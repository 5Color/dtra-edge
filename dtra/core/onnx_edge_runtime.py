"""Pi 5 / NPU / iGPU / CPU Static ONNX Opset 17 + Pure-NumPy `StaticCellPool` Edge Runtime.

Implements Section 2.3 & Step 3 of the DTRA Next-Gen Unified Architecture:
1. Static Perception Graph (`ResNet-18 L1-L3` + `FrozenORFTrunk` + visual key/CMC projections):
   Compiled once to static-shape ONNX opset 17 (`dtra_*_orf_trunk_opset17.onnx`) with zero
   dynamic control flow or unsupported operators, outputting fixed-size float32 vectors
   `(phi_orf [1, M], p_scaled [1, D_p], key_vis [1, 64], cmc_vis [1, 256])`.
2. Dynamic Routing, Motor Control & Real-Time Online Learning (`EdgeStaticOrganRuntime`):
   100% pure `NumPy BLAS` over preallocated contiguous `StaticCellPool` (`K_max` slots +
   `valid_mask` bitmap, zero recompilation, zero `torch`/Autograd dependency at runtime),
   completing `OrganResonantRouter + Top-5 CMC + StaticCellPool BLAS + BSpline + GatedDirectionalRLS`
   in `< 0.15 ms` on CPU (`< 10 ms` end-to-end including dual-camera ONNX Runtime execution).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dtra.core.analytic_organ_core import (
    AnalyticBasisSlot,
    AnalyticCellSlot,
    AnalyticMagneticKeyExtractor,
    AnalyticOrganPolicy,
    AnalyticOrganRouter,
    AnalyticSharedBasisBank,
    GatedDirectionalRLS,
    RLSConfig,
    StaticCellPool,
    compute_delta_z_pad,
    decay_refractory_penalties,
    encode_text_hash_np,
    evaluate_myelin_handoff_from_vis,
    l2_normalize_np,
    update_stall_streak_from_eef,
)
from dtra.core.bspline_core import build_clamped_knot_vector, build_design_matrix


def _rerank_leaf_from_precomputed_vis_np(
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    q_vis: np.ndarray,
    prop_single: np.ndarray,
    lang_single: np.ndarray,
    slot_vis_sigs: Sequence[np.ndarray],
    slot_prop_sigs: Sequence[np.ndarray],
    slot_lang_sigs: Sequence[np.ndarray],
    margin_thresh: float = 0.12,
    raw_cand_scores: Optional[np.ndarray] = None,
    lang_bucket_ids: Optional[Sequence[int]] = None,
    lang_bucket_gap: float = 0.20,
) -> Tuple[int, float]:
    """O(1) Leaf Top-5 3-modality CMC using `cmc_vis` precomputed by the static ONNX graph.

    `lang_bucket_ids` mirrors `AnalyticMagneticKeyExtractor.rerank_leaf_candidates_cmc` (Track A).
    """
    m = len(cand_ids)
    if m <= 1 or len(slot_vis_sigs) <= int(np.max(cand_ids)):
        return int(cand_ids[0]), 1.0

    order = np.argsort(-cand_scores)
    top_idx = cand_ids[order]
    top_vals = cand_scores[order]
    raw_vals = raw_cand_scores[order] if raw_cand_scores is not None else top_vals
    raw_margin = float(raw_vals[0] - raw_vals[1])

    q_lang = l2_normalize_np(lang_single.reshape(-1), axis=0)
    cand_langs = np.stack([slot_lang_sigs[int(i)] for i in top_idx], axis=0)
    q_lang_sims = cand_langs @ q_lang
    score_gaps = top_vals[0] - top_vals

    exact_dup_mask = (q_lang_sims > 0.998) & (score_gaps < margin_thresh)
    if lang_bucket_ids:
        bucket_mask = np.isin(top_idx, np.asarray(list(lang_bucket_ids), dtype=np.int64))
        exact_dup_mask = exact_dup_mask | (
            bucket_mask & (q_lang_sims > 0.998) & (score_gaps < float(lang_bucket_gap))
        )
    sim_lang_mask = (q_lang_sims > 0.88) & (score_gaps < 0.06)
    need_rerank = (int(exact_dup_mask.sum()) >= 2) or (int(sim_lang_mask.sum()) >= 2) or (raw_margin < 0.05)
    if not need_rerank:
        return int(top_idx[0]), max(0.0, raw_margin)

    if int(exact_dup_mask.sum()) >= 2:
        sub_pos = np.nonzero(exact_dup_mask)[0]
        c_idx = top_idx[sub_pos]
        s_lang_cm = np.zeros(len(c_idx), dtype=np.float32)
        w_l, w_v, w_p = 0.0, 0.25, 0.04
    else:
        sub_pos = np.nonzero(sim_lang_mask)[0] if int(sim_lang_mask.sum()) >= 2 else np.array([0, 1])
        c_idx = top_idx[sub_pos]
        p_lang = np.stack([slot_lang_sigs[int(i)] for i in c_idx], axis=0)
        mu_lang = p_lang.mean(axis=0, keepdims=True)
        p_lang_res = l2_normalize_np(p_lang - mu_lang, axis=-1)
        q_lang_res = l2_normalize_np(q_lang[None, :] - mu_lang, axis=-1)
        s_lang_cm = (q_lang_res @ p_lang_res.T).reshape(-1)
        w_l, w_v, w_p = 0.20, 0.04, 0.01

    p_vis = np.stack([slot_vis_sigs[int(i)] for i in c_idx], axis=0)
    mu_vis = p_vis.mean(axis=0, keepdims=True)
    p_vis_res = l2_normalize_np(p_vis - mu_vis, axis=-1)
    q_vis_res = l2_normalize_np(q_vis.reshape(1, -1) - mu_vis, axis=-1)
    s_vis_cm = (q_vis_res @ p_vis_res.T).reshape(-1)

    p_prop = np.stack([slot_prop_sigs[int(i)] for i in c_idx], axis=0)
    mu_prop = p_prop.mean(axis=0, keepdims=True)
    sd_prop = np.maximum(p_prop.std(axis=0, keepdims=True), 1e-2)
    p_prop_res = l2_normalize_np((p_prop - mu_prop) / sd_prop, axis=-1)
    q_prop_res = l2_normalize_np((prop_single.reshape(1, -1) - mu_prop) / sd_prop, axis=-1)
    s_prop_cm = (q_prop_res @ p_prop_res.T).reshape(-1)

    cmc_boost = w_l * s_lang_cm + w_v * s_vis_cm + w_p * s_prop_cm
    s_comb = top_vals[sub_pos] + cmc_boost
    s_raw_cmc = raw_vals[sub_pos] + cmc_boost
    if len(s_raw_cmc) >= 2:
        sr_sort = np.sort(s_raw_cmc)[::-1]
        cmc_margin = max(0.0, float(sr_sort[0] - sr_sort[1]))
    else:
        cmc_margin = max(0.0, raw_margin)
    return int(c_idx[int(np.argmax(s_comb))]), cmc_margin


class EdgeStaticOrganRuntime:
    """Zero-PyTorch Edge Runtime (`ONNX Runtime opset 17` + `StaticCellPool` Pure-NumPy BLAS).

    Runs on Raspberry Pi 5 ARM64 / NPU / OpenVINO / CPU with zero `torch` dependency:
    - Static perception (`ResNet-18 L1-L3` + `FrozenORFTrunk` + visual projections) executes
      inside an optimized ONNX Runtime session (`CPUExecutionProvider` / NPU EP).
    - Dynamic sub-linear routing (`Organ -> Region -> Cell` + Leaf Top-5 CMC), `StaticCellPool`
      low-rank control-point readout, B-spline decoding, `sparse_myelin` forward transitions,
      and 1-step `GatedDirectionalRLS` online plasticity execute in `< 0.15 ms` pure NumPy BLAS.
    """

    def __init__(
        self,
        meta: Dict[str, Any],
        static_pool: StaticCellPool,
        w_dz_proj_pool: np.ndarray,
        basis_bank: AnalyticSharedBasisBank,
        router: AnalyticOrganRouter,
        w_prop_key: np.ndarray,
        w_lang_key: np.ndarray,
        proprio_scale: np.ndarray,
        slot_vis_sigs: List[np.ndarray],
        slot_prop_sigs: List[np.ndarray],
        slot_lang_sigs: List[np.ndarray],
        cell_meta: List[Dict[str, Any]],
        entry_vis_sigs: Dict[int, np.ndarray],
        entry_prop_means: Dict[int, np.ndarray],
        rls_config: RLSConfig,
        onnx_path: Optional[str | Path] = None,
        ort_session: Any = None,
        intra_op_num_threads: int = 4,
        providers: Optional[List[str]] = None,
    ) -> None:
        self.meta = dict(meta)
        self.pool_mode = str(meta["pool_mode"])
        self.m_dim = int(meta["m_dim"])
        self.rank = int(meta["rank"])
        self.num_knots = int(meta["num_knots"])
        self.num_cp = int(meta["num_cp"])
        self.horizon = int(meta["horizon"])
        self.action_dim = int(meta["action_dim"])
        self.proprio_dim = int(meta["proprio_dim"])
        self.out_dim = self.num_cp * self.action_dim
        self.d_topo = int(meta["d_topo"])
        self.d_lang = int(meta["d_lang"])
        self.binary_gripper = bool(meta["binary_gripper"])
        self.gripper_hysteresis = float(meta["gripper_hysteresis"])
        self.clip_action_bound = float(meta["clip_action_bound"])
        self.enable_delta_z_proj = bool(meta["enable_delta_z_proj"])
        self.dz_max_norm = float(meta.get("dz_max_norm", 0.65))
        self.dz_compliance_gain = float(meta.get("dz_compliance_gain", 1.0))
        self.input_hw = int(meta.get("input_hw", 128))

        self.static_pool = static_pool
        self.w_dz_proj_pool = np.ascontiguousarray(w_dz_proj_pool, dtype=np.float32)
        self.w_dz_proj_pool.setflags(write=False)

        self.basis_bank = basis_bank
        self.router = router
        self.w_prop_key = np.ascontiguousarray(w_prop_key, dtype=np.float32)
        self.w_prop_key.setflags(write=False)
        self.w_lang_key = np.ascontiguousarray(w_lang_key, dtype=np.float32)
        self.w_lang_key.setflags(write=False)
        self.proprio_scale = np.ascontiguousarray(proprio_scale, dtype=np.float32)
        self.proprio_scale.setflags(write=False)

        self.slot_vis_sigs = slot_vis_sigs
        self.slot_prop_sigs = slot_prop_sigs
        self.slot_lang_sigs = slot_lang_sigs

        self.rls = GatedDirectionalRLS(rls_config)

        # Build AnalyticCellSlot handles backed directly by StaticCellPool buffers (zero duplication!)
        self.cells: List[AnalyticCellSlot] = []
        active_k = int(meta["num_active_cells"])
        for cid in range(active_k):
            cm = cell_meta[cid]
            v_view = self.static_pool.V_pool[cid]
            v_view.setflags(write=False)
            anc_view = self.static_pool.A_anchor_pool[cid]
            anc_view.setflags(write=False)
            key_view = self.static_pool.key_pool[cid]
            key_view.setflags(write=False)
            dz_view = self.w_dz_proj_pool[cid]
            dz_view.setflags(write=False)

            slot = AnalyticCellSlot(
                cell_id=cid,
                basis_idx=int(self.static_pool.basis_idx_pool[cid]),
                rank=self.rank,
                m_dim=self.m_dim,
                proprio_dim=self.proprio_dim,
                out_dim=self.out_dim,
                mag_key=key_view,
                anchor_mu=self.router.cell_anchors[cid],
                V_r=v_view,
                A_r=self.static_pool.A_pool[cid],  # Direct mutable view into StaticCellPool!
                A_r_anchor=anc_view,
                P_r=self.static_pool.P_pool[cid],  # Direct mutable view into StaticCellPool!
                W_dz_proj=dz_view,
                W_full=None,
                svd_energy_ratio=float(cm.get("svd_energy_ratio", 1.0)),
                parent_task_id=int(cm.get("parent_task_id", cid)),
                subcell_idx=int(cm.get("subcell_idx", 0)),
                predecessor_cell=cm.get("predecessor_cell", None),
                entry_vis_sig=entry_vis_sigs.get(cid),
                entry_prop_mean=entry_prop_means.get(cid),
                entry_gripper_closed=cm.get("entry_gripper_closed", None),
            )
            self.cells.append(slot)

        kv = build_clamped_knot_vector(self.num_cp, degree=3)
        b_mat, _ = build_design_matrix(np.linspace(0.0, 1.0, self.horizon), self.num_cp, 3, kv)
        self.bspline_b = np.ascontiguousarray(b_mat, dtype=np.float32)
        self.bspline_pinv = np.ascontiguousarray(np.linalg.pinv(self.bspline_b), dtype=np.float32)

        self.onnx_path = Path(onnx_path) if onnx_path is not None else None
        self.ort_session = ort_session
        if self.ort_session is None and self.onnx_path is not None and self.onnx_path.exists():
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
            sess_opts.inter_op_num_threads = 1
            ep_list = providers or ["CPUExecutionProvider"]
            self.ort_session = ort.InferenceSession(
                str(self.onnx_path), sess_options=sess_opts, providers=ep_list
            )

        # Volatile episode / chunk QUERY state (reset to exact 0.0000 on snap-back)
        self.prev_selected: Optional[int] = None
        self.ep_gripper_state: float = -1.0
        self.ep_gripper_initialized: bool = False
        self.min_dwell_chunks: int = 3
        self.ep_refractory_cells: Dict[int, float] = {}
        self.ep_eef_history: List[np.ndarray] = []
        self.ep_cell_start_eef: Optional[np.ndarray] = None
        self.ep_cell_dwell_chunks: int = 0
        self.ep_stalled_streak: int = 0
        self.ep_chunk_count: int = 0
        self.ep_transitions: List[Dict[str, Any]] = []

        self.last_selected_cell: Optional[int] = None
        self.last_u_vec: Optional[np.ndarray] = None
        self.last_pred_cp: Optional[np.ndarray] = None
        self.last_voronoi_margin: float = 1.0
        self.last_u_geom: float = 0.0
        self.last_onnx_ms: float = 0.0
        self.last_cpu_dynamic_ms: float = 0.0

    def extract_perception_onnx(
        self,
        av_nchw: np.ndarray,
        eih_nchw: np.ndarray,
        prop_single: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Run static ONNX opset 17 perception graph -> `(phi_orf, p_sc, key_vis, cmc_vis, ms)`."""
        if self.ort_session is None:
            raise RuntimeError("ONNX Runtime session is not initialized on EdgeStaticOrganRuntime.")
        t0 = time.perf_counter()
        av_f32 = np.ascontiguousarray(av_nchw, dtype=np.float32)
        eih_f32 = np.ascontiguousarray(eih_nchw, dtype=np.float32)
        pr_f32 = np.ascontiguousarray(prop_single.reshape(1, self.proprio_dim), dtype=np.float32)
        phi_orf, p_sc, key_vis, cmc_vis = self.ort_session.run(
            None,
            {
                "agentview_f32": av_f32,
                "eye_in_hand_f32": eih_f32,
                "proprio": pr_f32,
            },
        )
        onnx_ms = (time.perf_counter() - t0) * 1000.0
        self.last_onnx_ms = onnx_ms
        return phi_orf, p_sc, key_vis, cmc_vis, onnx_ms

    def _evaluate_myelin_handoff_precomputed(
        self,
        cmc_vis: np.ndarray,
        prop_single: np.ndarray,
    ) -> Optional[int]:
        return evaluate_myelin_handoff_from_vis(
            prev_selected=self.prev_selected,
            cells=self.cells,
            sparse_myelin=self.router.sparse_myelin,
            refractory_cells=self.ep_refractory_cells,
            prop_single=prop_single,
            ep_eef_history=self.ep_eef_history,
            ep_cell_start_eef=self.ep_cell_start_eef,
            ep_cell_dwell_chunks=self.ep_cell_dwell_chunks,
            min_dwell_chunks=self.min_dwell_chunks,
            ep_stalled_streak=self.ep_stalled_streak,
            ep_gripper_state=self.ep_gripper_state,
            ep_chunk_count=self.ep_chunk_count,
            ep_transitions=self.ep_transitions,
            get_q_vis=lambda: cmc_vis,
        )

    def _apply_gripper_hysteresis(self, traj_chunk: np.ndarray) -> np.ndarray:
        out = traj_chunk.copy()
        g_col = self.action_dim - 1
        thr = self.gripper_hysteresis
        for k in range(out.shape[0]):
            g_val = float(out[k, g_col])
            if not self.ep_gripper_initialized:
                self.ep_gripper_state = 1.0 if g_val > 0.0 else -1.0
                self.ep_gripper_initialized = True
            elif g_val > thr:
                self.ep_gripper_state = 1.0
            elif g_val < -thr:
                self.ep_gripper_state = -1.0
            out[k, g_col] = self.ep_gripper_state
        return out

    def step_from_perception(
        self,
        phi_orf: np.ndarray,
        p_sc: np.ndarray,
        key_vis: np.ndarray,
        cmc_vis: np.ndarray,
        prop_single: np.ndarray,
        lang_single: np.ndarray,
        apply_hysteresis: bool = True,
    ) -> Tuple[np.ndarray, int, Dict[str, float]]:
        """Execute `< 0.1 ms` pure-NumPy BLAS routing + `StaticCellPool` readout + B-spline decode."""
        t0 = time.perf_counter()
        pr_1 = prop_single.reshape(1, self.proprio_dim).astype(np.float32, copy=False)
        lg_1 = lang_single.reshape(1, self.d_lang).astype(np.float32, copy=False)

        if self.prev_selected is not None:
            self.ep_stalled_streak = update_stall_streak_from_eef(
                pr_1, self.ep_eef_history, self.ep_stalled_streak
            )
            cur_prev = self.cells[self.prev_selected]
            adj_prev = self.router.sparse_myelin.get(self.prev_selected, {})
            has_fwd = any(float(self.ep_refractory_cells.get(d, 0.0)) < 0.75 for d in adj_prev)
            decay_refractory_penalties(
                refractory_cells=self.ep_refractory_cells,
                cur_cell=cur_prev,
                ep_cell_dwell_chunks=self.ep_cell_dwell_chunks,
                ep_stalled_streak=self.ep_stalled_streak,
                ep_gripper_initialized=self.ep_gripper_initialized,
                ep_gripper_state=self.ep_gripper_state,
                has_forward_avail=has_fwd,
            )

        excited_cid = self._evaluate_myelin_handoff_precomputed(cmc_vis, pr_1)

        kp = l2_normalize_np(pr_1 @ self.w_prop_key, axis=-1)
        kl = l2_normalize_np(lg_1 @ self.w_lang_key, axis=-1)
        x_q = l2_normalize_np(0.25 * key_vis + 0.10 * kp + 0.65 * kl, axis=-1)[0]

        cand_ids, cand_scores, comps = self.router.route_top_m_candidates(
            x_q,
            prev_cell=self.prev_selected,
            refractory_cells=self.ep_refractory_cells,
            excited_cell=excited_cid,
            query_lang=lg_1,
        )
        bucket_ids = self.router.last_lang_bucket_ids if self.router.lang_bucket_merge else []
        cmc_kwargs: Dict[str, Any] = {}
        if bucket_ids:
            cmc_kwargs = {"lang_bucket_ids": bucket_ids, "lang_bucket_gap": self.router.lang_bucket_gap}
        sel, cmc_margin = _rerank_leaf_from_precomputed_vis_np(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            q_vis=cmc_vis,
            prop_single=pr_1,
            lang_single=lg_1,
            slot_vis_sigs=self.slot_vis_sigs,
            slot_prop_sigs=self.slot_prop_sigs,
            slot_lang_sigs=self.slot_lang_sigs,
            raw_cand_scores=getattr(self.router, "_last_top_raw_scores", None),
            **cmc_kwargs,
        )
        v_margin = max(self.router.last_voronoi_margin, cmc_margin)
        self.router.last_voronoi_margin = v_margin

        eef_now = pr_1[0, :3].copy()
        if self.prev_selected is None or sel != self.prev_selected:
            if (
                self.prev_selected is not None
                and excited_cid is None
                and self.cells[self.prev_selected].predecessor_cell == sel
            ):
                self.ep_refractory_cells[self.prev_selected] = 1.20
                self.ep_transitions.append(
                    {
                        "chunk_idx": self.ep_chunk_count,
                        "from_cell": int(self.prev_selected),
                        "to_cell": int(sel),
                        "reason": "refractory_recovery",
                        "entry_res": 0.0,
                        "ee_dist_m": 0.0,
                    }
                )
            self.ep_cell_dwell_chunks = 1
            self.ep_stalled_streak = 0
            self.ep_cell_start_eef = eef_now.copy()
        else:
            self.ep_cell_dwell_chunks += 1
        self.ep_eef_history.append(eef_now)
        self.ep_chunk_count += 1
        self.prev_selected = sel

        # Direct contiguous StaticCellPool BLAS readout (zero object indirection)
        b_idx = int(self.static_pool.basis_idx_pool[sel])
        base_cp = self.basis_bank.predict_base_cp(b_idx, p_sc)
        z_proj = phi_orf @ self.static_pool.V_pool[sel]  # (1, rank)
        dz = x_q[None, :] - self.static_pool.key_pool[sel : sel + 1]
        cell = self.cells[sel]
        cell.delta_z_state[:] = dz[0]
        cell.last_delta_z_norm = float(np.linalg.norm(dz[0]))

        if self.enable_delta_z_proj:
            dz_pad = compute_delta_z_pad(
                dz,
                self.w_dz_proj_pool[sel],
                max_dz_norm=self.dz_max_norm,
                compliance_gain=self.dz_compliance_gain,
            )
        else:
            dz_pad = np.zeros((1, 4), dtype=np.float32)

        u_vec = np.empty((1, self.static_pool.u_dim), dtype=np.float32)
        r = self.rank
        pd = self.proprio_dim
        u_vec[0, :r] = z_proj[0]
        u_vec[0, r : r + pd] = p_sc[0]
        u_vec[0, r + pd : r + pd + 4] = dz_pad[0]
        u_vec[0, -1] = 1.0

        res_cp = u_vec @ self.static_pool.A_pool[sel]  # (1, out_dim)
        cp0 = (base_cp + res_cp).reshape(self.num_cp, self.action_dim)

        vq = self.router.cell_val_queries[sel]
        max_ex_cos = float(np.max(vq @ x_q)) if vq.size > 0 else float(x_q @ cell.anchor_mu)
        self.last_selected_cell = int(sel)
        self.last_u_vec = u_vec[0].copy()
        self.last_pred_cp = cp0.copy()
        self.last_voronoi_margin = float(v_margin)
        self.last_u_geom = max(0.0, 1.0 - max(max_ex_cos, float(x_q @ cell.anchor_mu)))

        traj = np.clip(self.bspline_b @ cp0, -self.clip_action_bound, self.clip_action_bound)
        if apply_hysteresis and self.binary_gripper:
            traj = self._apply_gripper_hysteresis(traj)

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        self.last_cpu_dynamic_ms = cpu_ms
        return traj, sel, {
            "cpu_dynamic_core_ms": round(cpu_ms, 5),
            "comparisons": float(comps),
            "voronoi_margin": round(float(v_margin), 4),
            "u_geom": round(self.last_u_geom, 4),
            "delta_z_norm": round(cell.last_delta_z_norm, 4),
        }

    def step(
        self,
        av_nchw: np.ndarray,
        eih_nchw: np.ndarray,
        prop_single: np.ndarray,
        lang_single: np.ndarray,
        apply_hysteresis: bool = True,
    ) -> Tuple[np.ndarray, int, Dict[str, float]]:
        """Full end-to-end step: Static ONNX opset 17 perception + Pure-NumPy `StaticCellPool` core."""
        t0 = time.perf_counter()
        phi_orf, p_sc, key_vis, cmc_vis, onnx_ms = self.extract_perception_onnx(
            av_nchw, eih_nchw, prop_single
        )
        traj, sel, dyn_info = self.step_from_perception(
            phi_orf=phi_orf,
            p_sc=p_sc,
            key_vis=key_vis,
            cmc_vis=cmc_vis,
            prop_single=prop_single,
            lang_single=lang_single,
            apply_hysteresis=apply_hysteresis,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        dyn_info["onnx_perception_ms"] = round(onnx_ms, 4)
        dyn_info["total_step_ms"] = round(total_ms, 4)
        return traj, sel, dyn_info

    def _num_distinct_tasks(self) -> int:
        return len({c.parent_task_id for c in self.cells})

    def recompute_updated_traj(self, prop_single: np.ndarray) -> np.ndarray:
        """Re-decode `(H, D)` action chunk immediately after an online local RLS `WRITE`."""
        if self.last_selected_cell is None or self.last_u_vec is None:
            raise RuntimeError("recompute_updated_traj requires a preceding step().")
        sel = self.last_selected_cell
        p_sc = prop_single.reshape(1, self.proprio_dim).astype(np.float32) * self.proprio_scale[None, :]
        cp_upd = (
            self.basis_bank.predict_base_cp(int(self.static_pool.basis_idx_pool[sel]), p_sc)
            + self.last_u_vec[None, :] @ self.static_pool.A_pool[sel]
        ).reshape(self.num_cp, self.action_dim)
        return np.clip(self.bspline_b @ cp_upd, -self.clip_action_bound, self.clip_action_bound)

    def online_write_mode_a(
        self,
        intervention_traj_norm: np.ndarray,
        external_u_geom: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Mode A online local `WRITE` directly into `StaticCellPool.A_pool[sel]` & `P_pool[sel]`."""
        if self.last_selected_cell is None or self.last_u_vec is None or self.last_pred_cp is None:
            raise RuntimeError("online_write_mode_a requires a preceding step().")
        target_cp = self.rls.build_mode_a_target_cp(
            intervention_traj_norm, self.bspline_pinv, clip_bound=max(1.25, self.clip_action_bound)
        )
        eff_u = (
            max(self.last_u_geom, float(external_u_geom))
            if external_u_geom is not None
            else self.last_u_geom
        )
        return self.rls.update_cell(
            cell=self.cells[self.last_selected_cell],
            u_vec=self.last_u_vec,
            pred_cp=self.last_pred_cp,
            target_cp=target_cp,
            voronoi_margin=self.last_voronoi_margin,
            u_geom=eff_u,
            num_distinct_tasks=self._num_distinct_tasks(),
            static_pool=self.static_pool,
        )

    def online_write_mode_b(
        self,
        joint_delta_norm: Optional[np.ndarray] = None,
        gripper_force_deficit_n: float = 0.0,
        servo_lag_norm: Optional[np.ndarray] = None,
        gripper_close_sign: float = -1.0,
        external_u_geom: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Mode B online local `WRITE` from physical sensor residuals ONLY (zero self-collapse)."""
        if self.last_selected_cell is None or self.last_u_vec is None or self.last_pred_cp is None:
            raise RuntimeError("online_write_mode_b requires a preceding step().")
        target_cp = self.rls.build_mode_b_target_cp(
            pred_cp=self.last_pred_cp,
            joint_delta_norm=joint_delta_norm,
            gripper_force_deficit_n=gripper_force_deficit_n,
            servo_lag_norm=servo_lag_norm,
            gripper_close_sign=gripper_close_sign,
            clip_bound=max(1.25, self.clip_action_bound),
        )
        eff_u = (
            max(self.last_u_geom, float(external_u_geom))
            if external_u_geom is not None
            else self.last_u_geom
        )
        return self.rls.update_cell(
            cell=self.cells[self.last_selected_cell],
            u_vec=self.last_u_vec,
            pred_cp=self.last_pred_cp,
            target_cp=target_cp,
            voronoi_margin=self.last_voronoi_margin,
            u_geom=eff_u,
            num_distinct_tasks=self._num_distinct_tasks(),
            static_pool=self.static_pool,
        )

    def chunk_snap_back(self) -> float:
        max_post = 0.0
        for c in self.cells:
            c.delta_z_state.fill(0.0)
            c.last_delta_z_norm = 0.0
            max_post = max(max_post, float(np.max(np.abs(c.delta_z_state))))
        self.last_selected_cell = None
        self.last_u_vec = None
        self.last_pred_cp = None
        return max_post

    def episode_snap_back(self) -> Tuple[float, float]:
        pre_max = 0.0
        post_max = 0.0
        for c in self.cells:
            pre_max = max(
                pre_max,
                float(np.max(np.abs(c.delta_z_state))),
                float(np.max(np.abs(c.episodic_trace))),
            )
            c.delta_z_state.fill(0.0)
            c.episodic_trace.fill(0.0)
            c.last_delta_z_norm = 0.0
            c.gripper_state = -1.0
            post_max = max(
                post_max,
                float(np.max(np.abs(c.delta_z_state))),
                float(np.max(np.abs(c.episodic_trace))),
            )
        self.prev_selected = None
        self.ep_gripper_state = -1.0
        self.ep_gripper_initialized = False
        self.ep_refractory_cells.clear()
        self.ep_eef_history.clear()
        self.ep_cell_start_eef = None
        self.ep_cell_dwell_chunks = 0
        self.ep_stalled_streak = 0
        self.ep_chunk_count = 0
        self.ep_transitions.clear()
        self.last_selected_cell = None
        self.last_u_vec = None
        self.last_pred_cp = None
        self.last_voronoi_margin = 1.0
        self.last_u_geom = 0.0
        return pre_max, post_max

    def reset_episode(self) -> None:
        self.episode_snap_back()

    def memory_summary_mb(self) -> Dict[str, float]:
        active_mb = self.static_pool.active_memory_mb(include_rls_state=True)
        prealloc_pool_mb = float(
            self.static_pool.V_pool.nbytes
            + self.static_pool.A_pool.nbytes
            + self.static_pool.A_anchor_pool.nbytes
            + self.static_pool.P_pool.nbytes
            + self.static_pool.key_pool.nbytes
            + self.w_dz_proj_pool.nbytes
        ) / (1024.0 * 1024.0)
        onnx_mb = (
            float(self.onnx_path.stat().st_size) / (1024.0 * 1024.0)
            if self.onnx_path is not None and self.onnx_path.exists()
            else 0.0
        )
        return {
            "active_cells": float(self.static_pool.active_count()),
            "k_max_slots": float(self.static_pool.k_max),
            "active_cells_with_rls_mb": round(active_mb, 4),
            "preallocated_static_pool_mb": round(prealloc_pool_mb, 4),
            "static_onnx_perception_mb": round(onnx_mb, 4),
            "total_package_disk_and_pool_mb": round(prealloc_pool_mb + onnx_mb, 4),
        }

    def save_pool_npz(self, path: str | Path) -> Path:
        """Save updated `StaticCellPool` + router + basis bank to a pure-NumPy `.npz` (`allow_pickle=False`)."""
        return save_static_organ_pool_npz(
            out_path=path,
            meta=self.meta,
            static_pool=self.static_pool,
            w_dz_proj_pool=self.w_dz_proj_pool,
            basis_bank=self.basis_bank,
            router=self.router,
            w_prop_key=self.w_prop_key,
            w_lang_key=self.w_lang_key,
            proprio_scale=self.proprio_scale,
            slot_vis_sigs=self.slot_vis_sigs,
            slot_prop_sigs=self.slot_prop_sigs,
            slot_lang_sigs=self.slot_lang_sigs,
            cells=self.cells,
            rls_cfg=self.rls.cfg,
        )

    @classmethod
    def from_package(
        cls,
        onnx_path: Optional[str | Path],
        pool_npz_path: str | Path,
        intra_op_num_threads: int = 4,
        providers: Optional[List[str]] = None,
    ) -> "EdgeStaticOrganRuntime":
        """Load a complete Zero-PyTorch `EdgeStaticOrganRuntime` from `.onnx` + `.npz`."""
        data = np.load(str(pool_npz_path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"][0]))

        k_max = int(meta["k_max"])
        m_dim = int(meta["m_dim"])
        rank = int(meta["rank"])
        proprio_dim = int(meta["proprio_dim"])
        num_cp = int(meta["num_cp"])
        action_dim = int(meta["action_dim"])
        out_dim = num_cp * action_dim
        d_topo = int(meta["d_topo"])

        pool = StaticCellPool(
            k_max=k_max,
            m_dim=m_dim,
            rank=rank,
            proprio_dim=proprio_dim,
            out_dim=out_dim,
            d_topo=d_topo,
        )
        pool.V_pool[:] = data["V_pool"]
        pool.A_pool[:] = data["A_pool"]
        pool.A_anchor_pool[:] = data["A_anchor_pool"]
        pool.P_pool[:] = data["P_pool"]
        pool.key_pool[:] = data["key_pool"]
        pool.basis_idx_pool[:] = data["basis_idx_pool"]
        pool.valid_mask[:] = data["valid_mask"]
        w_dz_proj_pool = data["w_dz_proj_pool"].copy()

        # Reconstruct frozen AnalyticSharedBasisBank
        basis_bank = AnalyticSharedBasisBank(
            num_knots=int(meta["num_knots"]),
            num_cp=num_cp,
            action_dim=action_dim,
        )
        n_bases = int(meta["num_bases"])
        if n_bases > 0:
            b_sigs = data["basis_sigs"]
            b_wpk = data["basis_wpk"]
            b_k2c = data["basis_k2c"]
            b_res = data["basis_own_res"]
            has_q = bool(meta.get("basis_has_ee_quartiles", False))
            b_q25 = data["basis_q25"] if has_q else None
            b_q75 = data["basis_q75"] if has_q else None
            b_std = data["basis_std"] if has_q else None
            for bi in range(n_bases):
                wpk_i = b_wpk[bi].copy()
                wpk_i.setflags(write=False)
                sig_i = b_sigs[bi].copy()
                sig_i.setflags(write=False)
                k2c_i = b_k2c[bi].copy()
                k2c_i.setflags(write=False)
                basis_bank.slots.append(
                    AnalyticBasisSlot(
                        slot_id=bi,
                        motion_sig=sig_i,
                        w_prop_to_knots=wpk_i,
                        knot_to_cp_mat=k2c_i,
                        num_knots=int(meta["num_knots"]),
                        num_cp=num_cp,
                        action_dim=action_dim,
                        p_q25_ee=b_q25[bi].copy() if b_q25 is not None else None,
                        p_q75_ee=b_q75[bi].copy() if b_q75 is not None else None,
                        p_std_ee=b_std[bi].copy() if b_std is not None else None,
                        own_res_ratio=float(b_res[bi]),
                        frozen=True,
                    )
                )

        # Reconstruct Anchor-Locked AnalyticOrganRouter
        router_meta = meta["router"]
        router = AnalyticOrganRouter(
            d_topo=d_topo,
            region_capacity=int(router_meta["region_capacity"]),
            margin_thresh=float(router_meta["margin_thresh"]),
            min_region_sim=float(router_meta["min_region_sim"]),
            leaf_top_m=int(router_meta["leaf_top_m"]),
            sparse_top_k=int(router_meta["sparse_top_k"]),
            eta_inertia=float(router_meta["eta_inertia"]),
            lang_bucket_merge=bool(router_meta.get("lang_bucket_merge", False)),
            lang_bucket_gap=float(router_meta.get("lang_bucket_gap", 0.20)),
        )
        for ok in data["organ_keys"]:
            ok_c = ok.copy()
            ok_c.setflags(write=False)
            router.organ_keys.append(ok_c)
        router.organ_regions = [[int(x) for x in grp] for grp in router_meta["organ_regions"]]

        for rk in data["region_keys"]:
            rk_c = rk.copy()
            rk_c.setflags(write=False)
            router.region_keys.append(rk_c)
        router.region_cells = [[int(x) for x in grp] for grp in router_meta["region_cells"]]
        router.region_to_organ = [int(x) for x in router_meta["region_to_organ"]]

        active_k = int(meta["num_active_cells"])
        c_anchors = data["cell_anchors"]
        c_self_sims = data["cell_self_sims"]
        vq_lens = data["val_q_lengths"]
        vq_concat = data["val_q_concat"]
        vq_off = 0
        for cid in range(active_k):
            ck_c = pool.key_pool[cid].copy()
            ck_c.setflags(write=False)
            ca_c = c_anchors[cid].copy()
            ca_c.setflags(write=False)
            router.cell_keys.append(ck_c)
            router.cell_anchors.append(ca_c)
            router.cell_self_sims.append(float(c_self_sims[cid]))
            ln = int(vq_lens[cid])
            router.cell_val_queries.append(vq_concat[vq_off : vq_off + ln].copy())
            vq_off += ln

        router.cell_to_region = [int(x) for x in router_meta["cell_to_region"]]
        router.cell_parent_task = [int(x) for x in router_meta["cell_parent_task"]]
        router.sparse_myelin = {
            int(k): {int(dst): float(w) for dst, w in adj.items()}
            for k, adj in router_meta["sparse_myelin"].items()
        }
        router.predecessor_of = {
            int(k): (int(v) if v is not None else None)
            for k, v in router_meta["predecessor_of"].items()
        }

        s_vis = [data["slot_vis_sigs"][i].copy() for i in range(active_k)]
        s_prop = [data["slot_prop_sigs"][i].copy() for i in range(active_k)]
        s_lang = [data["slot_lang_sigs"][i].copy() for i in range(active_k)]
        # Track A: retroactively rebuild the O(1) language bucket index from slot_lang_sigs
        router.rebuild_lang_buckets(s_lang)

        entry_vis_ids = [int(x) for x in meta.get("entry_vis_cell_ids", [])]
        entry_vis_sigs = (
            {cid: data["entry_vis_arr"][i].copy() for i, cid in enumerate(entry_vis_ids)}
            if entry_vis_ids
            else {}
        )
        entry_prop_ids = [int(x) for x in meta.get("entry_prop_cell_ids", [])]
        entry_prop_means = (
            {cid: data["entry_prop_arr"][i].copy() for i, cid in enumerate(entry_prop_ids)}
            if entry_prop_ids
            else {}
        )

        rls_cfg = RLSConfig(**meta["rls_config"])
        return cls(
            meta=meta,
            static_pool=pool,
            w_dz_proj_pool=w_dz_proj_pool,
            basis_bank=basis_bank,
            router=router,
            w_prop_key=data["w_prop_key"],
            w_lang_key=data["w_lang_key"],
            proprio_scale=data["proprio_scale"],
            slot_vis_sigs=s_vis,
            slot_prop_sigs=s_prop,
            slot_lang_sigs=s_lang,
            cell_meta=meta["cells"],
            entry_vis_sigs=entry_vis_sigs,
            entry_prop_means=entry_prop_means,
            rls_config=rls_cfg,
            onnx_path=onnx_path,
            intra_op_num_threads=intra_op_num_threads,
            providers=providers,
        )


def save_static_organ_pool_npz(
    out_path: str | Path,
    meta: Dict[str, Any],
    static_pool: StaticCellPool,
    w_dz_proj_pool: np.ndarray,
    basis_bank: AnalyticSharedBasisBank,
    router: AnalyticOrganRouter,
    w_prop_key: np.ndarray,
    w_lang_key: np.ndarray,
    proprio_scale: np.ndarray,
    slot_vis_sigs: Sequence[np.ndarray],
    slot_prop_sigs: Sequence[np.ndarray],
    slot_lang_sigs: Sequence[np.ndarray],
    cells: Sequence[AnalyticCellSlot],
    rls_cfg: RLSConfig,
) -> Path:
    """Serialize `StaticCellPool + BasisBank + OrganRouter + RLSConfig` to `.npz` (`allow_pickle=False`)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    active_k = len(cells)
    n_bases = len(basis_bank.slots)
    has_ee_q = n_bases > 0 and all(s.p_q25_ee is not None for s in basis_bank.slots)

    entry_vis_ids = [c.cell_id for c in cells if c.entry_vis_sig is not None]
    entry_prop_ids = [c.cell_id for c in cells if c.entry_prop_mean is not None]

    full_meta = {
        **meta,
        "k_max": static_pool.k_max,
        "num_active_cells": active_k,
        "num_bases": n_bases,
        "basis_has_ee_quartiles": has_ee_q,
        "entry_vis_cell_ids": entry_vis_ids,
        "entry_prop_cell_ids": entry_prop_ids,
        "rls_config": {
            "lambda_forget": rls_cfg.lambda_forget,
            "eta_rls": rls_cfg.eta_rls,
            "gamma_anchor": rls_cfg.gamma_anchor,
            "r_tube_max": rls_cfg.r_tube_max,
            "rls_delta": rls_cfg.rls_delta,
            "rho_cov_damp": rls_cfg.rho_cov_damp,
            "p_min": rls_cfg.p_min,
            "p_max": rls_cfg.p_max,
            "surprise_min": rls_cfg.surprise_min,
            "margin_min": rls_cfg.margin_min,
            "u_adapt_max": rls_cfg.u_adapt_max,
            "max_cp_step_clip": rls_cfg.max_cp_step_clip,
        },
        "router": {
            "region_capacity": router.region_capacity,
            "margin_thresh": router.margin_thresh,
            "min_region_sim": router.min_region_sim,
            "leaf_top_m": router.leaf_top_m,
            "sparse_top_k": router.sparse_top_k,
            "eta_inertia": router.eta_inertia,
            "lang_bucket_merge": bool(getattr(router, "lang_bucket_merge", False)),
            "lang_bucket_gap": float(getattr(router, "lang_bucket_gap", 0.20)),
            "organ_regions": router.organ_regions,
            "region_cells": router.region_cells,
            "region_to_organ": router.region_to_organ,
            "cell_to_region": router.cell_to_region,
            "cell_parent_task": router.cell_parent_task,
            "sparse_myelin": {
                str(src): {str(dst): w for dst, w in adj.items()}
                for src, adj in router.sparse_myelin.items()
            },
            "predecessor_of": {str(k): v for k, v in router.predecessor_of.items()},
        },
        "cells": [
            {
                "cell_id": c.cell_id,
                "basis_idx": c.basis_idx,
                "svd_energy_ratio": c.svd_energy_ratio,
                "parent_task_id": c.parent_task_id,
                "subcell_idx": c.subcell_idx,
                "predecessor_cell": c.predecessor_cell,
                "entry_gripper_closed": c.entry_gripper_closed,
            }
            for c in cells
        ],
    }

    vq_lengths = np.array([int(vq.shape[0]) for vq in router.cell_val_queries], dtype=np.int32)
    vq_concat = (
        np.concatenate(router.cell_val_queries, axis=0).astype(np.float32)
        if router.cell_val_queries
        else np.zeros((0, static_pool.d_topo), dtype=np.float32)
    )

    arrays: Dict[str, np.ndarray] = {
        "meta_json": np.array([json.dumps(full_meta, ensure_ascii=False)]),
        "V_pool": static_pool.V_pool,
        "A_pool": static_pool.A_pool,
        "A_anchor_pool": static_pool.A_anchor_pool,
        "P_pool": static_pool.P_pool,
        "key_pool": static_pool.key_pool,
        "basis_idx_pool": static_pool.basis_idx_pool,
        "valid_mask": static_pool.valid_mask,
        "w_dz_proj_pool": w_dz_proj_pool,
        "w_prop_key": np.asarray(w_prop_key, dtype=np.float32),
        "w_lang_key": np.asarray(w_lang_key, dtype=np.float32),
        "proprio_scale": np.asarray(proprio_scale, dtype=np.float32),
        "organ_keys": (
            np.stack(router.organ_keys, axis=0).astype(np.float32)
            if router.organ_keys
            else np.zeros((0, static_pool.d_topo), dtype=np.float32)
        ),
        "region_keys": (
            np.stack(router.region_keys, axis=0).astype(np.float32)
            if router.region_keys
            else np.zeros((0, static_pool.d_topo), dtype=np.float32)
        ),
        "cell_anchors": (
            np.stack(router.cell_anchors, axis=0).astype(np.float32)
            if router.cell_anchors
            else np.zeros((0, static_pool.d_topo), dtype=np.float32)
        ),
        "cell_self_sims": np.asarray(router.cell_self_sims, dtype=np.float32),
        "val_q_lengths": vq_lengths,
        "val_q_concat": vq_concat,
        "slot_vis_sigs": (
            np.stack(list(slot_vis_sigs), axis=0).astype(np.float32)
            if slot_vis_sigs
            else np.zeros((0, 256), dtype=np.float32)
        ),
        "slot_prop_sigs": (
            np.stack(list(slot_prop_sigs), axis=0).astype(np.float32)
            if slot_prop_sigs
            else np.zeros((0, static_pool.proprio_dim), dtype=np.float32)
        ),
        "slot_lang_sigs": (
            np.stack(list(slot_lang_sigs), axis=0).astype(np.float32)
            if slot_lang_sigs
            else np.zeros((0, 128), dtype=np.float32)
        ),
    }

    if n_bases > 0:
        arrays["basis_sigs"] = np.stack([s.motion_sig for s in basis_bank.slots], axis=0).astype(np.float32)
        arrays["basis_wpk"] = np.stack([s.w_prop_to_knots for s in basis_bank.slots], axis=0).astype(np.float32)
        arrays["basis_k2c"] = np.stack([s.knot_to_cp_mat for s in basis_bank.slots], axis=0).astype(np.float32)
        arrays["basis_own_res"] = np.array([s.own_res_ratio for s in basis_bank.slots], dtype=np.float32)
        if has_ee_q:
            arrays["basis_q25"] = np.stack([s.p_q25_ee for s in basis_bank.slots], axis=0).astype(np.float32)  # type: ignore[arg-type]
            arrays["basis_q75"] = np.stack([s.p_q75_ee for s in basis_bank.slots], axis=0).astype(np.float32)  # type: ignore[arg-type]
            arrays["basis_std"] = np.stack([s.p_std_ee for s in basis_bank.slots], axis=0).astype(np.float32)  # type: ignore[arg-type]

    if entry_vis_ids:
        arrays["entry_vis_arr"] = np.stack(
            [cells[cid].entry_vis_sig for cid in entry_vis_ids], axis=0  # type: ignore[arg-type]
        ).astype(np.float32)
    if entry_prop_ids:
        arrays["entry_prop_arr"] = np.stack(
            [cells[cid].entry_prop_mean for cid in entry_prop_ids], axis=0  # type: ignore[arg-type]
        ).astype(np.float32)

    np.savez(p, **arrays)
    return p


def export_analytic_policy_package(
    policy: AnalyticOrganPolicy,
    onnx_out_path: str | Path,
    pool_npz_out_path: str | Path,
    resnet_l1_l3_trunk: Optional[Any] = None,
    pretrained_resnet: bool = True,
    input_hw: int = 128,
    opset: int = 17,
    k_max_export: Optional[int] = None,
) -> Dict[str, Any]:
    """Export `ResNet-18 L1-L3 + FrozenORFTrunk` to ONNX opset 17 + `StaticCellPool` to `.npz`.

    Imports `torch` and `onnx` strictly inside this offline packaging function; the resulting
    `EdgeStaticOrganRuntime` runs with zero `torch` dependency on Raspberry Pi 5 / NPU / CPU.
    """
    try:
        import onnx as _onnx_mod  # type: ignore[import-not-found]
    except ImportError:
        _onnx_mod = None
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _BasicBlock18Export(nn.Module):
        def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=False)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample: Optional[nn.Module] = None
            if stride != 1 or in_planes != planes:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x if self.downsample is None else self.downsample(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    def _build_default_l1_l3(pretrained: bool) -> nn.Module:
        conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        bn1 = nn.BatchNorm2d(64)
        relu = nn.ReLU(inplace=False)
        maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        layer1 = nn.Sequential(_BasicBlock18Export(64, 64, 1), _BasicBlock18Export(64, 64, 1))
        layer2 = nn.Sequential(_BasicBlock18Export(64, 128, 2), _BasicBlock18Export(128, 128, 1))
        layer3 = nn.Sequential(_BasicBlock18Export(128, 256, 2), _BasicBlock18Export(256, 256, 1))
        holder = nn.ModuleDict(
            {
                "conv1": conv1,
                "bn1": bn1,
                "layer1": layer1,
                "layer2": layer2,
                "layer3": layer3,
            }
        )
        if pretrained:
            state = torch.hub.load_state_dict_from_url(
                "https://download.pytorch.org/models/resnet18-f37072fd.pth",
                progress=False,
                map_location="cpu",
            )
            holder.load_state_dict(state, strict=False)
        trunk = nn.Sequential(conv1, bn1, relu, maxpool, layer1, layer2, layer3)
        for p in trunk.parameters():
            p.requires_grad_(False)
        return trunk.eval()

    class _StaticDualCamORFPerceptionONNX(nn.Module):
        """Static-shape ONNX opset 17 module fusing `ResNet-18 L1-L3 + FrozenORFTrunk + Key/CMC`."""

        def __init__(
            self,
            cnn_trunk: nn.Module,
            pol: AnalyticOrganPolicy,
        ) -> None:
            super().__init__()
            self.cnn_trunk = cnn_trunk.cpu().eval()
            for p in self.cnn_trunk.parameters():
                p.requires_grad_(False)

            orf = pol.orf_trunk
            ke = pol.key_extractor
            self.pool_mode = orf.pool_mode
            self.tau = float(orf.tau)
            self.orf_norm = float(orf.orf_norm)

            self.register_buffer(
                "img_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "img_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            )
            self.register_buffer("proprio_scale", torch.from_numpy(orf.proprio_scale.copy()))
            self.register_buffer("pos_x", torch.from_numpy(orf.pos_x.copy()))
            self.register_buffer("pos_y", torch.from_numpy(orf.pos_y.copy()))
            self.register_buffer("w_vis_orf", torch.from_numpy(orf.w_vis_orf.copy()))
            self.register_buffer("w_jnt_orf", torch.from_numpy(orf.w_jnt_orf.copy()))
            self.register_buffer("w_key_vis", torch.from_numpy(ke.w_vis.copy()))
            self.register_buffer("w_rerank", torch.from_numpy(ke.w_rerank.copy()))

        @staticmethod
        def _l2_norm(x: torch.Tensor) -> torch.Tensor:
            n = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True))
            return x / torch.clamp(n, min=1e-8)

        def _pool_cam_orf(self, f: torch.Tensor) -> torch.Tensor:
            if self.pool_mode == "spatial_softmax":
                flat = f.reshape(1, 256, 64)
                mu = flat.mean(dim=-1, keepdim=True)
                sd = torch.sqrt(torch.mean((flat - mu) * (flat - mu), dim=-1, keepdim=True))
                z = (flat - mu) / torch.clamp(sd, min=1e-5)
                logits = z * (1.0 / self.tau)
                logits = logits - torch.max(logits, dim=-1, keepdim=True)[0]
                exp_l = torch.exp(logits)
                attn = exp_l / torch.clamp(torch.sum(exp_l, dim=-1, keepdim=True), min=1e-8)
                exp_x = torch.matmul(attn, self.pos_x)
                exp_y = torch.matmul(attn, self.pos_y)
                gap = torch.clamp(mu.squeeze(-1), min=0.0)
                mean_e = torch.clamp(gap.mean(dim=-1, keepdim=True), min=1e-6)
                energy_w = torch.sqrt(torch.clamp(gap / mean_e, min=0.0, max=9.0))
                gap_n = self._l2_norm(gap)
                return self._l2_norm(torch.cat([exp_x * energy_w, exp_y * energy_w, gap_n], dim=-1))

            f_c = f - f.mean(dim=(2, 3), keepdim=True)
            p2 = self._l2_norm(F.avg_pool2d(f, kernel_size=4, stride=4).reshape(1, 1024))
            p4 = self._l2_norm(F.avg_pool2d(f_c, kernel_size=2, stride=2).reshape(1, 4096))
            return self._l2_norm(torch.cat([0.75 * p2, p4], dim=-1))

        def forward(
            self,
            agentview_f32: torch.Tensor,
            eye_in_hand_f32: torch.Tensor,
            proprio: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            imgs = torch.cat([agentview_f32, eye_in_hand_f32], dim=0)
            imgs_n = (imgs * (1.0 / 255.0) - self.img_mean) / self.img_std
            f3 = self.cnn_trunk(imgs_n)
            fa = f3[0:1]
            fe = f3[1:2]

            # 1) FrozenORFTrunk expansion -> phi_orf (1, M) & p_sc (1, D_p)
            va = self._pool_cam_orf(fa)
            ve = self._pool_cam_orf(fe)
            v_vis = self._l2_norm(torch.cat([va, ve], dim=-1))

            p_sc = proprio * self.proprio_scale
            p_norm = torch.sqrt(torch.sum(p_sc * p_sc, dim=-1, keepdim=True))
            p_unit = p_sc / torch.clamp(p_norm, min=1.5)
            z_jnt = self._l2_norm(torch.cat([v_vis, 0.70 * p_unit], dim=-1))

            u_vis = torch.matmul(v_vis, self.w_vis_orf)
            u_jnt = torch.matmul(z_jnt, self.w_jnt_orf)
            phi_orf = (
                torch.cat([torch.cos(u_vis), torch.sin(u_vis), torch.cos(u_jnt), torch.sin(u_jnt)], dim=-1)
                * self.orf_norm
            )

            # 2) Magnetic key visual branch -> key_vis (1, 64)
            ga = fa.mean(dim=(2, 3))
            qa = F.avg_pool2d(fa, kernel_size=4, stride=4).reshape(1, 1024)
            ge = fe.mean(dim=(2, 3))
            qe = F.avg_pool2d(fe, kernel_size=4, stride=4).reshape(1, 1024)
            key_vis = self._l2_norm(torch.matmul(torch.cat([ga, qa, ge, qe], dim=-1), self.w_key_vis))

            # 3) Leaf Top-5 CMC visual branch -> cmc_vis (1, 256)
            fa_c = fa - fa.mean(dim=(2, 3), keepdim=True)
            fa_2 = F.avg_pool2d(fa_c, kernel_size=4, stride=4).reshape(1, 1024)
            fa_4 = F.avg_pool2d(fa_c, kernel_size=2, stride=2).reshape(1, 4096)
            fa_pad = F.pad(fa, (1, 1, 1, 1), mode="replicate")
            fa_avg3 = F.avg_pool2d(fa_pad, kernel_size=3, stride=1, padding=0)
            fa_dog = torch.abs(fa - fa_avg3).mean(dim=(2, 3))
            fe_c = fe - fe.mean(dim=(2, 3), keepdim=True)
            fe_2 = F.avg_pool2d(fe_c, kernel_size=4, stride=4).reshape(1, 1024)
            raw_cmc = torch.cat([fa_2, fa_4, fa_dog, fe_2], dim=-1)
            cmc_vis = self._l2_norm(torch.matmul(raw_cmc, self.w_rerank))

            return phi_orf, p_sc, key_vis, cmc_vis

    trunk_mod = (
        resnet_l1_l3_trunk
        if resnet_l1_l3_trunk is not None
        else _build_default_l1_l3(pretrained=pretrained_resnet)
    )
    export_mod = _StaticDualCamORFPerceptionONNX(trunk_mod, policy).eval()

    onnx_p = Path(onnx_out_path)
    onnx_p.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(12345)
    dummy_av_u8 = rng.integers(0, 256, size=(1, 3, input_hw, input_hw), dtype=np.uint8)
    dummy_eih_u8 = rng.integers(0, 256, size=(1, 3, input_hw, input_hw), dtype=np.uint8)
    dummy_prop = rng.normal(0.0, 0.2, size=(1, policy.proprio_dim)).astype(np.float32)

    t_av = torch.from_numpy(dummy_av_u8.astype(np.float32))
    t_eih = torch.from_numpy(dummy_eih_u8.astype(np.float32))
    t_pr = torch.from_numpy(dummy_prop)

    with torch.no_grad():
        pt_phi, pt_psc, pt_kvis, pt_cvis = export_mod(t_av, t_eih, t_pr)
        imgs_cat = torch.cat([t_av, t_eih], dim=0)
        imgs_n = (imgs_cat / 255.0 - export_mod.img_mean) / export_mod.img_std
        f3_ref = export_mod.cnn_trunk(imgs_n).numpy()
        fa_ref, fe_ref = f3_ref[0:1], f3_ref[1:2]

    export_kwargs: Dict[str, Any] = dict(
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=["agentview_f32", "eye_in_hand_f32", "proprio"],
        output_names=["phi_orf", "p_scaled", "key_vis", "cmc_vis"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    if _onnx_mod is not None:
        torch.onnx.export(export_mod, (t_av, t_eih, t_pr), str(onnx_p), **export_kwargs)
        onnx_model = _onnx_mod.load(str(onnx_p))
        _onnx_mod.checker.check_model(onnx_model)
    else:
        # Standard ONNX opset 17 export via PyTorch's C++ protobuf serializer when Python `onnx` wheel is absent
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

        orig_fn = getattr(onnx_proto_utils, "_add_onnxscript_fn", None)
        try:
            if orig_fn is not None:
                onnx_proto_utils._add_onnxscript_fn = (  # type: ignore[assignment]
                    lambda proto, custom_opsets: proto if not custom_opsets else orig_fn(proto, custom_opsets)
                )
            torch.onnx.export(export_mod, (t_av, t_eih, t_pr), str(onnx_p), **export_kwargs)
        finally:
            if orig_fn is not None:
                onnx_proto_utils._add_onnxscript_fn = orig_fn  # type: ignore[assignment]

    # Compact or resize StaticCellPool if k_max_export is specified
    eff_k_max = int(k_max_export) if k_max_export is not None else policy.static_pool.k_max
    if eff_k_max < len(policy.cells):
        raise ValueError(f"k_max_export ({eff_k_max}) < active cells ({len(policy.cells)})")

    export_pool = StaticCellPool(
        k_max=eff_k_max,
        m_dim=policy.m_dim,
        rank=policy.rank,
        proprio_dim=policy.proprio_dim,
        out_dim=policy.out_dim,
        d_topo=policy.d_topo,
    )
    w_dz_proj_pool = np.zeros((eff_k_max, policy.d_topo, 4), dtype=np.float32)
    for c in policy.cells:
        export_pool.write_cell(c)
        w_dz_proj_pool[c.cell_id] = c.W_dz_proj

    meta = {
        "format_version": "dtra_nextgen_static_edge_v1",
        "pool_mode": policy.pool_mode,
        "m_dim": policy.m_dim,
        "rank": policy.rank,
        "num_knots": policy.num_knots,
        "num_cp": policy.num_cp,
        "horizon": policy.horizon,
        "action_dim": policy.action_dim,
        "proprio_dim": policy.proprio_dim,
        "d_topo": policy.d_topo,
        "d_lang": policy.d_lang,
        "binary_gripper": policy.binary_gripper,
        "gripper_hysteresis": policy.gripper_hysteresis,
        "clip_action_bound": policy.clip_action_bound,
        "enable_delta_z_proj": policy.enable_delta_z_proj,
        "dz_max_norm": policy.dz_max_norm,
        "dz_compliance_gain": policy.dz_compliance_gain,
        "input_hw": int(input_hw),
        "onnx_opset": int(opset),
    }

    npz_p = save_static_organ_pool_npz(
        out_path=pool_npz_out_path,
        meta=meta,
        static_pool=export_pool,
        w_dz_proj_pool=w_dz_proj_pool,
        basis_bank=policy.basis_bank,
        router=policy.router,
        w_prop_key=policy.key_extractor.w_prop,
        w_lang_key=policy.key_extractor.w_lang,
        proprio_scale=policy.orf_trunk.proprio_scale,
        slot_vis_sigs=policy.key_extractor.slot_vis_sigs,
        slot_prop_sigs=policy.key_extractor.slot_prop_sigs,
        slot_lang_sigs=policy.key_extractor.slot_lang_sigs,
        cells=policy.cells,
        rls_cfg=policy.rls.cfg,
    )

    # Verify ONNX Runtime + EdgeStaticOrganRuntime numerical parity vs AnalyticOrganPolicy
    edge_rt = EdgeStaticOrganRuntime.from_package(onnx_p, npz_p, intra_op_num_threads=4)
    ort_phi, ort_psc, ort_kvis, ort_cvis, _ = edge_rt.extract_perception_onnx(
        dummy_av_u8, dummy_eih_u8, dummy_prop
    )
    max_perc_diff = float(
        max(
            np.max(np.abs(pt_phi.numpy() - ort_phi)),
            np.max(np.abs(pt_psc.numpy() - ort_psc)),
            np.max(np.abs(pt_kvis.numpy() - ort_kvis)),
            np.max(np.abs(pt_cvis.numpy() - ort_cvis)),
        )
    )

    max_traj_diff = 0.0
    sel_match = True
    if len(policy.cells) > 0:
        lang_test = encode_text_hash_np("test parity instruction")[None, :]
        policy.reset_episode()
        edge_rt.reset_episode()
        traj_ref, sel_ref, _, _, _ = policy.step_numpy(fa_ref, fe_ref, dummy_prop, lang_test)
        traj_edge, sel_edge, _ = edge_rt.step(dummy_av_u8, dummy_eih_u8, dummy_prop, lang_test)
        max_traj_diff = float(np.max(np.abs(traj_ref - traj_edge)))
        sel_match = int(sel_ref) == int(sel_edge)
        policy.episode_snap_back()
        edge_rt.episode_snap_back()

    mem = edge_rt.memory_summary_mb()
    npz_mb = float(npz_p.stat().st_size) / (1024.0 * 1024.0)
    return {
        "onnx_path": str(onnx_p),
        "pool_npz_path": str(npz_p),
        "onnx_opset": int(opset),
        "onnx_size_mb": mem["static_onnx_perception_mb"],
        "pool_npz_size_mb": round(npz_mb, 4),
        "preallocated_static_pool_mb": mem["preallocated_static_pool_mb"],
        "active_cells_with_rls_mb": mem["active_cells_with_rls_mb"],
        "total_package_ram_mb": mem["total_package_disk_and_pool_mb"],
        "max_perception_abs_diff": max_perc_diff,
        "max_trajectory_abs_diff": max_traj_diff,
        "selected_cell_parity": sel_match,
    }
