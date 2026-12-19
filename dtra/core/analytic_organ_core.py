"""Zero-Autograd Pure-NumPy Analytic Organ Core for DTRA Next-Gen Architecture.

Implements the heterogeneous split runtime (Step 1 baseline + Step 2 slots):
- Perception features (`ResNet-18 layer3`, `(B, 256, 8, 8)`) enter as NumPy float32 arrays
  (extracted upstream under `torch.no_grad()` or ONNX Runtime opset 17).
- All pooling, Block-QR Orthogonal Random Features (`FrozenORFTrunk`), shared motor basis
  residual matching (`AnalyticSharedBasisBank`), streaming closed-form Ridge registration
  (`analytic_register`), gripper-weighted thin SVD compression (`svd_compress`),
  Anchor-Locked 3-level `Organ -> Region -> Cell` + Leaf Top-5 3-modality CMC routing
  (`AnalyticOrganRouter`), static memory pool (`StaticCellPool`), and B-Spline decoding
  are 100% pure NumPy BLAS with zero PyTorch/Autograd dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import zlib
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dtra.core.bspline_core import build_clamped_knot_vector, build_design_matrix


# Physical unit parity scaling for 12-d LIBERO proprioception:
# [ee_pos(3) in m (~0.1), gripper_qpos(2) in m (~0.02), joint_pos(7) in rad (~0.5)]
DEFAULT_PROPRIO_SCALE = np.array(
    [5.0, 5.0, 5.0, 25.0, 25.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)


def l2_normalize_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize a NumPy array along `axis` without mutating input."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32, copy=False)


def encode_text_hash_np(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic CRC32 word + char n-gram L2-normalized embedding (pure NumPy)."""
    cleaned = text.strip().lower()
    vec = np.zeros(dim, dtype=np.float32)

    def _det_hash(tag: str, token: str) -> int:
        return zlib.crc32(f"{tag}:{token}".encode("utf-8")) & 0xFFFFFFFF

    for tok in cleaned.replace("_", " ").split():
        t_idx = _det_hash("w", tok) % dim
        t_sign = 1.0 if (_det_hash("ws", tok) % 2 == 0) else -1.0
        vec[t_idx] += t_sign * 1.2
    for n in (2, 3, 4):
        for i in range(max(0, len(cleaned) - n + 1)):
            gram = cleaned[i : i + n]
            idx = _det_hash(f"c{n}", gram) % dim
            sign = 1.0 if (_det_hash("cs", gram) % 2 == 0) else -1.0
            vec[idx] += sign * 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _collect_demo_cut_candidates(
    ee_pos: np.ndarray,
    gripper_act: np.ndarray,
    min_seg_len: int,
) -> List[Tuple[int, int, float]]:
    """Return sorted physical boundary candidates `(cut_idx, priority_tier, vel_at_cut)`.

    Universal zero-hardcoding rules:
      - Tier 0 (`gripper_transition`): open<->close sign flip settled at the nearest
        post-transition EEF velocity local minimum (`[idx .. idx + 12]`), requiring
        meaningful `>= 0.10 m` EEF excursion both before and after the boundary.
      - Tier 1 (`vel_min_turn`): non-prehensile stroke completion where EEF speed hits
        a local minimum (`<= 0.85 * median`) with directional pivot (`cos < 0.20`)
        between two distinct `>= 0.12 m` manipulation excursions.
    """
    t_len = int(len(gripper_act))
    if t_len < 2 * min_seg_len:
        return []

    vel = np.linalg.norm(np.diff(ee_pos, axis=0, prepend=ee_pos[:1]), axis=-1)
    vel_s = np.convolve(vel, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    g_bin = (gripper_act > 0.0).astype(np.int32)
    g_diff = np.diff(g_bin, prepend=g_bin[0])

    candidates: List[Tuple[int, int, float]] = []

    for idx in np.nonzero(g_diff != 0)[0]:
        hi = min(t_len - 1, int(idx) + 12)
        cut = int(idx) + int(np.argmin(vel_s[int(idx) : hi + 1]))
        if min_seg_len <= cut <= t_len - min_seg_len:
            exc_pre = float(np.max(np.linalg.norm(ee_pos[:cut] - ee_pos[0], axis=-1)))
            exc_post = float(np.max(np.linalg.norm(ee_pos[cut:] - ee_pos[cut], axis=-1)))
            if exc_pre >= 0.10 and exc_post >= 0.10:
                candidates.append((cut, 0, float(vel_s[cut])))

    vel_med = float(np.median(vel_s))
    for t in range(min_seg_len, t_len - min_seg_len):
        if vel_s[t] > np.min(vel_s[max(0, t - 6) : min(t_len, t + 7)]) + 1e-7:
            continue
        if vel_s[t] > vel_med * 0.85:
            continue
        w_pre = ee_pos[t] - ee_pos[max(0, t - 25)]
        w_post = ee_pos[min(t_len - 1, t + 25)] - ee_pos[t]
        n_pre = float(np.linalg.norm(w_pre))
        n_post = float(np.linalg.norm(w_post))
        exc_pre = float(np.max(np.linalg.norm(ee_pos[: t + 1] - ee_pos[0], axis=-1)))
        exc_post = float(np.max(np.linalg.norm(ee_pos[t:] - ee_pos[t], axis=-1)))
        if exc_pre >= 0.12 and exc_post >= 0.12 and n_pre >= 0.05 and n_post >= 0.05:
            cos_turn = float(np.dot(w_pre, w_post) / (n_pre * n_post + 1e-8))
            if cos_turn < 0.20:
                candidates.append((t, 1, float(vel_s[t])))

    candidates.sort(key=lambda x: (x[1], x[2]))
    return candidates


def auto_segment_demo(
    ee_pos: np.ndarray,
    gripper_act: np.ndarray,
    min_seg_len: int = 48,
) -> List[Tuple[int, int]]:
    """Automatically segment a demonstration into `[start, end)` sub-skill intervals.

    Uses identical universal kinematic criteria on every task (gripper open<->close
    transitions + EEF local speed minima with directional pivot + minimum segment length).
    Atomic tasks return `[(0, T)]`; multi-stage composite tasks branch into `[(0, c1), ...]`.
    """
    t_len = int(len(gripper_act))
    candidates = _collect_demo_cut_candidates(ee_pos, gripper_act, min_seg_len=min_seg_len)
    if not candidates:
        return [(0, t_len)]

    cuts: List[int] = []
    for cut, _, _ in candidates:
        if all(abs(cut - c) >= min_seg_len for c in cuts):
            cuts.append(cut)
    cuts.sort()
    bounds = [0] + cuts + [t_len]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def align_demo_to_k_segments(
    ee_pos: np.ndarray,
    gripper_act: np.ndarray,
    target_k: int,
    min_seg_len: int = 48,
) -> List[Tuple[int, int]]:
    """Align a single demo to `target_k` physical sub-segments determined by task consensus."""
    t_len = int(len(gripper_act))
    if target_k <= 1 or t_len < target_k * 12:
        return [(0, t_len)]

    # Try strict min_seg_len first, then relaxed spacing if this demo was shorter than average
    for seg_floor in (min_seg_len, max(16, min_seg_len // 2), 12):
        cands = _collect_demo_cut_candidates(ee_pos, gripper_act, min_seg_len=seg_floor)
        cuts: List[int] = []
        for cut, _, _ in cands:
            if all(abs(cut - c) >= seg_floor for c in cuts):
                cuts.append(cut)
                if len(cuts) == target_k - 1:
                    break
        if len(cuts) == target_k - 1:
            cuts.sort()
            bounds = [0] + cuts + [t_len]
            return [(bounds[i], bounds[i + 1]) for i in range(target_k)]

    # Deterministic fallback if an outlier demo lacked a sharp turn: split at lowest velocity minima
    vel = np.linalg.norm(np.diff(ee_pos, axis=0, prepend=ee_pos[:1]), axis=-1)
    vel_s = np.convolve(vel, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    cuts = []
    margin = max(10, t_len // (target_k * 2))
    order = np.argsort(vel_s[margin : t_len - margin]) + margin
    for idx in order:
        c = int(idx)
        if all(abs(c - prev) >= margin for prev in cuts):
            cuts.append(c)
            if len(cuts) == target_k - 1:
                break
    if len(cuts) < target_k - 1:
        cuts = [int(round(t_len * i / target_k)) for i in range(1, target_k)]
    cuts.sort()
    bounds = [0] + cuts + [t_len]
    return [(bounds[i], bounds[i + 1]) for i in range(target_k)]


def segment_task_demos(
    demo_ee_list: Sequence[np.ndarray],
    demo_grip_list: Sequence[np.ndarray],
    min_seg_len: int = 48,
) -> Tuple[int, List[List[Tuple[int, int]]], Dict[int, int]]:
    """Determine modal sub-cell count `k_sub` across task demos and return aligned segments."""
    counts: Dict[int, int] = {}
    raw_segs_per_demo: List[List[Tuple[int, int]]] = []
    for ee, gr in zip(demo_ee_list, demo_grip_list):
        segs = auto_segment_demo(ee, gr, min_seg_len=min_seg_len)
        raw_segs_per_demo.append(segs)
        k = len(segs)
        counts[k] = counts.get(k, 0) + 1

    if not counts:
        return 1, [], {}

    # Select modal sub-skill count (tie-breaking toward fewer cells for parsimony)
    modal_k = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    if modal_k == 1:
        return 1, [[(0, len(ee))] for ee in demo_ee_list], counts

    raw_aligned: List[List[Tuple[int, int]]] = []
    for ee, gr, raw_s in zip(demo_ee_list, demo_grip_list, raw_segs_per_demo):
        if len(raw_s) == modal_k:
            raw_aligned.append(raw_s)
        else:
            raw_aligned.append(align_demo_to_k_segments(ee, gr, target_k=modal_k, min_seg_len=min_seg_len))

    # Universal DP consensus alignment across demos (eliminates phase-shift from outlier re-grasps)
    proto_ee: List[np.ndarray] = []
    proto_t: List[float] = []
    proto_g: List[float] = []
    for b_i in range(modal_k - 1):
        b_ees = [ee[min(len(ee) - 1, seg[b_i][1])] for ee, seg in zip(demo_ee_list, raw_aligned)]
        b_ts = [seg[b_i][1] / max(1.0, float(len(ee))) for ee, seg in zip(demo_ee_list, raw_aligned)]
        b_gs = [
            float(np.median(gr[seg[b_i][1] : min(len(gr), seg[b_i][1] + 12)]) > 0.0)
            for gr, seg in zip(demo_grip_list, raw_aligned)
        ]
        proto_ee.append(np.median(np.stack(b_ees, axis=0), axis=0))
        proto_t.append(float(np.median(b_ts)))
        proto_g.append(float(np.median(b_gs)))

    aligned: List[List[Tuple[int, int]]] = []
    min_gap = max(20, min_seg_len // 2)
    for (ee, gr), fallback_seg in zip(zip(demo_ee_list, demo_grip_list), raw_aligned):
        t_len = len(gr)
        if t_len <= 2 * min_gap:
            aligned.append(fallback_seg)
            continue
        cands_all = _collect_demo_cut_candidates(ee, gr, min_seg_len=min_gap)
        cand_ts = sorted(set(c[0] for c in cands_all))
        if len(cand_ts) < modal_k - 1:
            cand_ts = list(range(min_gap, t_len - min_gap, 4))
        if len(cand_ts) < modal_k - 1:
            aligned.append(fallback_seg)
            continue

        m_c = len(cand_ts)
        dp = np.full((modal_k - 1, m_c), 1e9, dtype=np.float64)
        parent = np.full((modal_k - 1, m_c), -1, dtype=np.int64)
        for j_idx, ct in enumerate(cand_ts):
            g_after = float(np.median(gr[ct : min(t_len, ct + 12)]) > 0.0)
            dp[0, j_idx] = (
                float(np.linalg.norm(ee[ct] - proto_ee[0])) / 0.08
                + 0.6 * abs(ct / float(t_len) - proto_t[0])
                + 0.8 * abs(g_after - proto_g[0])
            )
        for b_i in range(1, modal_k - 1):
            for j_idx, ct in enumerate(cand_ts):
                g_after = float(np.median(gr[ct : min(t_len, ct + 12)]) > 0.0)
                node_cost = (
                    float(np.linalg.norm(ee[ct] - proto_ee[b_i])) / 0.08
                    + 0.6 * abs(ct / float(t_len) - proto_t[b_i])
                    + 0.8 * abs(g_after - proto_g[b_i])
                )
                for p_idx, pt in enumerate(cand_ts[:j_idx]):
                    if ct - pt >= min_gap:
                        tot = dp[b_i - 1, p_idx] + node_cost
                        if tot < dp[b_i, j_idx]:
                            dp[b_i, j_idx] = tot
                            parent[b_i, j_idx] = p_idx

        best_last = int(np.argmin(dp[modal_k - 2]))
        if dp[modal_k - 2, best_last] >= 1e8:
            aligned.append(fallback_seg)
            continue
        chosen = [0] * (modal_k - 1)
        cur = best_last
        valid_backtrack = True
        for b_i in range(modal_k - 2, -1, -1):
            if cur < 0:
                valid_backtrack = False
                break
            chosen[b_i] = cand_ts[cur]
            cur = int(parent[b_i, cur])
        if not valid_backtrack:
            aligned.append(fallback_seg)
            continue
        bounds = [0] + chosen + [t_len]
        aligned.append([(bounds[i], bounds[i + 1]) for i in range(modal_k)])
    return modal_k, aligned, counts


def build_block_qr_orf_matrix(
    in_dim: int,
    out_dim: int,
    rng: np.random.Generator,
    gamma: float = 1.5,
) -> np.ndarray:
    """Construct block-orthogonal random projection matrix W of shape (in_dim, out_dim).

    Uses QR orthogonalization per block with sign stabilization so columns are
    orthonormal within blocks, scaled by `gamma * sqrt(in_dim)` so that for unit-norm
    inputs `||z||_2 = 1`, pre-activations `z @ W` have O(gamma) variance regardless of `in_dim`.
    """
    scale = float(gamma * math.sqrt(float(in_dim)))
    if in_dim >= out_dim:
        g = rng.standard_normal((in_dim, out_dim), dtype=np.float64)
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        q = q * signs[None, :]
        return (q * scale).astype(np.float32)

    blocks: List[np.ndarray] = []
    remaining = out_dim
    while remaining > 0:
        take = min(in_dim, remaining)
        g = rng.standard_normal((in_dim, in_dim), dtype=np.float64)
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        q = q[:, :take] * signs[None, :take]
        blocks.append(q)
        remaining -= take
    w = np.concatenate(blocks, axis=1)
    return (w * scale).astype(np.float32)


class FrozenORFTrunk:
    """Learning-free perceptual pooling + Block-QR Orthogonal Random Features (`M=1024`).

    Supports A/B switchable pooling modes over frozen `ResNet-18 layer3` `(B, 256, 8, 8)`:
      - `"spatial_softmax"`: Channel-wise spatial Z-score + sharp temperature (`tau=0.25`)
        expected `(x, y)` keypoints weighted by channel GAP energy + L2 norm.
      - `"multiscale_grid"`: `2x2` + `4x4` multi-scale spatial average pooling + L2 norm.
    Followed by permanently frozen multi-bandwidth Block-QR RBF-ORF expansion (`M=1024`).
    """

    def __init__(
        self,
        pool_mode: str = "spatial_softmax",
        m_dim: int = 1024,
        proprio_dim: int = 12,
        tau: float = 0.25,
        seed: int = 42,
        feat_channels: int = 256,
        grid_hw: Tuple[int, int] = (8, 8),
        proprio_scale: Optional[np.ndarray] = None,
    ) -> None:
        if pool_mode not in ("spatial_softmax", "multiscale_grid"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")
        if m_dim < 16 or (m_dim % 4) != 0:
            raise ValueError(f"m_dim ({m_dim}) must be >= 16 and divisible by 4.")

        self.pool_mode = pool_mode
        self.m_dim = int(m_dim)
        self.proprio_dim = int(proprio_dim)
        self.tau = float(tau)
        self.seed = int(seed)
        self.feat_channels = int(feat_channels)
        self.grid_h, self.grid_w = int(grid_hw[0]), int(grid_hw[1])

        if proprio_scale is not None:
            self.proprio_scale = np.asarray(proprio_scale, dtype=np.float32)
        elif proprio_dim == 12:
            self.proprio_scale = DEFAULT_PROPRIO_SCALE.copy()
        else:
            self.proprio_scale = np.ones(proprio_dim, dtype=np.float32)

        gy, gx = np.meshgrid(
            np.linspace(-1.0, 1.0, self.grid_h, dtype=np.float32),
            np.linspace(-1.0, 1.0, self.grid_w, dtype=np.float32),
            indexing="ij",
        )
        self.pos_x = gx.reshape(-1)  # (64,)
        self.pos_y = gy.reshape(-1)  # (64,)

        if pool_mode == "spatial_softmax":
            # Per cam: [w_e * exp_x (C), w_e * exp_y (C), l2(gap) (C)] = 3C -> dual cam = 6C
            self.vis_dim = self.feat_channels * 6
        else:
            # Per cam: [2x2 (4C), 4x4 (16C)] = 20C -> dual cam = 40C
            self.vis_dim = self.feat_channels * 40

        rng = np.random.default_rng(self.seed + 20261127)
        q_m = self.m_dim // 4
        joint_dim = self.vis_dim + self.proprio_dim

        # Shift-invariant paired [cos, sin] Block-QR ORF (256 vis projections + 256 joint projections -> M=1024)
        w_v1 = build_block_qr_orf_matrix(self.vis_dim, q_m // 2, rng, gamma=0.95)
        w_v2 = build_block_qr_orf_matrix(self.vis_dim, q_m - (q_m // 2), rng, gamma=1.85)
        self.w_vis_orf = np.ascontiguousarray(np.concatenate([w_v1, w_v2], axis=1), dtype=np.float32)

        w_j1 = build_block_qr_orf_matrix(joint_dim, q_m // 2, rng, gamma=1.10)
        w_j2 = build_block_qr_orf_matrix(joint_dim, q_m - (q_m // 2), rng, gamma=2.10)
        self.w_jnt_orf = np.ascontiguousarray(np.concatenate([w_j1, w_j2], axis=1), dtype=np.float32)

        self.orf_norm = float(1.0 / math.sqrt(float(self.m_dim // 2)))

    def scale_proprio(self, proprio: np.ndarray) -> np.ndarray:
        p = np.asarray(proprio, dtype=np.float32)
        if p.ndim == 1:
            p = p[None, :]
        return p * self.proprio_scale[None, :]

    def _pool_single_cam_spatial_softmax(self, feat: np.ndarray) -> np.ndarray:
        b, c, h, w = feat.shape
        flat = feat.reshape(b, c, h * w).astype(np.float32, copy=False)
        mu = flat.mean(axis=-1, keepdims=True)
        sd = flat.std(axis=-1, keepdims=True)
        z = (flat - mu) / np.maximum(sd, 1e-5)

        logits = z / self.tau
        logits = logits - logits.max(axis=-1, keepdims=True)
        exp_l = np.exp(logits)
        attn = exp_l / np.maximum(exp_l.sum(axis=-1, keepdims=True), 1e-8)

        if h == self.grid_h and w == self.grid_w:
            px, py = self.pos_x, self.pos_y
        else:
            gy, gx = np.meshgrid(
                np.linspace(-1.0, 1.0, h, dtype=np.float32),
                np.linspace(-1.0, 1.0, w, dtype=np.float32),
                indexing="ij",
            )
            px, py = gx.reshape(-1), gy.reshape(-1)

        exp_x = attn @ px  # (B, C)
        exp_y = attn @ py  # (B, C)

        gap = np.maximum(mu.squeeze(-1), 0.0)  # (B, C) channel energy
        mean_e = np.maximum(gap.mean(axis=-1, keepdims=True), 1e-6)
        # Active channels receive >1 weight, dead/zero channels receive 0 weight
        energy_w = np.sqrt(np.clip(gap / mean_e, 0.0, 9.0))
        wx = exp_x * energy_w
        wy = exp_y * energy_w
        gap_n = l2_normalize_np(gap, axis=-1)
        return l2_normalize_np(np.concatenate([wx, wy, gap_n], axis=-1), axis=-1)

    @staticmethod
    def _adaptive_avg_pool_8x8(feat: np.ndarray, grid: int) -> np.ndarray:
        b, c, h, w = feat.shape
        if h % grid == 0 and w % grid == 0:
            sh, sw = h // grid, w // grid
            return feat.reshape(b, c, grid, sh, grid, sw).mean(axis=(3, 5)).reshape(b, c * grid * grid)
        # Fallback general spatial bin average
        out = np.empty((b, c, grid, grid), dtype=np.float32)
        for iy in range(grid):
            y0 = (iy * h) // grid
            y1 = max(y0 + 1, ((iy + 1) * h) // grid)
            for ix in range(grid):
                x0 = (ix * w) // grid
                x1 = max(x0 + 1, ((ix + 1) * w) // grid)
                out[:, :, iy, ix] = feat[:, :, y0:y1, x0:x1].mean(axis=(2, 3))
        return out.reshape(b, c * grid * grid)

    def _pool_single_cam_multiscale(self, feat: np.ndarray) -> np.ndarray:
        f = feat.astype(np.float32, copy=False)
        f_centered = f - f.mean(axis=(2, 3), keepdims=True)
        p2 = l2_normalize_np(self._adaptive_avg_pool_8x8(f, 2), axis=-1)
        p4 = l2_normalize_np(self._adaptive_avg_pool_8x8(f_centered, 4), axis=-1)
        return l2_normalize_np(np.concatenate([0.75 * p2, p4], axis=-1), axis=-1)

    def pool_visual(self, fa: np.ndarray, fe: np.ndarray) -> np.ndarray:
        """Pool dual-camera `(B, 256, 8, 8)` maps into unit-norm visual vector `(B, vis_dim)`."""
        if self.pool_mode == "spatial_softmax":
            va = self._pool_single_cam_spatial_softmax(fa)
            ve = self._pool_single_cam_spatial_softmax(fe)
        else:
            va = self._pool_single_cam_multiscale(fa)
            ve = self._pool_single_cam_multiscale(fe)
        return l2_normalize_np(np.concatenate([va, ve], axis=-1), axis=-1)

    def forward_orf(
        self,
        fa: np.ndarray,
        fe: np.ndarray,
        proprio: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `(phi_orf (B, M=1024), p_scaled (B, 12))` in pure NumPy BLAS."""
        v_vis = self.pool_visual(fa, fe)
        p_sc = self.scale_proprio(proprio)
        p_unit = p_sc / np.maximum(np.linalg.norm(p_sc, axis=-1, keepdims=True), 1.5)
        z_jnt = l2_normalize_np(np.concatenate([v_vis, 0.70 * p_unit], axis=-1), axis=-1)

        u_vis = v_vis @ self.w_vis_orf
        u_jnt = z_jnt @ self.w_jnt_orf
        phi = (
            np.concatenate([np.cos(u_vis), np.sin(u_vis), np.cos(u_jnt), np.sin(u_jnt)], axis=-1)
            * self.orf_norm
        )
        return phi.astype(np.float32, copy=False), p_sc


@dataclass
class AnalyticBasisSlot:
    """Single permanently frozen `N_k=6` knot-compressed shared motor basis slot."""

    slot_id: int
    motion_sig: np.ndarray  # (D_sig,)
    w_prop_to_knots: np.ndarray  # (proprio_dim + 1, num_knots * action_dim)
    knot_to_cp_mat: np.ndarray  # (num_knots, num_cp)
    num_knots: int
    num_cp: int
    action_dim: int
    p_q25_ee: Optional[np.ndarray] = None
    p_q75_ee: Optional[np.ndarray] = None
    p_std_ee: Optional[np.ndarray] = None
    own_res_ratio: float = 1.0
    frozen: bool = True

    def predict_base_cp(self, p_scaled: np.ndarray) -> np.ndarray:
        """Return flattened `base_cp` of shape `(B, num_cp * action_dim)`."""
        b = p_scaled.shape[0]
        ones = np.ones((b, 1), dtype=np.float32)
        p_aug = np.concatenate([p_scaled, ones], axis=-1)  # (B, 13)
        knots = (p_aug @ self.w_prop_to_knots).reshape(b, self.num_knots, self.action_dim)
        # Interpolate N_k=6 knots -> num_cp=8 control points cleanly
        cp = np.einsum("mc,bcd->bmd", self.knot_to_cp_mat, knots)
        return cp.reshape(b, self.num_cp * self.action_dim).astype(np.float32, copy=False)


class AnalyticSharedBasisBank:
    """Zero-Autograd SharedBasisBank matching motion signatures and predicting `base_cp`.

    Once a basis slot is allocated, its weights are permanently frozen (`read-only` flags set)
    so subsequent tasks incur exact `0.0` drift.
    """

    def __init__(
        self,
        num_knots: int = 6,
        num_cp: int = 8,
        action_dim: int = 7,
        novelty_thresh: float = 0.88,
        max_bases: int = 48,
    ) -> None:
        self.num_knots = int(num_knots)
        self.num_cp = int(num_cp)
        self.action_dim = int(action_dim)
        self.novelty_thresh = float(novelty_thresh)
        self.max_bases = int(max_bases)
        self.slots: List[AnalyticBasisSlot] = []

        # Smooth B-spline resampling operator mapping N_k=6 knots -> num_cp=8 control points
        t_cp = np.linspace(0.0, 1.0, self.num_cp)
        kv = build_clamped_knot_vector(self.num_knots, degree=min(3, self.num_knots - 1))
        b_mat, _ = build_design_matrix(t_cp, self.num_knots, min(3, self.num_knots - 1), kv)
        self.knot_to_cp_mat = b_mat.astype(np.float32)  # (num_cp, num_knots)
        self.cp_to_knot_pinv = np.linalg.pinv(self.knot_to_cp_mat).astype(np.float32)  # (num_knots, num_cp)

    @property
    def active_basis_count(self) -> int:
        return len(self.slots)

    @staticmethod
    def compute_motion_signature(ctrl_gt: np.ndarray) -> np.ndarray:
        """Compute L2-normalized `[ctrl_mean, ctrl_diff]` signature from `(N, num_cp, action_dim)`."""
        c_mean = ctrl_gt.mean(axis=0).reshape(-1)
        c_diff = np.abs(ctrl_gt[:, 1:, :] - ctrl_gt[:, :-1, :]).mean(axis=0).reshape(-1)
        return l2_normalize_np(np.concatenate([c_mean, c_diff], axis=0), axis=0)

    def allocate_or_share_basis(
        self,
        motion_sig: np.ndarray,
        p_scaled: np.ndarray,
        ctrl_gt: np.ndarray,
    ) -> Tuple[int, bool, float]:
        """Match existing frozen basis if `cos >= novelty_thresh`, else fit & freeze a new slot."""
        sig = l2_normalize_np(motion_sig.reshape(-1), axis=0)
        best_sim = -1.0
        best_idx = -1
        if self.slots:
            sig_bank = np.stack([s.motion_sig for s in self.slots], axis=0)
            d_min = min(sig.shape[0], sig_bank.shape[1])
            sims = l2_normalize_np(sig_bank[:, :d_min], axis=-1) @ l2_normalize_np(sig[:d_min], axis=0)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if len(self.slots) >= self.max_bases:
                return best_idx, False, best_sim
            if best_sim >= self.novelty_thresh:
                # Verify variance-reduction & quartile workspace-envelope support invariants
                cand_slot = self.slots[best_idx]
                in_workspace_support = True
                if (
                    cand_slot.p_q25_ee is not None
                    and cand_slot.p_q75_ee is not None
                    and cand_slot.p_std_ee is not None
                    and p_scaled.shape[1] >= 3
                ):
                    new_q25 = np.percentile(p_scaled[:, :3], 25, axis=0)
                    new_q75 = np.percentile(p_scaled[:, :3], 75, axis=0)
                    new_std = p_scaled[:, :3].std(axis=0)
                    min_std = np.maximum(np.minimum(cand_slot.p_std_ee, new_std), 0.05)
                    env_gap = np.maximum(np.abs(new_q25 - cand_slot.p_q25_ee), np.abs(new_q75 - cand_slot.p_q75_ee))
                    in_workspace_support = bool(np.all(env_gap <= 1.8 * min_std))
                if in_workspace_support:
                    cand_base = cand_slot.predict_base_cp(p_scaled)
                    y_flat = ctrl_gt.reshape(ctrl_gt.shape[0], -1)
                    res_e = float(np.sum((y_flat - cand_base) ** 2))
                    raw_e = max(float(np.sum(y_flat * y_flat)), 1e-8)
                    cand_ratio = res_e / raw_e
                    if cand_ratio < 0.85 and cand_ratio <= max(0.30, 2.2 * cand_slot.own_res_ratio):
                        return best_idx, False, best_sim

        # Fit closed-form linear proprio -> N_k=6 knot basis for this new primitive
        n = p_scaled.shape[0]
        ones = np.ones((n, 1), dtype=np.float64)
        x_p = np.concatenate([p_scaled.astype(np.float64), ones], axis=-1)  # (N, 13)
        # Project control points `(N, num_cp, D)` into `N_k=6` knot targets `(N, num_knots * D)`
        knots_gt = np.einsum("km,nmd->nkd", self.cp_to_knot_pinv, ctrl_gt).reshape(
            n, self.num_knots * self.action_dim
        ).astype(np.float64)

        g_p = (x_p.T @ x_p) / max(1, n)
        reg = np.eye(x_p.shape[1], dtype=np.float64) * 1e-2
        reg[-1, -1] = 1e-8  # unpenalized mean trajectory offset
        c_p = (x_p.T @ knots_gt) / max(1, n)
        w_pk = np.linalg.solve(g_p + reg, c_p).astype(np.float32)

        w_pk.setflags(write=False)
        sig_ro = sig.copy()
        sig_ro.setflags(write=False)
        k2c_ro = self.knot_to_cp_mat.copy()
        k2c_ro.setflags(write=False)
        p_q25 = np.percentile(p_scaled[:, :3], 25, axis=0).astype(np.float32) if p_scaled.shape[1] >= 3 else None
        p_q75 = np.percentile(p_scaled[:, :3], 75, axis=0).astype(np.float32) if p_scaled.shape[1] >= 3 else None
        p_sd_ee = p_scaled[:, :3].std(axis=0).astype(np.float32) if p_scaled.shape[1] >= 3 else None

        slot = AnalyticBasisSlot(
            slot_id=len(self.slots),
            motion_sig=sig_ro,
            w_prop_to_knots=w_pk,
            knot_to_cp_mat=k2c_ro,
            num_knots=self.num_knots,
            num_cp=self.num_cp,
            action_dim=self.action_dim,
            p_q25_ee=p_q25,
            p_q75_ee=p_q75,
            p_std_ee=p_sd_ee,
            frozen=True,
        )
        own_base = slot.predict_base_cp(p_scaled)
        y_own = ctrl_gt.reshape(ctrl_gt.shape[0], -1)
        slot.own_res_ratio = float(np.sum((y_own - own_base) ** 2)) / max(float(np.sum(y_own * y_own)), 1e-8)
        self.slots.append(slot)
        return slot.slot_id, True, max(0.0, best_sim)

    def predict_base_cp(self, basis_idx: int, p_scaled: np.ndarray) -> np.ndarray:
        return self.slots[basis_idx].predict_base_cp(p_scaled)


@dataclass
class AnalyticCellSlot:
    """Single task Cell storing compressed `(V_r, A_r)` + Step 2 RLS slots + ephemeral buffers."""

    cell_id: int
    basis_idx: int
    rank: int
    m_dim: int
    proprio_dim: int
    out_dim: int
    mag_key: np.ndarray  # (64,)
    anchor_mu: np.ndarray  # (64,)
    V_r: np.ndarray  # (M, r) permanently frozen projection
    A_r: np.ndarray  # (r + proprio_dim + 4 + 1, out_dim) readout
    A_r_anchor: np.ndarray  # (r + proprio_dim + 4 + 1, out_dim) Step 2 anchor copy
    P_r: np.ndarray  # (r + proprio_dim + 4 + 1, r + proprio_dim + 4 + 1) Step 2 covariance
    W_dz_proj: np.ndarray  # (64, 4) fixed orthogonal projection for delta_z -> delta_z_proj(4)
    W_full: Optional[np.ndarray] = None  # (M + proprio_dim + 1, out_dim) optional pre-SVD diagnostic
    svd_energy_ratio: float = 1.0
    parent_task_id: int = -1
    subcell_idx: int = 0
    predecessor_cell: Optional[int] = None
    entry_vis_sig: Optional[np.ndarray] = None  # (256,) L2-normalized entry visual signature
    entry_prop_mean: Optional[np.ndarray] = None  # (12,) entry proprioception anchor
    entry_gripper_closed: Optional[bool] = None
    delta_z_state: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    episodic_trace: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    gripper_state: float = -1.0
    last_delta_z_norm: float = 0.0


class StaticCellPool:
    """Preallocated contiguous `float32` static memory pool (`K_max` slots, 0 recompilations)."""

    def __init__(
        self,
        k_max: int = 128,
        m_dim: int = 1024,
        rank: int = 32,
        proprio_dim: int = 12,
        out_dim: int = 56,
        d_topo: int = 64,
    ) -> None:
        self.k_max = int(k_max)
        self.m_dim = int(m_dim)
        self.rank = int(rank)
        self.proprio_dim = int(proprio_dim)
        self.out_dim = int(out_dim)
        self.d_topo = int(d_topo)
        self.u_dim = self.rank + self.proprio_dim + 4 + 1

        self.V_pool = np.zeros((self.k_max, self.m_dim, self.rank), dtype=np.float32)
        self.A_pool = np.zeros((self.k_max, self.u_dim, self.out_dim), dtype=np.float32)
        self.A_anchor_pool = np.zeros((self.k_max, self.u_dim, self.out_dim), dtype=np.float32)
        self.P_pool = np.zeros((self.k_max, self.u_dim, self.u_dim), dtype=np.float32)
        self.key_pool = np.zeros((self.k_max, self.d_topo), dtype=np.float32)
        self.basis_idx_pool = np.zeros(self.k_max, dtype=np.int32)
        self.valid_mask = np.zeros(self.k_max, dtype=bool)

    def write_cell(self, cell: AnalyticCellSlot) -> None:
        cid = cell.cell_id
        if cid < 0 or cid >= self.k_max:
            raise IndexError(f"cell_id {cid} exceeds StaticCellPool k_max={self.k_max}")
        r = min(self.rank, cell.V_r.shape[1])
        self.V_pool[cid, :, :r] = cell.V_r[:, :r]
        u_take = min(self.u_dim, cell.A_r.shape[0])
        self.A_pool[cid, :u_take, :] = cell.A_r[:u_take, :]
        self.A_anchor_pool[cid, :u_take, :] = cell.A_r_anchor[:u_take, :]
        self.P_pool[cid, :u_take, :u_take] = cell.P_r[:u_take, :u_take]
        self.key_pool[cid] = cell.mag_key
        self.basis_idx_pool[cid] = cell.basis_idx
        self.valid_mask[cid] = True

    def active_count(self) -> int:
        return int(self.valid_mask.sum())

    def active_memory_mb(self, include_rls_state: bool = False) -> float:
        k = max(0, self.active_count())
        v_bytes = k * self.m_dim * self.rank * 4
        a_bytes = k * self.u_dim * self.out_dim * 4
        k_bytes = k * self.d_topo * 4
        total = v_bytes + a_bytes + k_bytes
        if include_rls_state:
            total += k * self.u_dim * self.out_dim * 4  # A_anchor
            total += k * self.u_dim * self.u_dim * 4  # P_r
        return float(total) / (1024.0 * 1024.0)


def build_delta_z_proj_matrix(d_topo: int = 64, seed: int = 42) -> np.ndarray:
    """Construct fixed orthonormal `(d_topo, 4)` projection for `delta_z -> dz_pad`."""
    rng = np.random.default_rng(int(seed) + 991)
    w_dz = build_block_qr_orf_matrix(d_topo, 4, rng, gamma=1.0 / math.sqrt(float(d_topo)))
    w_dz.setflags(write=False)
    return w_dz


def compute_delta_z_pad(
    dz: np.ndarray,
    w_dz_proj: np.ndarray,
    max_dz_norm: float = 0.65,
    compliance_gain: float = 1.0,
) -> np.ndarray:
    """Compute norm-clipped, tanh-bounded `(B, 4)` ring compliance features."""
    dz_f = np.asarray(dz, dtype=np.float32)
    if dz_f.ndim == 1:
        dz_f = dz_f[None, :]
    if max_dz_norm > 0.0:
        norms = np.linalg.norm(dz_f, axis=-1, keepdims=True)
        scale = np.minimum(1.0, float(max_dz_norm) / np.maximum(norms, 1e-8))
        dz_f = dz_f * scale
    return (float(compliance_gain) * np.tanh(dz_f @ w_dz_proj)).astype(np.float32, copy=False)


def decay_refractory_penalties(
    refractory_cells: Dict[int, float],
    cur_cell: Optional["AnalyticCellSlot"],
    ep_cell_dwell_chunks: int,
    ep_stalled_streak: int,
    ep_gripper_initialized: bool,
    ep_gripper_state: float,
    has_forward_avail: bool,
    normal_decay: float = 0.80,
    recovery_decay: float = 0.40,
    clear_thresh: float = 0.05,
) -> bool:
    """Decay per-cell refractory penalties each chunk, accelerating under stall/mis-grasp."""
    if not refractory_cells:
        return False

    gripper_mismatch = bool(
        cur_cell is not None
        and cur_cell.entry_gripper_closed is True
        and ep_cell_dwell_chunks >= 2
        and ep_gripper_initialized
        and ep_gripper_state <= 0.0
    )
    downstream_stall = bool(
        cur_cell is not None
        and cur_cell.predecessor_cell is not None
        and ep_stalled_streak >= 2
        and (not has_forward_avail or ep_cell_dwell_chunks >= 4)
    )
    recovery_mode = gripper_mismatch or downstream_stall
    rate = float(recovery_decay) if recovery_mode else float(normal_decay)

    pred_id = cur_cell.predecessor_cell if cur_cell is not None else None
    to_del: List[int] = []
    for cid, pen in refractory_cells.items():
        eff_rate = rate * 0.85 if (recovery_mode and pred_id is not None and cid == pred_id) else rate
        new_pen = float(pen) * eff_rate
        if recovery_mode and gripper_mismatch and ep_stalled_streak >= 3 and pred_id is not None and cid == pred_id:
            new_pen = 0.0
        if new_pen < clear_thresh:
            to_del.append(cid)
        else:
            refractory_cells[cid] = new_pen
    for cid in to_del:
        del refractory_cells[cid]
    return recovery_mode


def update_stall_streak_from_eef(
    prop_single: np.ndarray,
    ep_eef_history: Sequence[np.ndarray],
    prev_stalled_streak: int,
) -> int:
    """Update consecutive low-displacement chunk counter from EEF position."""
    if not ep_eef_history:
        return 0
    eef_now = prop_single[0, :3]
    disp_1 = float(np.linalg.norm(eef_now - ep_eef_history[-1]))
    return (prev_stalled_streak + 1) if disp_1 < 0.012 else 0


def evaluate_myelin_handoff_from_vis(
    prev_selected: Optional[int],
    cells: Sequence["AnalyticCellSlot"],
    sparse_myelin: Mapping[int, Mapping[int, float]],
    refractory_cells: Dict[int, float],
    prop_single: np.ndarray,
    ep_eef_history: Sequence[np.ndarray],
    ep_cell_start_eef: Optional[np.ndarray],
    ep_cell_dwell_chunks: int,
    min_dwell_chunks: int,
    ep_stalled_streak: int,
    ep_gripper_state: float,
    ep_chunk_count: int,
    ep_transitions: List[Dict[str, Any]],
    get_q_vis: Callable[[], np.ndarray],
) -> Optional[int]:
    """Shared directed `sparse_myelin` forward transition (`a -> b`) with reversible refractory guard."""
    if prev_selected is None:
        return None
    adj = sparse_myelin.get(prev_selected, {})
    if not adj:
        return None
    # Allow forward re-entry to cooled-down targets (`penalty < 0.75`) after recovery
    avail = [dst for dst in adj if float(refractory_cells.get(dst, 0.0)) < 0.75]
    if not avail:
        return None

    next_cid = max(avail, key=lambda d: adj[d])
    cur_cell = cells[prev_selected]
    next_cell = cells[next_cid]

    if ep_cell_dwell_chunks < min_dwell_chunks:
        return None

    eef_now = prop_single[0, :3]
    disp_1 = float(np.linalg.norm(eef_now - ep_eef_history[-1])) if ep_eef_history else 1.0
    disp_2 = (
        float(np.linalg.norm(eef_now - ep_eef_history[-2]))
        if len(ep_eef_history) >= 2
        else disp_1
    )
    cell_excursion = (
        float(np.linalg.norm(eef_now - ep_cell_start_eef))
        if ep_cell_start_eef is not None
        else 0.0
    )
    ee_dist = (
        float(np.linalg.norm(eef_now - next_cell.entry_prop_mean[:3]))
        if next_cell.entry_prop_mean is not None
        else 0.0
    )
    entry_res = 0.0
    if next_cell.entry_vis_sig is not None and next_cell.entry_prop_mean is not None:
        q_vis = get_q_vis()
        vis_sim = float(q_vis[0] @ next_cell.entry_vis_sig)
        prop_sim = math.exp(-((ee_dist / 0.09) ** 2))
        entry_res = 0.50 * vis_sim + 0.50 * prop_sim

    stall_near_entry = ((disp_2 < 0.018) or (disp_1 < 0.008)) and (ee_dist <= 0.095)
    resonance_hit = (entry_res >= 0.78) and (ee_dist <= 0.075)
    deep_stall_escape = (ep_stalled_streak >= 3) and (ep_cell_dwell_chunks >= 5)

    if (
        cur_cell.entry_gripper_closed is not None
        and next_cell.entry_gripper_closed is not None
        and cur_cell.entry_gripper_closed != next_cell.entry_gripper_closed
    ):
        cur_cmd_closed = ep_gripper_state > 0.0
        grip_ok = (
            (cur_cmd_closed == next_cell.entry_gripper_closed)
            or ((disp_1 < 0.010) and (ee_dist <= 0.070) and (ep_cell_dwell_chunks >= 4))
            or deep_stall_escape
        )
    else:
        grip_ok = (cell_excursion >= 0.07) or deep_stall_escape

    if grip_ok and (resonance_hit or stall_near_entry or deep_stall_escape):
        reason = (
            "entry_resonance"
            if resonance_hit
            else ("stall_near_entry" if stall_near_entry else "deep_stall_escape")
        )
        refractory_cells.pop(next_cid, None)
        refractory_cells[prev_selected] = 1.25 if reason == "deep_stall_escape" else 1.80
        ep_transitions.append(
            {
                "chunk_idx": ep_chunk_count,
                "from_cell": int(prev_selected),
                "to_cell": int(next_cid),
                "reason": reason,
                "entry_res": round(entry_res, 4),
                "ee_dist_m": round(ee_dist, 4),
            }
        )
        return next_cid
    return None


def analytic_register(
    batch_iterator: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    orf_trunk: FrozenORFTrunk,
    basis_bank: AnalyticSharedBasisBank,
    basis_idx: int,
    ridge_rel: float = 1e-3,
    dz_pad_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
    dz_stats_out: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Closed-form 1-shot Ridge registration over streaming `(fa, fe, proprio, ctrl_gt)` batches.

    Solves ONLY for the residual `Y_res = Y_ctrl_flat - base_cp` relative to the matched
    frozen `SharedBasisBank` slot, accumulating `G = Σ H^T H` and `C = Σ H^T Y_res` in
    `float64` with zero backpropagation. Optionally accumulates `(G_dd, G_hd, C_dy)` for
    closed-form `delta_z_proj` Ridge fitting in `svd_compress`.
    """
    t0 = time.perf_counter()
    m_dim = orf_trunk.m_dim
    p_dim = orf_trunk.proprio_dim
    h_dim = m_dim + p_dim + 1

    g_acc: Optional[np.ndarray] = None
    c_acc: Optional[np.ndarray] = None
    g_dd: Optional[np.ndarray] = None
    g_hd: Optional[np.ndarray] = None
    c_dy: Optional[np.ndarray] = None
    y_res_sq_sum = 0.0
    y_raw_sq_sum = 0.0
    n_total = 0

    for fa_np, fe_np, prop_np, ctrl_np in batch_iterator:
        b = fa_np.shape[0]
        if b == 0:
            continue
        phi, p_sc = orf_trunk.forward_orf(fa_np, fe_np, prop_np)  # (B, M), (B, 12)
        base_cp = basis_bank.predict_base_cp(basis_idx, p_sc)  # (B, out_dim)
        y_flat = ctrl_np.reshape(b, -1).astype(np.float32, copy=False)
        y_res = (y_flat - base_cp).astype(np.float64)

        ones = np.ones((b, 1), dtype=np.float32)
        h_mat = np.concatenate([phi, p_sc, ones], axis=-1).astype(np.float64)  # (B, M + 13)

        if g_acc is None:
            out_dim = y_res.shape[1]
            g_acc = np.zeros((h_dim, h_dim), dtype=np.float64)
            c_acc = np.zeros((h_dim, out_dim), dtype=np.float64)
            if dz_pad_fn is not None:
                g_dd = np.zeros((4, 4), dtype=np.float64)
                g_hd = np.zeros((h_dim, 4), dtype=np.float64)
                c_dy = np.zeros((4, out_dim), dtype=np.float64)

        g_acc += h_mat.T @ h_mat
        c_acc += h_mat.T @ y_res
        if dz_pad_fn is not None and g_dd is not None and g_hd is not None and c_dy is not None:
            dz_pad = dz_pad_fn(fa_np, fe_np, prop_np).astype(np.float64, copy=False)
            g_dd += dz_pad.T @ dz_pad
            g_hd += h_mat.T @ dz_pad
            c_dy += dz_pad.T @ y_res
        y_res_sq_sum += float(np.sum(y_res * y_res))
        y_raw_sq_sum += float(np.sum(y_flat.astype(np.float64) ** 2))
        n_total += b

    if g_acc is None or c_acc is None or n_total == 0:
        raise ValueError("analytic_register received zero samples.")

    if dz_stats_out is not None and g_dd is not None and g_hd is not None and c_dy is not None:
        dz_stats_out["g_dd"] = g_dd
        dz_stats_out["g_hd"] = g_hd
        dz_stats_out["c_dy"] = c_dy
        dz_stats_out["n_total"] = n_total

    g_mean = g_acc / float(n_total)
    c_mean = c_acc / float(n_total)

    mean_phi_diag = max(float(np.mean(np.diag(g_mean[:m_dim, :m_dim]))), 1e-6)
    mean_prop_diag = max(
        float(np.mean(np.diag(g_mean[m_dim : m_dim + p_dim, m_dim : m_dim + p_dim]))),
        1e-3,
    )
    lam_phi = float(ridge_rel) * mean_phi_diag
    reg_vec = np.empty(h_dim, dtype=np.float64)
    reg_vec[:m_dim] = lam_phi
    reg_vec[m_dim : m_dim + p_dim] = max(1e-2, float(ridge_rel) * mean_prop_diag)
    reg_vec[m_dim + p_dim :] = 1e-8  # unpenalized bias

    g_reg = g_mean + np.diag(reg_vec)
    w_full = np.linalg.solve(g_reg, c_mean).astype(np.float32)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "n_streamed_samples": float(n_total),
        "register_time_ms": round(dt_ms, 2),
        "residual_energy_ratio": round(y_res_sq_sum / max(y_raw_sq_sum, 1e-8), 4),
        "lam_phi": float(lam_phi),
    }
    return w_full, stats


def svd_compress(
    w_full: np.ndarray,
    m_dim: int = 1024,
    proprio_dim: int = 12,
    num_cp: int = 8,
    action_dim: int = 7,
    rank: int = 32,
    gripper_weight: float = 2.5,
    rls_delta: float = 0.35,
    d_topo: int = 64,
    seed: int = 42,
    w_dz_proj: Optional[np.ndarray] = None,
    dz_stats: Optional[Dict[str, Any]] = None,
    dz_ridge_rel: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Gripper-weighted thin SVD compression of `W_vis` into `(V_r, A_r)` + Step 2 slots.

    Multiplies gripper control-point columns (`col % action_dim == action_dim - 1`) by
    `gripper_weight=2.5` prior to SVD so open/close singular directions are strictly
    preserved in `V_r`, then divides `gripper_weight` back out in `A_r`.
    Constructs `A_r` expecting `[V_r^T phi(x); proprio_scaled; delta_z_proj(4); 1]`.
    When `dz_stats` is provided, fits the 4 `delta_z_proj` rows via closed-form Ridge
    regression against the post-SVD residual `Y_res - H W_approx`.
    """
    out_dim = num_cp * action_dim
    r_eff = min(int(rank), m_dim, out_dim)

    w_vis = w_full[:m_dim, :].astype(np.float64)
    w_prop = w_full[m_dim : m_dim + proprio_dim, :].astype(np.float32)
    b_bias = w_full[m_dim + proprio_dim : m_dim + proprio_dim + 1, :].astype(np.float32)

    col_weights = np.ones(out_dim, dtype=np.float64)
    grip_col = action_dim - 1
    col_weights[grip_col::action_dim] = float(gripper_weight)

    w_weighted = w_vis * col_weights[None, :]
    u_mat, s_vals, vt_mat = np.linalg.svd(w_weighted, full_matrices=False)

    total_e = float(np.sum(s_vals * s_vals))
    kept_e = float(np.sum(s_vals[:r_eff] * s_vals[:r_eff]))
    energy_ratio = 1.0 if total_e <= 1e-12 else (kept_e / total_e)

    v_r = u_mat[:, :r_eff].astype(np.float32).copy()
    v_r.setflags(write=False)  # Permanently frozen projection basis

    a_vis_r = ((s_vals[:r_eff, None] * vt_mat[:r_eff, :]) / col_weights[None, :]).astype(np.float32)

    if dz_stats is not None and int(dz_stats.get("n_total", 0)) > 0:
        n_dz = float(dz_stats["n_total"])
        w_vis_approx = v_r.astype(np.float64) @ a_vis_r.astype(np.float64)
        w_approx = np.concatenate(
            [w_vis_approx, w_prop.astype(np.float64), b_bias.astype(np.float64)], axis=0
        )
        g_dd_mean = dz_stats["g_dd"] / n_dz
        c_dy_res = (dz_stats["c_dy"] - dz_stats["g_hd"].T @ w_approx) / n_dz
        mean_dz_diag = max(float(np.mean(np.diag(g_dd_mean))), 1e-4)
        lam_dz = max(1e-2, float(dz_ridge_rel) * mean_dz_diag)
        a_dz_f64 = np.linalg.solve(g_dd_mean + np.eye(4, dtype=np.float64) * lam_dz, c_dy_res)
        frob_dz = float(np.linalg.norm(a_dz_f64))
        if frob_dz > 3.0:
            a_dz_f64 = a_dz_f64 * (3.0 / frob_dz)
        a_dz = a_dz_f64.astype(np.float32)
    else:
        a_dz = np.zeros((4, out_dim), dtype=np.float32)

    a_r = np.concatenate([a_vis_r, w_prop, a_dz, b_bias], axis=0).astype(np.float32)
    a_r_anchor = a_r.copy()
    a_r_anchor.setflags(write=False)

    u_dim = r_eff + proprio_dim + 4 + 1
    p_r = (np.eye(u_dim, dtype=np.float32) / float(rls_delta)).astype(np.float32)

    if w_dz_proj is None:
        w_dz_proj = build_delta_z_proj_matrix(d_topo, seed)
    elif w_dz_proj.flags.writeable:
        w_dz_proj = w_dz_proj.copy()
        w_dz_proj.setflags(write=False)

    return v_r, a_r, a_r_anchor, p_r, w_dz_proj, energy_ratio


def refine_key_no_encroachment_np(
    raw_key: np.ndarray,
    existing_keys: Sequence[np.ndarray],
    sample_queries: Optional[np.ndarray] = None,
    existing_anchors: Optional[Sequence[np.ndarray]] = None,
    existing_self_sims: Optional[Sequence[float]] = None,
    existing_val_queries: Optional[Sequence[np.ndarray]] = None,
    margin_safe: float = 0.02,
    sep_cap: float = 0.72,
    steps: int = 40,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, Dict[str, float]]:
    """100% Pure-NumPy Riemannian tangent-space No-Encroachment key refinement on S^(d-1)."""
    if sample_queries is not None and sample_queries.size > 0:
        q_norm = l2_normalize_np(sample_queries, axis=-1)
        mu_i = l2_normalize_np(q_norm.mean(axis=0), axis=0)
    else:
        mu_i = l2_normalize_np(raw_key.reshape(-1), axis=0)
        q_norm = mu_i[None, :]

    mu_raw = l2_normalize_np(raw_key.reshape(-1), axis=0)
    min_self_sim = max(0.95, float(mu_i @ mu_raw) * 0.95)
    val_q = q_norm[:96].copy()

    if not existing_keys:
        return (
            mu_i.copy(),
            mu_i.copy(),
            1.0,
            val_q,
            {
                "max_cos_before": 0.0,
                "max_cos_after": 0.0,
                "query_route_acc": 1.0,
                "self_sim": 1.0,
            },
        )

    e_mat = np.stack([l2_normalize_np(k, axis=0) for k in existing_keys], axis=0)
    m_anc = (
        np.stack([l2_normalize_np(a, axis=0) for a in existing_anchors], axis=0)
        if existing_anchors is not None and len(existing_anchors) == len(existing_keys)
        else e_mat.copy()
    )
    s_self = (
        np.asarray(existing_self_sims, dtype=np.float32)
        if existing_self_sims is not None and len(existing_self_sims) == len(existing_keys)
        else np.sum(m_anc * e_mat, axis=-1)
    )
    vq_list = (
        list(existing_val_queries)
        if existing_val_queries is not None and len(existing_val_queries) == len(existing_keys)
        else [m_anc[j : j + 1] for j in range(len(existing_keys))]
    )

    base_accs: List[float] = []
    base_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for j, vq in enumerate(vq_list):
        sims_j = vq @ e_mat.T
        own_s = sims_j[:, j]
        if e_mat.shape[0] > 1:
            mask = np.ones(e_mat.shape[0], dtype=bool)
            mask[j] = False
            best_other = sims_j[:, mask].max(axis=-1)
        else:
            best_other = np.full_like(own_s, -1.0)
        base_pairs.append((own_s, best_other))
        base_accs.append(float(np.mean(own_s > best_other)))

    max_cos_before = float((e_mat @ mu_i).max())
    old_max_per_q = (q_norm @ e_mat.T).max(axis=-1)
    encroach_bound = s_self - float(margin_safe)

    def _eval(z_c: np.ndarray) -> Tuple[float, float, float, float, float]:
        s_sim = float(mu_i @ z_c)
        viol = float(np.maximum(0.0, (m_anc @ z_c) - encroach_bound).max())
        min_diff = 0.0
        for j, vq in enumerate(vq_list):
            own_s, best_other = base_pairs[j]
            new_other = np.maximum(best_other, vq @ z_c)
            diff = float(np.mean(own_s > new_other)) - base_accs[j]
            if diff < min_diff:
                min_diff = diff
        c_acc = float(np.mean((q_norm @ z_c) > old_max_per_q))
        c_cos = float((e_mat @ z_c).max())
        return s_sim, viol, min_diff, c_acc, c_cos

    best_z = mu_i.copy()
    best_self, _, _, best_acc, best_cos = _eval(best_z)
    z = mu_i.copy()
    lr = 0.08

    for _ in range(steps):
        anc_dots = m_anc @ z
        key_dots = e_mat @ z
        w_anc = np.maximum(0.0, anc_dots - encroach_bound)
        w_key = np.maximum(0.0, key_dots - sep_cap)
        if float(w_anc.max()) <= 0.0 and float(w_key.max()) <= 0.0:
            break
        rep = (w_anc[:, None] * m_anc).sum(axis=0) + 0.35 * (w_key[:, None] * e_mat).sum(axis=0)
        if float(mu_i @ z) < min_self_sim + 0.01:
            rep = rep - 0.5 * mu_i
        # Project onto tangent plane of S^(d-1) at z
        g_tan = rep - float(rep @ z) * z
        g_norm = float(np.linalg.norm(g_tan))
        if g_norm < 1e-8:
            break
        z_cand = l2_normalize_np(z - lr * (g_tan / g_norm), axis=0)
        s_sim, viol, min_diff, c_acc, c_cos = _eval(z_cand)
        if s_sim >= min_self_sim and min_diff >= -1e-6:
            z = z_cand
            if viol <= 1e-5 and (c_acc > best_acc or (c_acc == best_acc and c_cos < best_cos)):
                best_z = z_cand.copy()
                best_self, best_acc, best_cos = s_sim, c_acc, c_cos
        else:
            lr *= 0.5

    return (
        best_z,
        mu_i.copy(),
        float(best_self),
        val_q,
        {
            "max_cos_before": round(max_cos_before, 4),
            "max_cos_after": round(best_cos, 4),
            "query_route_acc": round(best_acc, 4),
            "self_sim": round(best_self, 4),
        },
    )


class AnalyticMagneticKeyExtractor:
    """100% Pure-NumPy multimodal S^63 magnetic key & 3-modality CMC signature extractor."""

    def __init__(self, d_topo: int = 64, d_lang: int = 128, seed: int = 42) -> None:
        self.d_topo = int(d_topo)
        self.d_lang = int(d_lang)
        self.vis_dim = 2560
        self.rerank_vis_dim = 6400
        self.d_rerank = 256

        rng = np.random.default_rng(seed + 1337)
        self.w_vis = (
            rng.standard_normal((self.vis_dim, d_topo)) / math.sqrt(float(self.vis_dim))
        ).astype(np.float32)
        self.w_prop = (rng.standard_normal((12, d_topo)) / math.sqrt(12.0)).astype(np.float32)
        self.w_lang = (
            rng.standard_normal((d_lang, d_topo)) / math.sqrt(float(d_lang))
        ).astype(np.float32)
        self.w_rerank = (
            rng.standard_normal((self.rerank_vis_dim, self.d_rerank))
            / math.sqrt(float(self.rerank_vis_dim))
        ).astype(np.float32)

        self.slot_vis_sigs: List[np.ndarray] = []
        self.slot_prop_sigs: List[np.ndarray] = []
        self.slot_lang_sigs: List[np.ndarray] = []
        self.last_cmc_margin: float = 1.0

    @staticmethod
    def _pool_cam(feat: np.ndarray) -> np.ndarray:
        b, c, h, w = feat.shape
        g = feat.mean(axis=(2, 3))
        q = FrozenORFTrunk._adaptive_avg_pool_8x8(feat, 2)
        return np.concatenate([g, q], axis=-1).astype(np.float32, copy=False)

    @staticmethod
    def _avg_pool_3x3_same(feat: np.ndarray) -> np.ndarray:
        # Exact 3x3 average pool with replicate/edge border on (B, C, 8, 8)
        p = np.pad(feat, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
        acc = (
            p[:, :, 0:-2, 0:-2]
            + p[:, :, 0:-2, 1:-1]
            + p[:, :, 0:-2, 2:]
            + p[:, :, 1:-1, 0:-2]
            + p[:, :, 1:-1, 1:-1]
            + p[:, :, 1:-1, 2:]
            + p[:, :, 2:, 0:-2]
            + p[:, :, 2:, 1:-1]
            + p[:, :, 2:, 2:]
        ) / 9.0
        return acc

    def extract_rerank_signature(
        self,
        fa: np.ndarray,
        fe: np.ndarray,
        proprio: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        fa_c = fa - fa.mean(axis=(2, 3), keepdims=True)
        fa_2 = FrozenORFTrunk._adaptive_avg_pool_8x8(fa_c, 2)
        fa_4 = FrozenORFTrunk._adaptive_avg_pool_8x8(fa_c, 4)
        fa_dog = np.abs(fa - self._avg_pool_3x3_same(fa)).mean(axis=(2, 3))

        fe_c = fe - fe.mean(axis=(2, 3), keepdims=True)
        fe_2 = FrozenORFTrunk._adaptive_avg_pool_8x8(fe_c, 2)
        raw = np.concatenate([fa_2, fa_4, fa_dog, fe_2], axis=-1).astype(np.float32, copy=False)
        vis_proj = l2_normalize_np(raw @ self.w_rerank, axis=-1)
        return vis_proj, proprio.astype(np.float32, copy=False)

    def register_slot_signature(
        self,
        vis_sig: np.ndarray,
        prop_sig: np.ndarray,
        lang_vec: np.ndarray,
    ) -> None:
        v_m = l2_normalize_np(vis_sig.mean(axis=0) if vis_sig.ndim == 2 else vis_sig, axis=0)
        p_m = (prop_sig.mean(axis=0) if prop_sig.ndim == 2 else prop_sig).astype(np.float32)
        l_m = l2_normalize_np(lang_vec.mean(axis=0) if lang_vec.ndim == 2 else lang_vec, axis=0)
        self.slot_vis_sigs.append(v_m)
        self.slot_prop_sigs.append(p_m)
        self.slot_lang_sigs.append(l_m)

    def extract_query(
        self,
        fa: np.ndarray,
        fe: np.ndarray,
        proprio: np.ndarray,
        lang_emb: np.ndarray,
    ) -> np.ndarray:
        vis = np.concatenate([self._pool_cam(fa), self._pool_cam(fe)], axis=-1)
        kv = l2_normalize_np(vis @ self.w_vis, axis=-1)
        kp = l2_normalize_np(proprio @ self.w_prop, axis=-1)
        kl = l2_normalize_np(lang_emb @ self.w_lang, axis=-1)
        return l2_normalize_np(0.25 * kv + 0.10 * kp + 0.65 * kl, axis=-1)

    def rerank_leaf_candidates_cmc(
        self,
        cand_ids: np.ndarray,
        cand_scores: np.ndarray,
        fa_single: np.ndarray,
        fe_single: np.ndarray,
        prop_single: np.ndarray,
        lang_single: np.ndarray,
        margin_thresh: float = 0.12,
        raw_cand_scores: Optional[np.ndarray] = None,
        lang_bucket_ids: Optional[Sequence[int]] = None,
        lang_bucket_gap: float = 0.20,
    ) -> int:
        """Apply O(1) 3-modality Common-Mode Cancellation ONLY over the Leaf Top-M (`M<=5`) cells.

        `lang_bucket_ids` (Track A Language-Cohesive Bucket Merge): root cells sharing the query's
        exact instruction. They join the exact-duplicate CMC set under the wider `lang_bucket_gap`
        score window, so a same-language root injected from another Organ/Region is never dropped
        from Common-Mode Cancellation merely because its coarse key score sits slightly lower.
        """
        m = len(cand_ids)
        if m <= 1 or len(self.slot_vis_sigs) <= int(np.max(cand_ids)):
            self.last_cmc_margin = 1.0
            return int(cand_ids[0])

        order = np.argsort(-cand_scores)
        top_idx = cand_ids[order]
        top_vals = cand_scores[order]
        raw_vals = raw_cand_scores[order] if raw_cand_scores is not None else top_vals
        margin = float(top_vals[0] - top_vals[1])
        raw_margin = float(raw_vals[0] - raw_vals[1])

        q_lang = l2_normalize_np(lang_single.reshape(-1), axis=0)
        cand_langs = np.stack([self.slot_lang_sigs[int(i)] for i in top_idx], axis=0)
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
            self.last_cmc_margin = max(0.0, raw_margin)
            return int(top_idx[0])

        if int(exact_dup_mask.sum()) >= 2:
            sub_pos = np.nonzero(exact_dup_mask)[0]
            c_idx = top_idx[sub_pos]
            s_lang_cm = np.zeros(len(c_idx), dtype=np.float32)
            w_l, w_v, w_p = 0.0, 0.25, 0.04
        else:
            sub_pos = np.nonzero(sim_lang_mask)[0] if int(sim_lang_mask.sum()) >= 2 else np.array([0, 1])
            c_idx = top_idx[sub_pos]
            p_lang = np.stack([self.slot_lang_sigs[int(i)] for i in c_idx], axis=0)
            mu_lang = p_lang.mean(axis=0, keepdims=True)
            p_lang_res = l2_normalize_np(p_lang - mu_lang, axis=-1)
            q_lang_res = l2_normalize_np(q_lang[None, :] - mu_lang, axis=-1)
            s_lang_cm = (q_lang_res @ p_lang_res.T).reshape(-1)
            w_l, w_v, w_p = 0.20, 0.04, 0.01

        q_vis, q_prop = self.extract_rerank_signature(fa_single, fe_single, prop_single)
        p_vis = np.stack([self.slot_vis_sigs[int(i)] for i in c_idx], axis=0)
        mu_vis = p_vis.mean(axis=0, keepdims=True)
        p_vis_res = l2_normalize_np(p_vis - mu_vis, axis=-1)
        q_vis_res = l2_normalize_np(q_vis - mu_vis, axis=-1)
        s_vis_cm = (q_vis_res @ p_vis_res.T).reshape(-1)

        p_prop = np.stack([self.slot_prop_sigs[int(i)] for i in c_idx], axis=0)
        mu_prop = p_prop.mean(axis=0, keepdims=True)
        sd_prop = np.maximum(p_prop.std(axis=0, keepdims=True), 1e-2)
        p_prop_res = l2_normalize_np((p_prop - mu_prop) / sd_prop, axis=-1)
        q_prop_res = l2_normalize_np((q_prop - mu_prop) / sd_prop, axis=-1)
        s_prop_cm = (q_prop_res @ p_prop_res.T).reshape(-1)

        cmc_boost = w_l * s_lang_cm + w_v * s_vis_cm + w_p * s_prop_cm
        s_comb = top_vals[sub_pos] + cmc_boost
        s_raw_cmc = raw_vals[sub_pos] + cmc_boost
        if len(s_raw_cmc) >= 2:
            sr_sort = np.sort(s_raw_cmc)[::-1]
            self.last_cmc_margin = max(0.0, float(sr_sort[0] - sr_sort[1]))
        else:
            self.last_cmc_margin = max(0.0, raw_margin)
        return int(c_idx[int(np.argmax(s_comb))])


class AnalyticOrganRouter:
    """Anchor-Locked 3-level `Organ -> Region -> Cell` router + Leaf Top-5 CMC.

    Enforces ARIN DYN-65 address coordinate stability:
    - `organ_keys` and `region_keys` are Anchor-Locked upon creation (never mutated by
      subsequent cell additions, preventing centroid drift).
    - `min_region_sim` isolates outlier tasks into fresh Regions instead of polluting
      existing Region neighborhoods.
    - Retrieves Top-5 leaf candidates in `O(log K)` inner products, then delegates only
      those `<=5` candidates to 3-modality Common-Mode Cancellation (`O(1)`).
    """

    def __init__(
        self,
        d_topo: int = 64,
        region_capacity: int = 16,
        margin_thresh: float = 0.08,
        min_region_sim: float = 0.55,
        leaf_top_m: int = 5,
        sparse_top_k: int = 4,
        eta_inertia: float = 0.15,
        lang_bucket_merge: bool = False,
        lang_bucket_gap: float = 0.20,
    ) -> None:
        self.d_topo = int(d_topo)
        self.region_capacity = max(2, int(region_capacity))
        self.margin_thresh = float(margin_thresh)
        self.min_region_sim = float(min_region_sim)
        self.leaf_top_m = int(leaf_top_m)
        self.sparse_top_k = int(sparse_top_k)
        self.eta_inertia = float(eta_inertia)

        self.organ_keys: List[np.ndarray] = []  # Anchor-locked
        self.organ_regions: List[List[int]] = []
        self.region_keys: List[np.ndarray] = []  # Anchor-locked
        self.region_cells: List[List[int]] = []
        self.region_to_organ: List[int] = []

        self.cell_keys: List[np.ndarray] = []
        self.cell_anchors: List[np.ndarray] = []
        self.cell_self_sims: List[float] = []
        self.cell_val_queries: List[np.ndarray] = []
        self.cell_to_region: List[int] = []
        self.cell_parent_task: List[int] = []
        self.sparse_myelin: Dict[int, Dict[int, float]] = {}
        self.predecessor_of: Dict[int, Optional[int]] = {}
        self.last_voronoi_margin: float = 1.0

        # Track A: O(1) Language-Cohesive Bucket index (exact instruction -> root cell ids).
        # The index is always maintained (cheap); candidate merging is gated by `lang_bucket_merge`
        # so pre-patch behaviour (Wave 1) stays bit-identical unless explicitly enabled.
        self.lang_bucket_merge = bool(lang_bucket_merge)
        self.lang_bucket_gap = float(lang_bucket_gap)
        self.lang_buckets: Dict[int, List[int]] = {}
        self.last_lang_bucket_added: int = 0
        self.last_lang_bucket_ids: List[int] = []

    # ------------------------------------------------------------------
    # Track A: Language-Cohesive Bucket Merge
    # ------------------------------------------------------------------
    @staticmethod
    def lang_bucket_key(lang_vec: np.ndarray) -> int:
        """Deterministic CRC32 bucket id of an L2-normalised instruction vector (1e-3 grid)."""
        v = np.asarray(lang_vec, dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            v = v / n
        q = np.round(v * 1000.0).astype(np.int16)
        return int(zlib.crc32(q.tobytes()) & 0xFFFFFFFF)

    def _ensure_lang_bucket_state(self) -> None:
        """Backfill Track A attributes on routers unpickled from pre-patch checkpoints."""
        if not hasattr(self, "lang_buckets"):
            self.lang_buckets = {}
        if not hasattr(self, "lang_bucket_merge"):
            self.lang_bucket_merge = False
        if not hasattr(self, "lang_bucket_gap"):
            self.lang_bucket_gap = 0.20
        if not hasattr(self, "last_lang_bucket_added"):
            self.last_lang_bucket_added = 0
        if not hasattr(self, "last_lang_bucket_ids"):
            self.last_lang_bucket_ids = []

    def register_lang_bucket(
        self,
        cell_id: int,
        lang_vec: np.ndarray,
        predecessor_cell: Optional[int] = None,
    ) -> Optional[int]:
        """Index a ROOT cell (`predecessor_cell is None`) under its instruction bucket."""
        self._ensure_lang_bucket_state()
        if predecessor_cell is not None:
            return None
        key = self.lang_bucket_key(lang_vec)
        members = self.lang_buckets.setdefault(key, [])
        if int(cell_id) not in members:
            members.append(int(cell_id))
        return key

    def rebuild_lang_buckets(self, slot_lang_sigs: Sequence[np.ndarray]) -> Dict[int, List[int]]:
        """Retroactively rebuild the bucket index from per-cell language signatures (pkl reuse)."""
        self._ensure_lang_bucket_state()
        self.lang_buckets = {}
        n = min(len(slot_lang_sigs), len(self.cell_keys))
        for cid in range(n):
            self.register_lang_bucket(cid, slot_lang_sigs[cid], self.predecessor_of.get(cid))
        return self.lang_buckets

    def query_lang_bucket(self, lang_vec: Optional[np.ndarray]) -> List[int]:
        self._ensure_lang_bucket_state()
        if lang_vec is None or not self.lang_buckets:
            return []
        return list(self.lang_buckets.get(self.lang_bucket_key(lang_vec), []))

    def _assign_region_to_organ(self, region_idx: int) -> None:
        r_key = self.region_keys[region_idx]
        best_organ = -1
        best_sim = self.min_region_sim * 0.5
        for o_idx, o_members in enumerate(self.organ_regions):
            if len(o_members) >= self.region_capacity:
                continue
            sim = float(self.organ_keys[o_idx] @ r_key)
            if sim > best_sim:
                best_sim = sim
                best_organ = o_idx

        if best_organ < 0:
            best_organ = len(self.organ_keys)
            anchor_o = r_key.copy()
            anchor_o.setflags(write=False)  # Anchor-Lock!
            self.organ_keys.append(anchor_o)
            self.organ_regions.append([region_idx])
        else:
            self.organ_regions[best_organ].append(region_idx)
        self.region_to_organ.append(best_organ)

    def register_cell(
        self,
        raw_key: np.ndarray,
        sample_queries: Optional[np.ndarray] = None,
        predecessor_cell: Optional[int] = None,
        parent_task_id: int = -1,
    ) -> Tuple[int, int, np.ndarray, np.ndarray, Dict[str, float]]:
        refined_key, anchor_mu, self_sim, val_q, stats = refine_key_no_encroachment_np(
            raw_key=raw_key,
            existing_keys=self.cell_keys,
            sample_queries=sample_queries,
            existing_anchors=self.cell_anchors,
            existing_self_sims=self.cell_self_sims,
            existing_val_queries=self.cell_val_queries,
        )
        refined_ro = refined_key.copy()
        refined_ro.setflags(write=False)
        anchor_ro = anchor_mu.copy()
        anchor_ro.setflags(write=False)

        cell_id = len(self.cell_keys)
        self.cell_keys.append(refined_ro)
        self.cell_anchors.append(anchor_ro)
        self.cell_self_sims.append(self_sim)
        self.cell_val_queries.append(val_q)
        self.cell_parent_task.append(cell_id if parent_task_id < 0 else int(parent_task_id))
        self.sparse_myelin[cell_id] = {}
        self.predecessor_of[cell_id] = predecessor_cell

        best_region = -1
        best_sim = self.min_region_sim
        for r_idx, r_members in enumerate(self.region_cells):
            if len(r_members) >= self.region_capacity:
                continue
            sim = float(self.region_keys[r_idx] @ refined_ro)
            if sim > best_sim:
                best_sim = sim
                best_region = r_idx

        if best_region < 0:
            best_region = len(self.region_keys)
            anchor_r = refined_ro.copy()
            anchor_r.setflags(write=False)  # Anchor-Lock!
            self.region_keys.append(anchor_r)
            self.region_cells.append([cell_id])
            self._assign_region_to_organ(best_region)
        else:
            self.region_cells[best_region].append(cell_id)

        self.cell_to_region.append(best_region)
        stats["region_id"] = float(best_region)
        stats["num_regions"] = float(len(self.region_keys))
        stats["num_organs"] = float(len(self.organ_keys))
        return cell_id, best_region, refined_ro, anchor_ro, stats

    def record_myelin_edge(self, src_cell: int, dst_cell: int, weight: float) -> None:
        if src_cell == dst_cell or src_cell not in self.sparse_myelin:
            return
        adj = self.sparse_myelin[src_cell]
        adj[dst_cell] = float(weight)
        if len(adj) > self.sparse_top_k:
            drop_id = min(adj, key=adj.get)
            del adj[drop_id]

    def route_top_m_candidates(
        self,
        query_key: np.ndarray,
        prev_cell: Optional[int] = None,
        refractory_cells: Optional[Any] = None,
        excited_cell: Optional[int] = None,
        query_lang: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Traverse `Organ -> Region -> Cell` to fetch up to `leaf_top_m` candidate cells.

        With `lang_bucket_merge=True` and `query_lang` given, the root cells of the query's exact
        instruction bucket (2~3 cells on LIBERO-100) are O(1)-merged into the candidate set and
        guaranteed to survive the Leaf Top-M cut (unless refractory).
        """
        if not self.cell_keys:
            raise RuntimeError("No cells registered in AnalyticOrganRouter.")
        self._ensure_lang_bucket_state()
        q = l2_normalize_np(query_key.reshape(-1), axis=0)
        comparisons = 0
        bucket_ids: List[int] = (
            self.query_lang_bucket(query_lang) if (self.lang_bucket_merge and query_lang is not None) else []
        )
        self.last_lang_bucket_added = 0
        self.last_lang_bucket_ids = list(bucket_ids)

        # Level 0: Organ dispatch (active when Region count exceeds region_capacity)
        if len(self.region_keys) > self.region_capacity and len(self.organ_keys) > 1:
            o_bank = np.stack(self.organ_keys, axis=0)
            o_sims = o_bank @ q
            comparisons += int(o_bank.shape[0])
            o_order = np.argsort(-o_sims)
            cand_organs = [int(o_order[0])]
            if len(o_order) >= 2 and float(o_sims[o_order[0]] - o_sims[o_order[1]]) < self.margin_thresh:
                cand_organs.append(int(o_order[1]))
            cand_region_ids: List[int] = []
            for oi in cand_organs:
                cand_region_ids.extend(self.organ_regions[oi])
        else:
            cand_region_ids = list(range(len(self.region_keys)))

        # Level 1: Region dispatch (gather enough Regions to cover leaf_top_m when ambiguous)
        r_bank = np.stack([self.region_keys[ri] for ri in cand_region_ids], axis=0)
        r_sims = r_bank @ q
        comparisons += int(r_bank.shape[0])
        r_order = np.argsort(-r_sims)

        selected_regions = [cand_region_ids[int(r_order[0])]]
        gathered_cells = len(self.region_cells[selected_regions[0]])
        for pos in range(1, len(r_order)):
            gap = float(r_sims[r_order[0]] - r_sims[r_order[pos]])
            if gap < self.margin_thresh or (gathered_cells < self.leaf_top_m and gap < 0.22):
                r_id = cand_region_ids[int(r_order[pos])]
                selected_regions.append(r_id)
                gathered_cells += len(self.region_cells[r_id])
                if len(selected_regions) >= 3 and gathered_cells >= self.leaf_top_m:
                    break
            else:
                break

        cand_ids_list: List[int] = []
        for r_id in selected_regions:
            cand_ids_list.extend(self.region_cells[r_id])

        if refractory_cells is None:
            ref_penalties: Dict[int, float] = {}
        elif isinstance(refractory_cells, Mapping):
            ref_penalties = {int(k): float(v) for k, v in refractory_cells.items() if float(v) > 0.0}
        else:
            ref_penalties = {int(k): 1e4 for k in refractory_cells}

        # Ensure O(1) sparse_myelin targets & direct predecessor from prev_cell are reachable across Regions
        if prev_cell is not None:
            cand_set = set(cand_ids_list)
            if prev_cell not in cand_set:
                cand_ids_list.append(prev_cell)
                cand_set.add(prev_cell)
            for dst_cid in self.sparse_myelin.get(prev_cell, {}):
                if dst_cid not in cand_set:
                    cand_ids_list.append(dst_cid)
                    cand_set.add(dst_cid)
            prev_pred = self.predecessor_of.get(prev_cell)
            if (
                prev_pred is not None
                and prev_pred not in cand_set
                and ref_penalties.get(prev_pred, 0.0) < 0.80
            ):
                cand_ids_list.append(prev_pred)
                cand_set.add(prev_pred)
        if excited_cell is not None and excited_cell not in cand_ids_list:
            cand_ids_list.append(excited_cell)

        # Track A: O(1) Language-Cohesive Bucket Merge across Organ/Region boundaries
        if bucket_ids:
            cand_set_b = set(cand_ids_list)
            for b_cid in bucket_ids:
                if b_cid not in cand_set_b and b_cid < len(self.cell_keys):
                    cand_ids_list.append(b_cid)
                    cand_set_b.add(b_cid)
                    self.last_lang_bucket_added += 1

        c_bank = np.stack([self.cell_keys[cid] for cid in cand_ids_list], axis=0)
        raw_sims = (c_bank @ q).astype(np.float32)
        c_sims = raw_sims.copy()
        comparisons += int(c_bank.shape[0])

        # Compute true S^63 Voronoi margin across distinct parent tasks (unmasked by inertia)
        task_best: Dict[int, float] = {}
        for idx_local, cid in enumerate(cand_ids_list):
            tid = self.cell_parent_task[cid] if cid < len(self.cell_parent_task) else cid
            s_val = float(raw_sims[idx_local])
            if tid not in task_best or s_val > task_best[tid]:
                task_best[tid] = s_val
        if len(task_best) >= 2:
            sorted_tb = sorted(task_best.values(), reverse=True)
            self.last_voronoi_margin = max(0.0, float(sorted_tb[0] - sorted_tb[1]))
        else:
            self.last_voronoi_margin = 1.0

        adj = self.sparse_myelin.get(prev_cell, {}) if prev_cell is not None else {}
        prev_pred_id = self.predecessor_of.get(prev_cell) if prev_cell is not None else None
        for idx_local, cid in enumerate(cand_ids_list):
            ref_pen = ref_penalties.get(cid, 0.0)
            if ref_pen > 0.0:
                c_sims[idx_local] -= ref_pen
                if ref_pen >= 10.0:
                    continue
            pred_cid = self.predecessor_of.get(cid)
            if excited_cell is not None and cid == excited_cell:
                w_m = float(adj.get(cid, 0.55))
                c_sims[idx_local] += w_m
            elif prev_cell is not None and cid == prev_cell:
                c_sims[idx_local] += self.eta_inertia
            elif pred_cid is not None:
                # Downstream continuation sub-cell stays below root threshold until excited,
                # except when acting as the direct predecessor recovery target for `prev_cell`.
                c_sims[idx_local] -= 0.04 if (prev_pred_id is not None and cid == prev_pred_id) else 0.22

        m_take = min(self.leaf_top_m, len(cand_ids_list))
        top_local = np.argsort(-c_sims)[:m_take]
        if bucket_ids:
            # Guarantee same-instruction roots survive the Leaf Top-M cut (strong refractory excluded)
            top_set = {int(i) for i in top_local}
            pos_of = {cid: i for i, cid in enumerate(cand_ids_list)}
            extra = [
                pos_of[b_cid]
                for b_cid in bucket_ids
                if b_cid in pos_of and pos_of[b_cid] not in top_set and ref_penalties.get(b_cid, 0.0) < 0.50
            ]
            if extra:
                top_local = np.concatenate([top_local, np.asarray(extra, dtype=top_local.dtype)])
        cand_ids = np.asarray([cand_ids_list[int(i)] for i in top_local], dtype=np.int64)
        cand_scores = c_sims[top_local]
        self._last_top_raw_scores = raw_sims[top_local]
        return cand_ids, cand_scores, comparisons

    def route(
        self,
        fa_single: np.ndarray,
        fe_single: np.ndarray,
        prop_single: np.ndarray,
        lang_single: np.ndarray,
        key_extractor: AnalyticMagneticKeyExtractor,
        prev_cell: Optional[int] = None,
        refractory_cells: Optional[Any] = None,
        excited_cell: Optional[int] = None,
    ) -> Tuple[int, np.ndarray, int]:
        """Full sub-linear route: S^63 Organ->Region->Cell Top-5 + O(1) 3-modality CMC."""
        x_q = key_extractor.extract_query(fa_single, fe_single, prop_single, lang_single)[0]
        cand_ids, cand_scores, comps = self.route_top_m_candidates(
            x_q,
            prev_cell=prev_cell,
            refractory_cells=refractory_cells,
            excited_cell=excited_cell,
            query_lang=lang_single,
        )
        bucket_ids = self.last_lang_bucket_ids if self.lang_bucket_merge else []
        cmc_kwargs: Dict[str, Any] = {}
        if bucket_ids:
            cmc_kwargs = {"lang_bucket_ids": bucket_ids, "lang_bucket_gap": self.lang_bucket_gap}
        sel = key_extractor.rerank_leaf_candidates_cmc(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            fa_single=fa_single,
            fe_single=fe_single,
            prop_single=prop_single,
            lang_single=lang_single,
            raw_cand_scores=getattr(self, "_last_top_raw_scores", None),
            **cmc_kwargs,
        )
        self.last_voronoi_margin = max(self.last_voronoi_margin, key_extractor.last_cmc_margin)
        return sel, x_q, comps


@dataclass
class RLSConfig:
    """Hyperparameters for `GatedDirectionalRLS` (`DYN-65` online plasticity + windup guard)."""

    lambda_forget: float = 0.95
    eta_rls: float = 0.92
    gamma_anchor: float = 0.005
    r_tube_max: float = 3.50
    rls_delta: float = 0.35
    rho_cov_damp: float = 0.015
    p_min: float = 1e-4
    p_max: float = 5.0
    surprise_min: float = 0.008
    margin_min: float = 0.04
    u_adapt_max: float = 0.22
    max_cp_step_clip: float = 0.40


class GatedDirectionalRLS:
    """Triple-Gated Directional-Forgetting RLS with Anchor Restoring Force (`DYN-65` Defense).

    Enforces all four `DYN-65` mathematical guarantees in 100% Pure NumPy BLAS:
    1. Address Anchor-Lock: never mutates `mag_key`, `V_r`, `A_r_anchor`, or `SharedBasisBank`.
    2. Strict `QUERY` vs `WRITE` separation: mutates ONLY `(cell.A_r, cell.P_r)` of the active cell.
    3. Triple Gate: requires `surprise_rms >= surprise_min` (Gate 1) AND
       `voronoi_margin >= margin_min` (Gate 2) AND `u_geom <= u_adapt_max` (Gate 3).
    4. Kulhavy Directional Forgetting + Anchor Pull + Frobenius Trust-Region Projection:
       forgets covariance ONLY along excited subspace `P u` (zero windup in orthogonal unexcited
       directions) with spectral safety ceiling `lambda_max(P_r) <= p_max`.
    """

    def __init__(self, config: Optional[RLSConfig] = None) -> None:
        self.cfg = config or RLSConfig()
        self.total_attempts: int = 0
        self.total_writes: int = 0
        self.gate_reject_counts: Dict[str, int] = {
            "gate1_low_surprise": 0,
            "gate2_low_margin": 0,
            "gate3_ood_rejected": 0,
            "zero_excitation": 0,
        }
        self.cross_cell_direct_mutations: int = 0
        self.windup_events: int = 0
        self.max_observed_eig_p: float = 1.0 / self.cfg.rls_delta

    def evaluate_triple_gate(
        self,
        pred_cp: np.ndarray,
        target_cp: np.ndarray,
        voronoi_margin: float,
        u_geom: float,
        num_distinct_tasks: int = 2,
    ) -> Tuple[bool, str, float]:
        """Evaluate `Gate 3 (OOD) -> Gate 2 (Voronoi Margin) -> Gate 1 (Surprise)`."""
        diff = target_cp.astype(np.float64) - pred_cp.astype(np.float64)
        surprise_rms = float(np.sqrt(np.mean(diff * diff)))

        if float(u_geom) > self.cfg.u_adapt_max:
            return False, "gate3_ood_rejected", surprise_rms
        if num_distinct_tasks >= 2 and float(voronoi_margin) < self.cfg.margin_min:
            return False, "gate2_low_margin", surprise_rms
        if surprise_rms < self.cfg.surprise_min:
            return False, "gate1_low_surprise", surprise_rms
        return True, "accepted", surprise_rms

    @staticmethod
    def build_mode_a_target_cp(
        intervention_traj_norm: np.ndarray,
        bspline_pinv: np.ndarray,
        clip_bound: float = 1.30,
    ) -> np.ndarray:
        """Mode A (Teleop / Safety IK Override): project verified `(H, D)` chunk to `(num_cp, D)`."""
        if intervention_traj_norm is None or intervention_traj_norm.ndim != 2:
            raise ValueError("Mode A requires a verified (H, D) teleop/IK trajectory chunk.")
        cp = bspline_pinv @ intervention_traj_norm.astype(np.float32)
        return np.clip(cp, -clip_bound, clip_bound).astype(np.float32)

    def build_mode_b_target_cp(
        self,
        pred_cp: np.ndarray,
        joint_delta_norm: Optional[np.ndarray] = None,
        gripper_force_deficit_n: float = 0.0,
        servo_lag_norm: Optional[np.ndarray] = None,
        gripper_close_sign: float = -1.0,
        clip_bound: float = 1.30,
    ) -> np.ndarray:
        """Mode B (Physical Sensor Residual Self-Supervision — Zero Self-Target Collapse).

        Maps ONLY measured physical sensor discrepancies (camera/Jacobian joint delta,
        bilateral contact force deficit / slip, servo tracking lag `q_cmd - q_meas`) into a
        bounded control-point correction `target_cp = pred_cp + clip(delta_cp)`.
        If all physical residuals are zero, returns `pred_cp.copy()` so Gate 1 skips `WRITE`.
        """
        num_cp, act_dim = pred_cp.shape
        delta_cp = np.zeros((num_cp, act_dim), dtype=np.float32)

        if joint_delta_norm is not None:
            jd = np.asarray(joint_delta_norm, dtype=np.float32)
            if jd.ndim == 1:
                delta_cp += jd[None, :]
            elif jd.shape == (num_cp, act_dim):
                delta_cp += jd

        if float(gripper_force_deficit_n) > 0.05:
            # Increase jaw closure along `gripper_close_sign` (-1.0 for SO101 angle decrease, +1.0 for LIBERO)
            g_step = min(0.18, 0.035 * float(gripper_force_deficit_n))
            delta_cp[:, act_dim - 1] += float(gripper_close_sign) * g_step

        if servo_lag_norm is not None:
            lag = np.asarray(servo_lag_norm, dtype=np.float32).reshape(1, act_dim)
            delta_cp += 0.35 * lag

        if not np.any(np.abs(delta_cp) > 1e-12):
            return pred_cp.astype(np.float32, copy=True)

        max_c = self.cfg.max_cp_step_clip
        delta_cp = np.clip(delta_cp, -max_c, max_c)
        return np.clip(pred_cp.astype(np.float32) + delta_cp, -clip_bound, clip_bound).astype(np.float32)

    def update_cell(
        self,
        cell: AnalyticCellSlot,
        u_vec: np.ndarray,
        pred_cp: np.ndarray,
        target_cp: np.ndarray,
        voronoi_margin: float,
        u_geom: float,
        num_distinct_tasks: int = 2,
        static_pool: Optional[StaticCellPool] = None,
    ) -> Dict[str, Any]:
        """Perform 1-step Triple-Gated Directional RLS local `WRITE` on `cell` only."""
        t0 = time.perf_counter()
        self.total_attempts += 1

        accepted, reason, surprise_rms = self.evaluate_triple_gate(
            pred_cp=pred_cp,
            target_cp=target_cp,
            voronoi_margin=voronoi_margin,
            u_geom=u_geom,
            num_distinct_tasks=num_distinct_tasks,
        )
        if not accepted:
            self.gate_reject_counts[reason] = self.gate_reject_counts.get(reason, 0) + 1
            return {
                "updated": False,
                "reason": reason,
                "surprise_rms": round(surprise_rms, 6),
                "voronoi_margin": round(float(voronoi_margin), 4),
                "u_geom": round(float(u_geom), 4),
                "rls_latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
            }

        u = np.asarray(u_vec, dtype=np.float64).reshape(-1)
        p_mat = cell.P_r.astype(np.float64, copy=True)
        q_p = p_mat @ u
        s = float(u @ q_p)
        if s <= 1e-9:
            self.gate_reject_counts["zero_excitation"] += 1
            return {
                "updated": False,
                "reason": "zero_excitation",
                "surprise_rms": round(surprise_rms, 6),
                "rls_latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
            }

        lam = self.cfg.lambda_forget
        gain_k = q_p / (lam + s)  # (u_dim,)

        # Exact Kulhavy Directional Forgetting rank-1 covariance update (0 orthogonal windup)
        s_safe = max(s, 0.15)
        df_coef = ((1.0 - lam) - s) / (s_safe * (lam + s))
        p_post = p_mat + df_coef * np.outer(q_p, q_p)

        # Gentle convex pull toward P_init + exact symmetrization
        rho = self.cfg.rho_cov_damp
        if rho > 0.0:
            p_init_diag = 1.0 / self.cfg.rls_delta
            p_post *= 1.0 - rho
            idx_d = np.arange(p_post.shape[0])
            p_post[idx_d, idx_d] += rho * p_init_diag
        p_post = 0.5 * (p_post + p_post.T)

        # Fast Gershgorin upper-bound check; run exact spectral clip only if bound > p_max
        gersh_max = float(np.max(np.sum(np.abs(p_post), axis=1)))
        min_diag = float(np.min(np.diag(p_post)))
        if gersh_max > self.cfg.p_max or min_diag < self.cfg.p_min:
            eig_w, eig_v = np.linalg.eigh(p_post)
            if float(eig_w[-1]) > self.cfg.p_max * 10.0:
                self.windup_events += 1
            eig_w = np.clip(eig_w, self.cfg.p_min, self.cfg.p_max)
            p_post = (eig_v * eig_w[None, :]) @ eig_v.T
            p_post = 0.5 * (p_post + p_post.T)
            lam_max = float(eig_w[-1])
        else:
            lam_max = gersh_max

        self.max_observed_eig_p = max(self.max_observed_eig_p, lam_max)

        # Residual error + Anchor elastic restoring force + Frobenius tube ball projection
        err_flat = (target_cp.reshape(-1) - pred_cp.reshape(-1)).astype(np.float64)
        a_cur = cell.A_r.astype(np.float64)
        a_anc = cell.A_r_anchor.astype(np.float64)
        a_cand = (
            a_cur
            + self.cfg.eta_rls * np.outer(gain_k, err_flat)
            - self.cfg.gamma_anchor * (a_cur - a_anc)
        )
        delta_a = a_cand - a_anc
        frob_norm = float(np.linalg.norm(delta_a))
        if frob_norm > self.cfg.r_tube_max:
            a_cand = a_anc + delta_a * (self.cfg.r_tube_max / frob_norm)
            frob_norm = self.cfg.r_tube_max

        cell.A_r[:, :] = a_cand.astype(np.float32)
        cell.P_r[:, :] = p_post.astype(np.float32)
        if static_pool is not None and 0 <= cell.cell_id < static_pool.k_max:
            u_take = min(static_pool.u_dim, cell.A_r.shape[0])
            static_pool.A_pool[cell.cell_id, :u_take, :] = cell.A_r[:u_take, :]
            static_pool.P_pool[cell.cell_id, :u_take, :u_take] = cell.P_r[:u_take, :u_take]

        self.total_writes += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "updated": True,
            "reason": "accepted",
            "cell_id": int(cell.cell_id),
            "surprise_rms": round(surprise_rms, 6),
            "voronoi_margin": round(float(voronoi_margin), 4),
            "u_geom": round(float(u_geom), 4),
            "delta_a_frob": round(frob_norm, 5),
            "p_upper_bound": round(lam_max, 5),
            "rls_latency_ms": round(dt_ms, 5),
        }


class ScalarWindupReferenceRLS:
    """Un-gated classic scalar-forgetting RLS reference (`P <- (P - k u^T P) / lambda`).

    Provided strictly for `DYN-65` ablation auditing to demonstrate exponential covariance
    windup (`lambda_max(P) -> inf`) in unexcited directions when directional forgetting is absent.
    """

    def __init__(self, lambda_forget: float = 0.94, rls_delta: float = 10.0, u_dim: int = 49) -> None:
        self.lambda_forget = float(lambda_forget)
        self.P = np.eye(u_dim, dtype=np.float64) / float(rls_delta)

    def step(self, u_vec: np.ndarray) -> float:
        u = np.asarray(u_vec, dtype=np.float64).reshape(-1)
        q = self.P @ u
        s = float(u @ q)
        lam = self.lambda_forget
        self.P = (self.P - np.outer(q, q) / (lam + s)) / lam
        self.P = 0.5 * (self.P + self.P.T)
        return float(np.linalg.eigvalsh(self.P)[-1])


class AnalyticOrganPolicy:
    """Zero-Autograd 100% Pure-NumPy BLAS Visuomotor Policy (`arm_dtra_analytic`)."""

    def __init__(
        self,
        pool_mode: str = "spatial_softmax",
        m_dim: int = 1024,
        rank: int = 32,
        num_knots: int = 6,
        num_cp: int = 8,
        horizon: int = 16,
        action_dim: int = 7,
        proprio_dim: int = 12,
        d_topo: int = 64,
        d_lang: int = 128,
        gripper_weight: float = 2.5,
        gripper_hysteresis: float = 0.20,
        binary_gripper: bool = True,
        clip_action_bound: float = 1.0,
        enable_delta_z_proj: bool = True,
        dz_max_norm: float = 0.65,
        dz_compliance_gain: float = 1.0,
        rls_config: Optional[RLSConfig] = None,
        proprio_scale: Optional[np.ndarray] = None,
        ridge_rel: float = 1e-3,
        region_capacity: int = 16,
        k_max: int = 128,
        max_bases: int = 256,
        seed: int = 42,
        keep_w_full: bool = False,
        lang_bucket_merge: bool = False,
        lang_bucket_gap: float = 0.20,
    ) -> None:
        self.pool_mode = pool_mode
        self.m_dim = int(m_dim)
        self.rank = int(rank)
        self.num_knots = int(num_knots)
        self.num_cp = int(num_cp)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.proprio_dim = int(proprio_dim)
        self.out_dim = self.num_cp * self.action_dim
        self.d_topo = int(d_topo)
        self.d_lang = int(d_lang)
        self.gripper_weight = float(gripper_weight)
        self.gripper_hysteresis = float(gripper_hysteresis)
        self.binary_gripper = bool(binary_gripper)
        self.clip_action_bound = float(clip_action_bound)
        self.enable_delta_z_proj = bool(enable_delta_z_proj)
        self.dz_max_norm = float(dz_max_norm)
        self.dz_compliance_gain = float(dz_compliance_gain)
        self.ridge_rel = float(ridge_rel)
        self.seed = int(seed)
        self.keep_w_full = bool(keep_w_full)

        self.orf_trunk = FrozenORFTrunk(
            pool_mode=pool_mode,
            m_dim=m_dim,
            proprio_dim=proprio_dim,
            seed=seed,
            proprio_scale=proprio_scale,
        )
        self.basis_bank = AnalyticSharedBasisBank(
            num_knots=num_knots,
            num_cp=num_cp,
            action_dim=action_dim,
            max_bases=max_bases,
        )
        self.key_extractor = AnalyticMagneticKeyExtractor(
            d_topo=d_topo,
            d_lang=d_lang,
            seed=seed,
        )
        self.router = AnalyticOrganRouter(
            d_topo=d_topo,
            region_capacity=region_capacity,
            lang_bucket_merge=lang_bucket_merge,
            lang_bucket_gap=lang_bucket_gap,
        )
        self.static_pool = StaticCellPool(
            k_max=k_max,
            m_dim=m_dim,
            rank=rank,
            proprio_dim=proprio_dim,
            out_dim=self.out_dim,
            d_topo=d_topo,
        )
        self.rls = GatedDirectionalRLS(rls_config)
        self.cells: List[AnalyticCellSlot] = []

        kv = build_clamped_knot_vector(num_cp, degree=3)
        b_mat, _ = build_design_matrix(np.linspace(0.0, 1.0, horizon), num_cp, 3, kv)
        self.bspline_b = b_mat.astype(np.float32)  # (H, num_cp)
        self.bspline_pinv = np.linalg.pinv(self.bspline_b).astype(np.float32)  # (num_cp, H)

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

        # Ephemeral last-step QUERY cache for optional immediate local RLS WRITE (cleared on snap-back)
        self.last_selected_cell: Optional[int] = None
        self.last_u_vec: Optional[np.ndarray] = None
        self.last_pred_cp: Optional[np.ndarray] = None
        self.last_voronoi_margin: float = 1.0
        self.last_u_geom: float = 0.0

    def register_task(
        self,
        key_sample_fa: np.ndarray,
        key_sample_fe: np.ndarray,
        key_sample_prop: np.ndarray,
        lang_vec: np.ndarray,
        basis_sample_ctrl: np.ndarray,
        stream_batches: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        parent_task_id: int = -1,
        subcell_idx: int = 0,
        predecessor_cell: Optional[int] = None,
        entry_fa: Optional[np.ndarray] = None,
        entry_fe: Optional[np.ndarray] = None,
        entry_prop: Optional[np.ndarray] = None,
        entry_gripper_closed: Optional[bool] = None,
        myelin_weight: float = 0.55,
    ) -> Tuple[int, Dict[str, Any]]:
        """Register one cell/sub-cell end-to-end with 0 gradient steps (`SharedBasisBank + Ridge + SVD`)."""
        t0 = time.perf_counter()
        n_k = key_sample_fa.shape[0]
        lg_batch = np.broadcast_to(lang_vec.reshape(1, -1), (n_k, lang_vec.size)).astype(np.float32)

        sample_keys = self.key_extractor.extract_query(
            key_sample_fa, key_sample_fe, key_sample_prop, lg_batch
        )
        raw_mean_key = l2_normalize_np(sample_keys.mean(axis=0), axis=0)
        vis_sig, prop_sig = self.key_extractor.extract_rerank_signature(
            key_sample_fa, key_sample_fe, key_sample_prop
        )
        self.key_extractor.register_slot_signature(vis_sig, prop_sig, lang_vec)

        cell_id, region_id, refined_key, anchor_mu, key_stats = self.router.register_cell(
            raw_key=raw_mean_key,
            sample_queries=sample_keys,
            predecessor_cell=predecessor_cell,
            parent_task_id=parent_task_id,
        )
        if predecessor_cell is not None:
            self.router.record_myelin_edge(predecessor_cell, cell_id, weight=myelin_weight)
        lang_bucket_id = self.router.register_lang_bucket(cell_id, lang_vec, predecessor_cell)

        entry_vis_vec: Optional[np.ndarray] = None
        entry_prop_vec: Optional[np.ndarray] = None
        if entry_fa is not None and entry_fe is not None and entry_prop is not None and len(entry_fa) > 0:
            ev_sig, ep_sig = self.key_extractor.extract_rerank_signature(entry_fa, entry_fe, entry_prop)
            entry_vis_vec = l2_normalize_np(ev_sig.mean(axis=0), axis=0)
            entry_prop_vec = ep_sig.mean(axis=0).astype(np.float32)

        motion_sig = self.basis_bank.compute_motion_signature(basis_sample_ctrl)
        p_sc_basis = self.orf_trunk.scale_proprio(key_sample_prop)
        basis_idx, is_new_basis, basis_sim = self.basis_bank.allocate_or_share_basis(
            motion_sig=motion_sig,
            p_scaled=p_sc_basis[: basis_sample_ctrl.shape[0]],
            ctrl_gt=basis_sample_ctrl,
        )

        w_dz_proj = build_delta_z_proj_matrix(self.d_topo, self.seed + cell_id)
        dz_stats_out: Optional[Dict[str, Any]] = {} if self.enable_delta_z_proj else None
        dz_pad_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None
        if self.enable_delta_z_proj:
            max_dz_n = self.dz_max_norm
            comp_gain = self.dz_compliance_gain

            def _dz_pad_batch(fa_b: np.ndarray, fe_b: np.ndarray, pr_b: np.ndarray) -> np.ndarray:
                lg_b = np.broadcast_to(lang_vec.reshape(1, -1), (fa_b.shape[0], lang_vec.size)).astype(np.float32)
                xq_b = self.key_extractor.extract_query(fa_b, fe_b, pr_b, lg_b)
                dz_b = xq_b - refined_key[None, :]
                return compute_delta_z_pad(dz_b, w_dz_proj, max_dz_norm=max_dz_n, compliance_gain=comp_gain)

            dz_pad_fn = _dz_pad_batch

        w_full, reg_stats = analytic_register(
            batch_iterator=stream_batches,
            orf_trunk=self.orf_trunk,
            basis_bank=self.basis_bank,
            basis_idx=basis_idx,
            ridge_rel=self.ridge_rel,
            dz_pad_fn=dz_pad_fn,
            dz_stats_out=dz_stats_out,
        )

        v_r, a_r, a_r_anchor, p_r, w_dz_proj, svd_e = svd_compress(
            w_full=w_full,
            m_dim=self.m_dim,
            proprio_dim=self.proprio_dim,
            num_cp=self.num_cp,
            action_dim=self.action_dim,
            rank=self.rank,
            gripper_weight=self.gripper_weight,
            rls_delta=self.rls.cfg.rls_delta,
            d_topo=self.d_topo,
            seed=self.seed + cell_id,
            w_dz_proj=w_dz_proj,
            dz_stats=dz_stats_out,
            dz_ridge_rel=self.ridge_rel,
        )

        eff_task_id = cell_id if parent_task_id < 0 else int(parent_task_id)
        cell = AnalyticCellSlot(
            cell_id=cell_id,
            basis_idx=basis_idx,
            rank=self.rank,
            m_dim=self.m_dim,
            proprio_dim=self.proprio_dim,
            out_dim=self.out_dim,
            mag_key=refined_key,
            anchor_mu=anchor_mu,
            V_r=v_r,
            A_r=a_r,
            A_r_anchor=a_r_anchor,
            P_r=p_r,
            W_dz_proj=w_dz_proj,
            W_full=w_full if self.keep_w_full else None,
            svd_energy_ratio=svd_e,
            parent_task_id=eff_task_id,
            subcell_idx=int(subcell_idx),
            predecessor_cell=predecessor_cell,
            entry_vis_sig=entry_vis_vec,
            entry_prop_mean=entry_prop_vec,
            entry_gripper_closed=entry_gripper_closed,
        )
        self.cells.append(cell)
        self.static_pool.write_cell(cell)

        total_ms = (time.perf_counter() - t0) * 1000.0
        info: Dict[str, Any] = {
            "cell_id": cell_id,
            "parent_task_id": eff_task_id,
            "subcell_idx": int(subcell_idx),
            "predecessor_cell": predecessor_cell,
            "region_id": region_id,
            "lang_bucket_id": lang_bucket_id,
            "basis_idx": basis_idx,
            "is_new_basis": bool(is_new_basis),
            "basis_sim": round(basis_sim, 4),
            "active_basis_count": self.basis_bank.active_basis_count,
            "svd_energy_ratio": round(svd_e, 5),
            "dz_a_frob": round(
                float(np.linalg.norm(a_r[self.rank + self.proprio_dim : self.rank + self.proprio_dim + 4, :])),
                5,
            ),
            "total_register_ms": round(total_ms, 2),
            **reg_stats,
            **key_stats,
        }
        return cell_id, info

    def predict_control_points_batch(
        self,
        cell_id: int,
        fa: np.ndarray,
        fe: np.ndarray,
        proprio: np.ndarray,
        use_w_full: bool = False,
        x_query: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict `(B, num_cp, action_dim)` control points via `(V_r, A_r)` or pre-SVD `W_full`."""
        cell = self.cells[cell_id]
        phi, p_sc = self.orf_trunk.forward_orf(fa, fe, proprio)
        base_cp = self.basis_bank.predict_base_cp(cell.basis_idx, p_sc)
        b = phi.shape[0]
        ones = np.ones((b, 1), dtype=np.float32)

        if use_w_full:
            if cell.W_full is None:
                raise RuntimeError("W_full was not retained on this cell (set keep_w_full=True).")
            h_mat = np.concatenate([phi, p_sc, ones], axis=-1)
            res_cp = h_mat @ cell.W_full
        else:
            z_proj = phi @ cell.V_r  # (B, r)
            if x_query is not None:
                dz = x_query - cell.mag_key[None, :]
                cell.delta_z_state[:] = dz[0]
                cell.last_delta_z_norm = float(np.linalg.norm(dz[0]))
                dz_pad = (
                    compute_delta_z_pad(
                        dz,
                        cell.W_dz_proj,
                        max_dz_norm=self.dz_max_norm,
                        compliance_gain=self.dz_compliance_gain,
                    )
                    if self.enable_delta_z_proj
                    else np.zeros((b, 4), dtype=np.float32)
                )
            else:
                cell.delta_z_state.fill(0.0)
                cell.last_delta_z_norm = 0.0
                dz_pad = np.zeros((b, 4), dtype=np.float32)
            u_vec = np.concatenate([z_proj, p_sc, dz_pad, ones], axis=-1)  # (B, r + 17)
            res_cp = u_vec @ cell.A_r

        cp = (base_cp + res_cp).reshape(b, self.num_cp, self.action_dim)
        return cp.astype(np.float32, copy=False)

    def apply_gripper_hysteresis(self, traj_chunk: np.ndarray) -> np.ndarray:
        """Apply `±gripper_hysteresis` (`±0.20`) deadband stabilization on gripper channel."""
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

    def _evaluate_myelin_handoff(
        self,
        fa_single: np.ndarray,
        fe_single: np.ndarray,
        prop_single: np.ndarray,
    ) -> Optional[int]:
        """Check directed `sparse_myelin` forward transition (`a -> b`) with reversible refractory guard."""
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
            get_q_vis=lambda: self.key_extractor.extract_rerank_signature(
                fa_single, fe_single, prop_single
            )[0],
        )

    def step_numpy(
        self,
        fa_single: np.ndarray,
        fe_single: np.ndarray,
        prop_single: np.ndarray,
        lang_single: np.ndarray,
        use_w_full: bool = False,
        apply_hysteresis: bool = True,
    ) -> Tuple[np.ndarray, int, float, int, float]:
        """Pure-NumPy single-chunk closed-loop inference (`route + myelin handoff + decode`).

        Returns:
            `(chunk (H, D), selected_cell, delta_z_norm, comparisons, numpy_latency_ms)`
        """
        t0 = time.perf_counter()
        phi_1, p_sc_1 = self.orf_trunk.forward_orf(fa_single, fe_single, prop_single)
        t_core0 = time.perf_counter()

        if self.prev_selected is not None:
            self.ep_stalled_streak = update_stall_streak_from_eef(
                prop_single, self.ep_eef_history, self.ep_stalled_streak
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

        excited_cid = self._evaluate_myelin_handoff(fa_single, fe_single, prop_single)
        sel, x_q, comps = self.router.route(
            fa_single=fa_single,
            fe_single=fe_single,
            prop_single=prop_single,
            lang_single=lang_single,
            key_extractor=self.key_extractor,
            prev_cell=self.prev_selected,
            refractory_cells=self.ep_refractory_cells,
            excited_cell=excited_cid,
        )
        eef_now = prop_single[0, :3].copy()
        if self.prev_selected is None or sel != self.prev_selected:
            if (
                self.prev_selected is not None
                and excited_cid is None
                and self.cells[self.prev_selected].predecessor_cell == sel
            ):
                # Backward recovery to predecessor: inhibit immediate bounce-back until re-grasp finishes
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

        cell = self.cells[sel]
        base_cp = self.basis_bank.predict_base_cp(cell.basis_idx, p_sc_1)
        ones = np.ones((1, 1), dtype=np.float32)
        if use_w_full:
            if cell.W_full is None:
                raise RuntimeError("W_full was not retained on this cell.")
            res_cp = np.concatenate([phi_1, p_sc_1, ones], axis=-1) @ cell.W_full
            self.last_u_vec = None
        else:
            z_proj = phi_1 @ cell.V_r
            dz = x_q[None, :] - cell.mag_key[None, :]
            cell.delta_z_state[:] = dz[0]
            cell.last_delta_z_norm = float(np.linalg.norm(dz[0]))
            dz_pad = (
                compute_delta_z_pad(
                    dz,
                    cell.W_dz_proj,
                    max_dz_norm=self.dz_max_norm,
                    compliance_gain=self.dz_compliance_gain,
                )
                if self.enable_delta_z_proj
                else np.zeros((1, 4), dtype=np.float32)
            )
            u_vec = np.concatenate([z_proj, p_sc_1, dz_pad, ones], axis=-1)
            res_cp = u_vec @ cell.A_r
            self.last_u_vec = u_vec[0].copy()

        cp0 = (base_cp + res_cp).reshape(self.num_cp, self.action_dim).astype(np.float32, copy=False)
        vq = self.router.cell_val_queries[sel]
        max_ex_cos = float(np.max(vq @ x_q)) if vq.size > 0 else float(x_q @ cell.anchor_mu)
        self.last_selected_cell = int(sel)
        self.last_pred_cp = cp0.copy()
        self.last_voronoi_margin = float(self.router.last_voronoi_margin)
        self.last_u_geom = max(0.0, 1.0 - max(max_ex_cos, float(x_q @ cell.anchor_mu)))

        traj = (self.bspline_b @ cp0).astype(np.float32, copy=False)  # (H, D)
        b_lim = self.clip_action_bound
        traj = np.clip(traj, -b_lim, b_lim)
        if apply_hysteresis and self.binary_gripper:
            traj = self.apply_gripper_hysteresis(traj)
        t_end = time.perf_counter()
        self.last_core_only_ms = (t_end - t_core0) * 1000.0
        lat_ms = (t_end - t0) * 1000.0
        return traj, sel, self.cells[sel].last_delta_z_norm, comps, lat_ms

    def _num_distinct_tasks(self) -> int:
        return len({c.parent_task_id for c in self.cells})

    def online_write_mode_a(
        self,
        intervention_traj_norm: np.ndarray,
        external_u_geom: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Mode A online local `WRITE` from verified teleop / safety IK trajectory chunk."""
        if self.last_selected_cell is None or self.last_u_vec is None or self.last_pred_cp is None:
            raise RuntimeError("online_write_mode_a requires a preceding step_numpy() call.")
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
        """Mode B online local `WRITE` from physical sensor residuals ONLY (anti-collapse)."""
        if self.last_selected_cell is None or self.last_u_vec is None or self.last_pred_cp is None:
            raise RuntimeError("online_write_mode_b requires a preceding step_numpy() call.")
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

    def chunk_snap_back(self) -> Tuple[float, float]:
        """Reset volatile `delta_z_state` at chunk boundary while preserving episode state."""
        max_pre = 0.0
        max_post = 0.0
        self.last_u_vec = None
        self.last_pred_cp = None
        for c in self.cells:
            max_pre = max(max_pre, c.last_delta_z_norm)
            c.delta_z_state.fill(0.0)
            c.last_delta_z_norm = 0.0
            max_post = max(max_post, float(np.linalg.norm(c.delta_z_state)))
        return max_pre, max_post

    def episode_snap_back(self) -> Tuple[float, float]:
        """Reset all volatile episode/routing/myelin/refractory buffers to exact `0.0000`."""
        max_pre = float(len(self.ep_refractory_cells) + self.ep_cell_dwell_chunks)
        max_post = 0.0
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
        for c in self.cells:
            pre = max(c.last_delta_z_norm, float(np.linalg.norm(c.episodic_trace)))
            max_pre = max(max_pre, pre)
            c.delta_z_state.fill(0.0)
            c.episodic_trace.fill(0.0)
            c.gripper_state = -1.0
            c.last_delta_z_norm = 0.0
            post = float(np.linalg.norm(c.delta_z_state) + np.linalg.norm(c.episodic_trace))
            max_post = max(max_post, post)
        residual_state = (
            0.0
            if (
                self.prev_selected is None
                and not self.ep_gripper_initialized
                and len(self.ep_refractory_cells) == 0
                and len(self.ep_eef_history) == 0
                and self.ep_cell_start_eef is None
                and self.ep_cell_dwell_chunks == 0
                and self.ep_stalled_streak == 0
                and len(self.ep_transitions) == 0
                and self.last_selected_cell is None
                and self.last_u_vec is None
                and self.last_pred_cp is None
            )
            else 1.0
        )
        return max_pre, max(max_post, residual_state)

    def reset_episode(self) -> None:
        self.episode_snap_back()

    def cell_memory_summary(self) -> Dict[str, float]:
        """Compute exact MB breakdown for compressed `(V_r, A_r)` vs pre-SVD `W_full`."""
        k = len(self.cells)
        compressed_mb = self.static_pool.active_memory_mb(include_rls_state=False)
        compressed_with_rls_mb = self.static_pool.active_memory_mb(include_rls_state=True)
        basis_bytes = sum(s.w_prop_to_knots.nbytes + s.motion_sig.nbytes for s in self.basis_bank.slots)
        w_full_bytes = k * (self.m_dim + self.proprio_dim + 1) * self.out_dim * 4
        return {
            "num_cells": float(k),
            "compressed_cells_mb": round(compressed_mb, 4),
            "compressed_with_step2_rls_mb": round(compressed_with_rls_mb, 4),
            "shared_basis_mb": round(basis_bytes / (1024.0 * 1024.0), 4),
            "pre_svd_w_full_mb": round(w_full_bytes / (1024.0 * 1024.0), 4),
        }
