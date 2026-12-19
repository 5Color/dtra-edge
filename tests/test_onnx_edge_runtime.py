"""Unit tests for Step 3 Static ONNX Opset 17 + Pure-NumPy `StaticCellPool` Edge Runtime."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dtra.core.analytic_organ_core import AnalyticOrganPolicy, RLSConfig, encode_text_hash_np
from dtra.core.bspline_core import build_clamped_knot_vector, build_design_matrix
from dtra.core.onnx_edge_runtime import EdgeStaticOrganRuntime, export_analytic_policy_package


class TestONNXEdgeStaticRuntime(unittest.TestCase):
    def _build_registered_policy(self, pool_mode: str = "multiscale_grid") -> AnalyticOrganPolicy:
        rng = np.random.default_rng(2026)
        policy = AnalyticOrganPolicy(
            pool_mode=pool_mode,
            m_dim=512,
            rank=32,
            num_knots=6,
            num_cp=8,
            horizon=16,
            action_dim=6,
            proprio_dim=12,
            binary_gripper=False,
            clip_action_bound=1.35,
            enable_delta_z_proj=True,
            rls_config=RLSConfig(
                lambda_forget=0.95,
                eta_rls=0.78,
                rls_delta=0.35,
                p_max=5.0,
                surprise_min=0.008,
                margin_min=0.04,
                u_adapt_max=0.22,
            ),
            ridge_rel=0.10,
            k_max=32,
            seed=42,
        )
        kv = build_clamped_knot_vector(8, 3)
        bm, _ = build_design_matrix(np.linspace(0.0, 1.0, 16), 8, 3, kv)
        pinv = np.linalg.pinv(bm).astype(np.float32)

        for cid, prompt in enumerate(
            [
                "pick cup from conveyor",
                "hook strip lid and straw",
                "pour residual liquid into tank",
                "drop paper cup and return ready",
            ]
        ):
            fa = rng.normal(0.2 * cid, 1.0, size=(32, 256, 8, 8)).astype(np.float32)
            fe = rng.normal(-0.1 * cid, 1.0, size=(32, 256, 8, 8)).astype(np.float32)
            pr = rng.normal(0.05 * cid, 0.2, size=(32, 12)).astype(np.float32)
            ch = np.tanh(rng.normal(0.1 * (cid + 1), 0.3, size=(32, 16, 6))).astype(np.float32)
            ct = np.einsum("mh,nhd->nmd", pinv, ch).astype(np.float32)
            policy.register_task(
                key_sample_fa=fa,
                key_sample_fe=fe,
                key_sample_prop=pr,
                lang_vec=encode_text_hash_np(prompt),
                basis_sample_ctrl=ct,
                stream_batches=[(fa, fe, pr, ct)],
                parent_task_id=cid,
            )
        return policy

    def test_onnx_opset17_export_parity_and_roundtrip(self) -> None:
        for mode in ("multiscale_grid", "spatial_softmax"):
            pol = self._build_registered_policy(pool_mode=mode)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                onnx_p = tmp_dir / f"orf_{mode}_opset17.onnx"
                npz_p = tmp_dir / f"pool_{mode}.npz"
                rep = export_analytic_policy_package(
                    policy=pol,
                    onnx_out_path=onnx_p,
                    pool_npz_out_path=npz_p,
                    pretrained_resnet=False,
                    opset=17,
                    k_max_export=32,
                )
                self.assertLess(rep["max_perception_abs_diff"], 1e-4)
                self.assertLess(rep["max_trajectory_abs_diff"], 1e-4)
                self.assertTrue(rep["selected_cell_parity"])
                self.assertLess(rep["total_package_ram_mb"], 80.0)

    def test_sub_millisecond_cpu_dynamic_core_and_1000_step_rls_stability(self) -> None:
        pol = self._build_registered_policy(pool_mode="multiscale_grid")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_p = tmp_dir / "orf_opset17.onnx"
            npz_p = tmp_dir / "pool.npz"
            export_analytic_policy_package(
                policy=pol,
                onnx_out_path=onnx_p,
                pool_npz_out_path=npz_p,
                pretrained_resnet=False,
                opset=17,
                k_max_export=32,
            )
            rt = EdgeStaticOrganRuntime.from_package(onnx_p, npz_p, intra_op_num_threads=4)
            rng = np.random.default_rng(99)
            av = rng.integers(0, 256, size=(1, 3, 128, 128), dtype=np.uint8)
            eih = rng.integers(0, 256, size=(1, 3, 128, 128), dtype=np.uint8)
            pr = rng.normal(0.0, 0.1, size=(1, 12)).astype(np.float32)
            lg = encode_text_hash_np("pick cup from conveyor")[None, :]

            # Snapshot inactive cells #1, #2, #3 in StaticCellPool
            inact_a = rt.static_pool.A_pool[1:4].copy()
            inact_p = rt.static_pool.P_pool[1:4].copy()

            phi_orf, p_sc, key_vis, cmc_vis, _ = rt.extract_perception_onnx(av, eih, pr)
            # Warmup
            for _ in range(5):
                rt.step_from_perception(phi_orf, p_sc, key_vis, cmc_vis, pr, lg)
                rt.chunk_snap_back()

            dyn_lats = []
            for k in range(1050):
                traj, sel, info = rt.step_from_perception(phi_orf, p_sc, key_vis, cmc_vis, pr, lg)
                dyn_lats.append(info["cpu_dynamic_core_ms"])
                self.assertEqual(sel, 0)
                self.assertFalse(np.any(np.isnan(traj)))
                osc = 0.15 if (k % 2 == 0) else -0.15
                rt.online_write_mode_b(joint_delta_norm=np.full(6, osc, dtype=np.float32))
                rt.chunk_snap_back()

            _, post_snap = rt.episode_snap_back()
            self.assertEqual(post_snap, 0.0)
            self.assertGreaterEqual(rt.rls.total_writes, 1000)
            self.assertEqual(float(np.max(np.abs(rt.static_pool.A_pool[1:4] - inact_a))), 0.0)
            self.assertEqual(float(np.max(np.abs(rt.static_pool.P_pool[1:4] - inact_p))), 0.0)
            self.assertLessEqual(float(np.linalg.eigvalsh(rt.static_pool.P_pool[0])[-1]), 5.0 + 1e-4)
            # Dynamic CPU loop must easily beat the < 10 ms Gate 4 budget (typically ~0.08 ms!)
            self.assertLess(float(np.median(dyn_lats)), 1.0)

            # Verify updated StaticCellPool persists cleanly through save_pool_npz -> reload
            npz_updated = tmp_dir / "pool_after_rls.npz"
            rt.save_pool_npz(npz_updated)
            rt2 = EdgeStaticOrganRuntime.from_package(onnx_p, npz_updated, intra_op_num_threads=4)
            self.assertEqual(
                float(np.max(np.abs(rt2.static_pool.A_pool[0] - rt.static_pool.A_pool[0]))),
                0.0,
            )


if __name__ == "__main__":
    unittest.main()
