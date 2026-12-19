"""Unit tests for Zero-Autograd Pure-NumPy Analytic Organ Core (Step 1 spec)."""

from __future__ import annotations

import unittest

import numpy as np

import dtra.core.analytic_organ_core as aoc
from dtra.core.analytic_organ_core import (
    AnalyticOrganPolicy,
    FrozenORFTrunk,
    GatedDirectionalRLS,
    RLSConfig,
    ScalarWindupReferenceRLS,
    auto_segment_demo,
    encode_text_hash_np,
    l2_normalize_np,
    segment_task_demos,
    svd_compress,
)


class TestAnalyticOrganCore(unittest.TestCase):
    def test_zero_torch_dependency_in_core_module(self) -> None:
        self.assertNotIn("torch", aoc.__dict__)

    def test_frozen_orf_trunk_pooling_modes_and_non_collapse(self) -> None:
        rng = np.random.default_rng(7)
        fa = np.zeros((4, 256, 8, 8), dtype=np.float32)
        fe = np.zeros((4, 256, 8, 8), dtype=np.float32)
        # Localized peak in top-left corner of active channels (0..31); channels 32..255 dead (0)
        fa[:, :32, 1, 1] = 3.5
        fe[:, :32, 6, 6] = 2.8
        prop = rng.normal(0.0, 0.05, size=(4, 12)).astype(np.float32)

        t_sm = FrozenORFTrunk(pool_mode="spatial_softmax", m_dim=1024, tau=0.25, seed=42)
        t_mg = FrozenORFTrunk(pool_mode="multiscale_grid", m_dim=1024, seed=42)

        v_sm = t_sm.pool_visual(fa, fe)
        phi_sm, _ = t_sm.forward_orf(fa, fe, prop)
        phi_mg, _ = t_mg.forward_orf(fa, fe, prop)

        self.assertEqual(phi_sm.shape, (4, 1024))
        self.assertEqual(phi_mg.shape, (4, 1024))
        # Active channels must have non-collapsed off-center coordinates while dead channels get 0 weight
        self.assertGreater(float(np.abs(v_sm[:, :32]).mean()), 0.02)
        self.assertEqual(float(np.abs(v_sm[:, 32:256]).max()), 0.0)

    def test_svd_compress_gripper_weighting_and_readout_layout(self) -> None:
        rng = np.random.default_rng(123)
        # Construct rank-25 matrix where gripper columns carry small raw norm but critical signal
        u_true = l2_normalize_np(rng.standard_normal((1024, 25)).astype(np.float32), axis=0)
        v_true = rng.standard_normal((25, 56)).astype(np.float32) * 0.2
        v_true[-1, :] = 0.0
        v_true[-1, 6::7] = 0.05  # Subtle gripper-only mode
        w_vis = u_true @ v_true
        w_prop = rng.standard_normal((12, 56)).astype(np.float32) * 0.1
        b_bias = rng.standard_normal((1, 56)).astype(np.float32) * 0.05
        w_full = np.concatenate([w_vis, w_prop, b_bias], axis=0)

        for rk in (32, 24):
            v_r, a_r, a_anc, p_r, w_dz, e_ratio = svd_compress(
                w_full=w_full,
                m_dim=1024,
                proprio_dim=12,
                num_cp=8,
                action_dim=7,
                rank=rk,
                gripper_weight=2.5,
            )
            self.assertEqual(v_r.shape, (1024, rk))
            self.assertEqual(a_r.shape, (rk + 12 + 4 + 1, 56))
            self.assertEqual(a_anc.shape, a_r.shape)
            self.assertEqual(p_r.shape, (rk + 17, rk + 17))
            self.assertEqual(w_dz.shape, (64, 4))
            self.assertFalse(v_r.flags.writeable)
            self.assertFalse(a_anc.flags.writeable)
            # Zero-padded delta_z_proj(4) block in Step 1
            self.assertEqual(float(np.abs(a_r[rk + 12 : rk + 16, :]).max()), 0.0)
            if rk == 32:
                self.assertGreater(e_ratio, 0.999)
                recon_vis = v_r @ a_r[:rk, :]
                grip_err = float(np.max(np.abs(recon_vis[:, 6::7] - w_vis[:, 6::7])))
                self.assertLess(grip_err, 1e-5)

    def test_end_to_end_analytic_policy_dup_lang_cmc_and_zero_drift(self) -> None:
        rng = np.random.default_rng(99)
        policy = AnalyticOrganPolicy(
            pool_mode="multiscale_grid",
            m_dim=1024,
            rank=32,
            region_capacity=4,
            keep_w_full=True,
            seed=42,
        )

        # Register 3 tasks including an exact Duplicate-Language pair (T0 and T2)
        prompts = [
            "put the bowl on top of the cabinet",
            "open the middle drawer of the cabinet",
            "put the bowl on top of the cabinet",  # exact duplicate prompt!
        ]
        task_templates = []
        for t_i, prompt in enumerate(prompts):
            fa = np.abs(rng.normal(0.4, 0.2, size=(64, 256, 8, 8))).astype(np.float32)
            fe = np.abs(rng.normal(0.3, 0.2, size=(64, 256, 8, 8))).astype(np.float32)
            # Distinct spatial layout between T0 and T2 despite identical language prompt
            fa[:, t_i * 20 : (t_i + 1) * 20, t_i * 2 : t_i * 2 + 2, t_i * 2 : t_i * 2 + 2] += 4.0
            prop = rng.normal(0.05 * t_i, 0.01, size=(64, 12)).astype(np.float32)
            ctrl = np.broadcast_to(
                (np.linspace(-0.4, 0.4, 8)[:, None] * (t_i + 1) * 0.2).astype(np.float32),
                (64, 8, 7),
            ).copy()
            ctrl[:, :, :3] += 0.15 * fa[:, :3, 1, 1][:, None, :]
            ctrl[:, :, 6] = 1.0 if (t_i % 2 == 0) else -1.0
            lang_v = encode_text_hash_np(prompt)
            task_templates.append((fa, fe, prop, ctrl, lang_v))

            cid, info = policy.register_task(
                key_sample_fa=fa,
                key_sample_fe=fe,
                key_sample_prop=prop,
                lang_vec=lang_v,
                basis_sample_ctrl=ctrl,
                stream_batches=[(fa[:32], fe[:32], prop[:32], ctrl[:32]), (fa[32:], fe[32:], prop[32:], ctrl[32:])],
            )
            self.assertEqual(cid, t_i)
            self.assertGreater(info["svd_energy_ratio"], 0.90)

            if t_i == 0:
                v0_snap = policy.cells[0].V_r.copy()
                a0_snap = policy.cells[0].A_r.copy()
                r0_key_snap = policy.router.region_keys[0].copy()

        # Verify exact 0.0 drift on Cell 0 & Anchor-Locked Region 0 after subsequent registrations
        self.assertEqual(float(np.max(np.abs(policy.cells[0].V_r - v0_snap))), 0.0)
        self.assertEqual(float(np.max(np.abs(policy.cells[0].A_r - a0_snap))), 0.0)
        self.assertEqual(float(np.max(np.abs(policy.router.region_keys[0] - r0_key_snap))), 0.0)

        # Verify Leaf Top-5 CMC cleanly disambiguates T0 vs T2 under identical prompt
        for expected_id, (fa, fe, prop, ctrl, lang_v) in enumerate(task_templates):
            policy.reset_episode()
            chunk, sel, _, comps, _ = policy.step_numpy(
                fa[:1], fe[:1], prop[:1], lang_v[None, :]
            )
            self.assertEqual(sel, expected_id)
            self.assertEqual(chunk.shape, (16, 7))
            self.assertIn(float(chunk[0, 6]), (-1.0, 1.0))
            self.assertGreaterEqual(comps, 1)

        _, post_snap = policy.episode_snap_back()
        self.assertEqual(post_snap, 0.0)

    def test_universal_auto_segment_demo_atomic_vs_composite(self) -> None:
        # 1) Atomic reach-pull (no gripper flip, monotonic stroke) -> 1 segment
        t_atomic = 110
        ee_atomic = np.zeros((t_atomic, 3), dtype=np.float32)
        ee_atomic[:, 1] = np.linspace(0.0, -0.18, t_atomic)
        grip_atomic = -np.ones(t_atomic, dtype=np.float32)
        segs_atomic = auto_segment_demo(ee_atomic, grip_atomic, min_seg_len=48)
        self.assertEqual(len(segs_atomic), 1)
        self.assertEqual(segs_atomic[0], (0, t_atomic))

        # 2) Multi-stage composite: pull drawer (+y, open) -> pause & turn -> reach bowl (-x/-z, open) -> grasp & lift (+z, closed)
        p1 = np.column_stack([
            np.zeros(58),
            0.09 * (1.0 - np.cos(np.linspace(0, np.pi, 58))),
            np.ones(58) * 1.10,
        ])
        p2 = np.column_stack([
            -0.08 * (1.0 - np.cos(np.linspace(0, np.pi, 56))),
            np.ones(56) * 0.18,
            1.10 - 0.10 * (1.0 - np.cos(np.linspace(0, np.pi, 56))),
        ])
        p3 = np.column_stack([
            -0.16 + 0.08 * (1.0 - np.cos(np.linspace(0, np.pi, 62))),
            np.ones(62) * 0.18,
            0.90 + 0.12 * (1.0 - np.cos(np.linspace(0, np.pi, 62))),
        ])
        ee_comp = np.concatenate([p1, p2, p3], axis=0).astype(np.float32)
        grip_comp = np.concatenate([-np.ones(58 + 50), np.ones(6 + 62)]).astype(np.float32)

        # Outlier demo with an extra late re-grasp dip should still align first cut near t~58 via DP consensus
        ee_outlier = np.concatenate([p1, p2, p3[:35], p3[20:]], axis=0).astype(np.float32)
        grip_outlier = np.concatenate([
            -np.ones(58 + 50),
            np.ones(6 + 35),
            -np.ones(14),
            np.ones(len(p3[20:]) - 14),
        ]).astype(np.float32)

        k_mod, aligned, _ = segment_task_demos(
            [ee_comp, ee_comp, ee_comp, ee_outlier],
            [grip_comp, grip_comp, grip_comp, grip_outlier],
            min_seg_len=48,
        )
        self.assertEqual(k_mod, 3)
        for seg in aligned:
            self.assertEqual(len(seg), 3)
            self.assertTrue(48 <= seg[0][1] <= 70)

    def test_sparse_myelin_chaining_refractory_and_snap_back(self) -> None:
        rng = np.random.default_rng(2026)
        policy = AnalyticOrganPolicy(pool_mode="multiscale_grid", rank=32, seed=42)
        lang_v = encode_text_hash_np("open the top drawer and put the bowl inside")

        fa_a = np.abs(rng.normal(0.5, 0.1, size=(32, 256, 8, 8))).astype(np.float32)
        fe_a = np.abs(rng.normal(0.4, 0.1, size=(32, 256, 8, 8))).astype(np.float32)
        pr_a = np.zeros((32, 12), dtype=np.float32)
        pr_a[:, :3] = [0.02, -0.08, 1.10]
        ct_a = np.zeros((32, 8, 7), dtype=np.float32)
        ct_a[:, :, 6] = -1.0

        fa_b = np.abs(rng.normal(0.5, 0.1, size=(32, 256, 8, 8))).astype(np.float32)
        fa_b[:, :32, 2:4, 2:4] += 3.0
        fe_b = np.abs(rng.normal(0.4, 0.1, size=(32, 256, 8, 8))).astype(np.float32)
        pr_b = np.zeros((32, 12), dtype=np.float32)
        pr_b[:, :3] = [0.02, 0.07, 1.10]
        ct_b = np.zeros((32, 8, 7), dtype=np.float32)
        ct_b[:, :, 6] = 1.0

        cid_a, _ = policy.register_task(
            fa_a, fe_a, pr_a, lang_v, ct_a, [(fa_a, fe_a, pr_a, ct_a)],
            parent_task_id=0, subcell_idx=0, predecessor_cell=None,
            entry_fa=fa_a[:8], entry_fe=fe_a[:8], entry_prop=pr_a[:8], entry_gripper_closed=False,
        )
        cid_b, _ = policy.register_task(
            fa_b, fe_b, pr_b, lang_v, ct_b, [(fa_b, fe_b, pr_b, ct_b)],
            parent_task_id=0, subcell_idx=1, predecessor_cell=cid_a,
            entry_fa=fa_b[:8], entry_fe=fe_b[:8], entry_prop=pr_b[:8], entry_gripper_closed=False,
        )

        # Step 0..2: starts in root cell cid_a and respects min_dwell_chunks
        selected_seq = []
        for step_k in range(3):
            p_cur = pr_a[:1].copy()
            p_cur[0, 1] = -0.08 + 0.05 * step_k
            _, sel, _, _, _ = policy.step_numpy(fa_a[:1], fe_a[:1], p_cur, lang_v[None, :])
            selected_seq.append(sel)
        self.assertEqual(selected_seq, [cid_a, cid_a, cid_a])

        # Step 3: reaches cid_b entry state -> sparse_myelin fires cid_a -> cid_b!
        _, sel_trans, _, _, _ = policy.step_numpy(fa_b[:1], fe_b[:1], pr_b[:1], lang_v[None, :])
        self.assertEqual(sel_trans, cid_b)
        self.assertIn(cid_a, policy.ep_refractory_cells)
        self.assertEqual(len(policy.ep_transitions), 1)

        # Step 4: even if observation resembles fa_a again, refractory lock prevents cid_b -> cid_a oscillation!
        _, sel_after, _, _, _ = policy.step_numpy(fa_a[:1], fe_a[:1], pr_a[:1], lang_v[None, :])
        self.assertEqual(sel_after, cid_b)

        # Episode snap-back clears all transition/refractory buffers to exact 0.0
        _, post_norm = policy.episode_snap_back()
        self.assertEqual(post_norm, 0.0)
        self.assertEqual(len(policy.ep_refractory_cells), 0)
        self.assertEqual(len(policy.ep_transitions), 0)

    def test_gated_directional_rls_non_interference_1200_writes_and_windup_guard(self) -> None:
        """Verify Gate 1-3, >=1,200 online WRITEs L_inf==0.000000 on inactive cells, and zero windup."""
        rng = np.random.default_rng(31415)
        policy = AnalyticOrganPolicy(
            pool_mode="multiscale_grid",
            rank=32,
            action_dim=6,
            binary_gripper=False,
            clip_action_bound=1.30,
            enable_delta_z_proj=True,
            rls_config=RLSConfig(lambda_forget=0.94, eta_rls=0.85, surprise_min=0.008, u_adapt_max=0.22),
            seed=42,
        )

        # Register 4 distinct skills
        skill_packs = []
        for k_i in range(4):
            fa = np.abs(rng.normal(0.5, 0.15, size=(32, 256, 8, 8))).astype(np.float32)
            fa[:, k_i * 30 : (k_i + 1) * 30, 2:6, 2:6] += 3.5
            fe = np.abs(rng.normal(0.4, 0.15, size=(32, 256, 8, 8))).astype(np.float32)
            pr = rng.normal(0.1 * k_i, 0.01, size=(32, 12)).astype(np.float32)
            ct = np.full((32, 8, 6), 0.15 * (k_i + 1), dtype=np.float32)
            lg = encode_text_hash_np(f"cinema skill stage {k_i}")
            cid, _ = policy.register_task(fa, fe, pr, lg, ct, [(fa, fe, pr, ct)], parent_task_id=k_i)
            self.assertEqual(cid, k_i)
            skill_packs.append((fa, fe, pr, ct, lg))

        # Snapshot inactive cells (0, 2, 3) and SharedBasisBank before 1,250 online WRITEs on Cell 1
        inactive_ids = [0, 2, 3]
        snaps_a = {i: policy.cells[i].A_r.copy() for i in inactive_ids}
        snaps_p = {i: policy.cells[i].P_r.copy() for i in inactive_ids}
        snaps_v = {i: policy.cells[i].V_r.copy() for i in inactive_ids}
        snaps_k = {i: policy.cells[i].mag_key.copy() for i in inactive_ids}
        snaps_pool_a = {i: policy.static_pool.A_pool[i].copy() for i in inactive_ids}
        snaps_basis = [s.w_prop_to_knots.copy() for s in policy.basis_bank.slots]

        fa1, fe1, pr1, _, lg1 = skill_packs[1]
        scalar_ref = ScalarWindupReferenceRLS(lambda_forget=0.94, rls_delta=10.0, u_dim=49)
        scalar_max_eig = 0.0

        # 1) Gate 3 OOD rejection check (e.g., Popcorn Bucket u_geom = 0.31 > 0.22)
        policy.step_numpy(fa1[:1], fe1[:1], pr1[:1], lg1[None, :])
        ood_res = policy.online_write_mode_b(
            joint_delta_norm=np.full(6, 0.15, dtype=np.float32), external_u_geom=0.31
        )
        self.assertFalse(ood_res["updated"])
        self.assertEqual(ood_res["reason"], "gate3_ood_rejected")

        # 2) Mode B anti-collapse check: zero sensor residual must NOT trigger self-training WRITE
        policy.step_numpy(fa1[:1], fe1[:1], pr1[:1], lg1[None, :])
        zero_res = policy.online_write_mode_b()
        self.assertFalse(zero_res["updated"])
        self.assertEqual(zero_res["reason"], "gate1_low_surprise")

        # 3) Fire >= 1,200 persistent rank-1 online WRITEs on Cell 1 (Mode A + Mode B)
        writes_done = 0
        chunk_errs_3step = []
        shifted_target = np.full((16, 6), 0.52, dtype=np.float32)  # +0.22 shift on Cell 1
        for step_idx in range(1260):
            traj_pred, sel, _, _, _ = policy.step_numpy(fa1[:1], fe1[:1], pr1[:1], lg1[None, :])
            self.assertEqual(sel, 1)
            if step_idx < 4:
                chunk_errs_3step.append(float(np.sqrt(np.mean((traj_pred - shifted_target) ** 2))))
            assert policy.last_u_vec is not None
            if step_idx < 300:
                scalar_max_eig = max(scalar_max_eig, scalar_ref.step(policy.last_u_vec))

            # Keep persistent oscillating shift after chunk 4 so >1,200 actual WRITEs fire
            tgt = (
                shifted_target
                if step_idx < 4
                else np.full((16, 6), 0.45 if (step_idx % 2 == 0) else 0.20, dtype=np.float32)
            )
            w_info = policy.online_write_mode_a(tgt)
            if w_info["updated"]:
                writes_done += 1
            policy.chunk_snap_back()

        self.assertGreaterEqual(writes_done, 1200)
        # Verify <= 3-chunk closed-loop error collapse (Gate 3 DYN-54)
        self.assertLess(chunk_errs_3step[3], chunk_errs_3step[0] * 0.15)

        # Verify exact L_inf == 0.000000 on all inactive cells & SharedBasisBank (Gate 1)
        for i in inactive_ids:
            self.assertEqual(float(np.max(np.abs(policy.cells[i].A_r - snaps_a[i]))), 0.0)
            self.assertEqual(float(np.max(np.abs(policy.cells[i].P_r - snaps_p[i]))), 0.0)
            self.assertEqual(float(np.max(np.abs(policy.cells[i].V_r - snaps_v[i]))), 0.0)
            self.assertEqual(float(np.max(np.abs(policy.cells[i].mag_key - snaps_k[i]))), 0.0)
            self.assertEqual(float(np.max(np.abs(policy.static_pool.A_pool[i] - snaps_pool_a[i]))), 0.0)
        for b_i, b_old in enumerate(snaps_basis):
            self.assertEqual(float(np.max(np.abs(policy.basis_bank.slots[b_i].w_prop_to_knots - b_old))), 0.0)

        # Verify Covariance Windup immunity vs Scalar-RLS blowup (Gate 2 DYN-65)
        eig_dir = float(np.linalg.eigvalsh(policy.cells[1].P_r)[-1])
        self.assertLessEqual(eig_dir, policy.rls.cfg.p_max + 1e-5)
        self.assertEqual(policy.rls.windup_events, 0)
        self.assertGreater(scalar_max_eig, 1e5)  # Classic scalar RLS blows up > 100,000!

        _, post_snap = policy.episode_snap_back()
        self.assertEqual(post_snap, 0.0)

    def test_dyn65_next_write_parity_across_12_sequential_cells(self) -> None:
        """Verify DYN-65 Next-WRITE Parity: 12 sequential cells + online RLS writes preserve speed & accuracy."""
        rng = np.random.default_rng(6565)
        policy = AnalyticOrganPolicy(
            pool_mode="multiscale_grid",
            rank=32,
            action_dim=6,
            binary_gripper=False,
            clip_action_bound=1.30,
            enable_delta_z_proj=True,
            seed=42,
        )

        adapt_ratios = []
        for task_k in range(12):
            fa = np.abs(rng.normal(0.5, 0.12, size=(24, 256, 8, 8))).astype(np.float32)
            ch0 = (task_k * 16) % 220
            fa[:, ch0 : ch0 + 24, (task_k % 4) * 2 : (task_k % 4) * 2 + 2, 1:5] += 4.0
            fe = np.abs(rng.normal(0.4, 0.12, size=(24, 256, 8, 8))).astype(np.float32)
            pr = rng.normal(0.0, 0.005, size=(24, 12)).astype(np.float32)
            pr[:, 5 + (task_k % 7)] += 0.45
            base_val = -0.35 + 0.06 * task_k
            ct = np.full((24, 8, 6), base_val, dtype=np.float32)
            lg = encode_text_hash_np(f"continual dyn65 manipulation skill {task_k}")

            cid, _ = policy.register_task(fa, fe, pr, lg, ct, [(fa, fe, pr, ct)], parent_task_id=task_k)
            self.assertEqual(cid, task_k)

            # Apply a +0.25 step disturbance and adapt for 3 chunks via Mode B sensor residual
            policy.reset_episode()
            disturbed_goal = np.full((16, 6), base_val + 0.25, dtype=np.float32)
            err_0 = None
            err_3 = None
            for ch_i in range(4):
                pred_traj, sel, _, _, _ = policy.step_numpy(fa[:1], fe[:1], pr[:1], lg[None, :])
                self.assertEqual(sel, cid)
                cur_err = float(np.sqrt(np.mean((pred_traj - disturbed_goal) ** 2)))
                if ch_i == 0:
                    err_0 = cur_err
                if ch_i == 3:
                    err_3 = cur_err
                res_delta = (disturbed_goal - pred_traj).mean(axis=0)
                policy.online_write_mode_b(joint_delta_norm=res_delta)
                policy.chunk_snap_back()
            assert err_0 is not None and err_3 is not None
            adapt_ratios.append(err_3 / max(err_0, 1e-6))

        # Final cell (#11) must adapt with zero degradation vs Cell #0 (<= 15% residual after 3 chunks)
        self.assertLess(adapt_ratios[0], 0.15)
        self.assertLess(adapt_ratios[-1], 0.15)
        self.assertLessEqual(adapt_ratios[-1], adapt_ratios[0] + 0.03)

    def test_closed_form_delta_z_proj_compliance_default_enabled(self) -> None:
        rng = np.random.default_rng(777)
        policy = AnalyticOrganPolicy(pool_mode="multiscale_grid", m_dim=512, rank=32, ridge_rel=0.10, seed=42)
        self.assertTrue(policy.enable_delta_z_proj)

        n = 64
        fa = np.abs(rng.normal(0.5, 0.25, size=(n, 256, 8, 8))).astype(np.float32)
        fe = np.abs(rng.normal(0.4, 0.25, size=(n, 256, 8, 8))).astype(np.float32)
        # Split samples into two displaced states so delta_z carries genuine residual structure
        fa[n // 2 :, :64, 1:4, 1:4] += 3.0
        pr = rng.normal(0.0, 0.15, size=(n, 12)).astype(np.float32)
        ct = np.zeros((n, 8, 7), dtype=np.float32)
        ct[: n // 2, :, :3] = -0.35
        ct[n // 2 :, :, :3] = 0.45
        ct[:, :, 6] = 1.0
        lg = encode_text_hash_np("pick up the cup with elastic ring compliance")

        cid, info = policy.register_task(
            fa, fe, pr, lg, ct, [(fa[:32], fe[:32], pr[:32], ct[:32]), (fa[32:], fe[32:], pr[32:], ct[32:])]
        )
        self.assertEqual(cid, 0)
        self.assertGreater(info["dz_a_frob"], 0.0)
        dz_block = policy.cells[0].A_r[32 + 12 : 32 + 16, :]
        self.assertGreater(float(np.linalg.norm(dz_block)), 0.0)

        # Off-anchor query triggers non-zero delta_z and affects action trajectory, then snaps back cleanly
        policy.reset_episode()
        traj_on, sel, dz_norm, _, _ = policy.step_numpy(fa[-1:], fe[-1:], pr[-1:], lg[None, :], apply_hysteresis=False)
        self.assertEqual(sel, 0)
        self.assertGreater(dz_norm, 0.0)
        _, c_post = policy.chunk_snap_back()
        self.assertEqual(c_post, 0.0)

        policy.enable_delta_z_proj = False
        traj_off, _, _, _, _ = policy.step_numpy(fa[-1:], fe[-1:], pr[-1:], lg[None, :], apply_hysteresis=False)
        self.assertGreater(float(np.max(np.abs(traj_on - traj_off))), 1e-4)
        _, ep_post = policy.episode_snap_back()
        self.assertEqual(ep_post, 0.0)

    def test_reversible_refractory_decay_and_regrasp_recovery(self) -> None:
        rng = np.random.default_rng(888)
        policy = AnalyticOrganPolicy(pool_mode="multiscale_grid", m_dim=512, rank=32, seed=42)
        lang_v = encode_text_hash_np("grasp the bowl and place it on the plate")

        fa_a = np.abs(rng.normal(0.4, 0.05, size=(24, 256, 8, 8))).astype(np.float32)
        fa_a[:, :48, 0:3, 0:3] += 4.5
        fe_a = np.abs(rng.normal(0.4, 0.05, size=(24, 256, 8, 8))).astype(np.float32)
        pr_a = np.zeros((24, 12), dtype=np.float32)
        pr_a[:, :3] = [0.0, -0.10, 0.90]
        ct_a = np.zeros((24, 8, 7), dtype=np.float32)
        ct_a[:, :, 6] = -1.0  # Open gripper during approach

        fa_b = np.abs(rng.normal(0.4, 0.05, size=(24, 256, 8, 8))).astype(np.float32)
        fa_b[:, 48:96, 4:7, 4:7] += 4.5
        fe_b = np.abs(rng.normal(0.4, 0.05, size=(24, 256, 8, 8))).astype(np.float32)
        pr_b = np.zeros((24, 12), dtype=np.float32)
        pr_b[:, :3] = [0.15, 0.10, 1.15]
        ct_b = np.zeros((24, 8, 7), dtype=np.float32)
        ct_b[:, :, 6] = 1.0  # Closed gripper expected in carry subcell

        cid_a, _ = policy.register_task(
            fa_a, fe_a, pr_a, lang_v, ct_a, [(fa_a, fe_a, pr_a, ct_a)],
            parent_task_id=0, subcell_idx=0, predecessor_cell=None,
            entry_fa=fa_a[:8], entry_fe=fe_a[:8], entry_prop=pr_a[:8], entry_gripper_closed=False,
        )
        cid_b, _ = policy.register_task(
            fa_b, fe_b, pr_b, lang_v, ct_b, [(fa_b, fe_b, pr_b, ct_b)],
            parent_task_id=0, subcell_idx=1, predecessor_cell=cid_a,
            entry_fa=fa_b[:8], entry_fe=fe_b[:8], entry_prop=pr_b[:8], entry_gripper_closed=True,
        )

        # Dwell in cid_a with stall (6 calls -> dwell==5 at handoff check) -> premature deep_stall_escape forces cid_a -> cid_b while gripper still open
        policy.reset_episode()
        for _ in range(6):
            _, sel, _, _, _ = policy.step_numpy(fa_a[:1], fe_a[:1], pr_a[:1], lang_v[None, :])
        self.assertEqual(sel, cid_b)
        self.assertIn(cid_a, policy.ep_refractory_cells)

        # Immediate next step must still prevent bounce-back oscillation to cid_a
        _, sel_imm, _, _, _ = policy.step_numpy(fa_a[:1], fe_a[:1], pr_a[:1], lang_v[None, :])
        self.assertEqual(sel_imm, cid_b)

        # Simulate mis-grasp: gripper remains open (force open state) & stalled while observation matches cid_a
        recovered = False
        for _ in range(8):
            policy.ep_gripper_state = -1.0  # still open despite cid_b expecting closed grasp
            _, sel_rec, _, _, _ = policy.step_numpy(fa_a[:1], fe_a[:1], pr_a[:1], lang_v[None, :])
            if sel_rec == cid_a:
                recovered = True
                break
        self.assertTrue(recovered)
        self.assertTrue(any(tr.get("reason") == "refractory_recovery" for tr in policy.ep_transitions))

        # After re-grasping (3+ chunks dwell, gripper closes, moves to cid_b entry), forward handoff works again
        for step_i in range(4):
            policy.ep_gripper_state = 1.0
            _, sel_fwd, _, _, _ = policy.step_numpy(
                fa_b[:1] if step_i == 3 else fa_a[:1],
                fe_b[:1] if step_i == 3 else fe_a[:1],
                pr_b[:1] if step_i == 3 else pr_a[:1],
                lang_v[None, :],
            )
        self.assertEqual(sel_fwd, cid_b)


if __name__ == "__main__":
    unittest.main()
