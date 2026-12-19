"""Phase-Gated T(3) adapter unit tests (pure NumPy, synthetic cameras + linear toy kinematics)."""

from __future__ import annotations

import unittest

import numpy as np

from dtra.core.t3_phase_gated_adapter import (
    OBJECT_T3,
    WORLD,
    PhaseGatedT3Adapter,
    StopLatch,
    T3Estimator,
    ray_plane_point,
    triangulate_points,
)


def look_at_P(c, target, f=120.0, hw=128):
    c = np.asarray(c, float)
    z = np.asarray(target, float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    k = np.array([[f, 0, hw / 2], [0, f, hw / 2], [0, 0, 1]])
    return k @ np.c_[r, -r @ c]


def proj(P, X):
    h = P @ np.r_[X, 1.0]
    return h[:2] / h[2]


class LinearKin:
    """Toy kinematics: claw = A @ q[:4] + b (invertible on 3 of the 4 joints)."""

    def __init__(self):
        self.A = np.array([[0.2, 0.0, 0.05, 0.0], [0.0, 0.25, 0.0, 0.03], [0.02, 0.0, 0.2, 0.0]])
        self.b = np.array([0.0, 0.3, 0.2])

    def claw_pos(self, q):
        q = np.atleast_2d(q)
        return q[:, :4] @ self.A.T + self.b

    def dls_reach(self, q, target, iters=4, damping=0.02, n_joints=4, keep_axis=None, axis_weight=0.35):
        q = np.atleast_2d(np.asarray(q, float)).copy()
        for _ in range(iters):
            err = target - self.claw_pos(q)
            j = self.A
            y = np.linalg.solve(j @ j.T + damping**2 * np.eye(3), err.T).T  # (N,3)
            dq = y @ j  # J^T (J J^T + l^2 I)^-1 err
            q[:, :4] += dq
        return q, np.linalg.norm(target - self.claw_pos(q), axis=1)


class TestT3Adapter(unittest.TestCase):
    def setUp(self):
        self.P_top = look_at_P([0.0, 0.07, 0.88], [0.045, 0.34, 0.24])
        self.P_side = look_at_P([0.05, 0.52, 0.34], [0.045, 0.34, 0.15])
        self.X_ref = np.array([0.045, 0.34, 0.243])

    def obs_at(self, X):
        return {"cam1_top": proj(self.P_top, X), "cam3_workzone": proj(self.P_side, X)}

    def test_triangulation_recovers_xyz_translation_including_height(self):
        est = T3Estimator({"cam1_top": self.P_top, "cam3_workzone": self.P_side})
        est.register_reference(self.obs_at(self.X_ref), z_nominal=0.0)  # z from triangulation
        t_true = np.array([0.03, -0.02, 0.015])  # taller cup -> +15 mm
        e = est.estimate(self.obs_at(self.X_ref + t_true))
        self.assertEqual(e.mode, "triangulate")
        np.testing.assert_allclose(e.t, t_true, atol=1e-9)

    def test_single_view_ray_plane_fallback(self):
        est = T3Estimator({"cam1_top": self.P_top, "cam3_workzone": self.P_side})
        est.register_reference(self.obs_at(self.X_ref), z_nominal=0.0)
        t_true = np.array([0.04, 0.01, 0.0])
        o = self.obs_at(self.X_ref + t_true)
        o["cam3_workzone"] = None  # truncated / invalid secondary view
        e = est.estimate(o)
        self.assertEqual(e.mode, "ray_plane")
        np.testing.assert_allclose(e.t, t_true, atol=1e-9)
        # consistency of the primitives
        X = ray_plane_point(self.P_top, proj(self.P_top, self.X_ref), self.X_ref[2])
        np.testing.assert_allclose(X, self.X_ref, atol=1e-9)
        Xt = triangulate_points([self.P_top, self.P_side], [proj(self.P_top, self.X_ref), proj(self.P_side, self.X_ref)])
        np.testing.assert_allclose(Xt, self.X_ref, atol=1e-9)

    def test_stop_latch_waits_for_stillness_and_freezes(self):
        latch = StopLatch()
        moving = [np.array([0.05 - 0.0063 * k, 0.0, 0.0]) for k in range(6)]
        for t in moving:
            self.assertIsNone(latch.update(t))  # 6.3 mm/tick never latches
        still = np.array([0.012, 0.0, 0.0])
        out = None
        for _ in range(4):
            out = latch.update(still + np.random.default_rng(0).normal(0, 1e-4, 3))
        self.assertIsNotNone(out)
        latch.freeze()
        self.assertTrue(np.allclose(latch.update(np.array([0.5, 0.5, 0.5])), out))

    def test_gate_and_joint_transport(self):
        kin = LinearKin()
        est = T3Estimator({"cam1_top": self.P_top})
        est.register_reference({"cam1_top": proj(self.P_top, self.X_ref)}, z_nominal=self.X_ref[2])
        ad = PhaseGatedT3Adapter(kin, est, action_scale=np.ones(6), cell_frames={0: OBJECT_T3, 1: WORLD})
        t_true = np.array([0.02, 0.01, 0.0])
        for _ in range(4):
            ad.observe({"cam1_top": proj(self.P_top, self.X_ref + t_true)}, gripper_closing=False)
        g0, t0 = ad.gate(0)
        g1, _ = ad.gate(1)
        self.assertEqual((g0, g1), (1.0, 0.0))
        traj = np.random.default_rng(1).normal(0, 0.3, (16, 6))
        out0, info = ad.transport_traj(traj, 0)
        np.testing.assert_allclose(kin.claw_pos(out0) - kin.claw_pos(traj), np.repeat(t_true[None], 16, 0), atol=1e-4)
        np.testing.assert_allclose(out0[:, 4:], traj[:, 4:], atol=1e-6)  # wrist_roll / gripper untouched
        self.assertLessEqual(info["max_res_m"], 1e-3)
        out1, info1 = ad.transport_traj(traj, 1)  # world-frame cell -> identity
        np.testing.assert_allclose(out1, traj, atol=1e-6)
        self.assertEqual(info1["g"], 0.0)
        # canonicalised proprio
        p = np.zeros(12, dtype=np.float32)
        np.testing.assert_allclose(ad.canonicalize_proprio(p, 0)[:3], -t_true, atol=1e-6)

    def test_clamp_disables_gate(self):
        est = T3Estimator({"cam1_top": self.P_top})
        est.register_reference({"cam1_top": proj(self.P_top, self.X_ref)}, z_nominal=self.X_ref[2])
        ad = PhaseGatedT3Adapter(LinearKin(), est, action_scale=np.ones(6))
        for _ in range(4):
            ad.observe({"cam1_top": proj(self.P_top, self.X_ref + np.array([0.09, 0.0, 0.0]))}, gripper_closing=False)
        self.assertEqual(ad.gate(0)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
