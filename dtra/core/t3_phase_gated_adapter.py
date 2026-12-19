"""Phase-Gated T(3) adapter — object-frame translation equivariance for approach/grasp DTRA cells.

Standalone biological visual cortex / phase-gated adapter module.
(2.5, 7.3, 7.6). Pure NumPy (Pi 5 runtime safe). Kinematics are injected (duck-typed `dls_reach`,
`claw_pos`), so this core module does not import the Recycling repository.

Pipeline per control tick
  1. `T3Estimator.estimate(obs)`  — cup reference point from calibrated static cameras:
       * 2-view linear DLT triangulation (height-free X, Y, Z) when every configured view is valid;
       * otherwise single-view ray / plane intersection on the primary camera at the registered
         reference height (t_z = 0). Mode is reported so the gate can log / restrict it.
     t_hat = X_now - X_ref, where X_ref was registered with the same estimator at the nominal pickup.
  2. `StopLatch` (7.3): t_hat is only accepted after 3 consecutive ticks with < 2 mm change, and is
     frozen at grasp (gripper closing) so lift / handoff never chase the moving object.
  3. `PhaseGatedT3Adapter.gate()` : g = 1 for cells tagged `object_t3` (pick approach/grasp), 0 for
     `world` cells (LidCatch strip, pour, toss); g = 0 on low confidence / clamp violations.
  4. `transport_traj()` : exact T(3) group action in joint space,
       q'_k = DLS-IK(FK(q_k) + g * t_hat) on (pan, lift, elbow, wrist_flex); wrist_roll / gripper untouched.
     Rows whose IK residual exceeds `max_ik_residual_m` fall back to the untransported command.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

OBJECT_T3 = "object_t3"
WORLD = "world"
# Cinema 4-skill pool (cell_id -> frame). Cell 0 = pick_cup_from_conveyor.
CINEMA_CELL_FRAMES: Dict[int, str] = {0: OBJECT_T3, 1: WORLD, 2: WORLD, 3: WORLD}


# ---------------------------------------------------------------------------
# Minimal projective geometry (kept local so the core module stays repo-independent)
# ---------------------------------------------------------------------------


def triangulate_points(ps: Sequence[np.ndarray], xs: Sequence[Sequence[float]]) -> np.ndarray:
    rows = []
    for p, (u, v) in zip(ps, xs):
        p = np.asarray(p, dtype=np.float64)
        rows.append(u * p[2] - p[0])
        rows.append(v * p[2] - p[1])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1]
    return h[:3] / h[3]


def ray_plane_point(p: np.ndarray, x: Sequence[float], z_plane: float) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    m, p4 = p[:, :3], p[:, 3]
    c = -np.linalg.solve(m, p4)
    d = np.linalg.solve(m, np.array([x[0], x[1], 1.0]))
    return c + ((float(z_plane) - c[2]) / d[2]) * d


# ---------------------------------------------------------------------------
# Translation estimator
# ---------------------------------------------------------------------------


@dataclass
class T3Estimate:
    t: np.ndarray
    mode: str  # "triangulate" | "ray_plane" | "none"
    x_now: Optional[np.ndarray]
    n_views: int


class T3Estimator:
    """Cup translation from calibrated static views (2-view triangulation first, ray-plane fallback)."""

    def __init__(
        self,
        projections: Mapping[str, np.ndarray],
        primary: str = "cam1_top",
        secondary: Sequence[str] = ("cam3_workzone",),
        prefer_triangulation: bool = True,
    ) -> None:
        self.P = {k: np.asarray(v, dtype=np.float64) for k, v in projections.items()}
        self.primary = primary
        self.secondary = [c for c in secondary if c in self.P]
        self.prefer_triangulation = bool(prefer_triangulation)
        self.x_ref: Optional[np.ndarray] = None
        self.z_ref: Optional[float] = None
        self.ref_mode: Optional[str] = None

    def _point(self, obs: Mapping[str, Optional[Sequence[float]]], z_plane: Optional[float]) -> Tuple[Optional[np.ndarray], str, int]:
        views = [c for c in [self.primary] + self.secondary if obs.get(c) is not None]
        if self.prefer_triangulation and len(views) >= 2 and self.primary in views:
            return triangulate_points([self.P[c] for c in views], [obs[c] for c in views]), "triangulate", len(views)
        if obs.get(self.primary) is not None and z_plane is not None:
            return ray_plane_point(self.P[self.primary], obs[self.primary], z_plane), "ray_plane", 1
        return None, "none", len(views)

    def register_reference(self, obs: Mapping[str, Optional[Sequence[float]]], z_nominal: float) -> np.ndarray:
        """Register X_ref at the nominal pickup. Height comes from triangulation when available."""
        x, mode, _ = self._point(obs, z_nominal)
        if x is None:
            raise RuntimeError("reference registration needs a valid primary-camera observation")
        self.x_ref = x
        self.z_ref = float(x[2]) if mode == "triangulate" else float(z_nominal)
        self.ref_mode = mode
        return x

    def estimate(self, obs: Mapping[str, Optional[Sequence[float]]]) -> T3Estimate:
        if self.x_ref is None or self.z_ref is None:
            raise RuntimeError("register_reference() first")
        x, mode, nv = self._point(obs, self.z_ref)
        if x is None:
            return T3Estimate(np.zeros(3), "none", None, nv)
        t = x - self.x_ref
        if mode == "ray_plane":
            t[2] = 0.0
        return T3Estimate(t, mode, x, nv)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary": self.primary,
            "secondary": self.secondary,
            "x_ref": None if self.x_ref is None else self.x_ref.round(6).tolist(),
            "z_ref": self.z_ref,
            "ref_mode": self.ref_mode,
        }


# ---------------------------------------------------------------------------
# Stop latch (design doc 7.3)
# ---------------------------------------------------------------------------


@dataclass
class StopLatch:
    still_ticks: int = 3
    still_step_m: float = 0.002
    history: List[np.ndarray] = field(default_factory=list)
    latched: Optional[np.ndarray] = None
    frozen: bool = False

    def reset(self) -> None:
        self.history.clear()
        self.latched = None
        self.frozen = False

    def update(self, t: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self.frozen or t is None:
            return self.latched
        self.history.append(np.asarray(t, dtype=np.float64))
        self.history = self.history[-(self.still_ticks + 1) :]
        if len(self.history) == self.still_ticks + 1:
            steps = np.linalg.norm(np.diff(np.stack(self.history), axis=0), axis=1)
            if np.all(steps < self.still_step_m):
                self.latched = np.mean(np.stack(self.history[1:]), axis=0)
        return self.latched

    def freeze(self) -> None:
        self.frozen = True


# ---------------------------------------------------------------------------
# Phase-gated adapter
# ---------------------------------------------------------------------------


@dataclass
class T3AdapterConfig:
    t_max_m: float = 0.06
    max_ik_residual_m: float = 0.001
    ik_iters: int = 8
    ik_damping: float = 0.02
    n_ik_joints: int = 4
    keep_axis: Optional[int] = 1  # preserve the gripper cup axis (expert `prefer_upright_cup`)
    axis_weight: float = 0.35


class PhaseGatedT3Adapter:
    def __init__(
        self,
        kinematics: Any,
        estimator: T3Estimator,
        action_scale: Sequence[float],
        cell_frames: Optional[Mapping[int, str]] = None,
        cfg: Optional[T3AdapterConfig] = None,
    ) -> None:
        self.kin = kinematics
        self.est = estimator
        self.action_scale = np.asarray(action_scale, dtype=np.float64)
        self.cell_frames = dict(cell_frames or CINEMA_CELL_FRAMES)
        self.cfg = cfg or T3AdapterConfig()
        self.latch = StopLatch()
        self.last: Dict[str, Any] = {}

    def reset_episode(self) -> None:
        self.latch.reset()
        self.last = {}

    def frame_of(self, cell_id: Optional[int]) -> str:
        return self.cell_frames.get(int(cell_id), WORLD) if cell_id is not None else WORLD

    def observe(self, obs: Mapping[str, Optional[Sequence[float]]], gripper_closing: bool) -> Optional[np.ndarray]:
        """Feed one tick of per-camera cup pixels; returns the latched t (or None)."""
        est = self.est.estimate(obs)
        t = est.t if est.mode != "none" else None
        latched = self.latch.update(t)
        if gripper_closing and latched is not None:
            self.latch.freeze()
        self.last = {"mode": est.mode, "t_raw": None if t is None else t.round(5).tolist(), "latched": latched is not None}
        return latched

    def gate(self, cell_id: Optional[int]) -> Tuple[float, Optional[np.ndarray]]:
        t = self.latch.latched
        if self.frame_of(cell_id) != OBJECT_T3 or t is None:
            return 0.0, None
        if float(np.linalg.norm(t)) > self.cfg.t_max_m:
            return 0.0, None
        return 1.0, t

    def canonicalize_proprio(self, prop12: np.ndarray, cell_id: Optional[int]) -> np.ndarray:
        """claw_xyz (dims 0..2) -> object frame for object_t3 cells (registration / ORF input)."""
        g, t = self.gate(cell_id)
        out = np.array(prop12, dtype=np.float32, copy=True)
        if g > 0 and t is not None:
            out[..., :3] -= (g * t).astype(np.float32)
        return out

    def transport_q(self, q: np.ndarray, t: np.ndarray, g: float = 1.0) -> Tuple[np.ndarray, Dict[str, float]]:
        """Joint-space T(3) transport of absolute joint targets q (N,6) [rad]."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        if g <= 0.0:
            return q.copy(), {"g": 0.0, "max_res_m": 0.0, "fallback_rows": 0}
        tgt = self.kin.claw_pos(q) + g * np.asarray(t, dtype=np.float64)[None, :]
        kw: Dict[str, Any] = {}
        if self.cfg.keep_axis is not None:
            kw = {"keep_axis": self.cfg.keep_axis, "axis_weight": self.cfg.axis_weight}
        q_new, res = self.kin.dls_reach(
            q, tgt, iters=self.cfg.ik_iters, damping=self.cfg.ik_damping, n_joints=self.cfg.n_ik_joints, **kw
        )
        bad = res > self.cfg.max_ik_residual_m
        q_new[bad] = q[bad]
        return q_new, {"g": float(g), "max_res_m": float(res.max()), "fallback_rows": int(bad.sum())}

    def transport_traj(self, traj_norm: np.ndarray, cell_id: Optional[int]) -> Tuple[np.ndarray, Dict[str, float]]:
        """Policy output (H,6) normalised by action_scale -> transported (H,6) normalised."""
        g, t = self.gate(cell_id)
        if g <= 0.0 or t is None:
            return np.asarray(traj_norm, dtype=np.float32).copy(), {"g": 0.0, "max_res_m": 0.0, "fallback_rows": 0}
        q = np.asarray(traj_norm, dtype=np.float64) * self.action_scale[None, :]
        q_new, info = self.transport_q(q, t, g)
        return (q_new / self.action_scale[None, :]).astype(np.float32), info
