"""SO-ARM101 + SO101_CupClaw_v6 pure-NumPy forward kinematics / Jacobian / DLS reach (batch).

담당: D (승준, @5Color) — Track B-2 Phase-Gated T(3) 어댑터용 (설계 문서
`docs/experiments/2026-11-30-babyvisualcortex-t3-adapter-design.md` 2.5.3절).

- MuJoCo / torch 의존성 없음 (Raspberry Pi 5 런타임에서 그대로 사용).
- 체인 상수는 `vision/sim/cinema_recycling_env.py::build_cinema_mujoco_xml`의 SO-101 바디 체인
  (`base -> shoulder -> upper_arm -> lower_arm -> wrist -> gripper -> cupclaw_center_site`)을 그대로 옮긴 값.
  MuJoCo `site_xpos` / `mj_jacSite` 패리티는 `vision/tests/test_so101_kinematics_np.py`에서 검증한다.
- 관절 순서: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper] (gripper는 FK 무관).
- ⚠️ 실기 SO-101의 관절 영점·부호 캘리브레이션 오프셋은 `arm/` 담당과 합의 후 `joint_offsets`/`joint_signs`로 주입
  (팀 합의 필요 항목, 시뮬 기본값은 0 / +1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

# (body_pos, body_quat[w,x,y,z]) of each moving body relative to its parent (MJCF values).
_CHAIN = (
    ("shoulder", (0.0388353, 0.0, 0.0624), (0.0, 0.0, -1.0, 0.0)),
    ("upper_arm", (-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
    ("lower_arm", (-0.11257, -0.028, 0.0), (0.707107, 0.0, 0.0, 0.707107)),
    ("wrist", (-0.1349, 0.0052, 0.0), (0.707107, 0.0, 0.0, -0.707107)),
    ("gripper", (0.0, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.706897, 0.706897)),
)
CLAW_SITE_POS = (0.036, 0.0, -0.100)  # cupclaw_center_site in gripper frame
# moving_jaw_so101_v1 body (pos, quat) in gripper frame; hinge about its local z (= gripper joint q[5])
_MOVING_JAW_POSE = ((0.0202, 0.0188, -0.0234), (0.707107, 0.707107, 0.0, 0.0))
# mean of the 5 moving claw pad capsule centres in the moving-jaw frame (cinema_recycling_env.py)
MOVING_JAW_PAD_CENTROID = (-0.0309, -0.08586, 0.0188)
JOINT_RANGES = np.array(
    [
        [-1.91986, 1.91986],
        [-1.74533, 1.74533],
        [-1.69, 1.69],
        [-1.65806, 1.65806],
        [-2.74385, 2.84121],
        [-0.17453, 1.74533],
    ],
    dtype=np.float64,
)


def quat_to_mat(q: Sequence[float]) -> np.ndarray:  # noqa: D103
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


_MOVING_JAW = (np.asarray(_MOVING_JAW_POSE[0], dtype=np.float64), quat_to_mat(_MOVING_JAW_POSE[1]))


@dataclass
class SO101Kinematics:
    """Batch FK/Jacobian for the 5 revolute arm joints (gripper excluded)."""

    base_pos: Tuple[float, float, float] = (0.0, 0.0, 0.085)
    base_yaw_deg: float = 150.0
    joint_offsets: np.ndarray = field(default_factory=lambda: np.zeros(5))
    joint_signs: np.ndarray = field(default_factory=lambda: np.ones(5))

    def __post_init__(self) -> None:
        h = math.radians(float(self.base_yaw_deg)) * 0.5
        self._r_base = quat_to_mat((math.cos(h), 0.0, 0.0, math.sin(h)))
        self._p_base = np.asarray(self.base_pos, dtype=np.float64)
        self._links = [(np.asarray(p, dtype=np.float64), quat_to_mat(q)) for _, p, q in _CHAIN]
        self._site = np.asarray(CLAW_SITE_POS, dtype=np.float64)
        self.joint_offsets = np.asarray(self.joint_offsets, dtype=np.float64).reshape(5)
        self.joint_signs = np.asarray(self.joint_signs, dtype=np.float64).reshape(5)

    @classmethod
    def from_sim_config(cls, cfg: dict) -> "SO101Kinematics":
        lay = cfg["layout"]
        return cls(base_pos=tuple(lay["robot_base_pos"]), base_yaw_deg=float(lay.get("robot_base_yaw_deg", 150.0)))

    def forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """q (N, >=5) -> (claw_pos (N,3), gripper_R (N,3,3), joint_origins (N,5,3), joint_axes (N,5,3))."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        n = q.shape[0]
        th = q[:, :5] * self.joint_signs[None, :] + self.joint_offsets[None, :]
        r = np.broadcast_to(self._r_base, (n, 3, 3)).copy()
        p = np.broadcast_to(self._p_base, (n, 3)).copy()
        origins = np.empty((n, 5, 3))
        axes = np.empty((n, 5, 3))
        for i, (lp, lr) in enumerate(self._links):
            p = p + r @ lp
            r = r @ lr
            origins[:, i] = p
            axes[:, i] = r[:, :, 2] * self.joint_signs[i]
            c, s = np.cos(th[:, i]), np.sin(th[:, i])
            rz = np.zeros((n, 3, 3))
            rz[:, 0, 0] = c
            rz[:, 0, 1] = -s
            rz[:, 1, 0] = s
            rz[:, 1, 1] = c
            rz[:, 2, 2] = 1.0
            r = r @ rz
        claw = p + r @ self._site
        return claw, r, origins, axes

    def claw_pos(self, q: np.ndarray) -> np.ndarray:
        return self.forward(q)[0]

    def gripper_point(self, q: np.ndarray, p_local: Sequence[float]) -> np.ndarray:
        """World position of a point fixed in the gripper (wrist_roll) body frame -> (N,3)."""
        claw, r, _, _ = self.forward(q)
        p_grip = claw - r @ self._site  # gripper body origin
        return p_grip + r @ np.asarray(p_local, dtype=np.float64)

    def moving_jaw_frame(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """World pose of the moving-jaw body frame after its hinge rotation -> (p (N,3), R (N,3,3))."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        claw, r, _, _ = self.forward(q)
        p_grip = claw - r @ self._site
        jp, jr = _MOVING_JAW
        g = q[:, 5]
        c, s = np.cos(g), np.sin(g)
        rz = np.zeros((len(g), 3, 3))
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -s, s, c, 1.0
        r_jaw = r @ jr[None] @ rz
        return p_grip + np.einsum("nij,j->ni", r, jp), r_jaw

    def moving_jaw_point(self, q: np.ndarray, p_jaw_local: Sequence[float] = MOVING_JAW_PAD_CENTROID) -> np.ndarray:
        """World position of a point on the moving jaw (depends on q[:, 5] gripper angle) -> (N,3)."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        claw, r, _, _ = self.forward(q)
        p_grip = claw - r @ self._site
        jp, jr = _MOVING_JAW
        g = q[:, 5]
        c, s = np.cos(g), np.sin(g)
        local = np.asarray(p_jaw_local, dtype=np.float64)
        rot_local = np.stack([c * local[0] - s * local[1], s * local[0] + c * local[1], np.full_like(g, local[2])], -1)
        p_jaw_in_grip = jp[None] + rot_local @ jr.T
        return p_grip + np.einsum("nij,nj->ni", r, p_jaw_in_grip)

    def jacobian_pos(self, q: np.ndarray, n_joints: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """Positional Jacobian d claw / d q[:n_joints] -> (claw (N,3), J (N,3,n_joints))."""
        claw, _, o, z = self.forward(q)
        j = np.cross(z[:, :n_joints], claw[:, None, :] - o[:, :n_joints])  # (N,n,3)
        return claw, np.transpose(j, (0, 2, 1))

    def dls_reach(
        self,
        q: np.ndarray,
        target_pos: np.ndarray,
        iters: int = 3,
        damping: float = 0.02,
        n_joints: int = 4,
        keep_axis: Optional[int] = None,
        axis_weight: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch damped-least-squares reach on q[:, :n_joints] (others untouched).

        `keep_axis` (e.g. 1 = gripper y / cup axis) adds the orientation task used by the expert IK
        (`solve_ik_claw(prefer_upright_cup=True)`): the input pose's axis direction is preserved, which
        fixes the redundant DoF of the 4-joint position task (otherwise the gripper tilts).
        Returns (q_new (N,6), residual_m (N,)). Joint limits are enforced each iteration.
        """
        q_new = np.atleast_2d(np.asarray(q, dtype=np.float64)).copy()
        tgt = np.atleast_2d(np.asarray(target_pos, dtype=np.float64))
        lam2 = float(damping) ** 2
        axis_goal = None
        if keep_axis is not None:
            # keep the gripper body axis (column `keep_axis`, 1 = cup axis) of the *input* pose
            axis_goal = self.forward(q_new)[1][:, :, int(keep_axis)].copy()
        for _ in range(int(iters)):
            claw, r, o, z = self.forward(q_new)
            jp = np.transpose(np.cross(z[:, :n_joints], claw[:, None, :] - o[:, :n_joints]), (0, 2, 1))
            err = tgt - claw
            jac = jp
            e = err
            if axis_goal is not None:
                cur = r[:, :, int(keep_axis)]
                e_rot = np.cross(cur, axis_goal) * float(axis_weight)
                jr = np.transpose(z[:, :n_joints], (0, 2, 1)) * float(axis_weight)  # revolute: d(omega)/dq = axis
                jac = np.concatenate([jp, jr], axis=1)
                e = np.concatenate([err, e_rot], axis=1)
            m = jac.shape[1]
            jjt = jac @ np.transpose(jac, (0, 2, 1)) + lam2 * np.eye(m)[None]
            dq = np.einsum("nij,nj->ni", np.transpose(jac, (0, 2, 1)), np.linalg.solve(jjt, e[..., None])[..., 0])
            q_new[:, :n_joints] = np.clip(
                q_new[:, :n_joints] + dq, JOINT_RANGES[:n_joints, 0], JOINT_RANGES[:n_joints, 1]
            )
        res = np.linalg.norm(tgt - self.claw_pos(q_new), axis=-1)
        return q_new, res

    def axis_angle_change_deg(self, q_a: np.ndarray, q_b: np.ndarray, axis: int = 1) -> np.ndarray:
        """Angle (deg) between gripper body axis `axis` at q_a and q_b (batch)."""
        a = self.forward(q_a)[1][:, :, axis]
        b = self.forward(q_b)[1][:, :, axis]
        return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))
