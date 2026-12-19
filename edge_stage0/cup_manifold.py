"""DTRA 본질 단순화 배경 무관 공명 엔진 (`vision/cup_manifold.py`).

Zero-Torch 순수 NumPy 구현 (수동 휴리스틱 게이트 0개, 역전파 0회):
  1. 단일 컵 매니폴드 Where + OOD (PCA 부분공간 잔차):
     - Stage-0 망막 특징(20ch, 64x64)을 좌우 불변 세로 6단 + 전역 140차원(`VB6+Global`)으로 압축하고,
       2D 적분 이미지(Integral Image)로 전 화면을 O(1) 스캔하여 SVD 부분공간 직교 잔차
       `resid = ||(z - mu) - ((z - mu) @ Uk) @ Uk.T||`가 가장 작은 컵 위치를 찾는다.
  2. 닫힌해 클래스 균형 Ridge 회귀 (Fine-Grained 상태 분류):
     - 매니폴드를 통과한 컵 후보에 대해 상단 정렬 `VB6+Global` 특징으로 뚜껑 O/X 등 세부 상태를
       닫힌해 선형 헤드로 판별한다 (`N < D`일 때 Dual/Woodbury 해법으로 고속·동치 풀이).
  3. 선택적 비컵(오답) 1클릭 차단:
     - 사용자가 `[✕ 컵 아님]`을 등록하면 같은 140D 공간에 오답 예시를 저장해 1-NN 경쟁으로 즉시 차단한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MANIFOLD_N_BANDS = 6
MANIFOLD_FEAT_DIM = 20 * (MANIFOLD_N_BANDS + 1)  # 140D (VB6 + Global)
RIM_N_BANDS = 4
RIM_FEAT_DIM = 20 * (2 * RIM_N_BANDS + 1)  # 180D (컵 상단 림·뚜껑·빨대 전용 4단 mean+max+global)
_ENROLL_SHIFTS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-3, 0),
    (3, 0),
)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)).astype(np.float32)


_l2 = l2_normalize


def hflip_stage0(e: np.ndarray) -> np.ndarray:
    """(20, H, W) Stage-0 맵을 좌우 반전하고 ±45° Gabor 채널(5↔7, 9↔11)을 대칭 교환한다."""
    ef = e[:, :, ::-1].copy()
    ef[[5, 7, 9, 11]] = ef[[7, 5, 11, 9]]
    return ef


_hflip_stage0 = hflip_stage0


def shift_stage0(e: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """(20, H, W) Stage-0 맵을 경계 복제(edge-pad)로 평행 이동한다."""
    if dy == 0 and dx == 0:
        return e
    _, h, w = e.shape
    py, px = abs(dy), abs(dx)
    pad = np.pad(e, ((0, 0), (py, py), (px, px)), mode="edge")
    return pad[:, py - dy : py - dy + h, px - dx : px - dx + w]


_shift_stage0 = shift_stage0


def pool_vbands(e: np.ndarray, n_bands: int = MANIFOLD_N_BANDS) -> np.ndarray:
    """(20, H, W) Stage-0 맵에서 좌우 불변 세로 N단 + 전역 = 20*(N+1) 차원 L2 정규화 벡터를 추출한다."""
    h = int(e.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    parts = [e[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(n_bands)]
    parts.append(e.mean(axis=(1, 2)))
    return l2_normalize(np.concatenate(parts, axis=0).astype(np.float32))


def pool_vbands_mean_max(e: np.ndarray, n_bands: int = MANIFOLD_N_BANDS) -> np.ndarray:
    """정렬된 (20, H, W) 컵 창에서 `VB6 mean + VB6 max + Global` = 20*(2*N+1) 차원 벡터를 추출한다.

    - `VB6 mean`: 전체 세로 구조 (좌우 이동 불변)
    - `VB6 max`: 가로축 최대 응답 후 세로 평균 — 얇은 투명 뚜껑 테두리·빨대 에지 희석 방지 (좌우 이동 불변)
    - `Global`: 전체 20채널 에너지 프로파일
    """
    h = int(e.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    means = []
    maxs = []
    for r in range(n_bands):
        band = e[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :]
        means.append(band.mean(axis=(1, 2)))
        maxs.append(band.max(axis=2).mean(axis=1))
    glob = e.mean(axis=(1, 2))
    return l2_normalize(np.concatenate(means + maxs + [glob], axis=0).astype(np.float32))


def pool_top_bands(e: np.ndarray, n_bands: int = MANIFOLD_N_BANDS, top_k: int = 3) -> np.ndarray:
    """상단 정렬 (20, 64, W) 맵에서 상단 top_k단(뚜껑·림·빨대 구역, 기본 60D)만 추출한다."""
    h = int(e.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    k = min(top_k, n_bands)
    parts = [e[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(k)]
    return l2_normalize(np.concatenate(parts, axis=0).astype(np.float32))


def crop_rim_band(e: np.ndarray, u0: int, v0: int, bw: int, bh: int) -> np.ndarray:
    """검출된 컵 창 (u0, v0, bw, bh) 기준 상단 림·뚜껑·빨대 구역만 잘라 컵 몸통 로고 간섭을 차단한다.

    빨대가 길어 `v0 < 8`에 닿을 때도 상단을 edge-padding으로 보충해 4단 수직 밴드 정렬을 일정하게 유지한다.
    """
    h_tot = int(e.shape[1])
    raw_ty0 = int(v0) - 8
    pad_top = max(0, -raw_ty0)
    ty0 = max(0, raw_ty0)
    target_h = 8 + min(18, max(12, int(bh) // 2))
    ty1 = min(h_tot, max(ty0 + 8, int(v0) + (target_h - 8)))
    ux0 = max(0, min(int(e.shape[2]) - 1, int(u0)))
    ux1 = min(int(e.shape[2]), max(ux0 + 1, ux0 + int(bw)))
    patch = e[:, ty0:ty1, ux0:ux1]
    if pad_top > 0 and patch.shape[1] > 0:
        patch = np.pad(patch, ((0, 0), (pad_top, 0), (0, 0)), mode="edge")
    return patch


def _target_group_key(label: str, meta: Dict[str, Any]) -> str:
    """타깃별 독립 PCA 매니폴드 격리 키를 반환한다.

    - 콘솔 슬롯(`t_<id>_lid` / `t_<id>_nolid` / `t_<id>_cup`)은 타깃 ID(`t_<id>`)별로 격리
    - 일반 슬롯(`paper_cup_with_lid` / `paper_cup_no_lid` 등)은 뚜껑 O/X 쌍만 같은 그룹으로 묶고
      서로 다른 타깃(예: CGV 컵 vs 토레타 PET)은 독립 매니폴드로 분리한다.
    """
    s = str(label or "")
    if s.startswith("t_"):
        parts = s.split("_")
        if len(parts) >= 3 and parts[-1] in ("lid", "nolid", "cup"):
            return "_".join(parts[:-1])
    for suffix in ("_with_lid", "_no_lid"):
        if s.endswith(suffix) and len(s) > len(suffix):
            return s[: -len(suffix)]
    if meta.get("has_lid") is not None:
        return str(meta.get("cup_type", s))
    return s


def _lid_pair_group_key(label: str, meta: Dict[str, Any]) -> str:
    """뚜껑 O/X 쌍 전용 림 헤드의 격리 키를 반환한다."""
    return _target_group_key(label, meta)


def _solve_balanced_krr(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    reg: float = 0.01,
    gamma_scale: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """클래스 균형 비선형 RBF+Cos² 커널 Ridge 닫힌해 (Zero-Torch 순수 NumPy)."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.int32)
    n = Xf.shape[0]
    counts = np.bincount(yf, minlength=k).astype(np.float64)
    w = np.zeros(n, dtype=np.float64)
    for c in range(k):
        if counts[c] > 0:
            w[yf == c] = 1.0 / (float(k) * counts[c])
    w /= max(float(w.sum()), 1e-12)

    dots = np.clip(Xf @ Xf.T, -1.0, 1.0)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * dots)
    pos_d = dist2[dist2 > 1e-6]
    med = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
    gamma = float(gamma_scale) / max(med, 1e-3)
    K = 0.7 * np.exp(-gamma * dist2) + 0.3 * (np.maximum(0.0, dots) ** 2)

    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), yf] = 1.0
    M = np.zeros((n + 1, n + 1), dtype=np.float64)
    M[:n, :n] = K + np.diag(max(float(reg), 1e-6) / np.maximum(w, 1e-12))
    M[:n, n] = 1.0
    M[n, :n] = 1.0
    rhs = np.zeros((n + 1, k), dtype=np.float64)
    rhs[:n] = Y
    try:
        sol = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return (
        Xf.astype(np.float32),
        sol[:n].astype(np.float32),
        sol[n].astype(np.float32),
        float(gamma),
    )


def _predict_balanced_krr(
    q: np.ndarray,
    X_sup: np.ndarray,
    alpha: np.ndarray,
    b: np.ndarray,
    gamma: float,
) -> np.ndarray:
    dots = np.clip(X_sup @ np.asarray(q, dtype=np.float32), -1.0, 1.0)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * dots)
    k_vec = 0.7 * np.exp(-np.float32(gamma) * dist2) + 0.3 * (np.maximum(0.0, dots) ** 2)
    return (k_vec @ alpha + b).astype(np.float32)


def scan_vbands_integral(
    e_side: np.ndarray,
    w: int,
    h: int,
    *,
    n_bands: int = MANIFOLD_N_BANDS,
    scan_stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(1) 2D 적분 이미지로 모든 (u0, v0) 창의 `VB6+Global` (140D) 특징을 한 번에 계산한다."""
    ii = np.zeros((20, 65, 65), dtype=np.float32)
    ii[:, 1:, 1:] = np.cumsum(np.cumsum(e_side.astype(np.float32, copy=False), axis=1), axis=2)
    ys = np.arange(0, 64 - h + 1, scan_stride, dtype=np.int32)
    xs = np.arange(0, 64 - w + 1, scan_stride, dtype=np.int32)
    if len(ys) == 0:
        ys = np.array([0], dtype=np.int32)
    if len(xs) == 0:
        xs = np.array([0], dtype=np.int32)
    ny, nx = len(ys), len(xs)
    bands = np.empty((n_bands, 20, ny, nx), dtype=np.float32)
    for r in range(n_bands):
        dy0 = (r * h) // n_bands
        dy1 = max(dy0 + 1, ((r + 1) * h) // n_bands)
        y0, y1 = ys + dy0, ys + dy1
        bands[r] = (
            ii[:, y1[:, None], (xs + w)[None, :]]
            - ii[:, y0[:, None], (xs + w)[None, :]]
            - ii[:, y1[:, None], xs[None, :]]
            + ii[:, y0[:, None], xs[None, :]]
        ) / float((dy1 - dy0) * w)
    b_arr = bands.reshape(n_bands, 20, ny * nx).transpose(2, 0, 1)
    feats = l2_normalize(
        np.concatenate([b_arr, b_arr.mean(axis=1, keepdims=True)], axis=1).reshape(ny * nx, -1),
        axis=1,
    )
    return feats, xs, ys


def solve_balanced_ridge(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    reg: float = 0.20,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """클래스 균형 닫힌해 Ridge 회귀 (가중 평균 중심화로 절편 분리 + N<D 시 Dual/Woodbury 고속 동치 풀이).

    반환: (mean_vec[D], W[D, K], b[K])
    """
    n, d = X.shape
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    for c in range(k):
        m = y == c
        if m.any():
            denom = float(sw[m].sum())
            if denom > 1e-12:
                w[m] = sw[m] / (float(k) * denom)

    w_sum = float(w.sum())
    if w_sum > 1e-12:
        w = w / w_sum
        mu = (w @ X.astype(np.float64)).astype(np.float32)
    else:
        w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
        mu = X.mean(axis=0).astype(np.float32)

    Xc = (X - mu).astype(np.float64)
    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    # 가중 중심화(w @ Xc == 0)이므로 절편 b는 정확히 가중 클래스 평균 w @ Y로 분리된다.
    b = (w @ Y).astype(np.float64)
    Yc = Y - b[None, :]

    sw_sqrt = np.sqrt(np.maximum(w, 0.0))[:, None]
    A_mat = Xc * sw_sqrt   # (N, D)
    B_mat = Yc * sw_sqrt   # (N, K)
    tr_cov = float(np.sum(A_mat * A_mat))
    eff_lam = max(1e-5, float(reg) * max(tr_cov, 1e-4) / float(max(1, k)))

    if n < d:
        # Dual / Woodbury 항등식: (A^T A + λI)^-1 A^T B == A^T (A A^T + λI)^-1 B (N×N 소형 행렬 고속 풀이)
        G = A_mat @ A_mat.T
        G[np.arange(n), np.arange(n)] += eff_lam
        try:
            alpha = np.linalg.solve(G, B_mat)
        except np.linalg.LinAlgError:
            alpha = np.linalg.pinv(G) @ B_mat
        W = (A_mat.T @ alpha).astype(np.float32)
    else:
        M = A_mat.T @ A_mat
        M[np.arange(d), np.arange(d)] += eff_lam
        rhs = A_mat.T @ B_mat
        try:
            W = np.linalg.solve(M, rhs).astype(np.float32)
        except np.linalg.LinAlgError:
            W = (np.linalg.pinv(M) @ rhs).astype(np.float32)
    return mu, W, b.astype(np.float32)


def estimate_auto_box64(e_maps: Sequence[np.ndarray]) -> Tuple[int, int, int, int]:
    """좌·우 배경 경계 대비 중앙값 맵의 2차 모멘트로 64x64 기준 대표 물체 창 (u0, v0, w, h)을 추정한다."""
    sals = []
    for e in e_maps:
        l_med = np.median(e[:, :, :4], axis=2, keepdims=True)
        r_med = np.median(e[:, :, -4:], axis=2, keepdims=True)
        sals.append(np.minimum(np.linalg.norm(e - l_med, axis=0), np.linalg.norm(e - r_med, axis=0)))
    med_sal = np.median(np.stack(sals, axis=0), axis=0)
    w_map = np.maximum(med_sal - float(np.percentile(med_sal, 40)), 0.0)
    tot = float(w_map.sum()) + 1e-8
    xs = np.arange(64, dtype=np.float32)[None, :]
    ys = np.arange(64, dtype=np.float32)[:, None]
    cx = float((w_map * xs).sum() / tot)
    cy = float((w_map * ys).sum() / tot)
    sx = float(np.sqrt(((w_map * (xs - cx) ** 2).sum()) / tot))
    sy = float(np.sqrt(((w_map * (ys - cy) ** 2).sum()) / tot))
    w = int(np.clip(round(2.8 * sx), 20, 52))
    h = int(np.clip(round(3.4 * sy), 24, 62))
    u0 = max(0, min(64 - w, int(round(cx - w / 2.0))))
    v0 = max(0, min(64 - h, int(round(cy - h / 2.0))))
    return u0, v0, w, h


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = max(1, a[2] - a[0]) * max(1, a[3] - a[1])
    ab = max(1, b[2] - b[0]) * max(1, b[3] - b[1])
    return float(inter) / float(aa + ab - inter)


@dataclass
class ManifoldHit:
    label: str
    is_cup: bool
    resid: float
    confidence: float
    margin: float
    bbox128: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    neg_rejected: bool = False


class ManifoldRidgeEngine:
    """140D `VB6+Global` 단일 매니폴드 PCA 잔차 + 닫힌해 균형 Ridge 엔진."""

    def __init__(
        self,
        n_bands: int = MANIFOLD_N_BANDS,
        k_sub: int = 4,
        ood_resid_thresh: float = 0.250,
        reg_lambda: float = 0.20,
        scan_stride: int = 2,
        max_neg_feats: int = 256,
    ) -> None:
        self.n_bands = int(n_bands)
        self.k_sub = int(k_sub)
        self.ood_resid_thresh = float(ood_resid_thresh)
        self.reg_lambda = float(reg_lambda)
        self.scan_stride = int(scan_stride)
        self.max_neg_feats = int(max_neg_feats)

        # 세션 내 원본 Stage-0 맵 캐시 (다중 슬롯 등록 시 모든 슬롯을 동일 win_wh로 재정렬하기 위함, 미저장)
        self._session_raw_maps: Dict[str, List[np.ndarray]] = {}
        self._session_raw_boxes: Dict[str, List[Tuple[int, int, int, int]]] = {}

        # 슬롯별 원시 Stage-0 특징 누적 저장소 (재등록/교체·부분공간 재계산용)
        self.pos_man: Dict[str, np.ndarray] = {}      # label -> (N_aug, 140)
        self.pos_head: Dict[str, np.ndarray] = {}     # label -> (N_aug, 140)
        self.pos_top: Dict[str, np.ndarray] = {}      # label -> (N_aug, 60)
        self.pos_meta: Dict[str, dict] = {}           # label -> {"cup_type", "has_lid", ...}
        self.pos_boxes: Dict[str, List[Tuple[int, int]]] = {}  # label -> [(w, h), ...]
        self.pos_raw_counts: Dict[str, int] = {}      # label -> 원본 등록 프레임 수 (소표본 자유도 보정용)
        self.neg_slots: Dict[str, np.ndarray] = {}    # neg_label -> (M, 140)

        # 적합된 매니폴드·헤드 파라미터 (타깃 그룹별 독립 PCA 매니폴드 + 단일 매니폴드 호환 필드)
        self.cup_labels: List[str] = []
        self.win_wh: Tuple[int, int] = (36, 52)
        self.mu_man: Optional[np.ndarray] = None
        self.Uk: Optional[np.ndarray] = None
        self.pos_all_mat: Optional[np.ndarray] = None
        self.class_centroids: Optional[np.ndarray] = None
        self.mu_ridge: Optional[np.ndarray] = None
        self.W_ridge: Optional[np.ndarray] = None
        self.b_ridge: Optional[np.ndarray] = None
        self.group_manifolds: Dict[str, Dict[str, Any]] = {}
        # 동일 타깃 내 뚜껑 O/X 전용 상단 림 헤드 (180D rim KRR 또는 구형 60D 선형 호환)
        self.lid_pair_heads: Dict[str, Tuple[Any, ...]] = {}
        self.neg_all_mat: Optional[np.ndarray] = None

    @property
    def is_ready(self) -> bool:
        return (
            self.mu_man is not None
            and self.Uk is not None
            and len(self.cup_labels) > 0
            and len(self.group_manifolds) > 0
        )

    def _scan_windows(self, e_side: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return scan_vbands_integral(e_side, w, h, n_bands=self.n_bands, scan_stride=self.scan_stride)

    @staticmethod
    def _pca_residuals_subspace(Z: np.ndarray, mu: np.ndarray, Uk: np.ndarray) -> np.ndarray:
        d = Z - mu
        coeff = d @ Uk
        resid_sq = np.sum((d - coeff @ Uk.T) ** 2, axis=1)
        return np.sqrt(np.maximum(resid_sq, 0.0)).astype(np.float32)

    def _pca_residuals(self, Z: np.ndarray) -> np.ndarray:
        assert self.mu_man is not None and self.Uk is not None
        return self._pca_residuals_subspace(Z, self.mu_man, self.Uk)

    def min_group_residual_and_sim(self, e_side: np.ndarray) -> Tuple[float, float]:
        """등록된 모든 타깃 그룹 매니폴드 중 최소 잔차와 그 위치에서의 최대 타깃 유사도를 반환한다."""
        if not self.group_manifolds:
            return 1.0, 0.0
        scan_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        best_r = 1.0
        best_sim = 0.0
        for gm in self.group_manifolds.values():
            wh = gm["win_wh"]
            if wh not in scan_cache:
                scan_cache[wh] = self._scan_windows(e_side, wh[0], wh[1])
            feats, _, _ = scan_cache[wh]
            resids = self._pca_residuals_subspace(feats, gm["mu_man"], gm["Uk"])
            bi = int(np.argmin(resids))
            r_val = float(resids[bi])
            s_val = float((gm["pos_mat"] @ feats[bi]).max())
            if r_val < best_r:
                best_r = r_val
                best_sim = s_val
        return best_r, best_sim

    def _extract_slot_arrays(
        self,
        e_maps: Sequence[np.ndarray],
        per_boxes: Sequence[Tuple[int, int, int, int]],
        bw: int,
        bh: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """지정된 통일 창 크기 (bw, bh)로 모든 프레임을 각자 컵 중심 기준으로 크롭해 증강 특징을 생성한다."""
        man_list: List[np.ndarray] = []
        head_list: List[np.ndarray] = []
        top_list: List[np.ndarray] = []
        for e, (bu0, bv0, bw_i, bh_i) in zip(e_maps, per_boxes):
            cx_i = bu0 + 0.5 * bw_i
            cy_i = bv0 + 0.5 * bh_i
            u0 = max(0, min(64 - bw, int(round(cx_i - 0.5 * bw))))
            v0 = max(0, min(64 - bh, int(round(cy_i - 0.5 * bh))))
            crop = e[:, v0 : v0 + bh, u0 : u0 + bw]
            crop_fh = e[:, 0:64, u0 : u0 + bw]
            crop_rim = crop_rim_band(e, u0, v0, bw, bh)
            for cf, cfh, crim in (
                (crop, crop_fh, crop_rim),
                (hflip_stage0(crop), hflip_stage0(crop_fh), hflip_stage0(crop_rim)),
            ):
                for dy, dx in _ENROLL_SHIFTS:
                    man_list.append(pool_vbands(shift_stage0(cf, dy, dx), self.n_bands))
                    sfh = shift_stage0(cfh, dy, dx)
                    head_list.append(pool_vbands(sfh, self.n_bands))
                    top_list.append(pool_vbands_mean_max(shift_stage0(crim, dy, dx), n_bands=RIM_N_BANDS))
        return (
            np.stack(man_list, axis=0).astype(np.float32),
            np.stack(head_list, axis=0).astype(np.float32),
            np.stack(top_list, axis=0).astype(np.float32),
        )

    def enroll_slot(
        self,
        label: str,
        e_maps: Sequence[np.ndarray],
        boxes64: Optional[Sequence[Optional[Tuple[int, int, int, int]]]] = None,
        *,
        is_cup: bool = True,
        cup_type: str = "paper_cup",
        has_lid: Optional[bool] = None,
        replace: bool = False,
    ) -> None:
        if not e_maps:
            return

        if not is_cup:
            neg_vecs: List[np.ndarray] = []

            def _is_exact_target_copy(vec: np.ndarray) -> bool:
                """등록된 타깃과 사실상 동일한 복제 샷(오염·중복)만 벡터 단위로 건너뛴다."""
                for gm in self.group_manifolds.values():
                    s_pos = float((gm["pos_mat"] @ vec).max())
                    if s_pos >= 0.992:
                        r_pos = float(self._pca_residuals_subspace(vec[None, :], gm["mu_man"], gm["Uk"])[0])
                        if r_pos <= 0.06:
                            return True
                return False

            for idx, e in enumerate(e_maps):
                # 1) 등록된 모든 타깃 그룹 매니폴드에서 오탐(최소 잔차)하는 창을 직접 수확 (Hard-Negative + 미세 이동)
                if self.group_manifolds:
                    scan_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                    for gm in self.group_manifolds.values():
                        w_c, h_c = gm["win_wh"]
                        if (w_c, h_c) not in scan_cache:
                            scan_cache[(w_c, h_c)] = self._scan_windows(e, w_c, h_c)
                        feats, xs, ys = scan_cache[(w_c, h_c)]
                        resids = self._pca_residuals_subspace(feats, gm["mu_man"], gm["Uk"])
                        bi = int(np.argmin(resids))
                        cand_v = feats[bi]
                        if not _is_exact_target_copy(cand_v):
                            neg_vecs.append(cand_v)
                            gy, gx = divmod(bi, len(xs))
                            u0, v0 = int(xs[gx]), int(ys[gy])
                            crop_hn = e[:, v0 : v0 + h_c, u0 : u0 + w_c]
                            for cf_hn in (crop_hn, hflip_stage0(crop_hn)):
                                for dx_hn in (0, -2, 2):
                                    vn = pool_vbands(shift_stage0(cf_hn, 0, dx_hn), self.n_bands)
                                    if not _is_exact_target_copy(vn):
                                        neg_vecs.append(vn)
                # 2) 검출된 물체 박스 자체의 140D 특징도 함께 저장
                bx = None if (boxes64 is None or idx >= len(boxes64)) else boxes64[idx]
                if bx is not None:
                    u0, v0, u1, v1 = bx
                    w_b = max(8, u1 - u0 + 1)
                    h_b = max(8, v1 - v0 + 1)
                    crop_b = e[:, v0 : min(64, v0 + h_b), u0 : min(64, u0 + w_b)]
                    if crop_b.shape[1] >= 4 and crop_b.shape[2] >= 4:
                        for vb in (
                            pool_vbands(crop_b, self.n_bands),
                            pool_vbands(hflip_stage0(crop_b), self.n_bands),
                        ):
                            if not _is_exact_target_copy(vb):
                                neg_vecs.append(vb)
            if not neg_vecs:
                return
            arr = np.stack(neg_vecs, axis=0).astype(np.float32)
            if (not replace) and (label in self.neg_slots):
                arr = np.concatenate([self.neg_slots[label], arr], axis=0)
            kept: List[np.ndarray] = []
            for v in reversed(arr):
                if not kept or float(max(float(np.dot(v, k)) for k in kept)) < 0.992:
                    kept.append(v)
                    if len(kept) >= self.max_neg_feats:
                        break
            kept.reverse()
            self.neg_slots[label] = np.stack(kept, axis=0).astype(np.float32)
            self._refit()
            return

        # Positive cup slot: 프레임별 중심·크기 추정 후 세션 캐시에 보관해
        # 다중 슬롯(예: no_lid + with_lid) 등록 시에도 모든 슬롯이 동일한 대표 창(win_wh)으로 정렬되게 한다.
        per_boxes = [estimate_auto_box64([e]) for e in e_maps]
        if replace or label not in self._session_raw_maps:
            self._session_raw_maps[label] = [e.astype(np.float32, copy=True) for e in e_maps]
            self._session_raw_boxes[label] = list(per_boxes)
        else:
            self._session_raw_maps[label].extend(e.astype(np.float32, copy=True) for e in e_maps)
            self._session_raw_boxes[label].extend(per_boxes)
        if len(self._session_raw_maps[label]) > 40:
            self._session_raw_maps[label] = self._session_raw_maps[label][-40:]
            self._session_raw_boxes[label] = self._session_raw_boxes[label][-40:]

        # 기존 로드된 뱅크에 증분 추가된 경우를 위한 폴백 특징도 계산
        bw = int(np.clip(round(float(np.median([b[2] for b in per_boxes]))), 20, 52))
        bh = int(np.clip(round(float(np.median([b[3] for b in per_boxes]))), 24, 62))
        m_arr, h_arr, t_arr = self._extract_slot_arrays(e_maps, per_boxes, bw, bh)
        wh_list = [(b[2], b[3]) for b in per_boxes]

        raw_cnt = len(e_maps)
        if (not replace) and (label in self.pos_man):
            m_arr = np.concatenate([self.pos_man[label], m_arr], axis=0)
            h_arr = np.concatenate([self.pos_head[label], h_arr], axis=0)
            prev_t = self.pos_top.get(label)
            if prev_t is not None and prev_t.ndim == 2 and prev_t.shape[1] == t_arr.shape[1]:
                t_arr = np.concatenate([prev_t, t_arr], axis=0)
            wh_list = list(self.pos_boxes.get(label, [])) + wh_list
            raw_cnt = int(self.pos_raw_counts.get(label, 0)) + raw_cnt

        max_views = 40 * 14
        if len(m_arr) > max_views:
            m_arr = m_arr[-max_views:]
            h_arr = h_arr[-max_views:]
            t_arr = t_arr[-max_views:]
        if len(wh_list) > 64:
            wh_list = wh_list[-64:]

        self.pos_man[label] = m_arr
        self.pos_head[label] = h_arr
        self.pos_top[label] = t_arr
        self.pos_boxes[label] = wh_list
        self.pos_raw_counts[label] = min(40, raw_cnt)
        self.pos_meta[label] = {"cup_type": str(cup_type), "has_lid": has_lid}
        self._refit()

    def _refit(self) -> None:
        self.cup_labels = list(self.pos_man.keys())
        if self.neg_slots:
            self.neg_all_mat = np.concatenate(list(self.neg_slots.values()), axis=0).astype(np.float32)
        else:
            self.neg_all_mat = None

        if not self.cup_labels:
            self.mu_man = None
            self.Uk = None
            self.pos_all_mat = None
            self.class_centroids = None
            self.mu_ridge = None
            self.W_ridge = None
            self.b_ridge = None
            self.group_manifolds = {}
            self.lid_pair_heads = {}
            return

        # 타깃 그룹별로 분리 (예: 기본 CGV 컵 vs 추가 등록 토레타 PET를 서로 다른 독립 매니폴드로 유지)
        groups: Dict[str, List[str]] = {}
        for lbl in self.cup_labels:
            gkey = _target_group_key(lbl, self.pos_meta.get(lbl, {}))
            groups.setdefault(gkey, []).append(lbl)

        # 대표 스캔 창 크기 (전체 중앙값, 단일 그룹 호환용)
        all_wh = [wh for lbl in self.cup_labels for wh in self.pos_boxes.get(lbl, [])]
        if all_wh:
            med_w = int(np.clip(round(float(np.median([x[0] for x in all_wh]))), 16, 56))
            med_h = int(np.clip(round(float(np.median([x[1] for x in all_wh]))), 20, 62))
            self.win_wh = (med_w, med_h)

        # 타깃 그룹별 독립 창 크기(g_wh) 및 독립 PCA 부분공간(mu_g, Uk_g) 적합
        # -> 이질적 타깃을 추가해도 두 타깃 사이의 빈 공간이 하나의 PCA로 뚫려 OOD가 누출되지 않는다.
        self.group_manifolds = {}
        for gkey, glbls in groups.items():
            g_wh_list = [wh for lbl in glbls for wh in self.pos_boxes.get(lbl, [])]
            if g_wh_list:
                gw = int(np.clip(round(float(np.median([x[0] for x in g_wh_list]))), 16, 56))
                gh = int(np.clip(round(float(np.median([x[1] for x in g_wh_list]))), 20, 62))
                g_wh = (gw, gh)
            else:
                g_wh = self.win_wh

            # 세션 내 원시 맵이 있으면 그룹 내 모든 슬롯(lid/nolid)을 해당 그룹의 g_wh로 통일 재크롭
            if all(lbl in self._session_raw_maps and len(self._session_raw_maps[lbl]) > 0 for lbl in glbls):
                for lbl in glbls:
                    m_u, h_u, t_u = self._extract_slot_arrays(
                        self._session_raw_maps[lbl],
                        self._session_raw_boxes[lbl],
                        g_wh[0],
                        g_wh[1],
                    )
                    self.pos_man[lbl] = m_u
                    self.pos_head[lbl] = h_u
                    self.pos_top[lbl] = t_u

            Xm_g = np.concatenate([self.pos_man[lbl] for lbl in glbls], axis=0)
            Xh_g = np.concatenate([self.pos_head[lbl] for lbl in glbls], axis=0)
            y_g = np.concatenate([np.full(len(self.pos_man[lbl]), i, dtype=np.int32) for i, lbl in enumerate(glbls)], axis=0)
            mu_g = Xm_g.mean(axis=0).astype(np.float32)
            _, s_g, vt_g = np.linalg.svd(Xm_g - mu_g, full_matrices=False)
            k_g = min(self.k_sub, len(s_g))
            Uk_g = vt_g[:k_g].T.astype(np.float32)

            raw_cnt_g = sum(int(self.pos_raw_counts.get(l, 1)) for l in glbls)
            # 부드러운 소표본 자유도 보정 (1장:+0.12, 2장:+0.08, 3장:+0.04, 4장+:+0.00)
            dof_margin_g = 0.12 * max(0.0, float(4 - raw_cnt_g) / 3.0)
            eff_thresh_g = self.ood_resid_thresh + dof_margin_g
            # 오답 슬롯(neg_all_mat)이 함께 등록된 현장 환경에서는 그룹 자체 분산(pos_r98)과
            # 오답 잔차 하한(neg_p10)을 이용해 투명/무채색 신규 타깃(예: 토레타 PET)의 OOD 상한을 자동 보정한다.
            if self.neg_all_mat is not None and len(self.neg_all_mat) > 0:
                pos_r98 = float(np.percentile(self._pca_residuals_subspace(Xm_g, mu_g, Uk_g), 98))
                neg_sims_g = (self.neg_all_mat @ Xm_g.T).max(axis=1)
                clean_neg = self.neg_all_mat[neg_sims_g < 0.990]
                if len(clean_neg) > 0:
                    neg_r = self._pca_residuals_subspace(clean_neg, mu_g, Uk_g)
                    neg_p10 = float(np.percentile(neg_r, 10))
                    # 회전·조명 변동 여유(+0.10, 최소 0.16)를 보장하되, 오답과 겹치지 않게 상한을 조임
                    safe_pos_ceil = max(0.16, pos_r98 + 0.10)
                    eff_thresh_g = min(self.ood_resid_thresh, max(safe_pos_ceil, 0.5 * (pos_r98 + neg_p10)))

            if len(glbls) >= 2:
                mu_rg, W_rg, b_rg = solve_balanced_ridge(Xh_g, y_g, k=len(glbls), reg=self.reg_lambda)
            else:
                mu_rg, W_rg, b_rg = None, None, None

            self.group_manifolds[gkey] = {
                "labels": list(glbls),
                "win_wh": g_wh,
                "pos_mat": Xm_g,
                "mu_man": mu_g,
                "Uk": Uk_g,
                "raw_cnt": raw_cnt_g,
                "eff_thresh": eff_thresh_g,
                "mu_ridge": mu_rg,
                "W_ridge": W_rg,
                "b_ridge": b_rg,
            }

        # 하위 호환용 전역 필드 (단일 그룹이면 group_manifolds[g]와 100% 동일)
        xm_list = [self.pos_man[lbl] for lbl in self.cup_labels]
        xh_list = [self.pos_head[lbl] for lbl in self.cup_labels]
        y_list = [np.full(len(self.pos_man[lbl]), ci, dtype=np.int32) for ci, lbl in enumerate(self.cup_labels)]

        Xm = np.concatenate(xm_list, axis=0)
        Xh = np.concatenate(xh_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        self.pos_all_mat = Xm
        self.class_centroids = np.stack([l2_normalize(self.pos_man[lbl].mean(axis=0)) for lbl in self.cup_labels], axis=0)
        if len(self.group_manifolds) == 1:
            only_gm = next(iter(self.group_manifolds.values()))
            self.win_wh = only_gm["win_wh"]
            self.mu_man = only_gm["mu_man"]
            self.Uk = only_gm["Uk"]
        else:
            self.mu_man = Xm.mean(axis=0).astype(np.float32)
            _, s, vt = np.linalg.svd(Xm - self.mu_man, full_matrices=False)
            k = min(self.k_sub, len(s))
            self.Uk = vt[:k].T.astype(np.float32)

        # Principle 2: 전체 긍정 컵 닫힌해 균형 Ridge 헤드 (하위 호환 + 동일 위치 동률 그룹 판별용)
        if len(self.cup_labels) >= 2:
            self.mu_ridge, self.W_ridge, self.b_ridge = solve_balanced_ridge(
                Xh, y, k=len(self.cup_labels), reg=self.reg_lambda
            )
        else:
            self.mu_ridge = None
            self.W_ridge = None
            self.b_ridge = None

        # 동일 타깃 내 뚜껑 O/X 쌍 전용 상단 림 헤드 (로고 간섭 차단: 180D rim KRR / 구형 60D 호환)
        self.lid_pair_heads = {}
        by_group: Dict[str, List[str]] = {}
        for lbl in self.cup_labels:
            meta = self.pos_meta.get(lbl, {})
            if meta.get("has_lid") is not None:
                by_group.setdefault(_lid_pair_group_key(lbl, meta), []).append(lbl)
        for gkey, lbls in by_group.items():
            lids = {bool(self.pos_meta[l]["has_lid"]) for l in lbls}
            if len(lbls) >= 2 and len(lids) == 2:
                dims = {int(self.pos_top[l].shape[1]) for l in lbls if l in self.pos_top and self.pos_top[l].ndim == 2}
                if dims == {RIM_FEAT_DIM}:
                    xt = np.concatenate([self.pos_top[l] for l in lbls], axis=0)
                    yt = np.concatenate([np.full(len(self.pos_top[l]), i, dtype=np.int32) for i, l in enumerate(lbls)], axis=0)
                    X_sup, alpha, b_k, gamma = _solve_balanced_krr(xt, yt, k=len(lbls), reg=0.01, gamma_scale=1.5)
                    self.lid_pair_heads[gkey] = ("rim_krr", list(lbls), X_sup, alpha, b_k, gamma)
                elif len(dims) == 1:
                    xt = np.concatenate([self.pos_top[l] for l in lbls], axis=0)
                    yt = np.concatenate([np.full(len(self.pos_top[l]), i, dtype=np.int32) for i, l in enumerate(lbls)], axis=0)
                    mu_t, W_t, b_t = solve_balanced_ridge(xt, yt, k=len(lbls), reg=self.reg_lambda)
                    self.lid_pair_heads[gkey] = ("top3_linear", list(lbls), mu_t, W_t, b_t)

    def predict(
        self,
        e_side: np.ndarray,
        *,
        max_objects: int = 5,
        ior_iou_thresh: float = 0.35,
    ) -> Tuple[List[ManifoldHit], Dict[str, Any]]:
        """타깃 그룹별 독립 O(1) 매니폴드 스캔 + Negative-IOR + 그룹 내 닫힌해/Rim-KRR 분류를 수행한다."""
        if not self.is_ready:
            return [], {"mode": "manifold_ridge_unready"}

        scan_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        group_scans: Dict[str, Dict[str, Any]] = {}
        all_cands: List[Tuple[float, str, int]] = []
        best_resid = 1.0
        best_thresh = self.ood_resid_thresh
        best_wh = self.win_wh

        for gkey, gm in self.group_manifolds.items():
            wh = gm["win_wh"]
            if wh not in scan_cache:
                scan_cache[wh] = self._scan_windows(e_side, wh[0], wh[1])
            feats, xs, ys = scan_cache[wh]
            ny, nx = len(ys), len(xs)
            resids = self._pca_residuals_subspace(feats, gm["mu_man"], gm["Uk"])
            resids_2d = resids.reshape(ny, nx)
            g_min_idx = int(np.argmin(resids))
            g_min = float(resids[g_min_idx])
            if g_min < best_resid:
                best_resid = g_min
                best_thresh = float(gm["eff_thresh"])
                best_wh = wh
            group_scans[gkey] = {
                "gm": gm,
                "feats": feats,
                "xs": xs,
                "ys": ys,
                "nx": nx,
                "ny": ny,
                "resids_2d": resids_2d,
            }
            passing = np.flatnonzero(resids < float(gm["eff_thresh"]))
            for idx_flat in passing:
                all_cands.append((float(resids[int(idx_flat)]), gkey, int(idx_flat)))

        all_cands.sort(key=lambda item: item[0])
        dbg: Dict[str, Any] = {
            "mode": "manifold_vb6_ridge",
            "win_wh": [best_wh[0], best_wh[1]],
            "num_groups": len(self.group_manifolds),
            "best_resid": round(best_resid, 4),
            "ood_thresh": round(best_thresh, 4),
        }

        kept: List[ManifoldHit] = []
        kept_grid: List[Tuple[str, int, int]] = []
        neg_rejected_boxes: List[Tuple[Tuple[int, int, int, int], float, float, float, float]] = []
        ridge_prominence = 0.03
        # 동일 크기 슬라이딩 창(w x h)은 중심이 0.45w만 어긋나도 IoU≈0.34로 0.35를 통과하므로
        # 물리적으로 불가능한 동일 컵 중첩(IoU>=0.15 또는 중심거리 <0.75w & <0.75h)을 함께 차단한다.
        eff_iou_thresh = min(float(ior_iou_thresh), 0.15)
        for r_val, gkey, idx_flat in all_cands:
            gs = group_scans[gkey]
            gm = gs["gm"]
            w, h = gm["win_wh"]
            nx, ny = gs["nx"], gs["ny"]
            xs, ys = gs["xs"], gs["ys"]
            resids_2d = gs["resids_2d"]
            gy, gx = divmod(idx_flat, nx)
            u0, v0 = int(xs[gx]), int(ys[gy])
            box128 = (u0 * 2, v0 * 2, min(127, (u0 + w - 1) * 2 + 1), min(127, (v0 + h - 1) * 2 + 1))
            cx_c = 0.5 * (box128[0] + box128[2])
            cy_c = 0.5 * (box128[1] + box128[3])
            bw128 = max(1.0, float(box128[2] - box128[0]))
            bh128 = max(1.0, float(box128[3] - box128[1]))

            # Negative-IOR: 이미 오답(not_cup_*)으로 기각된 물체와 겹치는 인접 2px 슬라이딩 창이
            # 빈틈으로 뚫고 나오는 오탐을 즉시 억제한다.
            if neg_rejected_boxes:
                if any(
                    _bbox_iou(box128, nb) >= 0.20
                    or (abs(cx_c - ncx) < 0.65 * max(bw128, nbw) and abs(cy_c - ncy) < 0.65 * max(bh128, nbh))
                    for nb, ncx, ncy, nbw, nbh in neg_rejected_boxes
                ):
                    continue

            if kept:
                if any(
                    _bbox_iou(box128, k.bbox128) >= eff_iou_thresh
                    or (
                        abs(cx_c - k.center_xy[0]) < 0.75 * max(bw128, float(k.bbox128[2] - k.bbox128[0]))
                        and abs(cy_c - k.center_xy[1]) < 0.75 * max(bh128, float(k.bbox128[3] - k.bbox128[1]))
                    )
                    for k in kept
                ):
                    continue
                # 2D 잔차 지형 국소 최솟값(3x3) 검증: 단일 컵 잔차 계곡의 단조 경사면이
                # IoU 반경 바깥에서 가짜 2번째 박스로 튀어나오는 이중 박스 현상을 원천 차단.
                patch = resids_2d[max(0, gy - 1) : min(ny, gy + 2), max(0, gx - 1) : min(nx, gx + 2)]
                if r_val > float(patch.min()) + 1e-6:
                    continue
                # 분수령 능선(watershed ridge) 검증 (동일 그룹 매니폴드 지형 내)
                same_basin = False
                for k_gkey, k_gx, k_gy in kept_grid:
                    if k_gkey != gkey:
                        continue
                    steps = max(abs(gx - k_gx), abs(gy - k_gy))
                    if steps <= 1:
                        same_basin = True
                        break
                    ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
                    ls_x = np.rint(gx + ts * (k_gx - gx)).astype(np.int32)
                    ls_y = np.rint(gy + ts * (k_gy - gy)).astype(np.int32)
                    if float(resids_2d[ls_y, ls_x].max()) < r_val + ridge_prominence:
                        same_basin = True
                        break
                if same_basin:
                    continue

            feat_win = gs["feats"][idx_flat]
            # 선택적 오답 슬롯(not_cup_*) 1-NN 경쟁 차단 (해당 타깃 그룹의 긍정 벡터와만 대결)
            if self.neg_all_mat is not None:
                neg_sim = float((self.neg_all_mat @ feat_win).max())
                pos_sim = float((gm["pos_mat"] @ feat_win).max())
                if (neg_sim >= pos_sim + 0.005) or (neg_sim >= 0.94 and neg_sim >= pos_sim):
                    neg_rejected_boxes.append((box128, cx_c, cy_c, bw128, bh128))
                    if not kept:
                        dbg["neg_rejected"] = True
                        dbg["neg_sim"] = round(neg_sim, 4)
                        dbg["pos_sim"] = round(pos_sim, 4)
                    continue

            # 그룹 내부 Fine-grained 분류 (다른 타깃 그룹의 선형 초평면에 의해 오분류되지 않도록 격리)
            glbls = gm["labels"]
            if len(glbls) == 1:
                lbl = glbls[0]
                margin = 1.0
            else:
                strip = e_side[:, 0:64, u0 : u0 + w]
                fh = pool_vbands(strip, self.n_bands)
                logits = (fh - gm["mu_ridge"]) @ gm["W_ridge"] + gm["b_ridge"]
                l_ord = np.argsort(logits)[::-1]
                lbl = glbls[int(l_ord[0])]
                margin = float(max(0.0, float(logits[l_ord[0]] - logits[l_ord[1]])))

                if gkey in self.lid_pair_heads:
                    head_entry = self.lid_pair_heads[gkey]
                    dbg["lid_head_mode"] = head_entry[0]
                    if head_entry[0] == "rim_krr":
                        _, p_lbls, X_sup, alpha, b_k, gamma = head_entry
                        q_rim = pool_vbands_mean_max(crop_rim_band(e_side, u0, v0, w, h), n_bands=RIM_N_BANDS)
                        t_logits = _predict_balanced_krr(q_rim, X_sup, alpha, b_k, gamma)
                        t_ord = np.argsort(t_logits)[::-1]
                        lbl = p_lbls[int(t_ord[0])]
                        margin = float(max(0.0, float(t_logits[t_ord[0]] - t_logits[t_ord[1]])))
                    elif int(gm["raw_cnt"]) <= 2:
                        _, p_lbls, mu_t, W_t, b_t = head_entry
                        ft = pool_top_bands(strip, self.n_bands, top_k=3)
                        t_logits = (ft - mu_t) @ W_t + b_t
                        t_ord = np.argsort(t_logits)[::-1]
                        lbl = p_lbls[int(t_ord[0])]
                        margin = float(max(0.0, float(t_logits[t_ord[0]] - t_logits[t_ord[1]])))

            cx = round(0.5 * (box128[0] + box128[2]), 2)
            cy = round(0.5 * (box128[1] + box128[3]), 2)
            conf = float(np.clip(1.0 - r_val, 0.0, 1.0))
            kept.append(
                ManifoldHit(
                    label=lbl,
                    is_cup=True,
                    resid=round(r_val, 4),
                    confidence=round(conf, 4),
                    margin=round(margin, 4),
                    bbox128=box128,
                    center_xy=(cx, cy),
                )
            )
            kept_grid.append((gkey, gx, gy))
            if len(kept) >= max_objects:
                break

        if kept:
            dbg["top1_label"] = kept[0].label
            dbg["top1_resid"] = kept[0].resid
            dbg["top1_conf"] = kept[0].confidence
        return kept, dbg

    def to_npz_dict(self) -> Dict[str, np.ndarray]:
        """`allow_pickle=False` 호환 `.npz` 저장 딕셔너리를 생성한다."""
        meta = {
            "n_bands": self.n_bands,
            "k_sub": self.k_sub,
            "ood_resid_thresh": self.ood_resid_thresh,
            "reg_lambda": self.reg_lambda,
            "scan_stride": self.scan_stride,
            "win_wh": list(self.win_wh),
            "cup_labels": list(self.cup_labels),
            "pos_meta": self.pos_meta,
            "pos_boxes": {k: [list(wh) for wh in v] for k, v in self.pos_boxes.items()},
            "pos_raw_counts": dict(self.pos_raw_counts),
            "neg_labels": list(self.neg_slots.keys()),
        }
        out: Dict[str, np.ndarray] = {"vb_meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
        if self.cup_labels:
            out["vb_pos_lengths"] = np.array([len(self.pos_man[l]) for l in self.cup_labels], dtype=np.int32)
            out["vb_pos_man"] = np.concatenate([self.pos_man[l] for l in self.cup_labels], axis=0).astype(np.float32)
            out["vb_pos_head"] = np.concatenate([self.pos_head[l] for l in self.cup_labels], axis=0).astype(np.float32)
            out["vb_pos_top"] = np.concatenate([self.pos_top[l] for l in self.cup_labels], axis=0).astype(np.float32)
        if self.neg_slots:
            n_lbls = list(self.neg_slots.keys())
            out["vb_neg_lengths"] = np.array([len(self.neg_slots[l]) for l in n_lbls], dtype=np.int32)
            out["vb_neg_concat"] = np.concatenate([self.neg_slots[l] for l in n_lbls], axis=0).astype(np.float32)
        return out

    def load_npz_dict(self, data: Any) -> bool:
        """`.npz` 아카이브에서 매니폴드 엔진을 복원한다 (미포함 구버전 파일이면 False)."""
        if "vb_meta_json" not in data:
            return False
        meta = json.loads(str(data["vb_meta_json"].item()))
        self.n_bands = int(meta.get("n_bands", MANIFOLD_N_BANDS))
        self.k_sub = int(meta.get("k_sub", 4))
        self.ood_resid_thresh = float(meta.get("ood_resid_thresh", 0.250))
        self.reg_lambda = float(meta.get("reg_lambda", 0.20))
        self.scan_stride = int(meta.get("scan_stride", 2))
        wh = meta.get("win_wh", [36, 52])
        self.win_wh = (int(wh[0]), int(wh[1]))
        self.pos_meta = dict(meta.get("pos_meta", {}))
        self.pos_boxes = {k: [(int(a), int(b)) for a, b in v] for k, v in meta.get("pos_boxes", {}).items()}
        self.pos_raw_counts = {k: int(v) for k, v in meta.get("pos_raw_counts", {}).items()}

        self._session_raw_maps = {}
        self._session_raw_boxes = {}
        self.pos_man = {}
        self.pos_head = {}
        self.pos_top = {}
        cup_labels = list(meta.get("cup_labels", []))
        if cup_labels and "vb_pos_lengths" in data:
            lens = [int(n) for n in data["vb_pos_lengths"]]
            pm = data["vb_pos_man"]
            ph = data["vb_pos_head"]
            pt = data["vb_pos_top"]
            cur = 0
            for lbl, ln in zip(cup_labels, lens):
                self.pos_man[lbl] = pm[cur : cur + ln].copy()
                self.pos_head[lbl] = ph[cur : cur + ln].copy()
                self.pos_top[lbl] = pt[cur : cur + ln].copy()
                cur += ln

        self.neg_slots = {}
        neg_labels = list(meta.get("neg_labels", []))
        if neg_labels and "vb_neg_lengths" in data:
            nlens = [int(n) for n in data["vb_neg_lengths"]]
            nc = data["vb_neg_concat"]
            cur = 0
            for lbl, ln in zip(neg_labels, nlens):
                self.neg_slots[lbl] = nc[cur : cur + ln].copy()
                cur += ln

        self._refit()
        return self.is_ready
