"""BabyVisualCortex (BVC) — developmental visual trunk replacing ImageNet ResNet-18 L1-L3.

Standalone biological visual cortex / phase-gated adapter module.

Zero-backprop by design (2026-11-30 decision): the capstone stack learns online without gradient
training — fixed Stage 0 retina, analytic self-mask (CAD + kinematics + self-calibrated cameras),
1-shot memory registration and RLS adaptation. No offline pretraining stage exists in this module.

This module implements **Stage 0 (innate retina layer)**:
  * fixed analytic filters only (`register_buffer`, zero `nn.Parameter`, zero backprop);
  * luminance ON/OFF DoG (2 scales), oriented Gabor energy (4 ori x 2 scales),
    log colour-opponent R-G / B-Y (ON/OFF), transparent-edge bypass (4 ch);
  * per-group divisive normalisation (illumination gain invariance);
  * motion-gated Leaky Temporal Trace  S_t = a_t * S_{t-1} + (1 - a_t) * E_t,
    a_t(x) = a0 * s_t * (1 - clip(Tbar_t(x) / tau_m, 0, 1))   (design doc 7.3).

Tensor contract (static, ONNX opset 17 friendly):
  rgb          (B, 3, 128, 128) float32 in [0, 255]
  trace_in     (B, 20, 64, 64)  float32 (previous S_{t-1}; zeros at reset)
  alpha_scale  (B, 1, 1, 1)     float32 (0 on the first frame of an episode, else 1)
  -> stage1_in (B, 24, 64, 64) = cat(S_t, Tbar_t)
     trace_out (B, 20, 64, 64) = S_t
     e_t       (B, 20, 64, 64) = instantaneous normalised retina response

`torch` is only required for offline development / ONNX export. The deployed edge runtime
consumes the exported ONNX graph through onnxruntime (no torch on Pi 5).
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Channel layout of E_t (20 ch) — groups are divisively normalised independently.
STAGE0_GROUPS: Dict[str, Tuple[int, int]] = {
    "dog": (0, 4),  # ON/OFF x {fine (128->64), coarse (64)}
    "gabor": (4, 12),  # 4 orientations x {lambda 4px, lambda 8px} quadrature energy
    "color": (12, 16),  # +RG, -RG, +BY, -BY
    "transparent": (16, 20),  # |LoG fine|, contrast-norm grad, specular, low-sat edge
}
STAGE0_E_CHANNELS = 20
STAGE0_T_CHANNELS = 4
STAGE0_OUT_CHANNELS = STAGE0_E_CHANNELS + STAGE0_T_CHANNELS
STAGE0_HW = 64

# Divisive-normalisation semi-saturation constants sigma_g (fixed; 0.1 x median pooled group
# energy over nominal-light CinemaRecyclingSimEnv frames, see `calibrate_stage0_sigmas`).
DEFAULT_GROUP_SIGMAS: Tuple[float, float, float, float] = (0.165, 1.56, 0.028, 0.067)


# ---------------------------------------------------------------------------
# Analytic kernel builders (NumPy, deterministic)
# ---------------------------------------------------------------------------


def gaussian_kernel_2d(sigma: float, size: int) -> np.ndarray:
    r = (size - 1) / 2.0
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


def dog_kernel(sigma_c: float, sigma_s: float, size: int) -> np.ndarray:
    k = gaussian_kernel_2d(sigma_c, size) - gaussian_kernel_2d(sigma_s, size)
    return (k - k.mean()).astype(np.float32)


def gabor_pair(lam: float, theta: float, size: int, gamma: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-mean, unit-L2 even/odd Gabor quadrature pair (sigma = 0.56 * lambda)."""
    sigma = 0.56 * lam
    r = (size - 1) / 2.0
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    xr = x * math.cos(theta) + y * math.sin(theta)
    yr = -x * math.sin(theta) + y * math.cos(theta)
    env = np.exp(-(xr * xr + (gamma * yr) ** 2) / (2.0 * sigma * sigma))
    even = env * np.cos(2.0 * math.pi * xr / lam)
    odd = env * np.sin(2.0 * math.pi * xr / lam)
    even = even - even.mean()
    odd = odd - odd.mean()
    even /= max(np.linalg.norm(even), 1e-8)
    odd /= max(np.linalg.norm(odd), 1e-8)
    return even.astype(np.float32), odd.astype(np.float32)


def log_kernel(sigma: float, size: int) -> np.ndarray:
    r = (size - 1) / 2.0
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    r2 = x * x + y * y
    k = (r2 - 2.0 * sigma * sigma) / (sigma**4) * np.exp(-r2 / (2.0 * sigma * sigma))
    k = k - k.mean()
    return (k / np.abs(k).sum()).astype(np.float32)


def _t4(k: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(k, dtype=np.float32))[None, None]


# ---------------------------------------------------------------------------
# Stage 0 — innate retina layer
# ---------------------------------------------------------------------------


class RetinaStage0(nn.Module):
    """Fixed-filter retina (zero trainable parameters, zero backprop).

    Every kernel is a registered buffer; `parameters()` is empty by construction.
    """

    def __init__(
        self,
        alpha0: float = 0.6,
        tau_motion: float = 0.15,
        motion_gated_trace: bool = True,
        group_sigmas: Sequence[float] = DEFAULT_GROUP_SIGMAS,
        imagenet_normalized_input: bool = False,
    ) -> None:
        super().__init__()
        self.alpha0 = float(alpha0)
        self.tau_motion = float(tau_motion)
        self.motion_gated_trace = bool(motion_gated_trace)
        self.imagenet_normalized_input = bool(imagenet_normalized_input)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("w_lum", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

        # Fused fixed kernel banks (one Conv per distinct input -> few ONNX nodes).
        # Bank Y (11x11, 9 out): [DoG sigma 1/2] + Gabor(lambda 4px) 4 ori x {even, odd}.
        #   applied to Y128 with stride 2 (fine scale) and to Y64 with stride 1 (coarse scale).
        bank_y: List[np.ndarray] = [np.pad(dog_kernel(1.0, 2.0, 9), 1)]
        for th in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
            e, o = gabor_pair(4.0, th, 11)
            bank_y.extend([e, o])
        self.register_buffer("k_bank_y", torch.from_numpy(np.stack(bank_y)[:, None].astype(np.float32)))
        # Bank T (9x9, input [Y, Y^2], 6 out, stride 2): LoG 0.7, Sobel x/y, box5(Y), box9(Y), box9(Y^2)
        sob = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
        bank_t = np.zeros((6, 2, 9, 9), dtype=np.float32)
        bank_t[0, 0] = np.pad(log_kernel(0.7, 5), 2)
        bank_t[1, 0] = np.pad(sob, 3)
        bank_t[2, 0] = np.pad(sob.T, 3)
        bank_t[3, 0] = np.pad(np.full((5, 5), 1.0 / 25.0, dtype=np.float32), 2)
        bank_t[4, 0] = np.full((9, 9), 1.0 / 81.0, dtype=np.float32)
        bank_t[5, 1] = np.full((9, 9), 1.0 / 81.0, dtype=np.float32)
        self.register_buffer("k_bank_t", torch.from_numpy(bank_t))
        # 0-d colour low-pass (7x7, sigma 1.5), depthwise on [RG, BY]
        self.register_buffer("k_color", _t4(gaussian_kernel_2d(1.5, 7)).repeat(2, 1, 1, 1))
        # 0-f divisive normalisation: per-group mean|r| (1x1) -> gaussian 5x5 (grouped) -> expand + sigma
        sizes = [b - a for a, b in STAGE0_GROUPS.values()]
        w_avg = np.zeros((4, STAGE0_E_CHANNELS, 1, 1), dtype=np.float32)
        w_exp = np.zeros((STAGE0_E_CHANNELS, 4, 1, 1), dtype=np.float32)
        for gi, (a, b) in enumerate(STAGE0_GROUPS.values()):
            w_avg[gi, a:b] = 1.0 / sizes[gi]
            w_exp[a:b, gi] = 1.0
        self.register_buffer("w_group_avg", torch.from_numpy(w_avg))
        self.register_buffer("w_group_exp", torch.from_numpy(w_exp))
        self.register_buffer("k_pool", _t4(gaussian_kernel_2d(1.0, 5)).repeat(4, 1, 1, 1))
        sig = np.concatenate([np.full(n, float(sv), dtype=np.float32) for n, sv in zip(sizes, group_sigmas)])
        self.register_buffer("sigma_ch", torch.from_numpy(sig))
        for p in self.parameters():  # pragma: no cover - there are none
            p.requires_grad_(False)
        self.eval()

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _conv(x: torch.Tensor, k: torch.Tensor, stride: int = 1, groups: int = 1) -> torch.Tensor:
        p = k.shape[-1] // 2
        return F.conv2d(F.pad(x, (p, p, p, p), mode="replicate"), k, stride=stride, groups=groups)

    def _raw_groups(self, rgb: torch.Tensor) -> torch.Tensor:
        """Un-normalised rectified responses R (B, 20, 64, 64)."""
        x = rgb
        if self.imagenet_normalized_input:
            x = x * self.img_std + self.img_mean
        x = torch.clamp(x, 0.0, 255.0)
        y = F.conv2d(x, self.w_lum)  # (B,1,128,128)
        y64 = F.avg_pool2d(y, 2)

        # 0-b/0-c DoG + Gabor at two scales (fused bank)
        b_f = self._conv(y, self.k_bank_y, stride=2)  # (B,9,64,64)
        b_c = self._conv(y64, self.k_bank_y)
        d_f, d_c = b_f[:, 0:1], b_c[:, 0:1]
        dog = torch.cat([F.relu(d_f), F.relu(-d_f), F.relu(d_c), F.relu(-d_c)], dim=1)
        g_f, g_c = b_f[:, 1:9], b_c[:, 1:9]
        e_f = torch.sqrt(g_f[:, 0::2] ** 2 + g_f[:, 1::2] ** 2 + 1e-6)
        e_c = torch.sqrt(g_c[:, 0::2] ** 2 + g_c[:, 1::2] ** 2 + 1e-6)
        gabor = torch.cat([e_f, e_c], dim=1)

        # 0-d log colour opponency (computed on the 2x2-averaged image -> 64x64)
        x64 = F.avg_pool2d(x, 2)
        lx = torch.log(x64 + 1.0)
        lr, lg, lb = lx[:, 0:1], lx[:, 1:2], lx[:, 2:3]
        opp = self._conv(torch.cat([lr - lg, lb - 0.5 * (lr + lg)], dim=1), self.k_color, groups=2)
        color = torch.cat([F.relu(opp), F.relu(-opp)], dim=1)[:, [0, 2, 1, 3]]

        # 0-e transparent-edge bypass (chromaticity-free cues). Fine-scale LoG/Sobel are sampled
        # from full-res Y with stride 2; local statistics use the 64x64 pyramid level.
        mx = torch.max(x64, dim=1, keepdim=True)[0]
        mn = torch.min(x64, dim=1, keepdim=True)[0]
        low_sat = 1.0 - (mx - mn) / (mx + 1.0)
        bt = self._conv(torch.cat([y, y * y], dim=1), self.k_bank_t, stride=2)  # (B,6,64,64)
        log_abs = bt[:, 0:1].abs()
        grad = torch.sqrt(bt[:, 1:2] ** 2 + bt[:, 2:3] ** 2 + 1e-6)
        cn_grad = grad / (bt[:, 3:4] + 8.0)
        mu9 = bt[:, 4:5]
        var9 = torch.clamp(bt[:, 5:6] - mu9 * mu9, min=0.0)
        spec = F.relu(y64 - mu9 - 1.5 * torch.sqrt(var9 + 1e-6)) * low_sat
        transp = torch.cat([log_abs, cn_grad, spec, grad * low_sat], dim=1)
        return torch.cat([dog, gabor, color, transp], dim=1)

    def _divnorm_all(self, r: torch.Tensor, sigma_ch: Optional[torch.Tensor] = None) -> torch.Tensor:
        g = F.conv2d(r.abs(), self.w_group_avg)  # (B,4,64,64)
        pooled = self._conv(g, self.k_pool, groups=4)
        den = F.conv2d(pooled, self.w_group_exp) + (self.sigma_ch if sigma_ch is None else sigma_ch).view(1, -1, 1, 1)
        return r / den

    # -- stages ------------------------------------------------------------------
    def retina_response(self, rgb: torch.Tensor) -> torch.Tensor:
        """Instantaneous normalised retina response E_t (B, 20, 64, 64)."""
        return self._divnorm_all(self._raw_groups(rgb))

    def group_transient(self, e_t: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        return F.conv2d((e_t - s_prev).abs(), self.w_group_avg)

    def forward(
        self,
        rgb: torch.Tensor,
        trace_in: torch.Tensor,
        alpha_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_t = self.retina_response(rgb)
        t_bar = self.group_transient(e_t, trace_in)
        if self.motion_gated_trace:
            motion = torch.clamp(t_bar.mean(dim=1, keepdim=True) * (1.0 / self.tau_motion), 0.0, 1.0)
            alpha = self.alpha0 * alpha_scale * (1.0 - motion)
        else:
            alpha = self.alpha0 * alpha_scale
        s_t = alpha * trace_in + (1.0 - alpha) * e_t
        return torch.cat([s_t, t_bar], dim=1), s_t, e_t


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


@torch.no_grad()
def mask_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample IoU of boolean masks (B,1,H,W) -> (B,)."""
    inter = (pred & target).sum(dim=(1, 2, 3)).float()
    union = (pred | target).sum(dim=(1, 2, 3)).float()
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))


# ---------------------------------------------------------------------------
# Calibration & export utilities
# ---------------------------------------------------------------------------


@torch.no_grad()
def calibrate_stage0_sigmas(frames_rgb_u8: np.ndarray, frac: float = 0.1) -> List[float]:
    """Return sigma_g = frac * median pooled mean|r| per group over (N,H,W,3) uint8 frames."""
    probe = RetinaStage0()
    x = torch.from_numpy(np.transpose(frames_rgb_u8, (0, 3, 1, 2)).astype(np.float32))
    g = F.conv2d(probe._raw_groups(x).abs(), probe.w_group_avg)
    pooled = probe._conv(g, probe.k_pool, groups=4)
    return [float(frac * pooled[:, i].median()) for i in range(4)]


def stage0_parameter_count(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


class _Stage0DualCamExport(nn.Module):
    def __init__(self, s0: RetinaStage0) -> None:
        super().__init__()
        self.s0 = s0

    def forward(self, av, eih, trace_av_in, trace_eih_in, alpha_scale):  # type: ignore[no-untyped-def]
        x, s_t, _ = self.s0(
            torch.cat([av, eih], dim=0), torch.cat([trace_av_in, trace_eih_in], dim=0), alpha_scale
        )
        return x[0:1], x[1:2], s_t[0:1], s_t[1:2]


def export_stage0_onnx(out_path: str | Path, stage0: Optional[RetinaStage0] = None, opset: int = 17) -> Path:
    """Export dual-camera Stage 0 (with trace state I/O) to static ONNX opset 17."""
    s0 = (stage0 or RetinaStage0()).eval()
    mod = _Stage0DualCamExport(s0).eval()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    args = (
        torch.zeros(1, 3, 128, 128),
        torch.zeros(1, 3, 128, 128),
        torch.zeros(1, STAGE0_E_CHANNELS, STAGE0_HW, STAGE0_HW),
        torch.zeros(1, STAGE0_E_CHANNELS, STAGE0_HW, STAGE0_HW),
        torch.ones(1, 1, 1, 1),
    )
    kw: Dict[str, object] = dict(
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=["agentview_f32", "eye_in_hand_f32", "trace_av_in", "trace_eih_in", "alpha_scale"],
        output_names=["stage1_in_av", "stage1_in_eih", "trace_av_out", "trace_eih_out"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    try:
        import onnx  # noqa: F401  # type: ignore[import-not-found]

        torch.onnx.export(mod, args, str(out), **kw)
    except ImportError:
        # Same fallback as onnx_edge_runtime.export_analytic_policy_package (no `onnx` wheel).
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

        orig_fn = getattr(onnx_proto_utils, "_add_onnxscript_fn", None)
        try:
            if orig_fn is not None:
                onnx_proto_utils._add_onnxscript_fn = (  # type: ignore[assignment]
                    lambda proto, custom_opsets: proto if not custom_opsets else orig_fn(proto, custom_opsets)
                )
            torch.onnx.export(mod, args, str(out), **kw)
        finally:
            if orig_fn is not None:
                onnx_proto_utils._add_onnxscript_fn = orig_fn  # type: ignore[assignment]
    return out
