"""BabyVisualCortex Stage 0 unit tests (design doc G0 + 7.3 motion-gated trace)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dtra.core.baby_visual_cortex import (
    STAGE0_E_CHANNELS,
    STAGE0_OUT_CHANNELS,
    RetinaStage0,
    export_stage0_onnx,
    stage0_parameter_count,
)


def _synthetic_scene(seed: int = 0, shift: int = 0) -> np.ndarray:
    """Textured background + red cup-like disc + translucent white lid disc (H,W,3 uint8)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    bg = 60 + 25 * np.sin(xx / 7.0) * np.cos(yy / 11.0) + rng.normal(0, 2.0, (128, 128))
    img = np.stack([bg * 1.1, bg * 0.8, bg * 0.9], axis=-1)
    cx, cy = 64 + shift, 40
    cup = (xx - cx) ** 2 + (yy - cy) ** 2 < 14**2
    lid = (xx - cx) ** 2 + (yy - cy) ** 2 < 10**2
    img[cup] = [200, 35, 30]
    img[lid] = 0.3 * img[lid] + 0.7 * np.array([225, 230, 238])
    img[30:34, 20:110] = [70, 70, 75]  # belt edge
    return np.clip(img, 0, 255).astype(np.uint8)


def _t(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(img, (2, 0, 1))[None].astype(np.float32))


class TestRetinaStage0(unittest.TestCase):
    def setUp(self) -> None:
        self.s0 = RetinaStage0()

    def test_zero_trainable_parameters_and_no_grad(self) -> None:
        self.assertEqual(stage0_parameter_count(self.s0), 0)
        x = _t(_synthetic_scene()).requires_grad_(False)
        with torch.no_grad():
            out, s_t, e_t = self.s0(x, torch.zeros(1, 20, 64, 64), torch.zeros(1, 1, 1, 1))
        self.assertFalse(out.requires_grad)
        self.assertEqual(tuple(out.shape), (1, STAGE0_OUT_CHANNELS, 64, 64))
        self.assertEqual(tuple(s_t.shape), (1, STAGE0_E_CHANNELS, 64, 64))
        self.assertTrue(torch.isfinite(out).all())
        # alpha_scale = 0 (episode cold start) -> trace equals instantaneous response
        self.assertTrue(torch.allclose(s_t, e_t))

    def test_illumination_gain_invariance(self) -> None:
        x = _t(_synthetic_scene())
        with torch.no_grad():
            e = self.s0.retina_response(x)
            for k in (0.5, 0.7):
                ek = self.s0.retina_response(x * k)
                cos = torch.nn.functional.cosine_similarity(e.flatten(1), ek.flatten(1)).item()
                self.assertGreaterEqual(cos, 0.98, f"gain {k}: cos {cos:.4f}")

    def test_motion_gated_trace_has_no_lag_but_fixed_alpha_does(self) -> None:
        gated = RetinaStage0(motion_gated_trace=True)
        fixed = RetinaStage0(motion_gated_trace=False)
        tr_g = torch.zeros(1, 20, 64, 64)
        tr_f = torch.zeros(1, 20, 64, 64)
        with torch.no_grad():
            for k, shift in enumerate([0, 3, 6, 9, 12, 12]):
                x = _t(_synthetic_scene(shift=shift))
                a = torch.full((1, 1, 1, 1), 0.0 if k == 0 else 1.0)
                _, tr_g, e_t = gated(x, tr_g, a)
                _, tr_f, _ = fixed(x, tr_f, a)
        err_g = float((tr_g - e_t).abs().max())
        err_f = float((tr_f - e_t).abs().max())
        self.assertLess(err_g, 0.35 * err_f, f"gated {err_g:.3f} vs fixed {err_f:.3f}")

    def test_static_scene_trace_converges(self) -> None:
        x = _t(_synthetic_scene())
        tr = torch.zeros(1, 20, 64, 64)
        with torch.no_grad():
            for k in range(4):
                _, tr, e_t = self.s0(x, tr, torch.full((1, 1, 1, 1), 0.0 if k == 0 else 1.0))
        self.assertLess(float((tr - e_t).abs().max()), 1e-5)

    def test_onnx_opset17_parity(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:  # pragma: no cover
            self.skipTest("onnxruntime not installed")
        with tempfile.TemporaryDirectory() as td:
            p = export_stage0_onnx(Path(td) / "bvc_stage0.onnx", self.s0)
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            av = _t(_synthetic_scene(1))
            eih = _t(_synthetic_scene(2, shift=5))
            rng = np.random.default_rng(0)
            tr_a = torch.from_numpy(rng.random((1, 20, 64, 64), dtype=np.float32))
            tr_e = torch.from_numpy(rng.random((1, 20, 64, 64), dtype=np.float32))
            one = torch.ones(1, 1, 1, 1)
            out = sess.run(
                None,
                {
                    "agentview_f32": av.numpy(),
                    "eye_in_hand_f32": eih.numpy(),
                    "trace_av_in": tr_a.numpy(),
                    "trace_eih_in": tr_e.numpy(),
                    "alpha_scale": one.numpy(),
                },
            )
            with torch.no_grad():
                ra = self.s0(av, tr_a, one)
                re = self.s0(eih, tr_e, one)
            refs = [ra[0], re[0], ra[1], re[1]]
            # float32 conv-order differences: bound the error relative to each output's dynamic range
            rel = max(float(np.abs(o - r.numpy()).max()) / max(1.0, float(np.abs(r.numpy()).max())) for o, r in zip(out, refs))
            self.assertLess(rel, 1e-4)
            self.assertLess(p.stat().st_size, 200_000)


if __name__ == "__main__":
    unittest.main()
