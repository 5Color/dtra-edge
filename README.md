# DTRA-Edge: Zero-Autograd Organ Core & Stage-0 Artificial Retina

Standalone, MIT-licensed edge runtime and Stage-0 vision artifacts from the **DTRA** (*Dynamic Topology Ring Architecture*) research line — built for CPU-only robotics deployments such as **Raspberry Pi 5**.

- **Demo Video**: [YouTube — 39KB AI Robot Arm Cup Recycling Demo](https://youtu.be/aY3_59UMuYg)
- **Frozen Preprint Repo (`DTRA v3.0 / v3.1`, LIBERO-100)**: [github.com/5Color/dtra](https://github.com/5Color/dtra) (`Zenodo DOI: 10.5281/zenodo.24297711`)

---

## Why This Repo Exists

`5Color/dtra` is frozen to match the 23-page `DTRA v3.0 / v3.1` preprint (`PyTorch`, `ResNet-18`, `LIBERO-100`).
This repo separates out the **standalone post-v3 Zero-Autograd / Edge core** and the **39.3 KB Stage-0 artificial retina ONNX artifact** used in the Raspberry Pi 5 demo — with zero private team glue code or unrelated hardware dependencies.

## Why Not Just Frozen Backbone + kNN?

| Bottleneck | Naive Frozen Backbone + kNN / MLP | DTRA-Edge / Analytic Organ |
| :--- | :--- | :--- |
| Identical prompts (`Dup-Lang`) | Shared mean collapses nearest-neighbor retrieval | **O(1) Language Bucket Merge + Top-M CMC** subtracts shared mean before reranking |
| Sequential scaling & interference | New keys encroach on old Voronoi cells; scalar RLS diverges | **No-Encroachment margins + `GatedDirectionalRLS`** (3-gate surprise / Voronoi / OOD guard, `L_inf = 0.0` drift on inactive cells) |
| Edge deployment & motor bases | Needs PyTorch + linear `O(K)` scans | **PyTorch-free NumPy + ONNX opset 17** (`StaticCellPool`, `39,319 B` Stage-0 retina graph, sub-linear routing) |

---

## Repository Layout

```text
dtra-edge/
├── dtra/core/
│   ├── analytic_organ_core.py      # Pure-NumPy zero-autograd core: FrozenORFTrunk,
│   │                               # AnalyticSharedBasisBank, AnalyticOrganRouter
│   │                               # (O(1) lang_buckets), GatedDirectionalRLS, StaticCellPool
│   ├── onnx_edge_runtime.py        # PyTorch-free ONNX opset 17 runtime (EdgeStaticOrganRuntime)
│   ├── baby_visual_cortex.py       # Developmental V1 DoG/Gabor front-end trunk interface
│   └── t3_phase_gated_adapter.py   # Phase-gated task adapter module
├── edge_stage0/
│   ├── models/
│   │   └── dtra_bvc_stage0_opset17.onnx   # 39,319-byte Stage-0 20ch artificial retina (opset 17)
│   ├── cup_manifold.py             # Multi-target independent manifold & negative-IOR guard
│   ├── roi.py                      # Lightweight ROI camera wrapper
│   └── so101_kinematics_np.py      # Pure-NumPy SO-ARM101 kinematics
├── tests/                          # Standalone unit tests
├── requirements.txt
└── LICENSE                         # MIT
```

> **Scope note:** Application-specific web panels, conveyor controllers, and robot-side HTTP wiring live outside this repository. Only standalone, self-contained vision and control modules are included here.

## Demo Highlights (Raspberry Pi 5 Showcase)

- **Stage-0 vision artifact**: `edge_stage0/models/dtra_bvc_stage0_opset17.onnx` (`39,319` bytes, `20` channels: DoG / V1 Gabor / Color-Opponent / Specular)
- **On-device headline metrics** (shown in the linked demo video): `39.3 KB` core, `0.22 s` 1-click enrollment (0 backprop steps), `39.5 FPS` standalone Raspberry Pi 5 inference, `29/30 (97%)` end-to-end cup processing

## Quick Verification

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

*(Some tests in `test_onnx_edge_runtime.py`, `test_baby_visual_cortex.py`, and `test_t3_phase_gated_adapter.py` require optional `torch` / `onnx` packages; `test_analytic_organ_core.py` and `test_lang_bucket_router.py` run with pure NumPy.)*

## License

Released under the [MIT License](LICENSE).
