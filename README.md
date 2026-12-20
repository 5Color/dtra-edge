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

- **Stage-0 vision graph**: `edge_stage0/models/dtra_bvc_stage0_opset17.onnx` — **`39,319 B` (`38.4 KiB` / `39.3 KB` decimal)**, `20` channels (DoG / V1 Gabor / Color-Opponent / Specular)
- **Why the demo says `~1.3 MB` total**: deployed showcase package sums `39,319 B` Stage-0 ONNX + `884,800 B` (`864.1 KiB`) wrist-cam lid bank + `423,337 B` (`413.4 KiB`) main-cam lid bank = **`1,347,456 B` (`1.29 MiB` / `1.35 MB` decimal)** *(site-specific `.npz` calibration banks stay outside this repo)*
- **On-device headline metrics** (shown in the linked demo video): `0.22 s` 1-click enrollment (0 backprop steps), `39.5 FPS` standalone Raspberry Pi 5 inference, `29/30 (97%)` end-to-end cup processing

## Scope & Limitations

- **Engineering boundary (`Stage-0`)**: `Stage-0` combines classical visual primitives (DoG, Gabor, color-opponent, specular) with closed-form / cosine / kernel matching — it is designed as a lightweight, zero-backprop edge front-end, not a replacement for learned deep representations in arbitrary open-world scenes.
- **Generalization boundary (`29/30`)**: The showcase success rate was measured on a fixed camera, fixed workbench, and registered theater cup setup; performance under severe lighting shifts, heavy clutter, crushed cups, and long-horizon uptime remains unverified.
- **Memory disclosure (`v3.0` link)**: For the frozen `LIBERO-100` benchmark in [`5Color/dtra`](https://github.com/5Color/dtra), DTRA's per-task adapters total `183.14 MB` (vs. `151.67 MB` Frozen MLP and `1.70–2.09 MB` monolithic baselines, documented explicitly in that repo's README).

## Quick Verification

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Verified test result**: **`28 / 28` passing** (`16 / 16` pure-NumPy core & router tests + `12 / 12` optional `torch` / `onnx` / `BabyVisualCortex` / `T3` tests).

## License

Released under the [MIT License](LICENSE).
