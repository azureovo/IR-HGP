# Models, datasets and public illumination priors

No model weights, datasets, credentials, or third-party source code are included in this repository.

## Required baseline components

- **IRGS** ([github.com/LogosIntelligenceLab/IRGS](https://github.com/LogosIntelligenceLab/IRGS), pinned commit `c484710`): provides
  the Ref-Gaussian geometry stage, 2D Gaussian rasterizer, OptiX surfel tracer, renderutils,
  raytracing, and the official IRGS baseline renderer used for comparison. Build it according to
  [`submodules/README.md`](../submodules/README.md) and expose it at `IRGS_ROOT` or
  `submodules/IRGS`.
- **nvdiffrast 0.3.1** ([github.com/NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast)): CUDA
  rasterization / cube-map utilities used by the renderer and environment module. Install it
  separately into the active Python environment.
- **Dataset**: ReCap RelightObj and its HDR environment maps
  ([github.com/jingzhi/ReCap](https://github.com/jingzhi/ReCap), CVPR 2025). Use them according to the
  dataset's own license and terms. See the README for the expected folder layout and preparation
  commands.

## Public illumination prior interface

The paper's generative illumination prior is not publicly released and is not included here. The
public implementation defines a backend-agnostic file interface around an offline public predictor:

1. A public backend—reference implementation **LuxDiT** from
   [github.com/nv-tlabs/LuxDiT](https://github.com/nv-tlabs/LuxDiT) with weights
   [`nvidia/LuxDiT`](https://huggingface.co/nvidia/LuxDiT) and
   [`THUDM/CogVideoX-5b-I2V`](https://huggingface.co/THUDM/CogVideoX-5b-I2V)—is run offline on 4–8
   **training-only** views. `scripts/generate_prior.py` invokes the external LuxDiT
   `inference_luxdit.py` and `hdr_merger.py` commands and writes EXR latitude-longitude predictions.
   LuxDiT and CogVideoX weights are not distributed here; accept their licenses yourself.
2. `scripts/build_prior_manifest.py` verifies the independent synthetic calibration record
   (`docs/luxdit_basis_calibration.json`), converts predictions to world space per training view,
   and writes `predictions.json` with cross-view consistency diagnostics. No target-scene
   ground-truth environment map is used.
3. `scripts/fuse_prior.py` fuses the predictions with confidence weighting and produces
   `prior_luxdit_<object>_fireplace.npz` for training via `--prior_npz`.

The released checkpoints include their prior reports/diagnostics for reference. LuxDiT weights are
not required to render or relight with released checkpoints; they are only needed to regenerate
priors for new scenes. Training with `--prior_mode none` runs without a generative prior and never
falls back to a ground-truth environment map.

## Checkpoint format

A trained model folder contains:

```text
<model_path>/
├── point_cloud/iteration_<N>/
│   ├── point_cloud.ply       # Gaussian geometry and material parameters
│   ├── point_cloud1.map      # collapsed HDR environment map
│   ├── normal_res.pt         # tangent-space normal residual (mode/bounds included)
│   ├── materials_extra.pt    # learnable clearcoat weight and roughness
│   └── training_state.pt     # optimizer/RNG/stage/evidence/prior state for resume
├── hvd/
│   ├── hvd_mesh_v0001.ply
│   ├── hvd_mesh_v0001.json
│   └── hvd_latest.json
├── config.yaml
├── source_path.txt
├── prior_report.json
├── prior_diagnostics.json
└── train_summary.json
```

`normal_res.pt` and `materials_extra.pt` are loaded automatically by `render.py`, `relight.py`, and
`evaluate.py`. HVD mesh paths in the JSON metadata are stored relative to the `hvd/` folder so a
checkpoint can be moved without changing numeric contents. Released model archives are provided
separately from the source repository with a `CHECKPOINTS.md` manifest.
