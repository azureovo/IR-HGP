# Reproducibility notes

## Environment

- Linux, Python 3.8, PyTorch 2.0.1+cu118, CUDA 11.8, OptiX 7.x runtime.
- Reference hardware: one NVIDIA RTX 3090 24 GB; the protocol runs each model on a single GPU.
- External IRGS checkout pinned at commit `c484710`, with the rasterizer, OptiX surfel tracer,
  raytracing, and Ref-Gaussian geometry stage built as described in `submodules/README.md`.
- nvdiffrast 0.3.1 installed separately (see `docs/MODELS.md`).
- LuxDiT reference prior uses a separate compatible Python environment and externally obtained
  public weights (see `docs/MODELS.md`).

## Data and splits

- Use `scripts/prepare_aboutdata.py` to reorganize the official ReCap RelightObj hierarchy into the
  per-object, per-light `AboutData` layout expected by this code.
- Use `scripts/prepare_data.py` to build 180 train / 20 held-out validation / 200 test splits per
  object. Splits pair fireplace validation frames with relighting **train** frames for fixed
  validation; test images/transforms are never used for model selection.
- Geometry initialization must come from train-split-only Ref-Gaussian checkpoints. In the released
  protocol, geometry is trained on the 180 training views for each object.
- Random seed is 0 by default in `configs/default.yaml`.

## Commands

See the README sections Installation, Dataset Preparation, Public Illumination Prior, Training,
Rendering and Relighting, and Evaluation, as well as `scripts/install.sh`, `scripts/run_pipeline.sh`,
and `scripts/run_benchmark.sh`.

## Notes on the public release

- Released model checkpoints include the full inference state (`point_cloud.ply`, environment map,
  normal residual, clearcoat parameters, HVD mesh, and metadata) and are evaluated on the ReCap
  RelightObj benchmark with the public implementation. They follow the public setting and are not
  the exact paper dataset/models; numerical results therefore differ from the paper tables.
- The original generative illumination prior is not included. The public prior interface uses
  LuxDiT as a replaceable backend; the provided calibration record is
  `docs/luxdit_basis_calibration.json`.
