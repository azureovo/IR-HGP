# Assets

Figures and videos in this directory come from two sources.

**Paper figures** (rendered from the CVPR 2026 camera-ready vector sources, © the authors):

- `teaser_paper.png` — paper Figure 1: environment-map recovery and novel-view synthesis on
  high-illumination scenes, compared with TensoIR, GS-IR, R3DG and DSDF.
- `pipeline_paper.png` — paper Figure 3: overview of HVD, GIFP and PARC.

**Public-implementation results** (generated from real evaluations of the released 10k checkpoints
with `scripts/make_assets.py` and `scripts/render_videos.py`; no synthetic renders):

- `teaser.png` — ground truth | IRGS | IR-HGP across the four benchmark objects.
- `pipeline.png` — pipeline schematic of the public implementation.
- `multi_object_nvs.png` — novel-view synthesis on the 20-view test protocol.
- `multi_env_relighting.png` — relighting under unseen courtyard/forest environments.
- `highlight_comparison.png` — top-highlight crops vs IRGS.
- `material_decomposition.png` — albedo/roughness/metallic/clearcoat/normal maps.
- `environment_recovery.png` — recovered HDR environment maps (diagnostic only; GT never used as prior).
- `continuous_view.gif` / `.mp4` — 24-frame continuous novel-view render of the ficus model.
- `rotating_relight.gif` / `.mp4` — 24-frame continuous environment-rotation relighting.

The result figures and videos were produced by the public implementation on the ReCap RelightObj
benchmark and are not the paper's original figure set. Weights, datasets and full evaluation
materials are not part of the source tree; checkpoints are distributed with the
[`v1.0.0` release](https://github.com/azureovo/IR-HGP/releases/tag/v1.0.0).
