# Third-party notices

This repository does not redistribute third-party source code, compiled extensions, model weights,
or datasets, with one narrow exception: the small IRGS-derived training/evaluation overlay under
`irhgp/native/irgs_overlay/` is a derivative of IRGS (commit `c484710`) and is distributed under the
Gaussian-Splatting research license; a complete copy of that license is provided in
`licenses/IRGS_LICENSE.txt`. Upstream components must be obtained and used under their own licenses.
Nothing in this repository grants an MIT or commercial license over third-party components.

- **IRGS** ([github.com/LogosIntelligenceLab/IRGS](https://github.com/LogosIntelligenceLab/IRGS), commit `c484710`, CVPR 2025):
  provides the 2D Gaussian rasterizer, OptiX surfel tracer, renderutils/raytracing, Ref-Gaussian
  geometry stage, and official IRGS baseline. IRGS and its submodules/derivatives inherit the
  Gaussian-Splatting research license (non-commercial research/evaluation; see upstream `LICENSE.md`,
  Inria/MPII terms) and upstream component notices. The upstream IRGS repository is not bundled
  here; only the small derivative overlay under `irhgp/native/irgs_overlay/` is included under the
  IRGS license (`licenses/IRGS_LICENSE.txt`).
- **2D Gaussian Splatting / 3D Gaussian Splatting / Diff-Gaussian-Rasterization / simple-knn /
  surfel_tracer / nvdiffrast / lpipsPyTorch**: external components used through the IRGS checkout
  or installed separately; see each upstream repository's license and attribution notices. Not
  bundled here.
- **Ref-Gaussian** ([github.com/fudan-zvg/ref-gaussian](https://github.com/fudan-zvg/ref-gaussian)):
  geometry initialization methodology integrated in IRGS `train_refgaussian.py`; see upstream terms.
- **ReCap RelightObj and `high_res_env_maps_1k`** ([github.com/jingzhi/ReCap](https://github.com/jingzhi/ReCap),
  CVPR 2025): benchmark data, paired relighting images, and HDR environment maps. Distributed under
  ReCap's upstream license (Gaussian-Splatting License / research-only terms) and dataset access
  terms. Not bundled here; download and use according to upstream instructions.
- **LuxDiT** ([github.com/nv-tlabs/LuxDiT](https://github.com/nv-tlabs/LuxDiT), weights
  [`nvidia/LuxDiT`](https://huggingface.co/nvidia/LuxDiT)): optional public offline illumination
  predictor under the NVIDIA OneWay Noncommercial License. Not bundled; weights must be obtained
  separately and users must accept the upstream license. LuxDiT is a public replacement prior and is
  not the original closed-source generative illumination model from the IR-HGP paper.
- **CogVideoX-5b-I2V** ([github.com/THUDM/CogVideoX](https://github.com/THUDM/CogVideoX), weights
  [`THUDM/CogVideoX-5b-I2V`](https://huggingface.co/THUDM/CogVideoX-5b-I2V)): dependency used by the
  external LuxDiT inference backend; see upstream license. Not bundled.
- **LPIPS** ([github.com/richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)),
  **PyTorch**, **torchvision**, **Open3D**, **trimesh**, **OpenCV**, **imageio**, **pyexr**,
  **Pillow**, and other Python packages: see their respective licenses.
- **Paper and supplementary material**: the CVPR 2026 paper/supplement are authored by the IR-HGP
  authors and subject to the publisher's terms; redistribution permission should be confirmed by the
  authors.

Figures and videos included in this repository were rendered with the public implementation on
ReCap RelightObj data. The IR-HGP source code and the released model checkpoints are provided for
non-commercial academic research use only.
