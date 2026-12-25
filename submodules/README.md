# Submodules and external components

Third-party source code is not redistributed in this repository. The public implementation depends
on the upstream **IRGS** repository pinned at commit `c484710`.

## IRGS checkout

```bash
cd IR-HGP
git clone https://github.com/LogosIntelligenceLab/IRGS.git submodules/IRGS
cd submodules/IRGS && git checkout c484710
```

Build the components used by IR-HGP and the IRGS baseline according to the upstream instructions:

```bash
# From IR-HGP/submodules/IRGS
pip install submodules/diff-surfel-rasterization submodules/simple-knn
pip install submodules/raytracing

# OptiX surfel tracer (CMake + Python package)
cd submodules/surfel_tracer
rm -rf ./build && mkdir build && cd build
cmake .. && make
cd ../../
pip install submodules/surfel_tracer
cd ../..
```

`IRGS_ROOT` must point to this checkout and `PYTHONPATH` must include both `IRGS_ROOT` and the
IR-HGP repository root (see `scripts/install.sh` and the README). IRGS provides:

- `scene/`, `utils/`, `gaussian_renderer/`: baseline scene handling, renderer, and camera utilities.
- `diff_surfel_rasterization` (`submodules/diff-surfel-rasterization`): 2DGS rasterizer.
- `surfel_tracer` (`submodules/surfel_tracer`): OptiX Gaussian ray tracer with dynamic feature
  dimensions (used for normal residual and clearcoat features).
- `raytracing` (`submodules/raytracing`): triangle-mesh BVH tracer used by the Ref-Gaussian geometry
  stage and HVD.
- `lpipsPyTorch/`: LPIPS wrapper imported from `IRGS_ROOT`.
- `train_refgaussian.py`: stage-1 Ref-Gaussian geometry initialization.

## Additional external packages

- **nvdiffrast 0.3.1** (separate install):
  ```bash
  git clone https://github.com/NVlabs/nvdiffrast.git /path/to/nvdiffrast
  cd /path/to/nvdiffrast && git checkout tags/v0.3.1 && pip install .
  ```
- **LuxDiT** (optional public illumination-prior backend, not needed for rendering with released
  checkpoints): see the README (`Public Illumination Prior`) and the `v1.0.0` release `CHECKPOINTS.md`.

See `THIRD_PARTY_NOTICES.md` for license and redistribution notes. No third-party licenses are
accepted on the user's behalf.
