"""Equirectangular / sphere direction conventions.

Two conventions are kept deliberately separate and are tested against each other:

1. IRGS native EnvLight latlong convention (submodules/IRGS/scene/light.py and
   scene/gaussian_model.py::get_env_direction1):
       u = atan2(d_x, -d_z) / (2*pi) + 0.5,   v = acos(d_y) / pi
       d(u, v) = (sin(theta) sin(2*pi*u - pi), cos(theta), -sin(theta) cos(2*pi*u - pi))
   At (u=0.5, v=0.5) this is -Z; u increases toward +X; v=0 is +Y.

2. Public-prior canonical map convention (task specification):
       center (u=0.5, v=0.5) -> +Z
       right quarter (u=0.75, v=0.5) -> +X
       top (v=0) -> +Y
       d(u, v) = (sin(theta) sin(phi), cos(theta), sin(theta) cos(phi)),
       phi = 2*pi*(u - 0.5), theta = pi*v
   Note that this basis has determinant -1 when embedded with +Y up; it is
   therefore handled symbolically through `map_to_world` (an orthonormal 3x3
   matrix whose columns are the world-space directions of the prior map's local
   +X, +Y, +Z axes), never assumed to be a proper rotation.

`map_to_world` maps prior-map local directions to IRGS/Blender world directions:
    d_world = M @ d_local      (column vectors)
    d_local = M^T @ d_world    (row-vector form: d_local = d_world @ M)
"""
import math

import numpy as np
import torch

# Fixed IRGS world <-> latlong transform applied for Synthetic4Relight when scene.light_rotate is true.
# Stored explicitly here so training, resume, NVS and relighting use the same convention.
IRGS_ENV_ROTATION = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]


def irgs_native_directions(H, W=None, device="cpu", dtype=torch.float32):
    """World/local directions of IRGS EnvLight's native latlong texels (H x W x 3)."""
    if W is None:
        W = 2 * H
    gy = torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=device, dtype=dtype)
    gx = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device, dtype=dtype)
    gy2, gx2 = torch.meshgrid(gy, gx, indexing="ij")
    sintheta, costheta = torch.sin(gy2 * math.pi), torch.cos(gy2 * math.pi)
    sinphi, cosphi = torch.sin(gx2 * math.pi), torch.cos(gx2 * math.pi)
    return torch.stack((sintheta * sinphi, costheta, -sintheta * cosphi), dim=-1)


def canonical_directions(H, W=None, device="cpu", dtype=torch.float32):
    """World directions of the public-prior canonical latlong grid (H x W x 3)."""
    if W is None:
        W = 2 * H
    v = torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=device, dtype=dtype)
    u = torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=device, dtype=dtype)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    theta = vv * math.pi
    phi = (uu - 0.5) * 2.0 * math.pi
    st = torch.sin(theta)
    return torch.stack((st * torch.sin(phi), torch.cos(theta), st * torch.cos(phi)), dim=-1)


def dirs_to_uv_canonical(d):
    """Map unit directions (...,3) to (u, v) of the canonical convention, u in [0,1)."""
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u = (torch.atan2(d[..., 0], d[..., 2]) / (2.0 * math.pi) + 0.5) % 1.0
    v = torch.acos(d[..., 1].clamp(-1.0, 1.0)) / math.pi
    return u, v


def sample_equirect(img, dirs, map_to_world=None, wrap_u=True):
    """Bilinearly sample an equirectangular tensor `img` [H,W,C] in canonical convention.

    Args:
        img: torch.Tensor or np.ndarray [H,W,C] (C may be 1 or 3)
        dirs: torch.Tensor [...,3] unit directions in world space
        map_to_world: optional 3x3 whose columns are the world directions of the
            image's local +X,+Y,+Z axes (orthonormal basis; may have det=-1).
            None means the image is already in world-canonical convention (M=I).
    Returns:
        tensor [...,C] with same dtype/device as img (if img is ndarray, converted to tensor).
    """
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img)
    device = dirs.device
    img = img.to(device=device, dtype=torch.float32)
    H, W = img.shape[:2]
    shape = dirs.shape[:-1]
    d = dirs.reshape(-1, 3).float()
    if map_to_world is not None:
        M = torch.as_tensor(map_to_world, device=device, dtype=torch.float32)
        # d_world = M d_local  =>  row form d_local = d_world @ M
        d = d @ M
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u, v = dirs_to_uv_canonical(d)
    x = u * W - 0.5
    y = v * H - 0.5
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    tx = (x - x0).unsqueeze(-1)
    ty = (y - y0).unsqueeze(-1)
    x0 = x0.long()
    y0 = y0.long()

    def fetch(yy, xx):
        if wrap_u:
            xx = xx % W
        else:
            xx = xx.clamp(0, W - 1)
        yy = yy.clamp(0, H - 1)
        return img[yy, xx]

    c00 = fetch(y0, x0)
    c01 = fetch(y0, x0 + 1)
    c10 = fetch(y0 + 1, x0)
    c11 = fetch(y0 + 1, x0 + 1)
    out = (
        c00 * (1.0 - tx) * (1.0 - ty)
        + c01 * tx * (1.0 - ty)
        + c10 * (1.0 - tx) * ty
        + c11 * tx * ty
    )
    return out.reshape(*shape, img.shape[-1])


def rotate_equirect_world(img, deg, axis="y"):
    """Rotate the world-space light pattern of a canonical-convention map by `deg`.

    The returned map satisfies new(d_world) = old(R^T d_world), i.e. the light
    pattern is rigidly rotated by R (right-hand rule about +axis).
    """
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img)
    H, W = img.shape[:2]
    device = img.device
    dirs = canonical_directions(H, W, device=device)
    ang = math.radians(deg)
    c, s = math.cos(ang), math.sin(ang)
    if axis == "y":
        R = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device)
    elif axis == "x":
        R = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=device)
    elif axis == "z":
        R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device)
    else:
        raise ValueError(axis)
    # pull back: sample old at R^T d
    d_query = dirs.reshape(-1, 3) @ R  # row form: (R^T d)^T = d @ R
    return sample_equirect(img, d_query, map_to_world=None).reshape(H, W, img.shape[-1])


def solid_angle_weights_from_dirs(dirs):
    """Relative solid-angle weights sin(theta) for directions [... ,3]."""
    st = torch.sqrt(dirs[..., 0] ** 2 + dirs[..., 2] ** 2)
    return st


def spherical_mean_luminance(values, dirs, eps=1e-8):
    """Solid-angle weighted mean luminance of [...,3] values sampled on dirs."""
    lum = (0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]).clamp_min(0.0)
    w = solid_angle_weights_from_dirs(dirs)
    while w.dim() < lum.dim():
        w = w.unsqueeze(-1)
    return (lum * w).sum() / (w.sum().clamp_min(eps))


def map_to_world_from_c2w(c2w, center_axis="camera_forward", prior_center="+Z"):
    """Build `map_to_world` for single-image prior maps centered on the camera.

    Backend EXR maps produced by LuxDiT (hdr_merger) and DiffusionLight place the
    image's forward direction at the map center.  Under the canonical prior
    convention the map's local axes are (+X right, +Y up, +Z center/forward);
    a camera c2w (Blender/OpenGL: columns x_right, y_up, z_back) gives
        local +X -> c2w x-axis (camera right)
        local +Y -> c2w y-axis (camera up)
        local +Z -> camera forward = -c2w z-axis
    (det = -1, a valid orthonormal basis for the left-handed prior convention).

    If the backend uses the opposite center axis (+Z = backward), pass
    prior_center="+Z_backward" (equivalently center_axis="opengl") and local +Z
    maps to +c2w z-axis instead.
    """
    R = np.asarray(c2w, dtype=np.float32)[:3, :3]
    col_x = R[:, 0]
    col_y = R[:, 1]
    if prior_center == "+Z":
        col_z = -R[:, 2]  # camera forward (-Z in our canonical convention)
    elif prior_center == "+Z_opengl":
        col_z = R[:, 2]
    else:
        raise ValueError(prior_center)
    return np.stack([col_x, col_y, col_z], axis=1).astype(np.float32)
