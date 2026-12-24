"""Lightweight camera and split loader (no eager full ray buffers, no IRGS Scene)."""
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.general_utils import PILtoTorch
from utils.graphics_utils import getWorld2View2, getProjectionMatrix, focal2fov, fov2focal


class Camera:
    def __init__(self, R, T, FoVx, FoVy, image, mask=None, image_name="", uid=0,
                 data_device="cuda", image_path=""):
        self.uid = uid
        self.colmap_id = uid
        self.R_np = np.asarray(R, dtype=np.float32)
        self.T_np = np.asarray(T, dtype=np.float32)
        self.FoVx = float(FoVx)
        self.FoVy = float(FoVy)
        self.image_name = image_name
        self.image_path = image_path
        self.data_device = torch.device(data_device)
        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = int(self.original_image.shape[2])
        self.image_height = int(self.original_image.shape[1])
        self.mask = mask.to(self.data_device) if mask is not None else None
        self.gt_alpha_mask = None
        self.zfar = 100.0
        self.znear = 0.01
        self.world_view_transform = torch.tensor(
            getWorld2View2(self.R_np, self.T_np, np.zeros(3), 1.0)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(
            znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(
            self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.R = torch.tensor(self.R_np, dtype=torch.float32, device="cuda")
        self.T = torch.tensor(self.T_np, dtype=torch.float32, device="cuda")
        self.c2w = self.world_view_transform.transpose(0, 1).inverse()
        self._rays = None
        self._rays_n = None
        self.width = self.image_width
        self.height = self.image_height

    def _make_rays(self):
        if self._rays is None:
            v, u = torch.meshgrid(torch.arange(self.image_height, device="cuda"),
                                  torch.arange(self.image_width, device="cuda"), indexing="ij")
            fx = self.image_width / (2 * math.tan(self.FoVx * 0.5))
            fy = self.image_height / (2 * math.tan(self.FoVy * 0.5))
            rdc = torch.stack([(u - self.image_width / 2 + 0.5) / fx,
                               (v - self.image_height / 2 + 0.5) / fy,
                               torch.ones_like(u, dtype=torch.float32)], dim=-1).reshape(-1, 3)
            rays = (rdc @ self.world_view_transform[:3, :3].T).reshape(self.image_height, self.image_width, 3)
            self._rays = rays
            self._rays_n = F.normalize(rays, dim=-1)
        return self._rays, self._rays_n

    @property
    def rays_d_hw_unnormalized(self):
        return self._make_rays()[0]

    @property
    def rays_d_hw(self):
        return self._make_rays()[1]

    def get_rays(self):
        r, rn = self._make_rays()
        rr = r.reshape(-1, 3)
        return self.camera_center[None].expand_as(rr), self._rays_n.reshape(-1, 3)

    def get_rays_rgb(self):
        return self.original_image.permute(1, 2, 0).reshape(-1, 3)


def load_cameras_from_transforms(source_path, transforms_file, dataset_ns, max_views=0):
    if transforms_file is None:
        transforms_file = os.path.join(source_path, "transforms_test.json")
    if not os.path.isabs(transforms_file):
        transforms_file = os.path.join(source_path, transforms_file)
    if not os.path.exists(transforms_file):
        raise FileNotFoundError(transforms_file)
    contents = json.load(open(transforms_file))
    fovx = contents.get("camera_angle_x", None)
    if fovx is None:
        w = contents["w"]; fl_x = contents["fl_x"]
        fovx = 2 * math.atan(w / (2 * fl_x))
    frames = contents["frames"]
    if max_views > 0 and len(frames) > max_views:
        idx = np.linspace(0, len(frames) - 1, max_views).round().astype(int).tolist()
        frames = [frames[i] for i in idx]
    cams = []
    for idx, frame in enumerate(frames):
        fp = frame["file_path"]
        if not os.path.isabs(fp):
            fp = os.path.join(source_path, fp)
        if not os.path.splitext(fp)[1]:
            fp = fp + ".png"
        if not os.path.exists(fp):
            print("[camera] missing", fp); continue
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1.0
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3]); T = w2c[:3, 3]
        im = Image.open(fp).convert("RGBA")
        arr = np.array(im, dtype=np.float32) / 255.0
        mask_np = arr[:, :, 3] > 0.5
        bg = np.array([1, 1, 1]) if getattr(dataset_ns, "white_background", False) else np.array([0, 0, 0])
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + bg * (1 - arr[:, :, 3:4])
        pil = Image.fromarray(np.array(rgb * 255.0, dtype=np.uint8), "RGB")
        ow, oh = pil.size
        res_arg = getattr(dataset_ns, "resolution", -1)
        if res_arg in (1, 2, 4, 8):
            sc = float(res_arg); res = (round(ow / sc), round(oh / sc))
        elif res_arg == -1:
            if ow > 1600:
                gd = ow / 1600.0; res = (int(ow / gd), int(oh / gd))
            else:
                res = (ow, oh)
        else:
            sc = ow / float(res_arg); res = (int(ow / sc), int(oh / sc))
        img_t = PILtoTorch(pil, res)
        if mask_np.shape[::-1] != res:
            mask_np = cv2.resize(mask_np.astype(np.float32), res).astype(bool)
        mask_t = torch.from_numpy(mask_np).bool().unsqueeze(0)
        fovy = focal2fov(fov2focal(fovx, img_t.shape[2]), img_t.shape[1])
        cams.append(Camera(R=R, T=T, FoVx=fovx, FoVy=fovy, image=img_t, mask=mask_t,
                             image_name=Path(fp).stem, uid=idx, image_path=fp))
    return cams
