"""Multi-resolution HDR environment light.

E_total(w) = exp( logE_base(w) + Up(delta_low)(w) + delta_high(w) )
  * base: frozen log radiance initialised from a reference environment / prior / checkpoint.
  * delta_low  [64,128,3]:  smooth low/mid-frequency residual (bilinear upsampled).
  * delta_high [H,W,3]:     full-resolution high-frequency / local peak residual.
Low-frequency stability is enforced by a pooled anchor to base in the trainer.
Cubemap mips used by indirect/local reflection are refreshed from the effective
environment; direct queries always evaluate the effective latent grid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from scene.light import EnvLight, pixel_grid, latlong_to_cubemap, cubemap_mip, ru


class MultiScaleEnvironment(EnvLight):
    def __init__(self, log_base, max_res=256, low_height=64, activation="exp"):
        H, W = int(log_base.shape[0]), int(log_base.shape[1])
        super().__init__(path=None, device="cuda", resolution=[H, W], max_res=max_res,
                         min_res=8, min_roughness=0.08, max_roughness=0.5,
                         activation=activation, init_value=1.0)
        self.base = nn.Parameter(torch.as_tensor(log_base, device="cuda", dtype=torch.float32).contiguous().clone(), requires_grad=False)
        self.env_log0 = self.base.detach().clone()
        self.low_height = int(low_height)
        self.delta_low = nn.Parameter(torch.zeros(self.low_height, 2 * self.low_height, 3,
                                                  device="cuda", dtype=torch.float32))
        self.delta_high = nn.Parameter(torch.zeros(H, W, 3, device="cuda", dtype=torch.float32))
        self.transform = None
        self.refresh_cubemaps()
        self.update_pdf()

    def effective_log(self):
        H, W = self.base.shape[:2]
        low_up = F.interpolate(self.delta_low.permute(2, 0, 1)[None], size=(H, W),
                               mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        return self.base + low_up + self.delta_high

    def effective_env(self):
        return self.activation(self.effective_log()).clamp_min(0.0)

    def refresh_cubemaps(self):
        with torch.no_grad():
            eff = self.effective_log().detach().contiguous()
            self.base_mip = latlong_to_cubemap(eff, [self.max_res, self.max_res], self.device)
            self.specular = [self.base_mip]
            while self.specular[-1].shape[1] > self.min_res:
                self.specular += [cubemap_mip.apply(self.specular[-1])]
            self.diffuse = ru.diffuse_cubemap(self.specular[-1])
            for idx in range(len(self.specular) - 1):
                roughness = (idx / max(1, len(self.specular) - 2)) * (self.max_roughness - self.min_roughness) + self.min_roughness
                self.specular[idx] = ru.specular_cubemap(self.specular[idx], roughness, 0.99)
            self.specular[-1] = ru.specular_cubemap(self.specular[-1], 1.0, 0.99)

    def update_pdf(self):
        with torch.no_grad():
            Y = pixel_grid(self.base.shape[1], self.base.shape[0])[..., 1]
            e = self.effective_env()
            self._pdf = torch.max(e, dim=-1)[0] * torch.sin(Y * torch.pi)
            self._pdf = self._pdf / self._pdf.sum().clamp_min(1e-12)

    def __call__(self, l, mode="pure_env", roughness=None):
        prefix = l.shape[:-1]
        if len(prefix) != 3:
            l = l.reshape(1, 1, -1, l.shape[-1])
            if self.transform is not None:
                l = l @ self.transform.T
            if roughness is not None:
                roughness = roughness.reshape(1, 1, -1, 1)
        if mode == "diffuse":
            light = dr_texture(self.diffuse[None, ...], l.contiguous(), filter_mode="linear", boundary_mode="cube")
        elif mode == "pure_env":
            uv = torch.cat([
                (torch.atan2(l[..., :1], -l[..., 2:3]).nan_to_num() / (2.0 * torch.pi) + 0.5),
                torch.acos(l[..., 1:2].clamp(-1.0 + 1e-6, 1.0 - 1e-6)) / torch.pi,
            ], dim=-1).clamp(0, 1)
            base_eff = self.effective_log()
            light = dr_texture(base_eff[None, ...], uv, filter_mode="linear")
        else:
            miplevel = self.get_mip(roughness)
            light = dr_texture(self.specular[0][None, ...], l,
                               mip=[m[None, ...] for m in self.specular[1:]],
                               mip_level_bias=miplevel[..., 0],
                               filter_mode="linear-mipmap-linear", boundary_mode="cube")
        light = light.view(*prefix, -1)
        return self.activation(light).clamp_min(0.0)

    def set_residual(self, delta_low, delta_high):
        with torch.no_grad():
            self.delta_low.data.copy_(torch.as_tensor(delta_low, dtype=torch.float32, device="cuda"))
            self.delta_high.data.copy_(torch.as_tensor(delta_high, dtype=torch.float32, device="cuda"))
        self.refresh_cubemaps(); self.update_pdf()

    def collapse_to_base_(self):
        """Write effective log env into frozen base (for compatibility map saving)."""
        with torch.no_grad():
            eff = self.effective_log().detach().contiguous()
            self.env_log0 = eff.clone()
            self.base.data.copy_(eff)
            self.delta_low.data.zero_(); self.delta_high.data.zero_()
        self.refresh_cubemaps(); self.update_pdf()


def dr_texture(base, uv, **kw):
    import nvdiffrast.torch as dr
    return dr.texture(base, uv, **kw)


MultiResEnv = MultiScaleEnvironment
