"""User 15/12: MedSigLIP region stage, (1) in place of AlphaCLIP (--alpha-feat medsig), (2) side by side with AlphaCLIP
(--alpha-feat both). Everything else (cross-attentions, FFNs, null key, zero-init, recipe, masks) = test 6.

- MedSigLIP = google/medsiglip-448 (SigLIP So400m/14, 448 px, 32 x 32 tokens, 1152-d), image encoder only, frozen.
- MedSigLIP has NO mask input (AlphaCLIP has one). Region vector = average of its output patch tokens weighted by the
  fraction of each 14-px patch covered by the mask. One vector per region, placed on the Qwen tokens the mask touches,
  exactly like AlphaCLIP's vector mode (same footprint map, AlphaStage._maps).
- both = PARALLEL: each region gives 9 AlphaCLIP keys and 9 MedSigLIP keys (two input projections, 768 -> hid and
  1152 -> hid) to the SAME cross-attentions; not two successive stages (that would double the trained parameters).
Inputs are packed flat per region so that the shared code (torch.cat over regions) needs no change.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import alpha_stage as A

MS_ID = "google/medsiglip-448"
MS_RES, MS_GRID, MS_DIM = 448, 32, 1152
N_RGB = 3 * MS_RES * MS_RES
N_MS = N_RGB + MS_GRID * MS_GRID
N_AL = 4 * A.RES * A.RES
FEATS = ("medsig", "both")


def load_medsig():
    from transformers import SiglipVisionModel
    if os.environ.get("MEDSIG_RANDOM") == "1":  # code test only: random weights, same architecture
        from transformers import SiglipVisionConfig
        return SiglipVisionModel(SiglipVisionConfig(hidden_size=MS_DIM, intermediate_size=4304, num_hidden_layers=27,
                                                    num_attention_heads=16, image_size=MS_RES, patch_size=14))
    m = SiglipVisionModel.from_pretrained(MS_ID, torch_dtype=torch.float32)
    c = m.config
    assert (c.hidden_size, c.image_size, c.patch_size) == (MS_DIM, MS_RES, 14), c
    return m


class MedSigEncoder(nn.Module):
    trainable, mode, dim = False, "vector", MS_DIM
    mean, std = np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32)

    def __init__(self):
        super().__init__()
        self.vit = load_medsig().eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        """x [R, N_MS] (flat RGB + 32x32 mask coverage) -> [R, 1, 1152]."""
        rgb, cov = x[:, :N_RGB], x[:, N_RGB:]
        out, tok = [], None
        for r in range(len(x)):  # regions of one image share the same RGB: encode it once
            if r == 0 or not torch.equal(rgb[r], rgb[r - 1]):
                im = rgb[r].reshape(1, 3, MS_RES, MS_RES).to(next(self.vit.parameters()).dtype)
                tok = self.vit(pixel_values=im).last_hidden_state[0].float()
            with torch.autocast(x.device.type, enabled=False):  # pooling in fp32
                w = cov[r].float()
                out.append((w @ tok) / w.sum().clamp_min(1e-6))
        return torch.stack(out)[:, None]


class BothEncoder(nn.Module):
    trainable, mode = False, "vector"
    mean, std = A.CLIP_MEAN, A.CLIP_STD

    def __init__(self):
        super().__init__()
        self.alpha = A.AlphaClipEncoder("vector")
        self.medsig = MedSigEncoder()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        a = self.alpha(x[:, :N_AL].reshape(-1, 4, A.RES, A.RES))
        return torch.cat([a.float(), self.medsig(x[:, N_AL:])], -1)  # [R, 1, 768 + 1152]


def medsig_inputs(pil, masks):
    a = np.asarray(pil.convert("RGB").resize((MS_RES, MS_RES), Image.BILINEAR), np.float32) / 255.0
    rgb = torch.from_numpy(((a - 0.5) / 0.5).transpose(2, 0, 1).copy()).flatten()
    return torch.stack([torch.cat([rgb, F.adaptive_avg_pool2d(
        torch.from_numpy(np.ascontiguousarray(m).astype(np.float32))[None, None], MS_GRID).flatten()]) for m in masks])


def region_inputs(feat, pil, masks):
    """Same contract as alpha_stage.region_inputs: (x, footprint maps) or (None, None)."""
    if not masks:
        return None, None
    xa, aux = A.alpha_region_inputs(pil, masks)  # aux: the footprint maps of test 6, unchanged
    xm = medsig_inputs(pil, masks)
    return (xm if feat == "medsig" else torch.cat([xa.flatten(1), xm], 1)), aux


class BothStage(A.AlphaStage):
    """AlphaStage whose keys hold, per region, the AlphaCLIP map then the MedSigLIP map."""

    def __init__(self, encoder, hid, local_field, use_ffn, n_deep=3):
        A.D.DamStage.__init__(self, encoder, hid, local_field, use_ffn, n_deep)
        self.in_dim = 768
        self.dam_pre_projector = nn.Linear(768, hid)
        self.dam_pre_projector_ms = nn.Linear(MS_DIM, hid)

    def _build_kv(self, device, dtype):
        feats = None
        xs = [x for x, _ in self._regions if x is not None]
        if xs:
            feats = self.encoder(torch.cat(xs).to(device)).float()
        kvs, k, lf = [], 0, self.lf
        for (x, aux), thw in zip(self._regions, self._grid):
            h, w = int(thw[-2]) // 2, int(thw[-1]) // 2
            ks = [self.dam_null_kv.to(dtype).expand(h * w, 1, self.hid)]
            keep = [torch.ones(h * w, 1, dtype=torch.bool, device=device)]
            if x is not None:
                R = x.shape[0]
                f = feats[k:k + R]; k += R
                valid = (F.adaptive_max_pool2d(aux.to(device)[:, None], (h, w)) > 0).float()
                v = F.unfold(valid, kernel_size=lf, padding=lf // 2)
                v = v.permute(2, 0, 1).reshape(h * w, R * lf * lf) > 0.5
                for proj, part in ((self.dam_pre_projector, f[:, 0, :768]), (self.dam_pre_projector_ms, f[:, 0, 768:])):
                    m = proj(part)[:, :, None, None].expand(R, self.hid, h, w).contiguous()
                    u = F.unfold(m, kernel_size=lf, padding=lf // 2).reshape(R, self.hid, lf * lf, h * w)
                    ks.append(u.permute(3, 0, 2, 1).reshape(h * w, R * lf * lf, self.hid).to(dtype)); keep.append(v)
            kvs.append((torch.cat(ks, 1), ~torch.cat(keep, 1)))
        return kvs


def make(feat, vis):
    args = (vis.original_enc_hid_size, vis.local_field, vis.use_ffn, len(vis.deepstack_fusion_projector))
    return A.AlphaStage(MedSigEncoder(), *args) if feat == "medsig" else BothStage(BothEncoder(), *args)
