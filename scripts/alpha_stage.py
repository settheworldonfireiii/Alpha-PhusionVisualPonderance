"""Test 6 (user 02/12): AlphaCLIP region features plugged into ClinFusion-8B like DINOv2/DAM (one more CaSL stage).

- AlphaCLIP ViT-L/14@336 (grit-20m, 4 epochs; SunzeY/AlphaCLIP), image encoder only, NO text. Input = RGB + alpha
  channel = the Medical-SAM3 mask (box-prompted). Frozen.
- Two feature modes (flag --alpha-feat):
    vector: AlphaCLIP's image embedding (CLS -> ln_post -> proj, 768-d), one vector per region. On the Qwen token grid
            the vector is the key/value at every token the region's mask touches (local 3x3 cross-attn, as DAM).
    patch : penultimate-layer patch tokens (24 x 24 x 1024, LLaVA convention), resized onto the Qwen token grid
            (as DAM 'full' mode).
- Stage = DamStage layout (dam_stage.py): pre-projector Linear(in_dim -> ViT hid) + local cross-attn + 3 deepstack
  cross-attns + FFNs + learned null key, zero-init outputs (step 0 = exactly ClinFusion). Only this stage is trained;
  ClinFusion and AlphaCLIP stay frozen (no LoRA unless --lora).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import resize as tensor_resize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dam_stage as D  # noqa: E402

ALPHA_REPO = "/scratch.global/radke149/rad3d/repos/AlphaCLIP/alpha_clip"
ALPHA_CKPT = "/scratch.global/radke149/rad3d/ckpt/alphaclip/clip_l14_336_grit_20m_4xe.pth"
RES, GRID = 336, 24
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
AUX = 64  # mask grid kept for the 'vector' mode validity map


class AlphaClipEncoder(nn.Module):
    def __init__(self, feat, trainable=False):
        super().__init__()
        self.trainable = trainable  # False: test 6 (frozen). True: grid 70 (user 03/12: trained like DAM)
        sys.path.insert(0, ALPHA_REPO)
        import model as alpha_model  # AlphaCLIP's alpha_clip/model.py (the package __init__ needs pkg_resources)
        self.vit = alpha_model.VisionTransformer(RES, 14, 1024, 24, 16, 768)
        self.vit.load_state_dict(torch.load(ALPHA_CKPT, map_location="cpu"))
        self.vit.eval().requires_grad_(trainable)
        self.mode = feat
        self.dim = 768 if feat == "vector" else 1024
        self.mean, self.std = CLIP_MEAN, CLIP_STD

    def train(self, mode=True):  # always eval mode (CLIP has no dropout); trained or not is set by requires_grad
        return super().train(False)

    def forward(self, x, chunk=4):
        """x [R, 4, 336, 336] -> vector: [R, 1, 768]; patch: [R, 576, 1024]."""
        if not self.trainable:
            with torch.no_grad():
                return self._enc(x)
        if not torch.is_grad_enabled():
            return self._enc(x)
        from torch.utils.checkpoint import checkpoint  # as DamRegionEncoder: checkpoint each chunk of regions
        return torch.cat([checkpoint(self._enc, x[i:i + chunk], use_reentrant=False) for i in range(0, len(x), chunk)])

    def _enc(self, x):
        v = self.vit
        dt = v.conv1.weight.dtype
        x = x.to(dt)
        h = v.conv1(x[:, :3]) + v.conv1_alpha(x[:, 3:])
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(dt) + torch.zeros(h.shape[0], 1, h.shape[-1], dtype=dt, device=h.device)
        h = v.ln_pre(torch.cat([cls, h], 1) + v.positional_embedding.to(dt)).permute(1, 0, 2)
        if self.mode == "vector":
            h = v.transformer(h).permute(1, 0, 2)
            return (v.ln_post(h[:, 0]) @ v.proj)[:, None]
        for blk in list(v.transformer.resblocks)[:-1]:
            h = blk(h)
        return h.permute(1, 0, 2)[:, 1:]


FEAT = "vector"  # set by attach_alpha; medsig / both (user 15/12): inputs prepared by medsig_stage.py


def region_inputs(pil, masks):
    if FEAT in ("medsig", "both"):
        import medsig_stage
        return medsig_stage.region_inputs(FEAT, pil, masks)
    return alpha_region_inputs(pil, masks)


def alpha_region_inputs(pil, masks):
    """pil RGB, masks: list of HxW bool. -> (x [R,4,336,336], aux [R,64,64]) or (None, None)."""
    if not masks:
        return None, None
    a = np.asarray(pil.convert("RGB").resize((RES, RES), Image.BICUBIC), np.float32) / 255.0
    img = torch.from_numpy(((a - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1).copy())
    xs, aux = [], []
    for m in masks:
        mi = Image.fromarray(m.astype(np.uint8) * 255)
        al = np.asarray(mi.resize((RES, RES), Image.NEAREST), np.float32) / 255.0
        xs.append(torch.cat([img, torch.from_numpy((al - 0.5) / 0.26)[None]]))  # AlphaCLIP README mask_transform
        aux.append(torch.from_numpy(np.asarray(mi.resize((AUX, AUX), Image.BOX), np.float32) / 255.0))
    return torch.stack(xs), torch.stack(aux)


class AlphaStage(D.DamStage):
    def __init__(self, encoder, hid, local_field, use_ffn, n_deep=3):
        super().__init__(encoder, hid, local_field, use_ffn, n_deep)
        self.in_dim = encoder.dim
        self.dam_pre_projector = nn.Linear(self.in_dim, hid)

    def _maps(self, feats, aux, h, w):
        R = feats.shape[0]
        feats = feats.float()
        if self.mode == "patch":
            g = feats.transpose(1, 2).reshape(R, self.in_dim, GRID, GRID)
            return tensor_resize(g, [h, w], antialias=False), feats.new_ones(R, h, w)
        maps = feats[:, 0, :, None, None].expand(R, self.in_dim, h, w).contiguous()
        valid = F.adaptive_max_pool2d(aux.to(feats.device)[:, None], (h, w))[:, 0] > 0
        return maps, valid.to(feats.dtype)


def attach_alpha(llm, feat, trainable=False):
    vis = llm.model.visual
    assert "cascade" in vis.fusion_type and "cross_attn_local" in vis.fusion_type, vis.fusion_type
    global FEAT
    FEAT = feat
    if feat in ("medsig", "both"):  # user 15/12: MedSigLIP in place of / side by side with AlphaCLIP, always frozen
        import medsig_stage
        assert not trainable, "medsig / both: frozen encoders only"
        stage = medsig_stage.make(feat, vis); enc = stage.encoder
    else:
        enc = AlphaClipEncoder(feat, trainable)
        stage = AlphaStage(enc, vis.original_enc_hid_size, vis.local_field, vis.use_ffn, len(vis.deepstack_fusion_projector))
    dev = next(vis.parameters()).device
    stage = stage.to(device=dev, dtype=torch.float32)
    if not trainable:  # frozen: bf16 weights; trained: fp32 master weights under bf16 autocast (as DAM)
        (enc.vit if hasattr(enc, "vit") else enc).to(torch.bfloat16)
    vis.dam_stage = stage  # same attribute name as DAM, so the hooks and save/load code are shared
    vis.fusion_projector = D._MainHook(stage, vis.fusion_projector)
    vis.deepstack_fusion_projector = nn.ModuleList(
        [D._DeepHook(stage, p, i) for i, p in enumerate(vis.deepstack_fusion_projector)])
    base = type(vis)

    def forward(self, pixel_values, grid_thw, **kw):
        self.dam_stage._grid = grid_thw
        return base.forward(self, pixel_values, grid_thw, **kw)

    vis.__class__ = type("AlphaQwen3VL_VisionWrapper", (base,), {"forward": forward})
    return stage


# ----------------------------------------------------------------------------------------------------------------- #
# data
# ----------------------------------------------------------------------------------------------------------------- #
BOXMASK = f"{D.PROC}/boxmask_orig"


def masks_for(q, size, boxmask_dir=BOXMASK):
    """The Medical-SAM3 box-prompted masks of the question's selected disease boxes, resized to size=(W,H);
    empty masks dropped. size=None: native size."""
    z = np.load(f"{boxmask_dir}/{q['image']}.npz")["masks"]
    out = []
    for i in q["box_idx"]:
        m = z[i]
        if size is not None and m.shape[::-1] != tuple(size):
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
        if m.any():
            out.append(m)
    return out


def overlay(pil, masks, color=(255, 0, 0), alpha=0.4):
    """Test 5: the original image with the masks laid over it (semi-transparent fill + 1-px contour)."""
    a = np.asarray(pil.convert("RGB"), np.float32).copy()
    if masks:
        u = np.any(np.stack(masks), 0)
        a[u] = (1 - alpha) * a[u] + alpha * np.array(color, np.float32)
        er = u.copy()
        er[1:, :] &= u[:-1, :]; er[:-1, :] &= u[1:, :]; er[:, 1:] &= u[:, :-1]; er[:, :-1] &= u[:, 1:]
        a[u & ~er] = color
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))
