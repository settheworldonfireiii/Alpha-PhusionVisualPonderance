"""DAM region stage for ClinFusion-8B (env: envs/slake-clinfusion).

User decisions (01/12):
  - DAM is only a region ENCODER: its LLM and mm_projector are dropped, we take its 1152-d SigLIP tokens.
  - It is plugged in like DINOv2/ConvNeXt: one more CaSL stage in Qwen3VL_VisionWrapper, after the existing cascade
    (DINOv2 -> ConvNeXt) and before fusion_projector / deepstack_fusion_projector:
        dam_pre_projector   Linear 1152 -> 4096 (as dinov2_pre_projector)
        cross_attn          local 3x3 cross-attention, Qwen tokens query DAM tokens (as dinov2_cross_attn)
        cross_attn_deepstack[3] + FFNs, same layout as ClinFusion's own stages
  - Two DAM modes: "full"  = whole image + mask channel, the 27x27 grid is resized onto the Qwen token grid;
                   "focal" = DAM's full+focal_crop input (context provider), the 27x27 crop grid is pasted back into
                             the crop box on the Qwen token grid (tokens outside the box are masked out).
  - One DAM pass per region; each Qwen token attends to its 3x3 neighbourhood in every region map plus one learned
    "null" key (so an image with no region is well defined).
  - New layers start at zero output (out_proj and last FFN linear zeroed): at step 0 the model is exactly ClinFusion.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import resize as tensor_resize

DAM_REPO = "/scratch.global/radke149/rad3d/repos/describe-anything"
DAM_SNAP = ("/scratch.global/radke149/fastdllm/hf_cache/hub/models--nvidia--DAM-3B/snapshots/"
            "0797bedd98d645cd021379a4661ee233da279bba")
DAM_SIZE = 384
DAM_GRID = 27  # SigLIP-so400m/14 at 384 px: 27 x 27 = 729 tokens ('cls_patch' keeps all of them, there is no CLS)
DAM_DIM = 1152


# ----------------------------------------------------------------------------------------------------------------- #
# DAM encoder (vision tower + context provider), cut before mm_projector
# ----------------------------------------------------------------------------------------------------------------- #
class DamRegionEncoder(nn.Module):
    def __init__(self, mode, snapshot=DAM_SNAP):
        super().__init__()
        sys.path.insert(0, DAM_REPO)
        from transformers import PretrainedConfig
        from dam.model.multimodal_encoder.builder import build_vision_tower, build_context_provider
        raw = json.load(open(f"{snapshot}/config.json"))
        cfg = PretrainedConfig(**raw)
        cfg.resume_path = snapshot
        cfg.model_dtype = "torch.float32"
        self.mode = mode
        self.vt = build_vision_tower(f"{snapshot}/vision_tower", cfg)
        # the context provider is only used by the focal mode (full mode = plain 4-channel vision tower)
        self.cp = build_context_provider(f"{snapshot}/context_provider", cfg) if mode == "focal" else None
        ip = self.vt.image_processor
        self.mean = np.array(ip.image_mean, np.float32)
        self.std = np.array(ip.image_std, np.float32)

    def _enc(self, x):
        full = self.vt(x[:, :4])
        if self.mode == "full":
            return full
        return self.cp(cimage_full_features=full, cimage_concatenated=x, vision_tower=self.vt)

    def forward(self, x, chunk=4):
        """x: [R, 4|8, 384, 384] -> [R, 729, 1152]. In training, each chunk of regions is checkpointed: one SigLIP
        pass keeps ~0.9 GB of activations, so 2 images x 8 regions x 2 passes (focal) would not fit otherwise."""
        if not (self.training and torch.is_grad_enabled()):
            return self._enc(x)
        from torch.utils.checkpoint import checkpoint
        return torch.cat([checkpoint(self._enc, x[i:i + chunk], use_reentrant=False) for i in range(0, len(x), chunk)])


# ----------------------------------------------------------------------------------------------------------------- #
# Region inputs (CPU side, in dataloader workers). Mirrors DAM's get_image_tensor / crop_image / process_image
# ('resize' aspect ratio, SigLIP normalisation, mask = channel 0 of the processed mask image).
# ----------------------------------------------------------------------------------------------------------------- #
def _norm_img(pil, mean, std):
    a = np.asarray(pil.convert("RGB").resize((DAM_SIZE, DAM_SIZE)), np.float32) / 255.0
    return torch.from_numpy(((a - mean) / std).transpose(2, 0, 1).copy())


def _norm_mask(m, mean, std):
    a = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).convert("RGB").resize((DAM_SIZE, DAM_SIZE)),
                   np.float32) / 255.0
    return torch.from_numpy(((a[..., 0] - mean[0]) / std[0])[None].copy())


def _focal_box(m, min_wh=48):
    """DAM's focal_crop box (describe_anything_model.crop_image), in pixels: x0, y0, x1, y1."""
    ys, xs = np.nonzero(m)
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    h, w = y1 - y0, x1 - x0
    xc, yc = x0 + w / 2, y0 + h / 2
    w, h = max(w, min_wh), max(h, min_wh)
    x0, y0 = int(xc - w / 2), int(yc - h / 2)
    H, W = m.shape
    return max(x0 - w, 0), max(y0 - h, 0), min(x0 + 2 * w, W), min(y0 + 2 * h, H)


def region_inputs(pil, masks, mode, mean, std):
    """pil: RGB image; masks: list of HxW bool arrays (same size as pil).
    Returns (x [R, 4|8, 384, 384] float32, boxes [R, 4] normalised x0 y0 x1 y1) or (None, None) when R = 0."""
    if not masks:
        return None, None
    img = _norm_img(pil, mean, std)
    W, H = pil.size
    xs, boxes = [], []
    for m in masks:
        full = torch.cat([img, _norm_mask(m, mean, std)])
        if mode == "full":
            xs.append(full)
            boxes.append([0.0, 0.0, 1.0, 1.0])
        else:
            x0, y0, x1, y1 = _focal_box(m)
            crop = pil.crop((x0, y0, x1, y1))
            xs.append(torch.cat([full, _norm_img(crop, mean, std), _norm_mask(m[y0:y1, x0:x1], mean, std)]))
            boxes.append([x0 / W, y0 / H, x1 / W, y1 / H])
    return torch.stack(xs), torch.tensor(boxes, dtype=torch.float32)


def select_masks(label_map, named_codes, regions, max_regions):
    """label_map: HxW uint8 class codes (0 = background) or None.
    regions='all': every structure in the map (largest first); 'named': only the structures the question names."""
    if label_map is None or regions == "none":  # 'none' (user 06/12): stage-only control without any region
        return []
    codes, counts = np.unique(label_map, return_counts=True)
    present = {int(c): int(n) for c, n in zip(codes, counts) if c != 0}
    if regions == "all":
        keep = sorted(present, key=lambda c: -present[c])
    else:
        keep = sorted((c for c in named_codes if c in present), key=lambda c: -present[c])
    return [label_map == c for c in keep[:max_regions]]


# ----------------------------------------------------------------------------------------------------------------- #
# CaSL stage
# ----------------------------------------------------------------------------------------------------------------- #
def _mha(hid):
    a = nn.MultiheadAttention(embed_dim=hid, num_heads=16, batch_first=True, dropout=0.1)
    nn.init.zeros_(a.out_proj.weight)
    nn.init.zeros_(a.out_proj.bias)
    return a


def _ffn(hid, use_ffn):
    if not use_ffn:
        return nn.Identity()
    f = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, hid * 4), nn.GELU(), nn.Linear(hid * 4, hid))
    nn.init.zeros_(f[-1].weight)
    nn.init.zeros_(f[-1].bias)
    return f


class DamStage(nn.Module):
    def __init__(self, encoder, hid, local_field, use_ffn, n_deep=3):
        super().__init__()
        self.encoder = encoder
        self.mode = encoder.mode
        self.hid, self.lf = hid, local_field
        self.dam_pre_projector = nn.Linear(DAM_DIM, hid)
        self.dam_cross_attn = _mha(hid)
        self.dam_cross_attn_deepstack = nn.ModuleList([_mha(hid) for _ in range(n_deep)])
        self.dam_ffn = _ffn(hid, use_ffn)
        self.dam_ffn_deepstack = nn.ModuleList([_ffn(hid, use_ffn) for _ in range(n_deep)])
        self.dam_null_kv = nn.Parameter(torch.zeros(1, hid))
        self._regions = None  # per image: (x [R,C,384,384] or None, boxes [R,4] or None); set before each forward
        self._grid = None
        self._kv = None

    def set_regions(self, regions):
        self._regions = regions

    def _maps(self, feats, boxes, h, w):
        """feats [R, 729, 1152] -> region maps [R, 1152, h, w] and validity [R, h, w] on the Qwen token grid."""
        R = feats.shape[0]
        g = feats.transpose(1, 2).reshape(R, DAM_DIM, DAM_GRID, DAM_GRID)
        if self.mode == "full":
            return tensor_resize(g, [h, w], antialias=False), feats.new_ones(R, h, w)
        maps, valid = feats.new_zeros(R, DAM_DIM, h, w), feats.new_zeros(R, h, w)
        for r in range(R):
            bx0, by0, bx1, by1 = boxes[r].tolist()
            tx0, ty0 = min(int(np.floor(bx0 * w)), w - 1), min(int(np.floor(by0 * h)), h - 1)
            tx1, ty1 = max(int(np.ceil(bx1 * w)), tx0 + 1), max(int(np.ceil(by1 * h)), ty0 + 1)
            maps[r, :, ty0:ty1, tx0:tx1] = tensor_resize(g[r], [ty1 - ty0, tx1 - tx0], antialias=False)
            valid[r, ty0:ty1, tx0:tx1] = 1
        return maps, valid

    def _build_kv(self, device, dtype):
        """Runs the DAM encoder on every region of the batch, then builds per image kv [h*w, 1+9R, hid] and the
        key padding mask [h*w, 1+9R] (True = ignore)."""
        xs = [x for x, _ in self._regions if x is not None]
        feats = self.encoder(torch.cat(xs).to(device)) if xs else None
        kvs, k = [], 0
        for (x, boxes), thw in zip(self._regions, self._grid):
            h, w = int(thw[-2]) // 2, int(thw[-1]) // 2
            null = self.dam_null_kv.to(dtype).expand(h * w, 1, self.hid)
            keep = torch.ones(h * w, 1, dtype=torch.bool, device=device)
            if x is None:
                kvs.append((null, ~keep))
                continue
            R = x.shape[0]
            maps, valid = self._maps(feats[k:k + R], boxes, h, w)
            k += R
            proj = self.dam_pre_projector(maps.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # [R, hid, h, w]
            lf = self.lf
            u = F.unfold(proj, kernel_size=lf, padding=lf // 2)  # [R, hid*lf*lf, h*w]
            u = u.reshape(R, self.hid, lf * lf, h * w).permute(3, 0, 2, 1).reshape(h * w, R * lf * lf, self.hid)
            v = F.unfold(valid[:, None].float(), kernel_size=lf, padding=lf // 2)  # [R, lf*lf, h*w]
            v = v.permute(2, 0, 1).reshape(h * w, R * lf * lf) > 0.5  # zero padding and outside-box keys masked
            kvs.append((torch.cat([null, u.to(dtype)], 1), ~torch.cat([keep, v], 1)))
        return kvs

    def _fuse(self, q, attn, ffn):
        out, s = [], 0
        for kv, pad in self._kv:
            n = kv.shape[0]
            qi = q[s:s + n].unsqueeze(1)
            a, _ = attn(query=qi, key=kv, value=kv, key_padding_mask=pad)
            qi = qi.squeeze(1) + a.squeeze(1)
            out.append(qi + ffn(qi))
            s += n
        assert s == q.shape[0], (s, q.shape)
        return torch.cat(out)

    def fuse_main(self, q):
        if self._regions is None:
            return q
        assert len(self._regions) == len(self._grid), "one region entry per image"
        self._kv = self._build_kv(q.device, q.dtype)
        return self._fuse(q, self.dam_cross_attn, self.dam_ffn)

    def fuse_deep(self, i, q):
        if self._regions is None:
            return q
        out = self._fuse(q, self.dam_cross_attn_deepstack[i], self.dam_ffn_deepstack[i])
        if i == len(self.dam_cross_attn_deepstack) - 1:
            self._kv = None
        return out


class _MainHook(nn.Module):
    """Replaces fusion_projector: DAM stage on the fused main tokens, then ClinFusion's projector."""
    def __init__(self, stage, proj):
        super().__init__()
        self.proj = proj
        self._stage = [stage]  # plain list: the stage is registered once, under visual.dam_stage

    def forward(self, x):
        return self.proj(self._stage[0].fuse_main(x))


class _DeepHook(nn.Module):
    def __init__(self, stage, proj, i):
        super().__init__()
        self.proj, self.i = proj, i
        self._stage = [stage]

    def forward(self, x):
        return self.proj(self._stage[0].fuse_deep(self.i, x))


def attach_dam(llm, mode, use_ffn=None):
    """Adds the DAM stage to a loaded ClinFusion MultiEnc_Qwen3VLForConditionalGeneration. Returns the stage.
    use_ffn=None: same as ClinFusion's own stages (its fusion_type has FFNs: 4 x 134M params)."""
    vis = llm.model.visual
    assert "cascade" in vis.fusion_type and "cross_attn_local" in vis.fusion_type, vis.fusion_type
    stage = DamStage(DamRegionEncoder(mode), vis.original_enc_hid_size, vis.local_field,
                     vis.use_ffn if use_ffn is None else use_ffn, len(vis.deepstack_fusion_projector))
    stage = stage.to(device=next(vis.parameters()).device, dtype=torch.float32)
    vis.dam_stage = stage
    vis.fusion_projector = _MainHook(stage, vis.fusion_projector)
    vis.deepstack_fusion_projector = nn.ModuleList(
        [_DeepHook(stage, p, i) for i, p in enumerate(vis.deepstack_fusion_projector)])
    base = type(vis)

    def forward(self, pixel_values, grid_thw, **kw):
        self.dam_stage._grid = grid_thw
        return base.forward(self, pixel_values, grid_thw, **kw)

    vis.__class__ = type("DamQwen3VL_VisionWrapper", (base,), {"forward": forward})
    return stage


# ----------------------------------------------------------------------------------------------------------------- #
# Data shared by training and eval
# ----------------------------------------------------------------------------------------------------------------- #
P = "/scratch.global/radke149/mask_protocol/data"
SLAKE_IMGS = f"{P}/slake/imgs"
PROC = f"{P}/slake_proc"
MEDIX_ITEMS = "/scratch.global/radke149/slake_compare/slake_results/medix_items.jsonl"


def qdir():
    """m97b (user 09/12): SLAKE_QDIR overrides the questions directory (filtered rows, own named_codes / has_gt_mask)."""
    return os.environ.get("SLAKE_QDIR") or PROC


def load_questions(split):
    """English SLAKE questions, X-ray excluded (user: 'ignorer les radios')."""
    return [q for q in map(json.loads, open(f"{qdir()}/questions_{split}.jsonl")) if q["modality"] != "X-Ray"]


def _coin(img, seed):
    import hashlib
    return int(hashlib.sha1(f"{seed}:{img}".encode()).hexdigest(), 16) % 2 == 0


def label_map_for(img, split, src, pred_dir, has_gt, seed=0):
    """Mask source for one image. gt: SLAKE masks; pred: Medical-SAM3 (fine-tuned) label maps; mix: per-image coin
    (fixed by seed) between gt and pred, pred whenever the image has no GT mask."""
    if src == "mix":
        src = "gt" if (has_gt and _coin(img, seed)) else "pred"
    gt_dir = os.environ.get("SLAKE_GTDIR") or f"{PROC}/gt"  # m97b (user 09/12): GT-box -> Medical-SAM3 label maps
    path = f"{gt_dir}/{img}.png" if src == "gt" else f"{pred_dir}/{split}/{img}.png"
    if src == "gt" and not has_gt:
        return None
    assert os.path.exists(path), f"missing mask file {path}"
    return np.array(Image.open(path))


def fit_map(lm, size):
    if lm is None or lm.shape[::-1] == tuple(size):
        return lm
    return np.array(Image.fromarray(lm).resize(size, Image.NEAREST))
