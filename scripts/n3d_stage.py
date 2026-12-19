"""N3-d (several candidate boxes per question): the region stage with rank and detector-score features.

Region feature = AlphaCLIP vector (768-d, frozen encoder, as test 6)
               + rank embedding  nn.Embedding(8, 768), zero-init   (rank 0 = highest detector score of the question)
               + score projection nn.Linear(1, 768), zero-init     (raw detector confidence)
added BEFORE the stage's pre-projector (AlphaStage._maps receives the sum). Everything else is AlphaStage / DamStage
unchanged: same pre-projector, local 3x3 cross-attentions, deepstack cross-attentions, FFNs, null key, zero-init outputs,
so at step 0 the model is exactly ClinFusion (and, at the same seed, the shared stage weights start identical to the
top-1 stage: the two new modules are created after them).

Data path (no existing module is changed):
  masks_for(q, size, dir) -> MaskList  (a list of HxW bool masks + aligned .ranks / .scores read from the per-question npz)
  region_inputs(pil, masks) -> (x [R,4,336,336], RegionMeta(aux [R,64,64], rank [R], score [R]))
The RegionMeta travels in the slot DamStage already passes untouched from set_regions() to _maps() (the 'boxes' / 'aux'
element of each (x, aux) pair), so train_dam_lora.collate_train and eval_box.gen carry it without modification.
install() points alpha_stage.AlphaStage / masks_for / region_inputs at the N3-d versions inside the calling process only
(n3d_train.py, n3d_gen.py); files on disk are not modified.
"""
import os
import sys
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha_stage as A  # noqa: E402

N_RANK = 8  # = the cap on regions per question


class RegionMeta(NamedTuple):
    aux: torch.Tensor    # [R, 64, 64] mask coverage grid (AlphaStage validity map input)
    rank: torch.Tensor   # [R] int64, 0 = highest detector score among the question's kept candidates
    score: torch.Tensor  # [R] float32, raw detector confidence


class N3dStage(A.AlphaStage):
    """AlphaStage + rank embedding + score projection, added to the region vector before dam_pre_projector."""

    def __init__(self, encoder, hid, local_field, use_ffn, n_deep=3):
        super().__init__(encoder, hid, local_field, use_ffn, n_deep)
        assert self.mode == "vector", "N3-d uses the AlphaCLIP vector mode only"
        self.n3d_rank_embed = nn.Embedding(N_RANK, self.in_dim)
        self.n3d_score_proj = nn.Linear(1, self.in_dim)
        nn.init.zeros_(self.n3d_rank_embed.weight)
        nn.init.zeros_(self.n3d_score_proj.weight)
        nn.init.zeros_(self.n3d_score_proj.bias)

    def region_bias(self, rank, score):
        """[R] ranks, [R] scores -> [R, in_dim] added to the AlphaCLIP vectors."""
        dev = self.n3d_rank_embed.weight.device
        r = rank.to(dev).long()
        if r.numel() and (int(r.min()) < 0 or int(r.max()) >= N_RANK):
            raise ValueError(f"rank outside [0, {N_RANK - 1}]: {r.tolist()}")
        s = score.to(dev).float()[:, None]
        return self.n3d_rank_embed(r).float() + self.n3d_score_proj(s).float()

    def _maps(self, feats, meta, h, w):
        if not isinstance(meta, RegionMeta):
            raise TypeError(f"N3dStage expects RegionMeta region data, got {type(meta).__name__} "
                            "(rank / score not passed through: use n3d_stage.region_inputs)")
        R = feats.shape[0]
        assert meta.rank.shape[0] == R and meta.score.shape[0] == R, (R, meta.rank.shape, meta.score.shape)
        feats = feats.float() + self.region_bias(meta.rank, meta.score)[:, None, :]
        return super()._maps(feats, meta.aux, h, w)


class MaskList(list):
    """HxW bool masks (a plain list for any caller) + aligned candidate ranks and detector scores."""

    def __init__(self, masks=(), ranks=(), scores=()):
        super().__init__(masks)
        self.ranks, self.scores = list(ranks), list(scores)


def masks_for(q, size, boxmask_dir):
    """Masks of the question's kept candidates (per-question npz written by n3d_data.py assemble: masks [R,H,W] in rank
    order, ranks [R], scores [R]); resized to size=(W,H) unless None; a mask emptied by the resize is dropped TOGETHER
    with its rank and score (the remaining ranks keep their values)."""
    z = np.load(f"{boxmask_dir}/{q['image']}.npz")
    M, rk, sc = z["masks"], z["ranks"], z["scores"]
    out = MaskList()
    for i in q["box_idx"]:
        m = M[i]
        if size is not None and m.shape[::-1] != tuple(size):
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
        if m.any():
            out.append(m)
            out.ranks.append(int(rk[i]))
            out.scores.append(float(sc[i]))
    return out


def region_inputs(pil, masks):
    """(x [R,4,336,336], RegionMeta) or (None, None) when there is no region."""
    assert A.FEAT == "vector", A.FEAT
    if not masks:
        return None, None
    if not isinstance(masks, MaskList) or not (len(masks) == len(masks.ranks) == len(masks.scores)):
        raise TypeError("region_inputs needs the MaskList returned by n3d_stage.masks_for")
    x, aux = A.alpha_region_inputs(pil, list(masks))
    return x, RegionMeta(aux, torch.tensor(masks.ranks, dtype=torch.long), torch.tensor(masks.scores, dtype=torch.float32))


def install():
    """In this process only: alpha_stage.attach_alpha builds N3dStage, and alpha_stage.masks_for / region_inputs return
    the rank / score data (used by train_alpha.build and eval_box.gen, which look these names up at call time)."""
    if getattr(A, "_n3d_installed", False):
        return
    A._n3d_orig = {"AlphaStage": A.AlphaStage, "masks_for": A.masks_for, "region_inputs": A.region_inputs}
    A.AlphaStage = N3dStage
    A.masks_for = masks_for
    A.region_inputs = region_inputs
    A._n3d_installed = True
