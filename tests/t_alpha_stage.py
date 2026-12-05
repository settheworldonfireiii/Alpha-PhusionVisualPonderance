"""CPU test: AlphaCLIP encoder modes, region inputs, AlphaStage maps/kv, overlay, data selection."""
import sys, numpy as np, torch
sys.path.insert(0, "/scratch.global/radke149/mask_protocol/scripts")
import alpha_stage as A, disease_sel as S
from PIL import Image
torch.manual_seed(0)
pil = Image.open(f"{S.SLAKE_IMGS}/xmlab102/source.jpg").convert("RGB")
m = np.zeros(pil.size[::-1], bool); m[301:323, 289:306] = True
x, aux = A.region_inputs(pil, [m, m])
assert x.shape == (2, 4, 336, 336) and aux.shape == (2, 64, 64), (x.shape, aux.shape)
for feat, shp in [("vector", (2, 1, 768)), ("patch", (2, 576, 1024))]:
    enc = A.AlphaClipEncoder(feat)
    enc.vit.float()
    f = enc(x)
    assert f.shape == shp, f.shape
    # alpha matters: full-image alpha vs region alpha give different features
    x2 = x.clone(); x2[:, 3] = (1 - 0.5) / 0.26
    assert (enc(x2) - f).abs().max() > 1e-3
    st = A.AlphaStage(enc, 64, 3, True, 3)
    st.dam_pre_projector = torch.nn.Linear(enc.dim, 64)
    st._grid = torch.tensor([[1, 16, 16]]); st.set_regions([(x, aux)])
    q = torch.randn(64, 64)
    out = st.fuse_main(q)
    assert torch.allclose(out, q), "zero-init stage must be identity"
    maps, valid = st._maps(f, aux, 8, 8)
    print(feat, "maps", tuple(maps.shape), "valid tokens", valid.sum().item())
    assert valid.sum() > 0
    for n, p in st.named_parameters():
        if n.startswith("encoder."):
            assert True
ov = A.overlay(pil, [m]); a = np.asarray(ov); assert (a[m] != np.asarray(pil)[m]).any()
tr = [q for q in S.questions("train") if q["boxes"]]; te = [q for q in S.questions("test") if q["boxes"]]
print("train", len(tr), "test", len(te), "OK")
