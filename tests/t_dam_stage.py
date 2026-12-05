"""CPU test of dam_stage.py (no ClinFusion weights): real DAM encoder + real SLAKE masks, small fake hidden size.
Checks: region inputs, encoder shapes, zero-init identity, focal box pasting/masking, gradient reaches DAM encoder,
and the label alignment of train_dam_lora.collate_train's rule with the Qwen3-VL chat template."""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "/scratch.global/radke149/mask_protocol/scripts")
import dam_stage as D
from PIL import Image

torch.manual_seed(0)
q = [r for r in D.load_questions("train") if r["has_gt_mask"] and len(r["named_codes"]) > 0][0]
pil = Image.open(f"{D.SLAKE_IMGS}/{q['image']}/source.jpg").convert("RGB")
for src in ("gt", "mix"):
    lm = D.label_map_for(q["image"], "train", src if src == "gt" else "gt", None, True)
print("image", q["image"], pil.size, "codes", np.unique(lm).tolist(), "named", q["named_codes"], flush=True)

for mode in ("full", "focal"):
    t = time.time()
    enc = D.DamRegionEncoder(mode)
    masks = D.select_masks(D.fit_map(lm, pil.size), q["named_codes"], "all", 3)
    x, boxes = D.region_inputs(pil, masks, mode, enc.mean, enc.std)
    print(mode, "inputs", tuple(x.shape), "boxes", boxes.numpy().round(2).tolist(), f"{time.time()-t:.0f}s", flush=True)
    hid = 64
    st = D.DamStage(enc, hid, 3, True)
    grid = torch.tensor([[1, 32, 32], [1, 24, 40]])
    n = 16 * 16 + 12 * 20
    st._grid = grid
    st.set_regions([(x, boxes), (None, None)])
    qm = torch.randn(n, hid)
    st.eval()
    with torch.no_grad():
        out = st.fuse_main(qm)
        deep = [st.fuse_deep(i, torch.randn(n, hid)) for i in range(3)]
    assert torch.equal(out, qm), "zero-init stage must be the identity"
    kv, pad = st.encoder and (None, None)
    print(mode, "identity at init OK", flush=True)
    # kv structure
    with torch.no_grad():
        kvs = st._build_kv(qm.device, qm.dtype)
    (kv0, pad0), (kv1, pad1) = kvs
    R = x.shape[0]
    assert kv0.shape == (256, 1 + 9 * R, hid) and pad0.shape == (256, 1 + 9 * R), (kv0.shape, pad0.shape)
    assert kv1.shape == (240, 1, hid) and not pad1.any()
    assert not pad0[:, 0].any(), "null key never masked"
    if mode == "full":
        centre = pad0.view(16, 16, -1)[1:-1, 1:-1, 1:]
        assert not centre.any(), "full mode: interior keys all valid"
    else:
        frac = (~pad0[:, 1:]).float().mean().item()
        print("focal: valid key fraction", round(frac, 3), flush=True)
        assert 0 < frac < 1
    # gradient reaches the DAM encoder (training mode, checkpointed chunks)
    st.train()
    for m in [st.dam_cross_attn, *st.dam_cross_attn_deepstack]:
        torch.nn.init.normal_(m.out_proj.weight, std=0.02)
    st.set_regions([(x, boxes), (None, None)])
    t = time.time()
    out = st.fuse_main(qm)
    out = sum(st.fuse_deep(i, out) for i in range(3))
    out.pow(2).mean().backward()
    g_vt = sum(p.grad.abs().sum().item() for p in enc.vt.parameters() if p.grad is not None)
    g_cp = sum(p.grad.abs().sum().item() for p in enc.cp.parameters() if p.grad is not None) if enc.cp else None
    g_pp = st.dam_pre_projector.weight.grad.abs().sum().item()
    print(mode, f"grad |vt| {g_vt:.3g} |cp| {g_cp} |pre_proj| {g_pp:.3g}  fwd+bwd {time.time()-t:.0f}s", flush=True)
    assert g_vt > 0 and g_pp > 0 and (g_cp is None or g_cp > 0)
    del enc, st

# labels: same rule as collate_train, Qwen3-VL-8B-Instruct template
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/scratch.global/radke149/slake_compare/ClinFusion/cache/models/Qwen3-VL-8B-Instruct")
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q["question"]}]}]
pt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
full = pt + q["answer"] + "<|im_end|>"
ids = tok(full, add_special_tokens=False)["input_ids"]
hdr = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
st_ = max(j for j in range(len(ids) - len(hdr) + 1) if ids[j:j + len(hdr)] == hdr) + len(hdr)
print("prompt tail:", repr(pt[-60:]))
print("label text:", repr(tok.decode(ids[st_:])), "answer:", repr(q["answer"]))
assert tok.decode(ids[st_:]) == q["answer"] + "<|im_end|>"
print("ALL OK")
