"""Equivalence check of the OOM opt-ins (CF_SHARD/CF_CHUNK_ATTN/CF_ANSWER_LOGITS) on small-image questions:
same loss and same region-stage gradient as the original path, dropout off (eval), with a smaller chunk to force slicing."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_alpha as TA, train_dam_lora as T, alpha_stage as A
Q = "/scratch.global/radke149/mask_protocol/data/maskq/medreg_r2t/gtbox"
from PIL import Image
rows = [r for r in map(json.loads, open(f"{Q}/questions_train.jsonl")) if r["boxes"]]
rows = [r for r in rows if (lambda s: s[0] * s[1])(Image.open(r["path"]).size) < 400_000][:3]
llm, proc, dev, stage = TA.build("vector")
TA._ChunkMHA.CH = int(os.environ.get("CHECK_CH", "2048"))
llm.eval(); stage.eval()
for p in stage.parameters():
    p.requires_grad_(True)
for p in stage.encoder.parameters():
    p.requires_grad_(False)
hdr = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
ds = TA.BoxSet(rows, TA.maskq_image, f"{Q}/masks")
mods = [m for m in llm.model.visual.modules() if isinstance(m, (TA._ChunkMHA, TA._CkptSeq))]
orig = {m: (torch.nn.MultiheadAttention if isinstance(m, TA._ChunkMHA) else torch.nn.Sequential) for m in mods}
new = {m: type(m) for m in mods}
def run(opt, ans=None, only=None):
    ans = opt if ans is None else ans
    for m in mods:
        on = opt and (only is None or (callable(only) and not isinstance(only, type) and only(m)) or (isinstance(only, type) and issubclass(new[m], only)))
        m.__class__ = new[m] if on else orig[m]
    enc, regions, _ = T.collate_train([ds[0]], proc, hdr)
    stage.set_regions(regions)
    stage.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inp = T.model_inputs(enc, dev, llm)
        out = TA.answer_loss(llm, inp) if ans else llm(**inp)
    out.loss.backward(); lv = out.loss.item(); del out; torch.cuda.empty_cache()
    g = torch.cat([p.grad.flatten().float().cpu() for p in stage.parameters() if p.grad is not None])
    return lv, g
def cmp(a, b):
    a, b = a.double(), b.double()
    return {"cos": round((a @ b / a.norm() / b.norm()).item(), 6), "rel": round(((a - b).norm() / a.norm()).item(), 4)}
print("n mha", sum(new[m] is TA._ChunkMHA for m in mods), "n seq", sum(new[m] is TA._CkptSeq for m in mods), flush=True)
for m in mods:
    if new[m] is TA._ChunkMHA:
        print("seq", [n for n, x in llm.named_modules() if x is m][0], any(p.requires_grad for p in m.parameters()))
for i in range(len(rows)):
    ds.rows = rows[i:i + 1]
    st = set(map(id, stage.modules()))
    l0, g0 = run(False); lm_, gm = run(True, False, lambda m: new[m] is TA._ChunkMHA and id(m) in st)
    ls_, gs = run(True, False, lambda m: new[m] is TA._ChunkMHA and id(m) not in st)
    with torch.no_grad():
        pass
    print(json.dumps({"q": i, "loss": {"orig": l0, "stage_mha_only": lm_, "clinfusion_mha_only": ls_},
                      "orig_vs_stage": cmp(g0, gm), "orig_vs_clinfusion": cmp(g0, gs)}), flush=True)
