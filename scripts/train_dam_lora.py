"""LoRA training of ClinFusion-8B on SLAKE CT/MRI (English train, X-ray excluded), with or without the DAM stage.
Env: envs/slake-clinfusion, 1 GPU (A40/L40S 48 GB).

Trainable: LoRA on the language model (q k v o gate up down), and with --dam: the DAM stage (pre-projector,
cross-attentions, FFNs, null key) + the DAM encoder (vision tower, + context provider in focal mode), all trained by
ClinFusion's answer loss. Everything else (Qwen ViT, DINOv2, ConvNeXt, existing fusion, LLM base) frozen.
Precision: frozen model bf16; trainable params fp32 under bf16 autocast; AdamW 8-bit (bitsandbytes) states.
Target = the SLAKE answer after the MediX-protocol prompt (raw question, image first, no system prompt).

Grid (PLAN.md): --train-src {gt,pred,mix} x --regions {all,named} x --dam-mode {full,focal}; control: --no-dam.
User 03/12: same grid with AlphaCLIP in place of DAM (--encoder alpha, --alpha-feat vector as test 6; no focal mode),
AlphaCLIP encoder TRAINED like DAM (lr --lr-dam), same stage layout, same LoRA.

python scripts/train_dam_lora.py --out runs/dam_gt_all_full --train-src gt --regions all --dam-mode full
python scripts/train_dam_lora.py --out runs/nodam --no-dam
"""
import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dam_stage as D  # noqa: E402

W = "/scratch.global/radke149/slake_compare"
LORA_TARGET = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def load_clinfusion():
    """ClinFusion-8B through its own adapter (same loader as every SLAKE number), on cuda:LOCAL_RANK."""
    spec = importlib.util.spec_from_file_location("slake_compare", f"{W}/slake_compare.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    a = argparse.Namespace(clin_root=f"{W}/ClinFusion")
    ad = sc.clin_model(a, max_new_tokens=2048).model_adapter
    return ad.llm, ad.processor, ad.device


def shard_llm(llm):
    """Opt-in (CF_SHARD=1, user 11/12 'fixe toutes les OOM ... avec plusieurs GPU'): same model, same weights, same
    inputs; only placement changes. The whole vision side (Qwen3-VL ViT + DINOv2/ConvNeXt fusion, and the region stage
    attached to it, so call this AFTER attaching it) stays alone on the first visible GPU, where the large-image OOMs happened; the language model
    is split over the other visible GPUs (accelerate hooks move activations between devices)."""
    from accelerate import dispatch_model
    n = torch.cuda.device_count()
    layers = llm.model.language_model.layers
    per = -(-len(layers) // (n - 1))
    dm = {"model.visual": 0, "model.language_model.embed_tokens": 1, "model.language_model.rotary_emb": 1,
          "model.language_model.norm": n - 1, "lm_head": n - 1}
    if n == 2:  # one LM GPU cannot also hold the full-sequence logits of a large image: head on the vision GPU
        dm["model.language_model.norm"] = dm["lm_head"] = 0
    for i in range(len(layers)):
        dm[f"model.language_model.layers.{i}"] = 1 + i // per
    named = dict(llm.named_children()), dict(llm.model.named_children()), dict(llm.model.language_model.named_children())
    missing = [k for k in named[2] if f"model.language_model.{k}" not in dm and k != "layers"]
    missing += [k for k in named[1] if k not in ("visual", "language_model")]
    missing += [k for k in named[0] if k not in ("model", "lm_head")]
    assert not missing, f"unplaced modules: {missing}"
    dispatch_model(llm, device_map=dm, main_device="cuda:0")
    print(f"[CF_SHARD] vision on cuda:0, {len(layers)} LM layers over cuda:1..{n - 1}", flush=True)


def build_model(args):
    llm, proc, dev = load_clinfusion()
    if not args.dam:
        return llm, proc, dev, None
    if getattr(args, "encoder", "dam") == "alpha":
        import alpha_stage as A
        stage = A.attach_alpha(llm, getattr(args, "alpha_feat", "vector"), trainable=getattr(args, "alpha_trainable", True))
    else:
        stage = D.attach_dam(llm, args.dam_mode, None if args.dam_ffn else False)
    return llm, proc, dev, stage


def add_lora(llm, args):
    from peft import LoraConfig, inject_adapter_in_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGET,
                     bias="none")
    inject_adapter_in_model(cfg, llm)
    for n, p in llm.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()


def trainable_named(llm):
    return {n: p for n, p in llm.named_parameters() if p.requires_grad}


def save_trainable(llm, path, args):
    sd = {n: p.detach().to(torch.bfloat16).cpu() for n, p in trainable_named(llm).items()}
    torch.save(sd, path)
    json.dump(vars(args), open(os.path.join(os.path.dirname(path), "args.json"), "w"), indent=1)


def load_trainable(llm, path):
    sd = torch.load(path, map_location="cpu")
    own = dict(llm.named_parameters())
    missing = [n for n in sd if n not in own]
    assert not missing, f"{len(missing)} saved params not in model, e.g. {missing[:3]}"
    with torch.no_grad():
        for n, t in sd.items():
            own[n].copy_(t.to(own[n].dtype))
    return len(sd)


class Slake(torch.utils.data.Dataset):
    """rows: question dicts; image_of(row) -> PIL; masks from label_map_for(src)."""

    def __init__(self, rows, split, src, args, image_of, mean_std):
        self.rows, self.split, self.src, self.a = rows, split, src, args
        self.image_of, (self.mean, self.std) = image_of, mean_std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        q = self.rows[i]
        pil = self.image_of(q)
        x = boxes = None
        nreg = 0
        if self.a.dam:
            lm = D.label_map_for(q["image"], self.split, self.src, self.a.pred_dir, q["has_gt_mask"], self.a.mix_seed)
            masks = D.select_masks(D.fit_map(lm, pil.size), q["named_codes"], self.a.regions, self.a.max_regions)
            masks = [m for m in masks if m.any()]
            if getattr(self.a, "encoder", "dam") == "alpha":
                import alpha_stage as A
                x, boxes = A.region_inputs(pil, masks)  # boxes = AlphaCLIP validity maps (AlphaStage._maps)
            else:
                x, boxes = D.region_inputs(pil, masks, self.a.dam_mode, self.mean, self.std)
            nreg = len(masks)
        return {"q": q, "pil": pil, "x": x, "boxes": boxes, "nreg": nreg}


def source_image(q):
    if "path" in q:  # opt-in by data (user 13/12, LoRA control on VQA-RAD / PathVQA rows): explicit image path
        return Image.open(q["path"]).convert("RGB")
    return Image.open(f"{D.SLAKE_IMGS}/{q['image']}/source.jpg").convert("RGB")


def prompt_text(proc, question):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
                                    tokenize=False, add_generation_prompt=True)


def collate_train(batch, proc, hdr_ids):
    tok = proc.tokenizer
    texts = [prompt_text(proc, b["q"]["question"]) + b["q"]["answer"] + "<|im_end|>" for b in batch]
    tok.padding_side = "right"
    enc = proc(text=texts, images=[[b["pil"]] for b in batch], padding=True, return_tensors="pt")
    ids = enc["input_ids"]
    labels = torch.full_like(ids, -100)
    for r in range(ids.shape[0]):
        row = ids[r].tolist()
        # last "<|im_start|>assistant\n": the answer starts right after it
        st = max(j for j in range(len(row) - len(hdr_ids) + 1) if row[j:j + len(hdr_ids)] == hdr_ids) + len(hdr_ids)
        n = int(enc["attention_mask"][r].sum())
        labels[r, st:n] = ids[r, st:n]
    enc["labels"] = labels
    return enc, [(b["x"], b["boxes"]) for b in batch], [b["nreg"] for b in batch]


def model_inputs(enc, dev, llm):
    import inspect
    names = set(inspect.signature(llm.forward).parameters)
    return {k: v.to(dev) for k, v in enc.items() if k in names and torch.is_tensor(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-dam", dest="dam", action="store_false")
    ap.add_argument("--train-src", choices=["gt", "pred", "mix"], default="gt")
    ap.add_argument("--regions", choices=["all", "named", "none"], default="all")
    ap.add_argument("--dam-mode", choices=["full", "focal"], default="full")
    ap.add_argument("--encoder", choices=["dam", "alpha"], default="dam", help="region encoder of the stage")
    ap.add_argument("--alpha-feat", choices=["vector", "patch", "medsig", "both"], default="vector", help="--encoder alpha")
    ap.add_argument("--pred-dir", default=f"{D.PROC}/pred_ft")
    ap.add_argument("--mix-seed", type=int, default=0)
    ap.add_argument("--max-regions", type=int, default=8)
    ap.add_argument("--no-lora", dest="lora", action="store_false",
                    help="user 06/12: no LoRA on the LLM (ClinFusion frozen), as in test 6")
    ap.add_argument("--freeze-alpha", dest="alpha_trainable", action="store_false",
                    help="user 06/12: AlphaCLIP encoder frozen, as in test 6 (only the stage is trained)")
    ap.add_argument("--no-dam-ffn", dest="dam_ffn", action="store_false",
                    help="DAM stage without FFNs (ClinFusion's stages have them); only if memory runs out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-stage", type=float, default=1e-4)
    ap.add_argument("--lr-dam", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many optimizer steps")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N questions")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    llm, proc, dev, stage = build_model(a)
    for p in llm.parameters():
        p.requires_grad_(False)
    if a.lora:
        add_lora(llm, a)
    if stage is not None:
        for n, p in stage.named_parameters():
            frozen_enc = n.startswith("encoder.") and not getattr(stage.encoder, "trainable", True)
            p.requires_grad_(not frozen_enc)
    llm.eval()  # frozen parts keep eval behaviour (ClinFusion's encoder dropout etc.)
    if stage is not None:
        stage.train()
    llm.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.model.language_model.train()  # checkpointing is only active in train mode; no dropout in Qwen3 LM layers
    llm.config.use_cache = False

    tr = trainable_named(llm)
    groups = {"lora": [], "stage": [], "dam": []}
    for n, p in tr.items():
        groups["lora" if "lora_" in n else "dam" if ".dam_stage.encoder." in n else "stage"].append(p)
    lrs = {"lora": a.lr_lora, "stage": a.lr_stage, "dam": a.lr_dam}
    counts = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    print("trainable params:", {k: f"{v / 1e6:.1f}M" for k, v in counts.items()}, flush=True)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit([{"params": v, "lr": lrs[k], "base_lr": lrs[k]} for k, v in groups.items() if v],
                              betas=(0.9, 0.999), weight_decay=0.0)

    rows = D.load_questions("train")
    if a.limit:
        rows = rows[:a.limit]
    ms = (stage.encoder.mean, stage.encoder.std) if stage is not None else (None, None)
    ds = Slake(rows, "train", a.train_src, a, source_image, ms)
    hdr_ids = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True,
                                     collate_fn=lambda b: collate_train(b, proc, hdr_ids),
                                     generator=torch.Generator().manual_seed(a.seed), persistent_workers=True)
    total = math.ceil(len(dl) * a.epochs / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    print(f"{len(rows)} questions, {len(dl)} batches/epoch, {total} optimizer steps", flush=True)
    answer_loss = None
    if os.environ.get("CF_ANSWER_LOGITS") == "1":  # opt-in 15/12 (OOM fix): same loss, logits only at answer positions
        from train_alpha import answer_loss

    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    step, micro, t0, run_loss, run_n, nreg_sum = 0, 0, time.time(), 0.0, 0, 0
    done = False
    epoch = 0
    while not done:
        for enc, regions, nregs in dl:
            if stage is not None:
                stage.set_regions(regions)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = answer_loss(llm, model_inputs(enc, dev, llm)) if answer_loss else llm(**model_inputs(enc, dev, llm))
            (out.loss / a.accum).backward()
            run_loss += out.loss.item(); run_n += 1; nreg_sum += sum(nregs)
            micro += 1
            if micro % a.accum:
                continue
            lr_scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale
            gn = torch.nn.utils.clip_grad_norm_(list(tr.values()), 1.0).item()
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                rec = {"step": step, "epoch": epoch, "loss": run_loss / run_n, "grad_norm": gn, "lr_scale": lr_scale,
                       "regions_per_q": nreg_sum / max(1, run_n * a.bs), "sec": round(time.time() - t0),
                       "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                run_loss, run_n, nreg_sum = 0.0, 0, 0
            if step >= total:
                done = True
                break
        epoch += 1
    if stage is not None:
        stage.set_regions(None)
    save_trainable(llm, os.path.join(a.out, "trainable.pt"), a)
    print(f"saved {a.out}/trainable.pt after {step} steps, {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
