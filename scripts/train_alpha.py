"""Test 7 (user 03/12): the same with DAM's region encoder (DAM-3B vision tower, image + mask channel, cut before
DAM's LLM: NO text) in place of AlphaCLIP: --encoder dam [--dam-mode full|focal]. Same masks, questions, stage layout
(dam_stage.DamStage), same frozen encoder and frozen ClinFusion, same training: only the stage is trained.

Test 6 (user 02/12): train ONLY the AlphaCLIP stage (pre-projector + cross-attentions + FFNs + null key) of
ClinFusion-8B; ClinFusion and AlphaCLIP frozen, no LoRA (--lora adds one, for the later fallback the user named).
Env: envs/slake-clinfusion, 1 GPU.

Data: SLAKE English train questions (all modalities) that get >= 1 disease box (disease_sel: disease named in the
question or generic disease word); masks = Medical-SAM3 box-only prompt (data/slake_proc/boxmask_orig); other
questions ignored. Image = SLAKE source.jpg; target = SLAKE answer after the MediX-protocol prompt.

python scripts/train_alpha.py --out runs/alpha_vector --alpha-feat vector
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha_stage as A  # noqa: E402
import disease_sel as S  # noqa: E402
import train_dam_lora as T  # noqa: E402


import dam_stage as D  # noqa: E402


class BoxSet(torch.utils.data.Dataset):
    def __init__(self, rows, image_of, boxmask_dir, dam=None):
        """dam = None: AlphaCLIP inputs; else (mode, mean, std): DAM inputs."""
        self.rows, self.image_of, self.bm, self.dam = rows, image_of, boxmask_dir, dam

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        q = self.rows[i]
        pil = self.image_of(q)
        masks = A.masks_for(q, pil.size, self.bm)
        x, aux = A.region_inputs(pil, masks) if self.dam is None else D.region_inputs(pil, masks, *self.dam)
        return {"q": q, "pil": pil, "x": x, "boxes": aux, "nreg": len(masks)}


def build(feat, lora=False, lora_r=64, lora_alpha=128, encoder="alpha", dam_mode="full"):
    llm, proc, dev = T.load_clinfusion()
    if feat == "none":
        stage = None
    elif encoder == "dam":
        stage = D.attach_dam(llm, dam_mode)
    else:
        stage = A.attach_alpha(llm, feat)
    for p in llm.parameters():
        p.requires_grad_(False)
    if lora:
        T.add_lora(llm, argparse.Namespace(lora_r=lora_r, lora_alpha=lora_alpha))
    return llm, proc, dev, stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", choices=["alpha", "dam"], default="alpha")
    ap.add_argument("--dam-mode", choices=["full", "focal"], default="full", help="--encoder dam")
    ap.add_argument("--alpha-feat", choices=["vector", "patch"], default="vector", help="--encoder alpha")
    ap.add_argument("--boxmask-dir", default=A.BOXMASK)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr-stage", type=float, default=1e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    llm, proc, dev, stage = build(a.alpha_feat, a.lora, a.lora_r, a.lora_alpha, a.encoder, a.dam_mode)
    for n, p in stage.named_parameters():
        p.requires_grad_(not n.startswith("encoder."))
    llm.eval()
    stage.train()
    lm = llm.model.language_model
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.train()
    llm.config.use_cache = False
    if not a.lora:  # no trainable param inside the LM: checkpointed blocks still need an input that requires grad
        llm.enable_input_require_grads()

    tr = T.trainable_named(llm)
    groups = {"lora": [p for n, p in tr.items() if "lora_" in n], "stage": [p for n, p in tr.items() if "lora_" not in n]}
    assert all(".dam_stage.encoder." not in n for n in tr), "the region encoder (AlphaCLIP / DAM) must stay frozen"
    print("trainable params:", {k: f"{sum(p.numel() for p in v) / 1e6:.1f}M" for k, v in groups.items()}, flush=True)
    lrs = {"lora": a.lr_lora, "stage": a.lr_stage}
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit([{"params": v, "lr": lrs[k], "base_lr": lrs[k]} for k, v in groups.items() if v],
                              betas=(0.9, 0.999), weight_decay=0.0)

    rows = [q for q in S.questions("train") if q["boxes"]]
    rows = [q for q in rows if A.masks_for(q, None, a.boxmask_dir)]  # drop questions whose masks are all empty
    if a.limit:
        rows = rows[:a.limit]
    ds = BoxSet(rows, T.source_image, a.boxmask_dir,
                None if a.encoder == "alpha" else (a.dam_mode, stage.encoder.mean, stage.encoder.std))
    hdr_ids = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True,
                                     collate_fn=lambda b: T.collate_train(b, proc, hdr_ids),
                                     generator=torch.Generator().manual_seed(a.seed), persistent_workers=True)
    total = math.ceil(len(dl) * a.epochs / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    print(f"{len(rows)} questions, {len(dl)} batches/epoch, {total} optimizer steps", flush=True)

    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    step, micro, t0, run_loss, run_n = 0, 0, time.time(), 0.0, 0
    done, epoch = False, 0
    params = list(tr.values())
    while not done:
        for enc, regions, nregs in dl:
            stage.set_regions(regions)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = llm(**T.model_inputs(enc, dev, llm))
            (out.loss / a.accum).backward()
            run_loss += out.loss.item(); run_n += 1; micro += 1
            if micro % a.accum:
                continue
            sc = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * sc
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == total:
                rec = {"step": step, "epoch": epoch, "loss": run_loss / run_n, "grad_norm": gn, "lr_scale": sc,
                       "sec": round(time.time() - t0), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                run_loss, run_n = 0.0, 0
            if step >= total:
                done = True
                break
        epoch += 1
    stage.set_regions(None)
    T.save_trainable(llm, os.path.join(a.out, "trainable.pt"), a)
    print(f"saved {a.out}/trainable.pt after {step} steps, {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
