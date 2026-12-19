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
import torch.utils.checkpoint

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


def maskq_image(q):
    from PIL import Image
    return Image.open(q["path"]).convert("RGB")


class _ChunkMHA(torch.nn.MultiheadAttention):
    """nn.MultiheadAttention run over slices of the batch dimension. In ClinFusion's local cross-attention (and the
    region stage's) each image token is its own batch row (query [N, 1, D], key/value [N, k, D], batch_first), so rows
    are independent and slicing gives the same output; only the peak memory of one call drops. Weights are not
    returned (ClinFusion and the stage discard them)."""
    CH = 2048

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, **kw):
        n = query.shape[0]
        ckpt = torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())
        if os.environ.get("CF_CHUNK_DEBUG"):
            print("chunkmha n", n, "ckpt", ckpt, flush=True)
        if not self.batch_first or attn_mask is not None or (n <= self.CH and not ckpt):
            return super().forward(query, key, value, key_padding_mask=key_padding_mask, need_weights=need_weights,
                                   attn_mask=attn_mask, **kw)
        base = super(_ChunkMHA, self).forward

        def one(q, k, v, m):
            return base(q, k, v, key_padding_mask=m, need_weights=need_weights, **kw)[0]
        # trained module (the region stage): recompute each slice in backward instead of keeping its activations
        # (torch checkpoint restores the RNG state, so dropout masks are the same in the recomputation)
        out = []
        for i in range(0, n, self.CH):
            k_ = key[i:i + self.CH]  # keep key-is-value (and query-is-key) identity: PyTorch then packs the projections
            args = (k_ if query is key else query[i:i + self.CH], k_, k_ if value is key else value[i:i + self.CH],
                    None if key_padding_mask is None else key_padding_mask[i:i + self.CH])
            out.append(torch.utils.checkpoint.checkpoint(one, *args, use_reentrant=False) if ckpt else one(*args))
        return torch.cat(out), None


ANSWER_LOGITS = os.environ.get("CF_ANSWER_LOGITS") == "1"


def answer_loss(llm, inp):
    """Opt-in CF_ANSWER_LOGITS=1 (user 11/12 'fixe toutes les OOM'): the same loss as HF's ForCausalLMLoss (mean
    token cross-entropy in fp32 over the positions whose next-token label is not -100), but the vocabulary logits are
    computed only at those positions instead of at every position of the (image-heavy) sequence: a large image gives
    ~16k positions x 151k vocab = 9 GiB of logits, all but the answer's discarded by the loss."""
    import types
    labels = inp.pop("labels")
    nxt = labels[:, 1:]
    pos = torch.nonzero((nxt != -100).any(0)).squeeze(1)
    out = llm(**inp, logits_to_keep=pos.to(dev_of(llm)))
    tgt = nxt[:, pos].to(out.logits.device)
    loss = torch.nn.functional.cross_entropy(out.logits.float().flatten(0, 1), tgt.flatten(), ignore_index=-100)
    return types.SimpleNamespace(loss=loss, logits=out.logits)


def dev_of(llm):
    return llm.lm_head.weight.device


class _CkptSeq(torch.nn.Sequential):
    """Token-wise FFN (LayerNorm-Linear-GELU-Linear, no dropout) of the region stage or of ClinFusion's fusion.
    Trained (stage, grad on): recomputed in backward instead of keeping its activations over every image token.
    Otherwise, above ROWS tokens (only large images / batches of large images): run over slices of ROWS tokens
    (each token is independent). Below ROWS tokens and without grad: the original call, unchanged."""
    ROWS = 16384

    def forward(self, x):
        if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
            return torch.utils.checkpoint.checkpoint(super().forward, x, use_reentrant=False)
        if torch.is_grad_enabled() or x.shape[0] <= self.ROWS:
            return super().forward(x)
        return torch.cat([super(_CkptSeq, self).forward(x[i:i + self.ROWS]) for i in range(0, x.shape[0], self.ROWS)])


def chunk_vision_attn(llm):
    """Opt-in CF_CHUNK_ATTN=1 (user 11/12 'fixe toutes les OOM'): large-image OOMs are in these cross-attentions
    (and, in training, in the region stage's FFN activations)."""
    k = 0
    for m in llm.model.visual.modules():
        if type(m) is torch.nn.MultiheadAttention:
            m.__class__ = _ChunkMHA; k += 1
    vis = llm.model.visual
    ffns = list(getattr(vis, "fusion_ffn", [])) + [f for g in getattr(vis, "fusion_ffn_deepstack", []) for f in g]
    stage = getattr(vis, "dam_stage", None)
    if stage is not None:
        ffns += [stage.dam_ffn, *stage.dam_ffn_deepstack]
    n = 0
    for m in ffns:
        if type(m) is torch.nn.Sequential and not any(isinstance(c, torch.nn.Dropout) for c in m):
            m.__class__ = _CkptSeq; n += 1
    print(f"[CF_CHUNK_ATTN] {n} fusion/stage FFNs: checkpointed when trained, sliced above {_CkptSeq.ROWS} tokens",
          flush=True)
    print(f"[CF_CHUNK_ATTN] {k} vision cross-attention modules run in slices of {_ChunkMHA.CH} tokens", flush=True)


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
    if os.environ.get("CF_CHUNK_ATTN") == "1":
        chunk_vision_attn(llm)
    if os.environ.get("CF_SHARD") == "1" and torch.cuda.device_count() > 1:
        T.shard_llm(llm)  # after the stage hooks are in place (accelerate wraps each module's forward)
    return llm, proc, dev, stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", choices=["alpha", "dam"], default="alpha")
    ap.add_argument("--dam-mode", choices=["full", "focal"], default="full", help="--encoder dam")
    ap.add_argument("--alpha-feat", choices=["vector", "patch", "medsig", "both"], default="vector", help="--encoder alpha")
    ap.add_argument("--dataset", choices=["slake", "vindr", "maskq"], default="slake",
                    help="vindr (user 07/12): VinDr-CXR-VQA train split, masks from vindr_boxmask.py; maskq (user 08/12): "
                         "SLAKE-other / VQA-RAD / PathVQA with predicted masks, data in --maskq-dir")
    ap.add_argument("--maskq-dir", help="--dataset maskq: data/maskq/<ds>/<box|word> (questions_train.jsonl + masks/)")
    ap.add_argument("--boxmask-dir", default=None, help="default: SLAKE boxmask_orig, or VinDr proc/boxmask")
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
    ap.add_argument("--init", default=None,
                    help="opt-in (user 13/12, transfer test): start the stage from this trainable.pt (e.g. a cascade stage)")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.dataset == "vindr":
        import vindr_data as V
    if a.dataset == "maskq":
        a.maskq_dir = os.path.abspath(a.maskq_dir)
    if a.boxmask_dir is None:
        a.boxmask_dir = V.BOXMASK if a.dataset == "vindr" else f"{a.maskq_dir}/masks" if a.dataset == "maskq" else A.BOXMASK
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    llm, proc, dev, stage = build(a.alpha_feat, a.lora, a.lora_r, a.lora_alpha, a.encoder, a.dam_mode)
    if a.init:  # opt-in (user 13/12): fine-tune from an existing stage instead of the zero-initialised one
        print("init from", a.init, T.load_trainable(llm, a.init), "tensors", flush=True)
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

    if a.dataset == "maskq":
        rows = [q for q in map(json.loads, open(f"{a.maskq_dir}/questions_train.jsonl")) if q["boxes"]]
    else:
        rows = [q for q in (V.questions("train") if a.dataset == "vindr" else S.questions("train")) if q["boxes"]]
    rows = [q for q in rows if A.masks_for(q, None, a.boxmask_dir)]  # drop questions whose masks are all empty
    if a.limit:
        rows = rows[:a.limit]
    if not rows:
        sys.exit("no training question with a non-empty mask")
    image_of = V.image if a.dataset == "vindr" else maskq_image if a.dataset == "maskq" else T.source_image
    ds = BoxSet(rows, image_of, a.boxmask_dir,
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
    n_oom = 0
    done, epoch = False, 0
    params = list(tr.values())
    while not done:
        for enc, regions, nregs in dl:
            stage.set_regions(regions)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = answer_loss(llm, T.model_inputs(enc, dev, llm)) if ANSWER_LOGITS else \
                        llm(**T.model_inputs(enc, dev, llm))
                (out.loss / a.accum).backward()
            except torch.OutOfMemoryError:
                # 09/12: MASKQ_SKIP_OOM=1 (VQA-RAD word OOM on an A40): drop the whole current accumulation window
                # (its partial gradients are discarded) and go on; the count is printed and written to the log
                if os.environ.get("MASKQ_SKIP_OOM") != "1":
                    raise
                out = None
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                n_oom += 1; micro -= micro % a.accum
                print(json.dumps({"event": "oom_skipped", "n_oom": n_oom, "step": step}), flush=True)
                log.write(json.dumps({"event": "oom_skipped", "n_oom": n_oom, "step": step}) + "\n"); log.flush()
                continue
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
    if n_oom:
        print(f"OOM: {n_oom} accumulation windows of {a.accum} questions dropped (MASKQ_SKIP_OOM=1)", flush=True)


if __name__ == "__main__":
    main()
