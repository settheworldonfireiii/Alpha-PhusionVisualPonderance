"""MediX-protocol eval of a mask-protocol run on SLAKE test, CT/MRI only (700 English questions, X-ray excluded).

gen   (env slake-clinfusion, 1 GPU): ClinFusion (+ LoRA, + DAM stage if the run has one) in HF, greedy, up to 2048
      new tokens, raw question, image first, no system prompt, the same JPEG MediX-R1 sends (slake_results/medix_imgs).
      One generation file per test mask source: <out>/<name>_<src>_medix_gen.jsonl (src: gt, pred, mix).
      --run base = plain ClinFusion through this same HF path (checks the HF path against the vLLM 89.4).
judge (env slake-vllm, GPUs for the judge): slake_compare.py's judge (MediX-R1 evaluate(), Qwen3-14B, 3 tries) on every
      *_medix_gen.jsonl in <out> that has no *_medix_eval.jsonl yet.
report: accuracy table (all / closed / open, SLAKE answer_type) for every *_medix_eval.jsonl in <out>.

python scripts/eval_dam.py gen --run runs/dam_gt_all_full --test-src gt pred mix --out results/slake
python scripts/eval_dam.py gen --run base --out results/slake
python scripts/eval_dam.py judge --out results/slake        # slake-vllm env
python scripts/eval_dam.py report --out results/slake
"""
import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = "/scratch.global/radke149/slake_compare"


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def test_rows():
    import dam_stage as D
    if os.environ.get("EVALDAM_ROWS"):  # opt-in (user 13/12, LoRA control): test rows from a jsonl (medix_id, jpg, ...)
        return read_jsonl(os.environ["EVALDAM_ROWS"])
    medix = read_jsonl(D.MEDIX_ITEMS)
    qs = read_jsonl(f"{D.PROC}/questions_test.jsonl")
    assert len(medix) == len(qs) and all(m["question"] == q["question"] and m["answer"] == q["answer"]
                                         for m, q in zip(medix, qs)), "medix_items and SLAKE test out of order"
    rows = [dict(q, medix_id=m["id"], jpg=m["image"]) for m, q in zip(medix, qs) if q["modality"] != "X-Ray"]
    if os.environ.get("SLAKE_QDIR"):  # m97b (user 09/12): keep only the filtered rows, with their own fields
        own = {q["id"]: q for q in read_jsonl(os.path.join(os.environ["SLAKE_QDIR"], "questions_test.jsonl"))}
        rows = [dict(r, **own[r["id"]]) for r in rows if r["id"] in own]
    return rows


def gen(a):
    import torch
    from PIL import Image
    import dam_stage as D
    import train_dam_lora as T

    if a.run == "base":
        cfg = argparse.Namespace(dam=False)
        name = a.name or "base"
    else:
        cfg = argparse.Namespace(**json.load(open(os.path.join(a.run, "args.json"))))
        name = a.name or os.path.basename(os.path.normpath(a.run))
    llm, proc, dev, stage = T.build_model(argparse.Namespace(dam=cfg.dam, dam_mode=getattr(cfg, "dam_mode", None),
                                                            dam_ffn=getattr(cfg, "dam_ffn", True),
                                                            encoder=getattr(cfg, "encoder", "dam"),
                                                            alpha_feat=getattr(cfg, "alpha_feat", "vector"),
                                                            alpha_trainable=getattr(cfg, "alpha_trainable", True)))
    if a.run != "base":
        if getattr(cfg, "lora", True):
            T.add_lora(llm, cfg)
        print("loaded", T.load_trainable(llm, os.path.join(a.run, "trainable.pt")), "tensors", flush=True)
    llm.eval()
    rows = test_rows()
    if a.limit:
        rows = rows[:a.limit]
    srcs = a.test_src if cfg.dam else ["none"]
    tok = proc.tokenizer
    tok.padding_side = "left"
    ms = (stage.encoder.mean, stage.encoder.std) if stage is not None else (None, None)
    for src in srcs:
        out = os.path.join(a.out, f"{name}_{src}_medix_gen.jsonl" if cfg.dam else f"{name}_medix_gen.jsonl")
        if os.path.exists(out) and not a.force:
            print("exists, skipped:", out, flush=True)
            continue
        dcfg = argparse.Namespace(dam=cfg.dam, regions=getattr(cfg, "regions", None),
                                  dam_mode=getattr(cfg, "dam_mode", None), max_regions=getattr(cfg, "max_regions", 8),
                                  encoder=getattr(cfg, "encoder", "dam"),
                                  pred_dir=a.pred_dir or getattr(cfg, "pred_dir", None), mix_seed=a.mix_seed)
        ds = T.Slake(rows, "test", src, dcfg, lambda q: Image.open(q["jpg"]).convert("RGB"), ms)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=4, collate_fn=lambda b: b)
        res = []
        for batch in dl:
            texts = [T.prompt_text(proc, b["q"]["question"]) for b in batch]
            enc = proc(text=texts, images=[[b["pil"]] for b in batch], padding=True, return_tensors="pt")
            if stage is not None:
                stage.set_regions([(b["x"], b["boxes"]) for b in batch])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = llm.generate(**T.model_inputs(enc, dev, llm), max_new_tokens=2048, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            texts = proc.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for b, t in zip(batch, texts):
                q = b["q"]
                res.append({"id": q["medix_id"], "question": q["question"], "answer": q["answer"],
                            "response": t.strip(), "answer_type": q["answer_type"], "image": q["image"],
                            "n_regions": b["nreg"], "test_src": src})
            print(f"{name} {src}: {len(res)}/{len(rows)}", flush=True)
        if stage is not None:
            stage.set_regions(None)
        with open(out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in res)


def judge(a):
    spec = importlib.util.spec_from_file_location("slake_compare", f"{W}/slake_compare.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    todo = sorted(f[:-len("_medix_gen.jsonl")] for f in os.listdir(a.out) if f.endswith("_medix_gen.jsonl")
                  and not os.path.exists(os.path.join(a.out, f.replace("_gen.jsonl", "_eval.jsonl"))))
    print("to judge:", todo, flush=True)
    if not todo:
        return
    sc.MODELS = dict.fromkeys(todo)
    ns = argparse.Namespace(protocol="medix", medix_root=os.path.abspath(a.medix_root), out=os.path.abspath(a.out),
                            tp=a.tp, workers=a.workers, medix_judge=a.medix_judge, medix_judge_server="local")
    sc.judge(ns)


def report(a):
    rows = []
    for f in sorted(os.listdir(a.out)):
        if not f.endswith("_medix_eval.jsonl"):
            continue
        r = read_jsonl(os.path.join(a.out, f))
        sc = lambda sel: [1.0 if x["score"] else 0.0 for x in r if sel(x)]
        al, cl, op = sc(lambda x: True), sc(lambda x: x["answer_type"] == "CLOSED"), sc(lambda x: x["answer_type"] == "OPEN")
        pct = lambda v: f"{100 * sum(v) / len(v):5.1f}" if v else "   - "
        rows.append((f[:-len("_medix_eval.jsonl")], pct(al), pct(cl), pct(op), len(al),
                     sum(x["score"] is None for x in r)))
    print(f"{'run_testsrc':<34} {'all':>6} {'closed':>7} {'open':>6} {'n':>5} {'failed':>7}")
    for n, al, cl, op, k, fl in rows:
        print(f"{n:<34} {al:>6} {cl:>7} {op:>6} {k:>5} {fl:>7}")
    print("Reference, same 700 questions, vLLM path (slake_results): ClinFusion 89.4 (closed 94.0, open 85.9), "
          "MediX-R1-30B 70.6 (84.4 / 60.1).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["gen", "judge", "report"])
    ap.add_argument("--run", help="run directory (args.json + trainable.pt) or 'base'")
    ap.add_argument("--name", help="result name (default: run directory name)")
    ap.add_argument("--test-src", nargs="+", default=["pred", "gt", "mix"], choices=["pred", "gt", "mix"])
    ap.add_argument("--pred-dir", help="override the run's predicted-mask directory")
    ap.add_argument("--mix-seed", type=int, default=1, help="test 'mix' coin seed (training mix used --mix-seed 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--medix-root", default=f"{W}/MediX-R1")
    ap.add_argument("--medix-judge", default="Qwen/Qwen3-14B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.run and a.run != "base":
        a.run = os.path.abspath(a.run)
    os.makedirs(a.out, exist_ok=True)
    {"gen": gen, "judge": judge, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
