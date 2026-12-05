"""Tests 5 and 6 (user 02/12) on SLAKE test: English questions (all modalities) that get >= 1 disease box
(disease_sel), Medical-SAM3 box-only masks (boxmask_orig). Other questions ignored. MediX protocol (raw question,
the MediX JPEG, greedy, 2048 new tokens; Qwen3-14B judge via eval_dam.judge).

gen --variant base     ClinFusion alone, original image (HF path), same questions: the comparison point
gen --variant overlay  test 5: 2 images = original + original with the mask laid over it, no training
gen --variant alpha --run runs/alpha_vector   test 6: ClinFusion + trained AlphaCLIP stage, original image
gen --variant dam --run runs/dam_full          test 7 (03/12): ClinFusion + trained DAM stage (no text), original image
judge                  every *_medix_gen.jsonl without *_medix_eval.jsonl (env slake-vllm)
report                 all / closed / open, per modality, and on the questions base got wrong / right
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_dam as E  # noqa: E402

REF = "/scratch.global/radke149/slake_compare/slake_results/clinfusion_medix_eval.jsonl"


def test_rows():
    import disease_sel as S
    medix = E.read_jsonl(E.__dict__["W"] + "/slake_results/medix_items.jsonl")
    qs = S.questions("test")
    assert len(medix) == len(qs) and all(m["question"] == q["question"] for m, q in zip(medix, qs))
    return [dict(q, medix_id=m["id"], jpg=m["image"]) for m, q in zip(medix, qs) if q["boxes"]]


def gen(a):
    import torch
    from PIL import Image
    import alpha_stage as A
    import dam_stage as D
    import train_alpha as TA
    import train_dam_lora as T

    if a.variant in ("alpha", "dam"):
        cfg = json.load(open(os.path.join(a.run, "args.json")))
        name = a.name or os.path.basename(os.path.normpath(a.run))
        llm, proc, dev, stage = TA.build(cfg["alpha_feat"], cfg.get("lora", False), cfg.get("lora_r", 64),
                                         cfg.get("lora_alpha", 128), cfg.get("encoder", "alpha"), cfg.get("dam_mode", "full"))
        assert cfg.get("encoder", "alpha") == a.variant, (cfg.get("encoder"), a.variant)
        print("loaded", T.load_trainable(llm, os.path.join(a.run, "trainable.pt")), "tensors", flush=True)
        bm = cfg.get("boxmask_dir", A.BOXMASK)
    else:
        name = a.name or a.variant
        llm, proc, dev, stage = TA.build("none")
        bm = A.BOXMASK
    llm.eval()
    out = os.path.join(a.out, f"{name}_medix_gen.jsonl")
    if os.path.exists(out) and not a.force:
        print("exists, skipped:", out)
        return
    rows = test_rows()
    if a.limit:
        rows = rows[:a.limit]
    tok = proc.tokenizer
    tok.padding_side = "left"
    n_img = 2 if a.variant == "overlay" else 1

    def prompt(q):
        content = [{"type": "image"}] * n_img + [{"type": "text", "text": q}]
        return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                        add_generation_prompt=True)

    def item(q):
        pil = Image.open(q["jpg"]).convert("RGB")
        masks = A.masks_for(q, pil.size, bm)
        d = {"q": q, "nreg": len(masks), "x": None, "aux": None}
        if a.variant == "overlay":
            d["imgs"] = [pil, A.overlay(pil, masks)]
        else:
            d["imgs"] = [pil]
            if a.variant == "alpha":
                d["x"], d["aux"] = A.region_inputs(pil, masks)
            elif a.variant == "dam":
                d["x"], d["aux"] = D.region_inputs(pil, masks, stage.mode, stage.encoder.mean, stage.encoder.std)
        return d

    if a.save_overlays and a.variant == "overlay":
        os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    res = []
    for i in range(0, len(rows), a.bs):
        batch = [item(q) for q in rows[i:i + a.bs]]
        if a.save_overlays and a.variant == "overlay":
            for b in batch:
                b["imgs"][1].save(os.path.join(a.out, "overlays", f"{b['q']['medix_id']}.png"))
        enc = proc(text=[prompt(b["q"]["question"]) for b in batch], images=[b["imgs"] for b in batch],
                   padding=True, return_tensors="pt")
        if stage is not None:
            stage.set_regions([(b["x"], b["aux"]) for b in batch])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = llm.generate(**T.model_inputs(enc, dev, llm), max_new_tokens=2048, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        texts = proc.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for b, t in zip(batch, texts):
            q = b["q"]
            res.append({"id": q["medix_id"], "question": q["question"], "answer": q["answer"], "response": t.strip(),
                        "answer_type": q["answer_type"], "modality": q["modality"], "image": q["image"],
                        "n_regions": b["nreg"], "diseases": [k for k, _ in q["boxes"]], "variant": a.variant})
        print(f"{name}: {len(res)}/{len(rows)}", flush=True)
    if stage is not None:
        stage.set_regions(None)
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in res)


def report(a):
    ids = {r["medix_id"]: r for r in test_rows()}
    runs = {f[:-len("_medix_eval.jsonl")]: {x["id"]: x for x in E.read_jsonl(os.path.join(a.out, f))}
            for f in sorted(os.listdir(a.out)) if f.endswith("_medix_eval.jsonl")}
    ref = {x["id"]: x for x in E.read_jsonl(REF) if x["id"] in ids}
    runs = {"ref_vllm_clinfusion": ref, **runs}
    base = runs.get("base", {})
    sel = {
        "all": lambda i: True, "closed": lambda i: ids[i]["answer_type"] == "CLOSED",
        "open": lambda i: ids[i]["answer_type"] == "OPEN",
        "CT": lambda i: ids[i]["modality"] == "CT", "MRI": lambda i: ids[i]["modality"] == "MRI",
        "X-Ray": lambda i: ids[i]["modality"] == "X-Ray",
        "base_wrong": lambda i: i in base and not base[i]["score"],
        "base_right": lambda i: i in base and bool(base[i]["score"]),
    }
    cols = list(sel)
    lines = [f"{len(ids)} SLAKE test questions with >= 1 disease box (Medical-SAM3 box-only masks)",
             f"{'run':<26}" + "".join(f"{c:>11}" for c in cols) + f"{'n':>6}{'failed':>8}"]
    for n, r in runs.items():
        cells = []
        for c in cols:
            v = [1.0 if r[i]["score"] else 0.0 for i in ids if i in r and sel[c](i)]
            cells.append(f"{100 * sum(v) / len(v):6.1f}({len(v):3d})" if v else f"{'-':>11}")
        lines.append(f"{n:<26}" + "".join(f"{c:>11}" for c in cells)
                     + f"{len(r):>6}{sum(x['score'] is None for x in r.values()):>8}")
    lines.append("Columns: accuracy % (n questions). base_wrong / base_right = questions the HF-path ClinFusion 'base' "
                 "run got wrong / right. ref_vllm_clinfusion = the existing ClinFusion SLAKE run (vLLM path) on the same "
                 "questions. Note: a subset chosen because base was wrong moves up partly by chance on a re-run.")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["gen", "judge", "report"])
    ap.add_argument("--variant", choices=["base", "overlay", "alpha", "dam"])
    ap.add_argument("--run")
    ap.add_argument("--name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--save-overlays", action="store_true")
    ap.add_argument("--medix-root", default=f"{E.W}/MediX-R1")
    ap.add_argument("--medix-judge", default="Qwen/Qwen3-14B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.run:
        a.run = os.path.abspath(a.run)
    os.makedirs(a.out, exist_ok=True)
    {"gen": gen, "judge": E.judge, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
