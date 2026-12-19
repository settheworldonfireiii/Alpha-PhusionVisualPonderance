"""Transfer test (user order 13/12), right after the DEIMv2 cascade: the 6 best cascade STAGES (config x seed, ranked by
the cascade's 700-question score) tested on VQA-RAD and PathVQA, without fine-tuning and fine-tuned on the dataset (init =
the cascade stage, 97 bis recipe: lr 1e-4, 1 x 16, 130 steps, 3 seeds).
Two region sources (user: both):
  a) z98 box version (data/maskq_bestdet/<ds>/box): each term the question names -> DEIMv2, else the fallback producers
     -> Medical-SAM3 fine-tuned; questions naming a term with a non-empty mask.
  b) the cascade rule as is, with the stage's own config (parser, threshold, variant; cap 8): DEIMv2 (39 SLAKE CT/MRI
     classes) -> Medical-SAM3 untuned, label maps painted as in the cascade. PathVQA images get (almost) no box.
Two question sets (user: both): z98 set (VQA-RAD 239 / PathVQA 1,867 questions with an a) mask) and ALL test questions
(451 / 6,719); a question the stage does not get is answered by ClinFusion alone (HF-path base generated here).

  python transfer.py pick                -> data/transfer/top6.json
  python transfer.py prep                -> data/transfer/<ds>/full (all rows), items_det.jsonl
  python transfer.py llm   (slake-vllm)  -> data/transfer/<ds>/llm_parse.jsonl (only if a top-6 config uses the LLM)
  python transfer.py sam3  (medsam3)     -> data/transfer/<ds>/sam3/<image>.npz
  python transfer.py assemble            -> data/transfer/<ds>/maps_t<T>/<image>.npz + b_<cfg>/questions_{train,test}.jsonl
  python transfer.py report              -> results/transfer/report.txt
"""
import hashlib
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade as C  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
OUT = f"{M}/data/transfer"
RES = f"{M}/results/transfer"
W = "/scratch.global/radke149/slake_compare"
TRAIN = {"rad_vqa": "/scratch.global/radke149/opd_cf2medix/data/train_prompts_rad_vqa_all.jsonl",
         "path_vqa": "/scratch.global/radke149/opd_cf2medix/data/train_prompts_path_vqa_full.jsonl"}
DSS = ["rad_vqa", "path_vqa"]
CAP = 8


def closed(ans):
    return "CLOSED" if str(ans).strip().lower() in ("yes", "no") else "OPEN"


def top6():
    return json.load(open(f"{OUT}/top6.json"))


def stage_pick():
    base = {r["id"]: r for r in C.rj(C.BASE)}
    rows = []
    for p, thr, v in C.all_cfgs():
        name = C.cfg_name(p, thr, v)
        for k in range(6):
            m = C.merged(f"{C.RES}/casc_{name}_s{k}_pred_medix_eval.jsonl", base)
            if m:
                rows.append({"cfg": name, "seed": k, "acc": round(100 * sum(m[0].values()) / len(m[0]), 2),
                             "run": f"{M}/runs/cascade/casc_{name}_s{k}", "parser": p, "thr": thr, "variant": v})
    assert len(rows) == 96, f"only {len(rows)} judged cascade stages"
    rows.sort(key=lambda r: -r["acc"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows[:6], open(f"{OUT}/top6.json", "w"), indent=1)
    for r in rows[:6]:
        print(f"{r['cfg']:<20} s{r['seed']}  {r['acc']:.2f}")


def full_rows(ds):
    out = {"train": [], "test": []}
    for r in C.rj(TRAIN[ds]):
        out["train"].append({"id": r["id"], "image": os.path.splitext(os.path.basename(r["image"]))[0], "path": r["image"],
                             "question": r["question"], "answer": r["answer"],
                             "answer_type": r.get("answer_type") or closed(r["answer"]), "modality": "-"})
    first = {}
    for r in C.rj(f"{W}/medix_{ds}/medix_items.jsonl"):
        h = hashlib.md5(open(r["image"], "rb").read()).hexdigest()
        key = first.setdefault(h, "t_" + os.path.splitext(os.path.basename(r["image"]))[0])
        out["test"].append({"id": r["id"], "image": key, "path": r["image"], "question": r["question"], "answer": r["answer"],
                            "answer_type": closed(r["answer"]), "modality": "-", "medix_id": r["id"], "jpg": r["image"]})
    return out


def stage_prep():
    for ds in DSS:
        rows = full_rows(ds)
        for sp in ["train", "test"]:
            C.wj(f"{OUT}/{ds}/full/questions_{sp}.jsonl", rows[sp])
        os.makedirs(f"{OUT}/{ds}/full/x", exist_ok=True)  # eval_box base reads dirname(--maskq-dir)/questions_test.jsonl
        ims = {}
        for sp in ["train", "test"]:
            for q in rows[sp]:
                ims.setdefault(q["image"], q["path"])
        C.wj(f"{OUT}/{ds}/items_det.jsonl", [{"id": k, "image": p, "prompts": [s.lower() for s in C.STRUCTS]}
                                             for k, p in sorted(ims.items())])
        print(ds, {sp: len(v) for sp, v in rows.items()}, len(ims), "images")


def stage_llm():
    from vllm import LLM, SamplingParams
    if not any(r["parser"] == "llm" for r in top6()):
        print("no top-6 stage uses the LLM parser: skipped"); return
    llm = LLM("Qwen/Qwen3-14B", tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.85)
    sp_ = SamplingParams(temperature=0.0, max_tokens=200)
    for ds in DSS:
        f = f"{OUT}/{ds}/llm_parse.jsonl"
        if os.path.exists(f):
            continue
        qs = sorted({q["question"] for sp in ["train", "test"] for q in C.rj(f"{OUT}/{ds}/full/questions_{sp}.jsonl")})
        msgs = [[{"role": "user", "content": C.LLM_PROMPT.format(dis=", ".join(d.lower() for d in C.DIS),
                                                                 org=", ".join(C.GROUPS), question=x)}] for x in qs]
        outs = llm.chat(msgs, sp_, chat_template_kwargs={"enable_thinking": False})
        res, bad = [], 0
        for x, o in zip(qs, outs):
            m = re.search(r"\{.*\}", o.outputs[0].text.split("</think>")[-1], re.S)
            try:
                j = json.loads(m.group(0))
            except Exception:
                j, bad = {}, bad + 1
            kind = str(j.get("finding", "none")).lower()
            dl = {str(d).lower() for d in j.get("diseases", []) or []}
            gl = [str(g).lower() for g in j.get("organs", []) or []]
            res.append({"question": x, "kind": kind if kind in ("tumor", "disease") else "none",
                        "specific": [d for d in C.DIS if d.lower() in dl], "groups": [g for g in C.GROUPS if g in gl]})
        C.wj(f, res)
        print(ds, "llm parse:", len(res), "distinct questions,", bad, "unparseable")


def stage_sam3():
    import glob
    import torch
    from pathlib import Path
    repo = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
    sys.path[:0] = [repo, f"{repo}/inference"]
    import sam3_inference
    sam3_inference.SAM3_ROOT = Path(repo)
    m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
        "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0])
    m.load_model()
    low = {s.lower(): s for s in C.STRUCTS}
    for ds in DSS:
        os.makedirs(f"{OUT}/{ds}/sam3", exist_ok=True)
        n = 0
        for it in C.rj(f"{OUT}/{ds}/items_det.jsonl"):
            f = f"{OUT}/{ds}/sam3/{it['id']}.npz"
            if os.path.exists(f):
                continue
            pil = Image.open(it["image"]).convert("RGB")
            W_, H = pil.size
            labs, scs, ms = [], [], []
            d = f"{OUT}/{ds}/det/{it['id']}.npz"
            dets = []
            if os.path.exists(d):
                z = np.load(d)
                dets = [(low[str(l)], float(s), b.tolist()) for l, s, b in zip(z["labels"], z["scores"], z["boxes"])]
            if dets:
                with torch.inference_mode():
                    st = m.encode_image(np.asarray(pil))
                    for k, s, (x0, y0, x1, y1) in dets:
                        pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W_))
                        pm = np.zeros((H, W_), bool) if pm is None else np.squeeze(pm).astype(bool)
                        if pm.shape != (H, W_):
                            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W_, H), Image.NEAREST)) > 0
                        labs.append(k); scs.append(s); ms.append(pm)
            np.savez_compressed(f, labels=np.array(labs), scores=np.array(scs, np.float32),
                                masks=np.array(ms, bool).reshape(-1, H, W_))
            n += 1
        print(ds, "sam3 done,", n, "images")


def stage_assemble():
    """Source b: per top-6 config, the cascade rule on this dataset; masks = the painted label map's classes."""
    cfgs = {r["cfg"]: r for r in top6()}
    for ds in DSS:
        llm = {r["question"]: r for r in C.rj(f"{OUT}/{ds}/llm_parse.jsonl")} if os.path.exists(f"{OUT}/{ds}/llm_parse.jsonl") else {}
        rows = {sp: C.rj(f"{OUT}/{ds}/full/questions_{sp}.jsonl") for sp in ["train", "test"]}
        ims = sorted({q["image"] for sp in rows for q in rows[sp]})
        conf = {}
        for thr in sorted({r["thr"] for r in cfgs.values()}):
            td = f"{OUT}/{ds}/maps_t{int(round(thr * 100)):02d}"
            os.makedirs(td, exist_ok=True)
            for img in ims:
                z = np.load(f"{OUT}/{ds}/sam3/{img}.npz")
                parts = [(str(l), float(s), np.asarray(mk, bool)) for l, s, mk in zip(z["labels"], z["scores"], z["masks"])
                         if s >= thr and np.asarray(mk).any()]
                parts.sort(key=lambda p: (p[0] in C.DIS, -int(p[2].sum())))
                shape = z["masks"].shape[1:] if len(z["masks"]) else (1, 1)
                lm = np.zeros(shape, np.uint8)
                for k, s, mk in parts:
                    lm[mk] = C.CATS[k]
                keep = [(k, s) for k, s, _ in parts if (lm == C.CATS[k]).any()]
                f = f"{td}/{img}.npz"
                if not os.path.exists(f):
                    np.savez_compressed(f, labels=np.array([k for k, _ in keep]),
                                        masks=np.array([lm == C.CATS[k] for k, _ in keep], bool).reshape(-1, *shape))
                conf[(thr, img)] = {k: s for k, s in keep}
        for name, r in cfgs.items():
            d = f"{OUT}/{ds}/b_{name}"
            os.makedirs(d, exist_ok=True)
            td = f"{OUT}/{ds}/maps_t{int(round(r['thr'] * 100)):02d}"
            if os.path.islink(f"{d}/masks"):
                os.remove(f"{d}/masks")
            os.symlink(td, f"{d}/masks")
            for sp in ["train", "test"]:
                out = []
                for q in rows[sp]:
                    t = q["question"].lower()
                    parse = C.parse_rules(q) if r["parser"] == "rules" else llm.get(q["question"], {"kind": "none", "specific": [], "groups": []})
                    want = C.codes_for(parse, t, r["variant"])
                    have = conf[(r["thr"], q["image"])]
                    order = list(have)  # index in the npz
                    got = order if want == ["*"] else [k for k in want if k in have]
                    got = sorted(got, key=lambda k: -have[k])[:CAP]
                    out.append(dict(q, box_idx=[order.index(k) for k in got], boxes=[[k, "deimv2"] for k in got]))
                C.wj(f"{d}/questions_{sp}.jsonl", out)
                print(ds, name, sp, sum(bool(x["boxes"]) for x in out), "of", len(out), "questions get >= 1 region")
    print("assemble done")


def stage_report():
    acc = lambda d: 100 * sum(d.values()) / len(d)
    lines = ["Transfer of the 6 best cascade stages to VQA-RAD / PathVQA (user 13/12). Score per question = the stage's answer "
             "if it got >= 1 region, else ClinFusion alone (HF path). 'z98 set' = questions naming a term with a z98 box mask; "
             "'all' = every test question. ft = fine-tuned on the dataset (init = the cascade stage, 130 steps): best of 3 "
             "seeds (mean in brackets). Judge Qwen3-14B (MediX).", ""]
    for ds in DSS:
        base = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f"{RES}/{ds}/base_full_medix_eval.jsonl")}
        z98 = {q["medix_id"] for q in C.rj(f"{M}/data/maskq_bestdet/{ds}/box/questions_test.jsonl") if q["boxes"]}
        z98 &= set(base)
        lines.append(f"== {ds}: ClinFusion alone  z98 set {acc({i: base[i] for i in z98}):.1f} (n {len(z98)})  "
                     f"all {acc(base):.1f} (n {len(base)})")
        lines.append(f"{'stage':<26} {'src':>3} {'routed':>6} | {'z98 no-ft':>9} {'z98 ft':>15} | {'all no-ft':>9} {'all ft':>15}")

        def score(name):
            f = f"{RES}/{ds}/{name}_medix_eval.jsonl"
            if not os.path.exists(f):
                m = re.match(r"(?:noft|ft)_b_(.+?)_s[0-9]+(?:_s[0-9]+)?$", name)
                if m:  # source b with no routed test question: every answer is ClinFusion alone
                    q = f"{OUT}/{ds}/b_{m.group(1)}/questions_test.jsonl"
                    if os.path.exists(q) and not any(x["boxes"] for x in C.rj(q)):
                        return dict(base), 0
                return None
            st = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f)}
            sc = {i: st.get(i, b) for i, b in base.items()}
            return sc, len(st)

        for r in top6():
            w = f"{r['cfg']}_s{r['seed']}"
            for src in ["a", "b"]:
                no = score(f"noft_{src}_{w}")
                fts = [score(f"ft_{src}_{w}_s{k}") for k in range(3)]
                fts = [x for x in fts if x]
                cell = lambda sel, x: f"{acc({i: x[0][i] for i in sel}):.1f}" if x else "-"
                def ftcell(sel):
                    if not fts:
                        return "-"
                    v = [acc({i: x[0][i] for i in sel}) for x in fts]
                    return f"{max(v):.1f} ({sum(v) / len(v):.1f})"
                lines.append(f"{w:<26} {src:>3} {(no[1] if no else 0):>6} | {cell(z98, no):>9} {ftcell(z98):>15} | "
                             f"{cell(base, no):>9} {ftcell(base):>15}")
        lines.append("")
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/report.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_allq_prep():
    """User 13/12 ('SLAKE, 2 b'): each of the 6 best cascade stages answers ALL 700 SLAKE CT/MRI test questions, no
    ClinFusion-alone fallback, no fine-tuning: questions the cascade rule gives regions keep them, the others get none
    (the stage's learned null key only)."""
    for r in top6():
        routed = {q["id"]: q["named_codes"] for q in C.rj(f"{C.OUT}/q_{r['cfg']}/questions_test.jsonl")}
        rows = [dict(q, has_gt_mask=False, named_codes=routed.get(q["id"], [])) for q in C.questions("test")]
        C.wj(f"{C.OUT}/allq_{r['cfg']}/questions_test.jsonl", rows)
        print(r["cfg"], "s%d" % r["seed"], len(rows), "questions,", sum(bool(x["named_codes"]) for x in rows), "with regions")


def stage_allq_report():
    base = {r["id"]: r for r in C.rj(C.BASE)}
    b0 = {i: (1.0 if r["score"] else 0.0) for i, r in base.items()}
    lines = ["6 best cascade stages, ALL 700 SLAKE CT/MRI test questions answered by the stage (no ClinFusion-alone fallback; "
             "questions without a region get the null key only), no fine-tuning (user 13/12).",
             f"ClinFusion alone {100 * sum(b0.values()) / len(b0):.1f}",
             f"{'stage':<26} {'cascade':>8} {'stage on all':>13} {'W/L vs ClinFusion':>18} {'p':>8} {'no-region Qs: stage / ClinFusion':>34}"]
    for r in top6():
        w = f"{r['cfg']}_s{r['seed']}"
        f = f"{M}/results/cascade_allq/allq_{w}_pred_medix_eval.jsonl"
        if not os.path.exists(f):
            lines.append(f"{w:<26} -"); continue
        ev = {x["id"]: x for x in C.rj(f)}
        sc = {i: (1.0 if ev[i]["score"] else 0.0) for i in b0 if i in ev}
        nr = [i for i in sc if ev[i].get("n_regions", 0) == 0]
        ww, ll, p = C.mcnemar(sc, {i: b0[i] for i in sc})
        a = lambda ids, d: 100 * sum(d[i] for i in ids) / max(1, len(ids))
        lines.append(f"{w:<26} {r['acc']:>8.1f} {a(list(sc), sc):>13.1f} {f'{ww}/{ll}':>18} {p:>8.2g} "
                     f"{a(nr, sc):>12.1f} / {a(nr, b0):.1f} (n {len(nr)})")
    os.makedirs(f"{M}/results/cascade_allq", exist_ok=True)
    open(f"{M}/results/cascade_allq/report.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"pick": stage_pick, "prep": stage_prep, "llm": stage_llm, "sam3": stage_sam3, "assemble": stage_assemble,
     "report": stage_report, "allq_prep": stage_allq_prep, "allq_report": stage_allq_report}[sys.argv[1]]()
