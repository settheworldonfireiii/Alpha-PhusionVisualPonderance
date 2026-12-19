"""User order 10/12: ORGAN-region chain on the test-6 questions (SLAKE English questions with a disease box, all
modalities; 233 test questions), no reference box used anywhere.

 1) organs : a text-only LLM (Qwen3-14B, NO image, thinking off) is asked, for each question, in which organ(s) the object
             the decision is about lies ("if the finding can be in several organs, list all of them"), answer restricted
             to an organ vocabulary (the organ part of seg_viz/scripts/prompts.py's lexicon, so every mask source of z98
             understands the term). Unparseable / empty answers -> no organ -> question skipped (as test 6 skipped
             questions without a box).
 2) prep   : maskq-format rows (terms = the predicted organs) under $MASKQ_ROOT/slake_dis; then z98's sources and
             maskq_assemble.py give two mask versions: box (YOLO26x-ft box -> Medical-SAM3-ft mask) and word (BiomedParse
             mask straight from the organ word).
 3) AlphaCLIP stage exactly as test 6 (train_alpha.py defaults), per version.
 Crop chain (same organ masks): crop --version box|word -> bounding box of the UNION of the question's organ masks,
 padded by 10% of its size on each side (clipped to the image), crop of the training image (source.jpg) and of the
 test image (MediX JPEG, same relative box), masks cropped the same way -> $MASKQ_ROOT/slake_dis_crop<v>/crop.
 Two regimes: CROP only (ClinFusion alone on the crop, nothing trained) and CROP + AlphaCLIP (stage trained as test 6
 on the crops with the cropped organ masks).
 report    : all runs on the questions every run answered.

  python organq.py organs        (env slake-vllm, 1 GPU)
  python organq.py prep          (any env)
  python organq.py crop --version box|word
  python organq.py report
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = "/scratch.global/radke149/mask_protocol"
ROOT = os.environ.get("MASKQ_ROOT", f"{M}/data/organq")
DS = f"{ROOT}/slake_dis"
RES = os.environ.get("ORGANQ_RES", f"{M}/results/organq")  # override: bestdet re-run (10/12)
W = "/scratch.global/radke149/slake_compare"

_src = open("/scratch.global/radke149/seg_viz/scripts/prompts.py").read().split("def load")[0]
_ns = {}
exec(_src, _ns)
_lex = [t.strip().lower() for t in _ns["LEX"].split("tumor;")[0].split(";") if t.strip()]
ORGANS = [t for t in dict.fromkeys(_lex) if t not in {"nucleus", "cell", "tissue", "epithelium", "mucosa", "gland"}]

PROMPT = """You will see a question asked about a medical image (CT, MRI or X-ray). You do NOT see the image.
In which organ(s) is the object that the question asks to decide about? If the finding could be in more than one organ,
list all of them. Answer only with a JSON list of organ names taken from this list:
{organs}

Question: {question}"""


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def test6_questions():
    import disease_sel as S
    medix = rj(f"{W}/slake_results/medix_items.jsonl")
    out = {}
    for sp in ["train", "test"]:
        qs = S.questions(sp)
        if sp == "test":
            assert len(medix) == len(qs) and all(m["question"] == q["question"] for m, q in zip(medix, qs))
        rows = []
        for k, q in enumerate(qs):
            if not q["boxes"]:
                continue
            r = {"id": f"slake_{q['id']}", "image": q["image"], "path": f"{M}/data/slake/imgs/{q['image']}/source.jpg",
                 "question": q["question"], "answer": q["answer"], "answer_type": q["answer_type"], "modality": q["modality"]}
            if sp == "test":
                r.update(medix_id=medix[k]["id"], jpg=medix[k]["image"])
            rows.append(r)
        out[sp] = rows
    return out


def parse(txt):
    # fix 13/12: Qwen3-14B often answers with malformed JSON such as {"lung", "left lung"} or {"organs": [...]};
    # the old parser required a [...] list and dropped those. Now: every quoted string in the answer is a candidate,
    # kept only if it is an organ of the list (JSON keys such as "organs" / "error" are not organs).
    txt = txt.split("</think>")[-1]
    cand = re.findall(r'"([^"]+)"', txt)
    return [o for o in dict.fromkeys(str(c).strip().lower() for c in cand) if o in ORGANS]


def stage_reparse():  # fix 13/12: re-read the stored raw LLM answers with the fixed parser (no new LLM call)
    for sp in ["train", "test"]:
        res = rj(f"{DS}/organs_{sp}.jsonl")
        for x in res:
            x["organs"] = parse(x["raw"])
        wj(f"{DS}/organs_{sp}.jsonl", res)
        n0 = sum(not x["organs"] for x in res)
        print(sp, len(res), "questions;", n0, "without a parseable organ; mean organs/question",
              round(np.mean([len(x["organs"]) for x in res]), 2))


def stage_organs():
    from vllm import LLM, SamplingParams
    qs = test6_questions()
    llm = LLM("Qwen/Qwen3-14B", tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.85)
    sp_ = SamplingParams(temperature=0.0, max_tokens=128)
    for sp, rows in qs.items():
        msgs = [[{"role": "user", "content": PROMPT.format(organs=", ".join(ORGANS), question=r["question"])}] for r in rows]
        outs = llm.chat(msgs, sp_, chat_template_kwargs={"enable_thinking": False})
        res = [{"id": r["id"], "question": r["question"], "raw": o.outputs[0].text, "organs": parse(o.outputs[0].text)}
               for r, o in zip(rows, outs)]
        wj(f"{DS}/organs_{sp}.jsonl", res)
        n0 = sum(not x["organs"] for x in res)
        print(sp, len(res), "questions;", n0, "without a parseable organ; mean organs/question",
              round(np.mean([len(x["organs"]) for x in res]), 2))


def stage_prep():
    qs = test6_questions()
    for sp, rows in qs.items():
        org = {x["id"]: x["organs"] for x in rj(f"{DS}/organs_{sp}.jsonl")}
        out = [dict(r, terms=org[r["id"]]) for r in rows if org.get(r["id"])]
        wj(f"{DS}/questions_{sp}.jsonl", out)
        items = {}
        for r in out:
            it = items.setdefault(r["image"], {"id": r["image"], "image": r["path"], "prompts": []})
            it["prompts"] = sorted(set(it["prompts"]) | set(r["terms"]))
        wj(f"{DS}/items_{sp}.jsonl", list(items.values()))
        print(sp, len(rows), "test-6 questions,", len(out), "with >= 1 organ,", len(items), "images")


def stage_crop(version, pad=0.10):
    from PIL import Image
    src = f"{DS}/{version}"
    out = f"{ROOT}/slake_dis_crop{version}/crop"
    os.makedirs(f"{out}/masks", exist_ok=True); os.makedirs(f"{out}/img", exist_ok=True)
    for sp in ["train", "test"]:
        rows, skipped = [], 0
        for q in rj(f"{src}/questions_{sp}.jsonl"):
            if not q["box_idx"]:
                skipped += 1; continue
            z = np.load(f"{src}/masks/{q['image']}.npz", allow_pickle=True)
            ms = z["masks"][q["box_idx"]].astype(bool)
            u = ms.any(0)
            ys, xs = np.nonzero(u)
            H, W = u.shape
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            px, py = pad * (x1 - x0), pad * (y1 - y0)
            x0, x1 = max(0, int(x0 - px)), min(W, int(np.ceil(x1 + px)))
            y0, y1 = max(0, int(y0 - py)), min(H, int(np.ceil(y1 + py)))
            rel = (x0 / W, y0 / H, x1 / W, y1 / H)
            key = q["id"]
            cp = f"{out}/img/{key}.png"
            im = Image.open(q["path"]).convert("RGB")
            sx, sy = im.size[0] / W, im.size[1] / H
            im.crop((int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy)))).save(cp)
            r = dict(q, image=key, path=cp, crop_rel=rel)
            if sp == "test":
                j = Image.open(q["jpg"]).convert("RGB"); w2, h2 = j.size
                cj = f"{out}/img/{key}_medix.png"
                j.crop((int(rel[0] * w2), int(rel[1] * h2), int(np.ceil(rel[2] * w2)), int(np.ceil(rel[3] * h2)))).save(cj)
                r["jpg"] = cj
            np.savez_compressed(f"{out}/masks/{key}.npz", masks=ms[:, y0:y1, x0:x1], labels=z["labels"][q["box_idx"]],
                                src=z["src"][q["box_idx"]] if "src" in z.files and len(z["src"]) == len(z["labels"]) else np.array([version] * len(q["box_idx"])))
            r["box_idx"] = list(range(len(q["box_idx"])))
            rows.append(r)
        wj(f"{out}/questions_{sp}.jsonl", rows)
        if sp == "test":
            wj(f"{os.path.dirname(out)}/questions_test.jsonl", rows)  # base on the crop = 'crop only'
        print(f"crop {version} {sp}: {len(rows)} cropped questions, {skipped} without an organ mask")


def stage_report():
    import math
    def ev(p):
        return {r["id"]: bool(r["score"]) for r in rj(p)} if os.path.exists(p) else None
    runs = {
        "base (ClinFusion alone, full image)": f"{RES}/slake_dis/base_medix_eval.jsonl",
        "organ mask box + AlphaCLIP": f"{RES}/slake_dis/box_medix_eval.jsonl",
        "organ mask word + AlphaCLIP": f"{RES}/slake_dis/word_medix_eval.jsonl",
        "crop(box) only": f"{RES}/slake_dis_cropbox/base_medix_eval.jsonl",
        "crop(box) + AlphaCLIP": f"{RES}/slake_dis_cropbox/crop_medix_eval.jsonl",
        "crop(word) only": f"{RES}/slake_dis_cropword/base_medix_eval.jsonl",
        "crop(word) + AlphaCLIP": f"{RES}/slake_dis_cropword/crop_medix_eval.jsonl",
        "test 6 (GT disease box + AlphaCLIP)": f"{M}/results/slake_box/alpha_vector_medix_eval.jsonl",
    }
    R = {k: ev(p) for k, p in runs.items()}
    have = {k: v for k, v in R.items() if v}
    ids = set.intersection(*[set(v) for v in have.values()])
    qt = {q["medix_id"]: q for q in rj(f"{DS}/questions_test.jsonl")}
    ids = sorted(i for i in ids if i in qt)
    b = have["base (ClinFusion alone, full image)"]
    L = [f"test-6 questions answered by every run below: {len(ids)} (of 233)",
         f"{'run':<40}{'all':>7}{'closed':>8}{'open':>7}{'won':>5}{'lost':>5}{'p':>7}"]
    for k, v in have.items():
        def acc(s): return 100 * sum(v[i] for i in s) / max(1, len(s))
        cl = [i for i in ids if qt[i]["answer_type"] == "CLOSED"]; op = [i for i in ids if qt[i]["answer_type"] != "CLOSED"]
        w = sum(v[i] and not b[i] for i in ids); l = sum(b[i] and not v[i] for i in ids)
        p = math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0
        L.append(f"{k:<40}{acc(ids):7.1f}{acc(cl):8.1f}{acc(op):7.1f}{w:>5}{l:>5}{p:7.3f}")
    for k in runs:
        if k not in have:
            L.append(f"{k:<40} (missing)")
    L.append("won / lost vs base on the same questions; p = McNemar (normal approx.). Judge Qwen3-14B, MediX protocol.")
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["organs", "reparse", "prep", "crop", "report"])
    ap.add_argument("--version", choices=["box", "word"])
    a = ap.parse_args()
    {"organs": stage_organs, "reparse": stage_reparse, "prep": stage_prep, "report": stage_report}.get(a.stage, lambda: stage_crop(a.version))()
