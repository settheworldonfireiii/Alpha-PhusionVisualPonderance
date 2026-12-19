"""DEIMv2 cascade test (user orders 13/12). SLAKE English CT/MRI (train 3,496 / test 700 questions, no X-ray).

Per question, the question text decides which DEIMv2 boxes (-> Medical-SAM3 masks) the AlphaCLIP CaSL stage gets; a box is
kept when ITS OWN DEIMv2 confidence >= threshold; a question with no kept region is answered by ClinFusion alone.
  generic disease word (disease, abnormal, lesion, healthy, normal, ...), no organ -> every disease box
  generic tumour word (tumor, cancer, malignant, mass, ...), no organ             -> every tumour box (edema excluded)
  disease / tumour word + ORGAN (or a named disease, e.g. liver cancer)         -> the organ box(es) + that organ's
                                                                                   disease (tumour) boxes
  no disease word: variant 'organ' -> the box(es) of the organ(s) the question names (none -> ClinFusion alone)
                   variant 'all'   -> every detected box
Factors: parser (rules = keyword regexes | llm = Qwen3-14B, text only) x threshold (0.25 0.4 0.5 0.75) x variant
(organ | all) = 16 configs; region cap (max regions per question) 8, highest-confidence boxes first; cap 6 / 10 for the
follow-up. One stage per config (trained with the same rule on the train split), 6 seeds; kept weights (test 6
runs/alpha_vector, 97 bis runs/m97b_v2_pred_all_s1) tested as-is. SLAKE has no whole-brain class: 'brain' -> its
disease boxes only. DEIMv2 keeps one box per class and image (best-scoring), as in every earlier bestdet run.

  python cascade.py items                  -> data/cascade/items_det.jsonl
  python cascade.py llm      (slake-vllm)  -> data/cascade/llm_parse.jsonl
  python cascade.py sam3     (medsam3)     -> data/cascade/sam3/<img>.npz (labels, scores, masks)
  python cascade.py assemble               -> data/cascade/maps_t<T>/{train,test}/<img>.png, q_<cfg>[_c6|_c10]/, counts.json
  python cascade.py report                 -> results/cascade/report.txt, followup.json
  python cascade.py report2                -> results/cascade/report_cap.txt
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
OUT = f"{M}/data/cascade"
RES = f"{M}/results/cascade"
BASE = f"{M}/results/slake_stageonly/base_medix_eval.jsonl"
CATS = {v: int(k) for k, v in json.load(open(f"{S.PROC}/categories.json")).items()}
NAME = {v: k for k, v in CATS.items()}
DIS = ["Brain Edema", "Brain Enhancing Tumor", "Brain Non-enhancing Tumor", "Liver Cancer", "Kidney Cancer", "Lung Cancer"]
TUM = [d for d in DIS if d != "Brain Edema"]
THRS = [0.25, 0.4, 0.5, 0.75]
PARSERS = ["rules", "llm"]
VARIANTS = ["organ", "all"]
CAPS = [6, 8, 10]

# organ group -> (question regex, classes, disease classes, tumour classes)
GROUPS = {
    "liver": (r"\bliver|hepat", ["Liver"], ["Liver Cancer"], ["Liver Cancer"]),
    "kidney": (r"kidney|renal", ["Left Kidney", "Right Kidney"], ["Kidney Cancer"], ["Kidney Cancer"]),
    "lung": (r"\blungs?\b|pulmonar", ["Left Lung", "Right Lung"], ["Lung Cancer"], ["Lung Cancer"]),
    "brain": (r"\bbrain\b(?!\s*stem)|cerebr", [], ["Brain Edema", "Brain Enhancing Tumor", "Brain Non-enhancing Tumor"],
              ["Brain Enhancing Tumor", "Brain Non-enhancing Tumor"]),
    "spleen": (r"spleen|splenic", ["Spleen"], [], []),
    "heart": (r"\bheart|cardiac", ["Heart"], [], []),
    "bladder": (r"bladder", ["Bladder"], [], []),
    "colon": (r"\bcolon", ["Colon"], [], []),
    "rectum": (r"rect(um|al)\b", ["Rectum"], [], []),
    "duodenum": (r"duoden", ["Duodenum"], [], []),
    "stomach": (r"stomach|gastric", ["Stomach"], [], []),
    "small bowel": (r"small (bowel|intestine)", ["Small Bowel"], [], []),
    "esophagus": (r"esophag|oesophag", ["Esophagus"], [], []),
    "trachea": (r"trache", ["Trachea"], [], []),
    "larynx": (r"laryn", ["Larynx"], [], []),
    "spinal cord": (r"spinal cord", ["Spinal Cord"], [], []),
    "brain stem": (r"brain\s*stem", ["Brain Stem"], [], []),
    "temporal lobe": (r"temporal lobe", ["Left Temporal Lobe", "Right Temporal Lobe"], [], []),
    "parotid": (r"parotid", ["Left Parotid", "Right Parotid"], [], []),
    "mandible": (r"mandib", ["Left Mandible", "Right Mandible"], [], []),
    "femoral head": (r"femoral head|femur", ["Left Femoral Head", "Right Femoral Head"], [], []),
    "humerus head": (r"humer", ["Left Humerus Head", "Right Humerus Head"], [], []),
    "eye": (r"\beyes?\b|eyeball", ["Left Eye", "Right Eye"], [], []),
    "ear": (r"\bears?\b", ["Left Ear", "Right Ear"], [], []),
    "tooth": (r"\btooth|\bteeth", ["Tooth"], [], []),
}
DIS_ORGAN = {"Brain Edema": "brain", "Brain Enhancing Tumor": "brain", "Brain Non-enhancing Tumor": "brain",
             "Liver Cancer": "liver", "Kidney Cancer": "kidney", "Lung Cancer": "lung"}
TUMOR_RE = r"tumou?r|cancer|malignan|benign|neoplas|carcinom|\bmass(es)?\b"
DISEASE_RE = r"abnormal|lesion|disease|patholog|healthy|\bnormal\b|edema|oedema"
STRUCTS = [n for n in CATS if n not in {"Nodule", "Cardiomegaly", "Mass", "Pneumonia", "Atelectasis", "Effusion",
                                        "Pneumothorax", "Infiltrate"}]  # the 39 CT/MRI classes (DEIMv2's classes)


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def questions(split):
    return [q for q in rj(f"{S.PROC}/questions_{split}.jsonl") if q["modality"] != "X-Ray"]


def images():
    return {sp: sorted({q["image"] for q in questions(sp)}) for sp in ["train", "test"]}


def src_img(img):
    return f"{S.SLAKE_IMGS}/{img}/source.jpg"


# ------------------------------------------------------------------------------------------------ question parsing
def group_classes(g, t):
    """Classes of organ group g, restricted to one side when the question says 'left <organ>' / 'right <organ>'."""
    cls = GROUPS[g][1]
    if len(cls) == 2:
        side = re.search(r"\b(left|right)\s+(" + GROUPS[g][0].replace("\\b", "") + ")", t)
        if side:
            cls = [c for c in cls if c.lower().startswith(side.group(1))]
    return cls


def parse_rules(q):
    t = q["question"].lower()
    specific = [d for d in DIS if re.search(S.DISEASES[d], t)]
    groups = [g for g, (rx, *_r) in GROUPS.items() if re.search(rx, t)]
    kind = "tumor" if re.search(TUMOR_RE, t) else "disease" if re.search(DISEASE_RE, t) else "none"
    return {"kind": kind, "specific": specific, "groups": groups}


def codes_for(parse, t, variant):
    """Ordered list of class names the question gets; ['*'] = every detected box; [] = ClinFusion alone."""
    kind, specific, groups = parse["kind"], parse["specific"], parse["groups"]
    out = []
    if specific:
        for d in specific:
            out += [d] + group_classes(DIS_ORGAN[d], t)
        for g in groups:
            out += group_classes(g, t)
    elif kind in ("tumor", "disease"):
        k = 3 if kind == "tumor" else 2
        if groups:
            for g in groups:
                out += group_classes(g, t) + GROUPS[g][k]
        else:
            out = list(TUM if kind == "tumor" else DIS)
    else:
        if variant == "all":
            return ["*"]
        for g in groups:
            out += group_classes(g, t)
    return list(dict.fromkeys(out))


LLM_PROMPT = """You will see a question asked about a CT or MRI image. You do NOT see the image. Classify the question.
- "finding": "tumor" if the question is about a tumor / cancer / mass, "disease" if it is about a disease, abnormality,
  lesion, edema or whether something is normal / healthy, otherwise "none".
- "diseases": the specific diseases the question names, from this list only: {dis}
- "organs": the organs the question names or asks about, from this list only: {org}
Answer only with JSON: {{"finding": "...", "diseases": [...], "organs": [...]}}

Question: {question}"""


def stage_llm():
    from vllm import LLM, SamplingParams
    qs = {q["question"] for sp in ["train", "test"] for q in questions(sp)}
    qs = sorted(qs)
    llm = LLM("Qwen/Qwen3-14B", tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.85)
    sp_ = SamplingParams(temperature=0.0, max_tokens=200)
    msgs = [[{"role": "user", "content": LLM_PROMPT.format(dis=", ".join(d.lower() for d in DIS),
                                                           org=", ".join(GROUPS), question=x)}] for x in qs]
    outs = llm.chat(msgs, sp_, chat_template_kwargs={"enable_thinking": False})
    res, bad = [], 0
    for x, o in zip(qs, outs):
        txt = o.outputs[0].text.split("</think>")[-1]
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            j = json.loads(m.group(0))
        except Exception:
            j, bad = {}, bad + 1
        kind = str(j.get("finding", "none")).lower()
        kind = kind if kind in ("tumor", "disease") else "none"
        dl = {str(d).lower() for d in j.get("diseases", []) or []}
        gl = [str(g).lower() for g in j.get("organs", []) or []]
        res.append({"question": x, "raw": o.outputs[0].text, "kind": kind,
                    "specific": [d for d in DIS if d.lower() in dl], "groups": [g for g in GROUPS if g in gl]})
    wj(f"{OUT}/llm_parse.jsonl", res)
    print("llm parse:", len(res), "distinct questions,", bad, "unparseable (-> none)")


# ------------------------------------------------------------------------------------------------ detection + masks
def stage_items():
    os.makedirs(OUT, exist_ok=True)
    wj(f"{OUT}/items_det.jsonl", [{"id": img, "image": src_img(img), "prompts": [s.lower() for s in STRUCTS]}
                                  for ims in images().values() for img in ims])
    print("items:", sum(len(v) for v in images().values()), "images,", len(STRUCTS), "classes")


def det_of(img):
    f = f"{OUT}/det/{img}.npz"
    if not os.path.exists(f):
        return []
    z = np.load(f)
    low = {s.lower(): s for s in STRUCTS}
    return [(low[str(l)], float(s), b.tolist()) for l, s, b in zip(z["labels"], z["scores"], z["boxes"])]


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
    os.makedirs(f"{OUT}/sam3", exist_ok=True)
    n = 0
    for ims in images().values():
        for img in ims:
            f = f"{OUT}/sam3/{img}.npz"
            if os.path.exists(f):
                continue
            pil = Image.open(src_img(img)).convert("RGB")
            W, H = pil.size
            labs, scs, ms = [], [], []
            dets = det_of(img)
            if dets:
                with torch.inference_mode():
                    st = m.encode_image(np.asarray(pil))
                    for k, s, (x0, y0, x1, y1) in dets:
                        pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W))
                        pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                        if pm.shape != (H, W):
                            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                        labs.append(k); scs.append(s); ms.append(pm)
            np.savez_compressed(f, labels=np.array(labs), scores=np.array(scs, np.float32),
                                masks=np.array(ms, bool).reshape(-1, H, W))
            n += 1
    print("sam3 done,", n, "images processed")


# ------------------------------------------------------------------------------------------------ assemble
def cfg_name(parser, thr, variant, cap=8):
    return f"{parser}_t{int(round(thr * 100)):02d}_{variant}" + ("" if cap == 8 else f"_c{cap}")


def all_cfgs():
    return [(p, t, v) for p in PARSERS for t in THRS for v in VARIANTS]


def stage_assemble():
    llm = {r["question"]: r for r in rj(f"{OUT}/llm_parse.jsonl")}
    counts, conf = {}, {}
    for thr in THRS:
        for sp, ims in images().items():
            os.makedirs(f"{OUT}/maps_t{int(round(thr * 100)):02d}/{sp}", exist_ok=True)
            for img in ims:
                f = f"{OUT}/sam3/{img}.npz"
                z = np.load(f)
                size = Image.open(src_img(img)).size
                parts = [(str(l), float(s), np.asarray(mk, bool)) for l, s, mk in zip(z["labels"], z["scores"], z["masks"])
                         if s >= thr and np.asarray(mk).any()]
                # organs first (largest first), diseases painted over them (largest first)
                parts.sort(key=lambda p: (p[0] in DIS, -int(p[2].sum())))
                lm = np.zeros(size[::-1], np.uint8)
                for k, s, mk in parts:
                    if mk.shape != lm.shape:
                        mk = np.array(Image.fromarray(mk.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
                    lm[mk] = CATS[k]
                Image.fromarray(lm).save(f"{OUT}/maps_t{int(round(thr * 100)):02d}/{sp}/{img}.png")
                present = {int(c) for c in np.unique(lm) if c}
                conf[(thr, img)] = {CATS[k]: s for k, s, _ in parts if CATS[k] in present}
    for p, thr, v in all_cfgs():
        for cap in CAPS:
            name = cfg_name(p, thr, v, cap)
            for sp in ["train", "test"]:
                rows, nfb, ncap = [], 0, 0
                for q in questions(sp):
                    t = q["question"].lower()
                    parse = parse_rules(q) if p == "rules" else llm[q["question"]]
                    want = codes_for(parse, t, v)
                    have = conf[(thr, q["image"])]
                    if want == ["*"]:
                        got = list(have)
                    else:
                        got = [CATS[c] for c in want if CATS[c] in have]
                    got = sorted(got, key=lambda c: -have[c])
                    if len(got) > cap:
                        ncap += 1
                    got = got[:cap]
                    if not got:
                        nfb += 1
                        continue
                    rows.append(dict(q, named_codes=got, has_gt_mask=False,
                                     want=want if want == ["*"] else want, conf=[round(have[c], 3) for c in got]))
                wj(f"{OUT}/q_{name}/questions_{sp}.jsonl", rows)
                counts[f"{name}_{sp}"] = {"stage": len(rows), "clinfusion_alone": nfb, "capped": ncap}
    json.dump(counts, open(f"{OUT}/counts.json", "w"), indent=1)
    for k, c in counts.items():
        if not re.search(r"_c[0-9]+_(train|test)$", k):
            print(f"{k:<28} {c}")


def same_as_cap8(name_cap, split="train"):
    """True when the capped question file equals the cap-8 one (same regions for every question)."""
    a = open(f"{OUT}/q_{name_cap}/questions_{split}.jsonl").read()
    b = open(f"{OUT}/q_{re.sub(r'_c[0-9]+$', '', name_cap)}/questions_{split}.jsonl").read()
    return a == b


# ------------------------------------------------------------------------------------------------ reports
def merged(run_eval, base):
    """Cascade score per base id: the stage's judged answer if the question was routed to it, else ClinFusion alone."""
    st = {r["id"]: r for r in rj(run_eval)} if os.path.exists(run_eval) else None
    if st is None:
        return None
    sc = {i: (1.0 if (st[i] if i in st else b)["score"] else 0.0) for i, b in base.items()}
    return sc, set(st)


def mcnemar(a, b):
    import math
    w = sum(1 for i in a if a[i] and not b[i]); l = sum(1 for i in a if b[i] and not a[i])
    p = math.erfc(abs(w - l) / math.sqrt(w + l) / math.sqrt(2)) if w + l else 1.0
    return w, l, p


def stage_report():
    base = {r["id"]: r for r in rj(BASE)}
    b0 = {i: (1.0 if r["score"] else 0.0) for i, r in base.items()}
    acc = lambda d: 100 * sum(d.values()) / len(d)
    lines = [f"DEIMv2 cascade, SLAKE CT/MRI test ({len(base)} questions). ClinFusion alone: {acc(b0):.1f}. "
             "Cascade = stage answer when the question gets >= 1 region, else ClinFusion alone. Cap 8. Judge Qwen3-14B (MediX).",
             f"{'config':<20} {'routed':>6} {'best':>6} {'seed':>4} {'W/L':>8} {'p':>8} {'mean':>6}  seeds 0..5"]
    best = {}
    for p, thr, v in all_cfgs():
        name = cfg_name(p, thr, v)
        accs = []
        for k in range(6):
            m = merged(f"{RES}/casc_{name}_s{k}_pred_medix_eval.jsonl", base)
            accs.append((acc(m[0]), k, m) if m else None)
        ok = [a for a in accs if a]
        if not ok:
            continue
        bst = max(ok, key=lambda a: a[0])
        w, l, pv = mcnemar(bst[2][0], b0)
        best[name] = {"acc": bst[0], "seed": bst[1], "seeds_ranked": [a[1] for a in sorted(ok, key=lambda a: -a[0])]}
        lines.append(f"{name:<20} {len(bst[2][1]):>6} {bst[0]:>6.1f} {'s' + str(bst[1]):>4} {f'{w}/{l}':>8} {pv:>8.2g} "
                     f"{sum(a[0] for a in ok) / len(ok):>6.1f}  " + " ".join(f"{a[0]:.1f}" if a else "-" for a in accs))
    lines.append("")
    lines.append("Kept weights tested as-is (not retrained): test6 = runs/alpha_vector; m97b = runs/m97b_v2_pred_all_s1")
    for w_ in ["test6", "m97b"]:
        for p, thr, v in all_cfgs():
            name = cfg_name(p, thr, v)
            m = merged(f"{RES}/kept_{w_}_{name}_pred_medix_eval.jsonl", base)
            if m:
                w, l, pv = mcnemar(m[0], b0)
                lines.append(f"  {w_:<6} {name:<20} routed {len(m[1]):>4}  {acc(m[0]):5.1f}  W/L {w}/{l}  p {pv:.2g}")
    lines.append("")
    lines.append("Routing counts (test): " + json.dumps({k: v for k, v in json.load(open(f"{OUT}/counts.json")).items()
                                                        if k.endswith("_test") and not re.search(r"_c[0-9]+_test$", k)}))
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/report.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if len(best) == len(all_cfgs()):
        vals = sorted(best.items(), key=lambda kv: -kv[1]["acc"])
        top, low = vals[0][0], vals[-1][0]
        mean = sum(b["acc"] for b in best.values()) / len(best)
        mid = min((k for k in best if k not in (top, low)), key=lambda k: abs(best[k]["acc"] - mean))
        fu = {"best": top, "worst": low, "closest_to_mean": mid, "mean": mean,
              "seeds": {k: best[k]["seeds_ranked"][:3] for k in (top, low, mid)}}
        json.dump(fu, open(f"{RES}/followup.json", "w"), indent=1)
        print("followup:", json.dumps(fu))


def stage_report2():
    base = {r["id"]: r for r in rj(BASE)}
    acc = lambda d: 100 * sum(d.values()) / len(d)
    fu = json.load(open(f"{RES}/followup.json"))
    lines = ["Region-cap follow-up (user 13/12): best / worst / closest-to-mean configs, caps 6 / 8 / 10, the config's 3 best "
             "cap-8 seeds. 'same data' = the capped question file equals cap 8 (no question has more regions than the cap).",
             f"{'role':<16} {'config':<20} {'seed':>4} {'cap 6':>8} {'cap 8':>8} {'cap 10':>8}"]
    for role in ["best", "worst", "closest_to_mean"]:
        cfg = fu[role]
        for k in fu["seeds"][cfg]:
            cells = []
            for cap in CAPS:
                n = cfg if cap == 8 else f"{cfg}_c{cap}"
                if cap != 8 and same_as_cap8(n) and same_as_cap8(n, "test"):
                    cells.append("same data")
                    continue
                m = merged(f"{RES}/casc_{n}_s{k}_pred_medix_eval.jsonl", base)
                cells.append(f"{acc(m[0]):.1f}" if m else "-")
            lines.append(f"{role:<16} {cfg:<20} {'s' + str(k):>4} " + " ".join(f"{c:>8}" for c in cells))
    open(f"{RES}/report_cap.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ any-box variant
# User order 14/12: "une config où la présence de n'importe quelle boîte est suffisante". No question parser: EVERY
# question whose image has >= 1 DEIMv2 box kept at the threshold goes to the stage with ALL those boxes (cap 8, highest
# confidence first); no kept box -> ClinFusion alone. Configs any_t25 / t40 / t50 / t75 (same maps_t<T> as the cascade).
def any_name(thr):
    return f"any_t{int(round(thr * 100)):02d}"


def stage_anybox():
    counts = {}
    for thr in THRS:
        T = f"{int(round(thr * 100)):02d}"
        conf = {}
        for sp, ims in images().items():
            for img in ims:
                z = np.load(f"{OUT}/sam3/{img}.npz")
                parts = {str(l): float(s) for l, s, mk in zip(z["labels"], z["scores"], z["masks"])
                         if s >= thr and np.asarray(mk).any()}
                present = {int(c) for c in np.unique(np.array(Image.open(f"{OUT}/maps_t{T}/{sp}/{img}.png"))) if c}
                conf[img] = {CATS[k]: s for k, s in parts.items() if CATS[k] in present}
        for sp in ["train", "test"]:
            rows, nfb, ncap = [], 0, 0
            for q in questions(sp):
                have = conf[q["image"]]
                got = sorted(have, key=lambda c: -have[c])
                if len(got) > 8:
                    ncap += 1
                got = got[:8]
                if not got:
                    nfb += 1
                    continue
                rows.append(dict(q, named_codes=got, has_gt_mask=False, want=["any"], conf=[round(have[c], 3) for c in got]))
            wj(f"{OUT}/q_{any_name(thr)}/questions_{sp}.jsonl", rows)
            counts[f"{any_name(thr)}_{sp}"] = {"stage": len(rows), "clinfusion_alone": nfb, "capped": ncap}
    json.dump(counts, open(f"{OUT}/counts_any.json", "w"), indent=1)
    for k, c in counts.items():
        print(f"{k:<16} {c}")


def stage_report_any():
    base = {r["id"]: r for r in rj(BASE)}
    b0 = {i: (1.0 if r["score"] else 0.0) for i, r in base.items()}
    acc = lambda d: 100 * sum(d.values()) / len(d)
    lines = [f"Any-box cascade (user 14/12), SLAKE CT/MRI test ({len(base)} questions). ClinFusion alone: {acc(b0):.1f}. "
             "Stage (all kept DEIMv2 boxes, cap 8) when the image has >= 1 box at the threshold, else ClinFusion alone. "
             "No question parser. Judge Qwen3-14B (MediX).",
             f"{'config':<10} {'routed':>6} {'best':>6} {'seed':>4} {'W/L':>8} {'p':>8} {'mean':>6}  seeds 0..5"]
    for thr in THRS:
        name = any_name(thr)
        accs = []
        for k in range(6):
            m = merged(f"{RES}/casc_{name}_s{k}_pred_medix_eval.jsonl", base)
            accs.append((acc(m[0]), k, m) if m else None)
        ok = [a for a in accs if a]
        if not ok:
            continue
        bst = max(ok, key=lambda a: a[0])
        w, l, pv = mcnemar(bst[2][0], b0)
        lines.append(f"{name:<10} {len(bst[2][1]):>6} {bst[0]:>6.1f} {'s' + str(bst[1]):>4} {f'{w}/{l}':>8} {pv:>8.2g} "
                     f"{sum(a[0] for a in ok) / len(ok):>6.1f}  " + " ".join(f"{a[0]:.1f}" if a else "-" for a in accs))
    lines.append("")
    lines.append("Kept weights tested as-is (not retrained): test6 = runs/alpha_vector; m97b = runs/m97b_v2_pred_all_s1")
    for w_ in ["test6", "m97b"]:
        for thr in THRS:
            m = merged(f"{RES}/kept_{w_}_{any_name(thr)}_pred_medix_eval.jsonl", base)
            if m:
                w, l, pv = mcnemar(m[0], b0)
                lines.append(f"  {w_:<6} {any_name(thr):<10} routed {len(m[1]):>4}  {acc(m[0]):5.1f}  W/L {w}/{l}  p {pv:.2g}")
    lines.append("")
    lines.append("Routing counts: " + json.dumps(json.load(open(f"{OUT}/counts_any.json"))))
    open(f"{RES}/report_any.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"items": stage_items, "llm": stage_llm, "sam3": stage_sam3, "assemble": stage_assemble,
     "report": stage_report, "report2": stage_report2,
     "anybox": stage_anybox, "report_any": stage_report_any}[sys.argv[1]]()
