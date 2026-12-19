"""m97b (user order 09/12): re-run of 97 (stage only) with test 6's batch / steps / masked structures / mask producer,
predicted regions for every question, 2 variants. Protocol: mask_protocol/PROTOCOL_m97b.md.

Stages (each idempotent):
  items     (any env)          data/m97b/items_yolo.jsonl: every SLAKE CT/MRI train+test image, prompts = 6 diseases + liver
  textitems (any env)          after YOLO: items_biomedparse.jsonl / items_unibiomed.jsonl (variant 1 text prompts)
  sam3      (env medsam3, GPU) Medical-SAM3 (untuned checkpoint_2D, box prompt only, thr 0.1, best instance) on
                               GT boxes (detection.json: 6 diseases + Liver) -> sam3_gt/, and on YOLO boxes -> sam3_yolo/
  assemble  (any env)          label maps (SLAKE codes): gt/<img>.png (images with >= 1 GT box),
                               pred_v1/<split>/<img>.png, pred_v2/<split>/<img>.png (every image), and the filtered
                               question files q_<v>_<regions>/questions_<split>.jsonl + counts.json

Variant 2 (pred): YOLO box -> Medical-SAM3 for every structure.
Variant 1 (pred): lung cancer, brain edema -> BiomedParse (word only, no box); liver -> UniBiomed (word only, no box);
  other diseases -> YOLO box -> Medical-SAM3; a disease NAMED in a question of the image that YOLO did not find ->
  BiomedParse with its name. BiomedParse / UniBiomed run for a structure when YOLO found it or a question of the image
  names it.
Exclusion (user 09/12, points 2 and 3): a question that gets NO region from its variant's pred maps (regions 'all': no
  structure on the image; 'named': none of the structures it names) is excluded, in train and test, for every source.
named_codes: diseases named (disease_sel regexes); generic disease word -> all 6 diseases; 'liver' -> liver (70).
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S  # noqa: E402

OUT = os.environ.get("M97B_OUT", "/scratch.global/radke149/mask_protocol/data/m97b")  # override: bestdet re-run (10/12)
CATS = {v: int(k) for k, v in json.load(open(f"{S.PROC}/categories.json")).items()}
DIS = ["Brain Edema", "Brain Enhancing Tumor", "Brain Non-enhancing Tumor", "Liver Cancer", "Kidney Cancer", "Lung Cancer"]
STRUCT = DIS + ["Liver"]
YOLO_TERM = {d: d.lower() for d in DIS} | {"Liver": "liver"}  # run_yolo_ft.py accepts SLAKE class names as-is
TEXT_TERM = {"Brain Edema": "brain edema", "Brain Enhancing Tumor": "enhancing brain tumor",  # as validated on MSD
             "Brain Non-enhancing Tumor": "non-enhancing brain tumor", "Liver Cancer": "liver tumor",
             "Kidney Cancer": "kidney tumor", "Lung Cancer": "lung tumor", "Liver": "liver"}
TERM2S = {v: k for k, v in TEXT_TERM.items()} | {v: k for k, v in YOLO_TERM.items()}
BP_ALWAYS = {"Lung Cancer", "Brain Edema"}  # variant 1: BiomedParse instead of YOLO -> SAM3
LIVER_RE = r"\bliver\b"


def questions(split):
    return [q for q in map(json.loads, open(f"{S.PROC}/questions_{split}.jsonl")) if q["modality"] != "X-Ray"]


def images():
    return {sp: sorted({q["image"] for q in questions(sp)}) for sp in ["train", "test"]}


def src_img(img):
    return f"{S.SLAKE_IMGS}/{img}/source.jpg"


def named(q):
    """Structures a question names (set of STRUCT names), and whether it uses a generic disease word."""
    t = q["question"].lower()
    gen = bool(re.search(S.GENERIC, t))
    n = {d for d in DIS if re.search(S.DISEASES[d], t)}
    if gen:
        n |= set(DIS)
    if re.search(LIVER_RE, t):
        n.add("Liver")
    return n, gen


def explicit(q):
    """Diseases explicitly named (no generic word) + liver."""
    t = q["question"].lower()
    n = {d for d in DIS if re.search(S.DISEASES[d], t)}
    if re.search(LIVER_RE, t):
        n.add("Liver")
    return n


def yolo_of(img):
    f = f"{OUT}/yolo/{img}.npz"
    if not os.path.exists(f):
        return {}
    z = np.load(f)
    return {TERM2S[str(l)]: b.tolist() for l, b in zip(z["labels"], z["boxes"])}


def stage_items():
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items_yolo.jsonl", "w") as f:
        for sp, ims in images().items():
            for img in ims:
                f.write(json.dumps({"id": img, "image": src_img(img), "prompts": [YOLO_TERM[s] for s in STRUCT]}) + "\n")
    print("items_yolo:", sum(len(v) for v in images().values()), "images")


def stage_textitems():
    byimg = {}
    for sp in ["train", "test"]:
        for q in questions(sp):
            byimg.setdefault(q["image"], set()).update(explicit(q))
    nb = nu = 0
    with open(f"{OUT}/items_biomedparse.jsonl", "w") as fb, open(f"{OUT}/items_unibiomed.jsonl", "w") as fu:
        for img, names in sorted(byimg.items()):
            y = yolo_of(img)
            bp = [s for s in sorted(BP_ALWAYS) if s in y or s in names]
            bp += [s for s in sorted(names) if s in DIS and s not in BP_ALWAYS and s not in y]  # named, YOLO missed
            if bp:
                fb.write(json.dumps({"id": img, "image": src_img(img), "prompts": [TEXT_TERM[s] for s in bp]}) + "\n"); nb += 1
            if "Liver" in y or "Liver" in names:
                fu.write(json.dumps({"id": img, "image": src_img(img), "prompts": ["liver"]}) + "\n"); nu += 1
    print("items_biomedparse:", nb, "images; items_unibiomed:", nu, "images")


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
    for d in ["sam3_gt", "sam3_yolo"]:
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    n = 0
    for sp, ims in images().items():
        for img in ims:
            gt = []
            for e in json.load(open(f"{S.SLAKE_IMGS}/{img}/detection.json")):
                for k, (x, y, w, h) in e.items():
                    if k in STRUCT:
                        gt.append((k, [x, y, x + w, y + h]))
            todo = [(d, bx) for d, bx in [("sam3_gt", gt), ("sam3_yolo", sorted(yolo_of(img).items()))]
                    if not os.path.exists(f"{OUT}/{d}/{img}.npz")]
            if not todo:
                continue
            pil = Image.open(src_img(img)).convert("RGB")
            W, H = pil.size
            with torch.inference_mode():
                st = m.encode_image(np.asarray(pil))
                for d, bx in todo:
                    labs, ms = [], []
                    for k, (x0, y0, x1, y1) in bx:
                        pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W))
                        pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                        if pm.shape != (H, W):
                            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                        labs.append(k); ms.append(pm)
                    np.savez_compressed(f"{OUT}/{d}/{img}.npz", labels=np.array(labs),
                                        masks=np.array(ms, bool).reshape(-1, H, W))
            n += 1
    print("sam3 done,", n, "images processed")


def _load(d, img):
    f = f"{OUT}/{d}/{img}.npz"
    if not os.path.exists(f):
        return []
    z = np.load(f)
    return [(str(l), m) for l, m in zip(z["labels"], z["masks"])]


def _text(model, img, size):
    f = f"{OUT}/{model}/{img}.npz"
    if not os.path.exists(f):
        return []
    z = np.load(f)
    out = []
    for l, m in zip(z["labels"], z["masks"]):
        m = np.asarray(m, bool)
        if m.shape != size[::-1]:
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
        out.append((TERM2S[str(l)], m))
    return out


def _paint(parts, size):
    lm = np.zeros(size[::-1], np.uint8)
    for k, m in sorted(parts, key=lambda p: p[0] != "Liver"):  # liver first, diseases painted over it
        if m.any():
            lm[m] = CATS[k]
    return lm


def stage_assemble():
    counts = {}
    present = {"v1": {}, "v2": {}}
    yolo_any = {}
    os.makedirs(f"{OUT}/gt", exist_ok=True)
    for sp, ims in images().items():
        for v in ["v1", "v2"]:
            os.makedirs(f"{OUT}/pred_{v}/{sp}", exist_ok=True)
        for img in ims:
            size = Image.open(src_img(img)).size
            g = _load("sam3_gt", img)
            if g:
                Image.fromarray(_paint(g, size)).save(f"{OUT}/gt/{img}.png")
            yl = _load("sam3_yolo", img)
            yolo_any[img] = sorted({k for k, _ in yl})
            v2 = _paint(yl, size)
            v1 = _paint([(k, m) for k, m in yl if k not in BP_ALWAYS and k != "Liver"]
                        + [(k, m) for k, m in _text("biomedparse", img, size)]
                        + [(k, m) for k, m in _text("unibiomed", img, size) if k == "Liver"], size)
            for v, lm in [("v1", v1), ("v2", v2)]:
                Image.fromarray(lm).save(f"{OUT}/pred_{v}/{sp}/{img}.png")
                present[v][img] = {int(c) for c in np.unique(lm) if c}
    for v in ["v1", "v2"]:
        for reg in ["all", "named"]:
            d = f"{OUT}/q_{v}_{reg}"
            os.makedirs(d, exist_ok=True)
            for sp in ["train", "test"]:
                rows, excl = [], 0
                for q in questions(sp):
                    nm, _ = named(q)
                    codes = sorted(CATS[s] for s in nm)
                    have = present[v][q["image"]]
                    keep = bool(have) if reg == "all" else bool(set(codes) & have)
                    if not keep:
                        excl += 1
                        continue
                    yl = {CATS[k] for k in yolo_any[q["image"]]}
                    q = dict(q, named_codes=codes, has_gt_mask=os.path.exists(f"{OUT}/gt/{q['image']}.png"),
                             yolo_found=bool(yl) if reg == "all" else bool(set(codes) & yl))
                    rows.append(q)
                with open(f"{d}/questions_{sp}.jsonl", "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
                counts[f"{v}_{reg}_{sp}"] = {"kept": len(rows), "excluded": excl,
                                             "yolo_found": sum(r["yolo_found"] for r in rows),
                                             "has_gt": sum(r["has_gt_mask"] for r in rows)}
    json.dump(counts, open(f"{OUT}/counts.json", "w"), indent=1)
    for k, c in counts.items():
        print(f"{k:<20} {c}")


if __name__ == "__main__":
    {"items": stage_items, "textitems": stage_textitems, "sam3": stage_sam3, "assemble": stage_assemble}[sys.argv[1]]()
