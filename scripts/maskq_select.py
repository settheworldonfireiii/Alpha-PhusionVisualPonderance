"""User 08/12: before the SLAKE-other / VQA-RAD / PathVQA mask tests, pick from the GT tests already run
(seg_viz/results/gt_report.json = MSD brain / liver / lung, 6 classes; seg_viz/results/slake_det_report.txt = SLAKE test
CT/MRI, 164 (image, class) pairs):
  1) box -> mask: every masker fed the SAME ground-truth boxes (maskq_gtbox.py: Medical-SAM3 untuned, Medical-SAM3
     fine-tuned on SLAKE, SAM ViT-H), Dice vs GT; score = mean over the 4 sets (MSD brain, liver, lung, SLAKE CT/MRI) of
     the class-mean Dice. (Rows with boxes from other models, earlier tests, are printed for information only.)
  2) box FROM A WORD (user 08/12 "ajouter test de choisir la boîte à partir du mot"): each producer gets the term and
     returns a box (YOLO-ft / MedROV: their detection; UniBiomed, BiomedParse, Medical-SAM3 text, MedCLIP-SAMv2: the
     bounding box of their mask); box IoU vs the GT box (bounding box of the class's GT mask), missing box = 0;
     class-mean per set on MSD (6 classes) and SLAKE test CT/MRI (seg_viz/data/out/<producer>/slakedet); ranking by the
     mean of the two sets (YOLO-ft was trained on SLAKE train: its SLAKE score is in-domain; MSD is shown apart);
     used as an ordered fallback list per term;
  3) word -> mask: the text model with the best mean of (SLAKE class-mean Dice, MSD class-mean Dice) among the models
     measured on both (UniBiomed, BiomedParse).
Writes data/maskq/choice.json and prints the table. Pathology has no GT test here: the choice is from radiology only."""
import json
import os
import re

import numpy as np

SEG = "/scratch.global/radke149/seg_viz/results"
OUT = os.environ.get("MASKQ_ROOT", "/scratch.global/radke149/mask_protocol/data/maskq") + "/choice.json"
TEXT = ["unibiomed", "biomedparse"]
BOXSRC = ["yolo_ft", "medrov", "biomedparse", "unibiomed", "medsam3", "medclipsam2"]


def slake_box_iou(src):
    """Class-mean box IoU on SLAKE test CT/MRI (slakedet items) of producer src, or None if not run."""
    from PIL import Image
    root = f"/scratch.global/radke149/seg_viz/data/out/{src}/slakedet"
    if not os.path.isdir(root):
        return None
    P = "/scratch.global/radke149/mask_protocol/data"
    cat = {v: int(k) for k, v in json.load(open(f"{P}/slake_proc/categories.json")).items()}

    def bb(m):
        ys, xs = np.nonzero(m)
        return None if len(xs) == 0 else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)

    def iou(a, b):
        if a is None or b is None:
            return 0.0
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / u if u > 0 else 0.0

    per = {}
    for it in map(json.loads, open("/scratch.global/radke149/seg_viz/data/slakedet_items.jsonl")):
        lab = np.array(Image.open(f"{P}/slake_proc/gt/{it['id']}.png"))
        f = f"{root}/{it['id']}.npz"
        p = np.load(f, allow_pickle=True) if os.path.exists(f) else None
        pl = [str(x) for x in p["labels"]] if p is not None else []
        for c in it["prompts"]:
            gb = bb(lab == cat[c]); v = 0.0
            if p is not None and c in pl:
                if "masks" in p.files:
                    pm = p["masks"][pl.index(c)]
                    if pm.shape != lab.shape:
                        pm = np.array(Image.fromarray(pm.astype(np.uint8)).resize(lab.shape[::-1], Image.NEAREST)).astype(bool)
                    v = iou(bb(pm), gb)
                else:  # box producers: best-scoring box of the term
                    ks = [i for i, x in enumerate(pl) if x == c]
                    k = max(ks, key=lambda i: float(p["scores"][i]))
                    v = iou(np.asarray(p["boxes"][k], float) * (lab.shape[1] / float(Image.open(it["image"]).size[0])), gb)
            per.setdefault(c, []).append(v)
    return float(np.mean([np.mean(v) for v in per.values()]))


def gtbox_dice(mk):
    """{set: class-mean Dice} of maskq_gtbox.py outputs for masker mk, or None if not run."""
    from PIL import Image
    root = f"/scratch.global/radke149/seg_viz/data/out/gtbox_{mk}"
    if not os.path.isdir(root):
        return None
    P = "/scratch.global/radke149/mask_protocol/data"
    cat = {v: int(k) for k, v in json.load(open(f"{P}/slake_proc/categories.json")).items()}
    res = {}
    for ds in ["msd_brain", "msd_liver", "msd_lung", "slake"]:
        f = (f"/scratch.global/radke149/seg_viz/data/slakedet_items.jsonl" if ds == "slake"
             else f"/scratch.global/radke149/seg_viz/data/gt_{ds}_items.jsonl")
        per = {}
        for it in map(json.loads, open(f)):
            if ds == "slake":
                lab = np.array(Image.open(f"{P}/slake_proc/gt/{it['id']}.png"))
                gts = {c: lab == cat[c] for c in it["prompts"]}
            else:
                g = np.load(it["gt"], allow_pickle=True)
                gts = {str(l): g["masks"][k] for k, l in enumerate(g["labels"]) if g["masks"][k].any()}
            pf = f"{root}/{ds}/{it['id']}.npz"
            p = np.load(pf, allow_pickle=True) if os.path.exists(pf) else None
            pl = [str(x) for x in p["labels"]] if p is not None else []
            for c, gm in gts.items():
                d = 0.0
                if c in pl:
                    pm = p["masks"][pl.index(c)]
                    if pm.shape != gm.shape:
                        pm = np.array(Image.fromarray(pm.astype(np.uint8)).resize(gm.shape[::-1], Image.NEAREST)).astype(bool)
                    d = 2 * (pm & gm).sum() / max(1, pm.sum() + gm.sum())
                per.setdefault(c, []).append(d)
        res[ds] = float(np.mean([np.mean(v) for v in per.values()]))
    return res


def main():
    g = json.load(open(f"{SEG}/gt_report.json"))
    classes = [(ds, c) for ds in sorted(g) if ds.startswith("msd") for c in g[ds].get("biomedparse", {})]
    assert len(classes) == 6, classes

    def msd(model, key):
        v = [g[ds].get(model, {}).get(c, {}).get(key) for ds, c in classes]
        return float(np.mean([x or 0.0 for x in v])) if any(x is not None for x in v) else None

    slake = open(f"{SEG}/slake_det_report.txt").read()

    def slake_cm(pat):
        m = re.search(pat + r".*?class-mean Dice ([0-9.]+)", slake)
        return float(m.group(1)) if m else None

    lines = ["1) box -> mask, GT boxes (class-mean Dice per set; mean of the 4 sets)"]
    maskers = {}
    for mk in ["medsam3", "medsam3_ft", "sam_vith"]:
        per = gtbox_dice(mk)
        if per is None:
            lines.append(f"   {mk:10s} not run"); continue
        maskers[mk] = {**per, "score": float(np.mean(list(per.values())))}
        lines.append(f"   {mk:10s} " + "  ".join(f"{k} {v:.3f}" for k, v in per.items()) + f"  mean {maskers[mk]['score']:.3f}")
    masker = max(maskers, key=lambda k: maskers[k]["score"])
    lines.append("   (info, earlier test, boxes from other models: Medical-SAM3 vs SAM ViT-H, MSD mean over sources "
                 + ", ".join(f"{mk} {np.mean([x for x in [msd(f'{mk}_box_{s}', 'dice') for s in ['biomedparse', 'unibiomed', 'medrov', 'medsam3', 'medclipsam2']] if x is not None]):.3f}"
                             for mk in ["medsam3", "sam_vith"]) + ")")

    lines.append("2) box from a word: box IoU vs GT box, class-mean (missing = 0); rank = mean of MSD and SLAKE")
    boxes = {}
    for s in BOXSRC:
        m, sl = msd(s, "box_iou"), slake_box_iou(s)
        if m is None or sl is None:
            lines.append(f"   {s:12s} MSD {m}  SLAKE {sl}  (not ranked: missing a set)"); continue
        boxes[s] = {"msd": m, "slake": sl, "score": (m + sl) / 2}
    rank = sorted(boxes, key=lambda s: -boxes[s]["score"])
    for s in rank:
        lines.append(f"   {s:12s} MSD {boxes[s]['msd']:.3f}  SLAKE {boxes[s]['slake']:.3f}  mean {boxes[s]['score']:.3f}")

    lines.append("3) word -> mask (class-mean Dice)")
    text = {}
    for t, sl in [("unibiomed", r"UniBiomed, text"), ("biomedparse", r"BiomedParse, text")]:
        text[t] = {"slake": slake_cm(sl), "msd": msd(t, "dice")}
        text[t]["score"] = float(np.mean([text[t]["slake"], text[t]["msd"]]))
        lines.append(f"   {t:12s} SLAKE {text[t]['slake']:.3f}  MSD {text[t]['msd']:.3f}  mean {text[t]['score']:.3f}")
    word = max(text, key=lambda k: text[k]["score"])
    ch = {"box_masker": masker, "box_rank": rank, "word_model": word, "slake_box_first": "yolo_ft",
          "detail": {"maskers": maskers, "box_iou": boxes, "text": text}}
    lines.append(f"CHOICE: box -> mask = {masker}; box producer order = {rank} (SLAKE: yolo_ft first, measured on SLAKE "
                 f"itself); word -> mask = {word}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(ch, open(OUT, "w"), indent=1)
    open(OUT.replace(".json", ".txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
