"""SLAKE -> data for the mask protocol (env: envs/medsam3, needs pycocotools).

Outputs in data/slake_proc/:
  coco_{train,test}.json   COCO json (RLE masks, one annotation per class per image) for Medical-SAM3 (COCO_FROM_JSON).
                           CT/MRI only: X-ray mask.png is the image with the box drawn on it, not a mask.
  gt/<img>.png             GT label map (uint8 class code from mask.txt, 0 = background), CT/MRI only.
  questions_{train,test}.jsonl  English questions: id, image, question, answer, answer_type, modality,
                           has_gt_mask, named_codes (structures the question names; region variant "named").
  categories.json          code -> name.
"""
import json, os, re, sys
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

ROOT = "/scratch.global/radke149/mask_protocol/data"
IMGS = f"{ROOT}/slake/imgs"
HF = "/scratch.global/radke149/dataset_search_20261130/dl/slake_hf"
OUT = f"{ROOT}/slake_proc"
os.makedirs(f"{OUT}/gt", exist_ok=True)

CODES = {int(k): v.strip() for k, v in (l.split(":", 1) for l in open(f"{HF}/mask.txt") if ":" in l)}
LESIONS = {c for c, n in CODES.items() if re.search(r"cancer|tumor|edema", n, re.I)}

# Generic words -> codes. Plain names from mask.txt are matched separately.
GENERIC = {
    r"\blungs?\b": [c for c, n in CODES.items() if n.endswith("Lung")],
    r"\bkidneys?\b": [c for c, n in CODES.items() if n.endswith("Kidney")],
    r"\beyes?\b": [c for c, n in CODES.items() if n.endswith("Eye")],
    r"\bears?\b": [c for c, n in CODES.items() if n.endswith("Ear")],
    r"\bparotids?\b": [c for c, n in CODES.items() if "Parotid" in n],
    r"\bmandibles?\b": [c for c, n in CODES.items() if "Mandible" in n],
    r"\btemporal lobes?\b": [c for c, n in CODES.items() if "Temporal Lobe" in n],
    r"\bfemoral heads?\b": [c for c, n in CODES.items() if "Femoral Head" in n],
    r"\bhumerus heads?\b": [c for c, n in CODES.items() if "Humerus Head" in n],
    r"\b(large bowel|colon)\b": [c for c, n in CODES.items() if n == "Colon"],
    r"\bsmall (bowel|intestine)\b": [c for c, n in CODES.items() if n == "Small Bowel"],
    r"\b(brain )?tumou?rs?\b": [c for c, n in CODES.items() if "Tumor" in n],
    r"\bcancers?\b": [c for c, n in CODES.items() if "Cancer" in n],
    # questions about "the abnormality / lesion / disease" name the lesion classes
    r"\b(abnormal\w*|lesions?|diseases?|tumou?rs?|cancers?|nodules?|mass(es)?)\b": sorted(LESIONS),
}


def named_codes(q):
    ql = q.lower()
    out = {c for c, n in CODES.items() if re.search(r"\b" + re.escape(n.lower()) + r"\b", ql)}
    for pat, cs in GENERIC.items():
        # a generic word ("kidney") adds the whole group only if no member was named precisely ("right kidney")
        if re.search(pat, ql) and not (out & set(cs) and set(cs) - out):
            out |= set(cs)
    return sorted(out)


def label_map(img):
    a = np.array(Image.open(f"{IMGS}/{img}/mask.png"))
    return a[..., 0] if a.ndim == 3 else a


def main():
    json.dump(CODES, open(f"{OUT}/categories.json", "w"), indent=1)
    cats = [{"id": c, "name": n.lower()} for c, n in sorted(CODES.items())]
    for split in ("train", "test"):
        rows = [x for x in json.load(open(f"{HF}/{split}.json")) if x["q_lang"] == "en"]
        mod = {x["img_name"].split("/")[0]: x["modality"] for x in rows}
        images, anns, has_gt = [], [], {}
        for k, (img, m) in enumerate(sorted(mod.items())):
            if m == "X-Ray":
                has_gt[img] = False
                continue
            lm = label_map(img)
            assert set(np.unique(lm).tolist()) <= set(CODES) | {0}, img
            Image.fromarray(lm.astype(np.uint8)).save(f"{OUT}/gt/{img}.png")
            has_gt[img] = bool(lm.any())
            h, w = lm.shape
            images.append({"id": k, "file_name": f"{img}/source.jpg", "height": h, "width": w})
            for c in sorted(set(np.unique(lm).tolist()) - {0}):
                bm = np.asfortranarray((lm == c).astype(np.uint8))
                rle = mask_util.encode(bm)
                x, y, bw, bh = mask_util.toBbox(rle).tolist()
                rle["counts"] = rle["counts"].decode()
                anns.append({"id": len(anns), "image_id": k, "category_id": c, "segmentation": rle,
                             "bbox": [x, y, bw, bh], "area": float(mask_util.area(rle)), "iscrowd": 0})
        json.dump({"images": images, "annotations": anns, "categories": cats}, open(f"{OUT}/coco_{split}.json", "w"))
        with open(f"{OUT}/questions_{split}.jsonl", "w") as f:
            for x in rows:
                img = x["img_name"].split("/")[0]
                f.write(json.dumps({"id": x["qid"], "image": img, "question": x["question"], "answer": str(x["answer"]),
                                    "answer_type": x["answer_type"], "modality": x["modality"],
                                    "has_gt_mask": has_gt[img], "named_codes": named_codes(x["question"])}) + "\n")
        nq = sum(1 for x in rows if x["modality"] != "X-Ray")
        named = sum(1 for x in rows if named_codes(x["question"]))
        print(f"{split}: {len(rows)} questions ({nq} CT/MRI), {len(images)} CT/MRI images, "
              f"{sum(has_gt.values())} with mask, {len(anns)} class masks, {named} questions naming a structure")


if __name__ == "__main__":
    main()
