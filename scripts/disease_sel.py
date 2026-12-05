"""Disease boxes per SLAKE question (user decisions 02/12, tests 5 and 6).

- "Structure" = disease / lesion only, never an organ. SLAKE disease classes:
    CT/MRI : Brain Edema, Brain Enhancing Tumor, Brain Non-enhancing Tumor, Liver Cancer, Kidney Cancer, Lung Cancer
    X-ray  : Nodule, Cardiomegaly, Mass, Pneumonia, Atelectasis, Effusion, Pneumothorax, Infiltrate
- A question gets a disease box if (a) the question names that disease, or (b) the question contains a generic
  disease word (abnormal, lesion, tumor, disease, cancer, healthy ...): then every disease box of the image.
- Questions with no selected box are ignored (not generated, not scored).
- Boxes come from SLAKE detection.json, format [x, y, w, h] in source.jpg pixels (checked against GT masks).
"""
import json
import re

P = "/scratch.global/radke149/mask_protocol/data"
SLAKE_IMGS = f"{P}/slake/imgs"
PROC = f"{P}/slake_proc"

# disease label -> regex that names it in a question
DISEASES = {
    "Brain Edema": r"edema|oedema",
    "Brain Enhancing Tumor": r"enhancing tumou?r",
    "Brain Non-enhancing Tumor": r"non-?enhancing tumou?r",
    "Liver Cancer": r"liver cancer|cancer of (the )?liver|hepatic (cancer|tumou?r)",
    "Kidney Cancer": r"kidney cancer|cancer of (the )?kidney|renal (cancer|tumou?r)",
    "Lung Cancer": r"lung cancer|cancer of (the )?lung",
    "Nodule": r"nodule",
    "Cardiomegaly": r"cardiomegal",
    "Mass": r"\bmass(es)?\b",
    "Pneumonia": r"pneumonia",
    "Atelectasis": r"atelecta",
    "Effusion": r"effusion",
    "Pneumothorax": r"pneumothora",
    "Infiltrate": r"infiltra",
}
GENERIC = r"abnormal|lesion|tumou?r|disease|cancer|healthy|unhealthy|patholog|malignan|benign"


def boxes_of(img):
    """[(label, [x0, y0, x1, y1]) ...] disease boxes of one image, pixels."""
    out = []
    for e in json.load(open(f"{SLAKE_IMGS}/{img}/detection.json")):
        for k, (x, y, w, h) in e.items():
            if k in DISEASES:
                out.append((k, [x, y, x + w, y + h]))
    return out


def select(q, boxes):
    """Indices of the disease boxes this question gets."""
    t = q["question"].lower()
    if re.search(GENERIC, t):
        return list(range(len(boxes)))
    return [i for i, (k, _) in enumerate(boxes) if re.search(DISEASES[k], t)]


def questions(split):
    """All English SLAKE questions of the split (all modalities), each with 'boxes' = selected disease boxes."""
    rows = []
    for q in map(json.loads, open(f"{PROC}/questions_{split}.jsonl")):
        b = boxes_of(q["image"])
        q["box_idx"] = select(q, b)  # indices into boxes_of(image) = rows of the image's mask npz
        q["boxes"] = [b[i] for i in q["box_idx"]]
        rows.append(q)
    return rows


if __name__ == "__main__":
    import collections
    for split in ["train", "test"]:
        rows = questions(split)
        kept = [q for q in rows if q["boxes"]]
        print(split, len(rows), "questions,", len(kept), "with >= 1 disease box;",
              dict(collections.Counter(q["modality"] for q in kept)),
              "closed/open", dict(collections.Counter(q["answer_type"] for q in kept)),
              "images", len({q["image"] for q in kept}))
        for q in kept[:3] + kept[-3:]:
            print("   ", q["modality"], q["question"], "->", q["answer"], [k for k, _ in q["boxes"]])
