# copied from /scratch.global/radke149/seg_viz/scripts/prompts.py on 2026-12-18
"""Per-image text prompts for the overlay job (user order 04/12, decision a: the organ/disease terms found in the image's
own test questions and answers). VQA-RAD: every distinct test image (203). PathVQA: a random sample of 100 distinct test
images (seed 0, decision b). Output: seg_viz/data/<task>_items.jsonl {image, task, prompts, questions}.
Terms = longest-match of a fixed lexicon (organs, structures, diseases/lesions; plural folded) in question + answer text.
Images with no term keep prompts=[] (no mask; MedROV still runs with the full lexicon as vocabulary)."""
import json, os, random, re, sys
W = "/scratch.global/radke149/slake_compare"
OUT = "/scratch.global/radke149/seg_viz/data"
LEX = """liver;spleen;kidney;left kidney;right kidney;pancreas;gallbladder;stomach;colon;small bowel;bowel;duodenum;
esophagus;bladder;urinary bladder;prostate;uterus;ovary;adrenal gland;aorta;inferior vena cava;heart;left ventricle;
right ventricle;atrium;lung;left lung;right lung;trachea;bronchus;diaphragm;rib;clavicle;spine;vertebra;spinal cord;
pelvis;femur;femoral head;humerus;skull;brain;cerebellum;brainstem;brain stem;ventricle;lateral ventricle;thalamus;
basal ganglia;frontal lobe;temporal lobe;parietal lobe;occipital lobe;orbit;eye;sinus;mandible;parotid;thyroid;
breast;lymph node;mediastinum;pleura;pericardium;appendix;rectum;skin;muscle;bone;artery;vein;vessel;blood vessel;
gland;epithelium;mucosa;nucleus;cell;tissue;
tumor;tumour;mass;nodule;lesion;cyst;abscess;cancer;carcinoma;adenocarcinoma;metastasis;lymphoma;glioma;
glioblastoma;meningioma;edema;brain edema;hemorrhage;haemorrhage;hematoma;infarct;infarction;stroke;ischemia;
aneurysm;dissection;thrombus;embolism;stenosis;calcification;effusion;pleural effusion;pneumothorax;pneumonia;
consolidation;opacity;infiltrate;atelectasis;cardiomegaly;fibrosis;emphysema;fracture;dislocation;
obstruction;dilation;hydronephrosis;hydrocephalus;cirrhosis;fatty liver;stone;kidney stone;gallstone;
appendicitis;diverticulitis;colitis;necrosis;granuloma;inflammation;ulcer;polyp;fluid;air;free air;
herniation;hernia;thickening;enlargement""".replace("\n", "")
TERMS = sorted({t.strip().lower() for t in LEX.split(";") if t.strip()}, key=len, reverse=True)

def find_terms(text):
    t = " " + re.sub(r"[^a-z0-9 ]", " ", text.lower()) + " "
    t = re.sub(r"(\w)(es|s) ", r"\1 ", t) + t  # crude plural fold, keep original too
    found = []
    for term in TERMS:
        if f" {term} " in t and not any(term in f for f in found):
            found.append(term)
    return found

def load(task):
    rows = [json.loads(l) for l in open(f"{W}/medix_{task}/medix_items.jsonl")]
    import hashlib
    by, first = {}, {}
    for r in rows:  # one JPEG per question: group identical files (same pixels -> same bytes)
        h = hashlib.md5(open(r["image"], "rb").read()).hexdigest()
        first.setdefault(h, r["image"])
        by.setdefault(first[h], []).append(r)
    return by

os.makedirs(OUT, exist_ok=True)
for task, n in [("rad_vqa", None), ("path_vqa", 100)]:
    by = load(task)
    imgs = sorted(by)
    if n:
        imgs = sorted(random.Random(0).sample(imgs, n))
    with open(f"{OUT}/{task}_items.jsonl", "w") as f:
        k = 0
        for im in imgs:
            qs = by[im]
            pr = []
            for q in qs:
                for t in find_terms(q["question"] + " " + str(q["answer"])):
                    if t not in pr: pr.append(t)
            k += bool(pr)
            f.write(json.dumps({"image": im, "task": task, "prompts": pr,
                                "questions": [{"q": q["question"], "a": q["answer"]} for q in qs]}) + "\n")
    print(task, "images", len(imgs), "with >=1 prompt", k)
json.dump(TERMS, open(f"{OUT}/lexicon.json", "w"))
