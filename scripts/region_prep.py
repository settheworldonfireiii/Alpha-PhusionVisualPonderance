"""Test 6 on downloaded region datasets (user order 09/12): MeCoVQA-Region (region given by a GT mask) and
MedRegInstruct region2text (region given by a box), EXACT test-6 protocol:
  - mask = Medical-SAM3 untuned checkpoint_2D, BOX PROMPT ONLY (threshold 0.1, best instance), the box being the
    question's region (MedRegInstruct: its <box>, 0-1000 normalised; MeCoVQA: bounding box of its GT region mask)
  - ClinFusion-8B + AlphaCLIP frozen, only the AlphaCLIP stage trained (train_alpha.py defaults: lr 1e-4, 2 epochs),
    bs 1 x accum 16; base = ClinFusion alone on the same test questions; Qwen3-14B judge, MediX protocol.
Choices (disclosed): train = 1,038 random questions per dataset (seed 0), i.e. test 6's train size -> 130 steps;
test = MeCoVQA-Region all 2,637, MedRegInstruct region2text 2,000 random (seed 0). MeCoVQA's "<region>masks/...png</region>"
(a file path) is replaced in the question text by the region's box in MedRegInstruct's format
"<box>[[x0, y0, x1, y1]]</box>" (0-1000), seen identically by the base and the stage runs.
Images (and MeCoVQA masks) come from SA-Med2D-16M (extracted by region_extract.sbatch).
RadGenome-ChestCT (user 09/12, "ajoute RadGenome"; 3D, so a 2D adaptation, disclosed): VQA rows (presence, abnormality,
size; not location, whose answer is the region itself) whose Anatomy is one of the 10 top-level regions that have a
region mask (lung, abdomen, mediastinum, heart, bone, esophagus, pleura, trachea and bronchie, breast, thyroid); question
text from the official qa_templates (random template, seed 0); image = the axial slice of the preprocessed volume where
that region's mask is largest, rotated 180 deg (radiological view), windowed (lung/pleura/trachea: L-600 W1500;
bone: L400 W1800; others: L40 W400); box = the region mask's bounding box on that slice -> Medical-SAM3 as above.
Train = train split, test = validation split (RadGenome has no test split). ClinFusion saw RadGenome in training.

  python region_prep.py lists        # samples + file lists for the extraction
  python region_prep.py build        # after extraction: boxes, items for SAM3
  python region_prep.py sam3         # env medsam3, 1 GPU: masks + maskq-format question files
Output: data/maskq/<ds>/gtbox/{questions_train,questions_test}.jsonl + masks/<id>.npz ; data/maskq/<ds>/questions_test.jsonl
"""
import glob
import json
import os
import random
import re
import sys
import zipfile

import numpy as np

M = "/scratch.global/radke149/mask_protocol"
RD = "/scratch.global/radke149/data/region_ds"
EXT = f"{RD}/samed2d/extracted"  # SA-Med2D files extracted here
OUT = f"{M}/data/maskq"
DS = ["mecovqa_region", "medreg_r2t", "radgenome"]
RG = "/scratch.global/radke149/data/region_ds/radgenome/RadGenome-ChestCT/dataset"
RG_MASK = f"{RD}/radgenome/region_masks"  # extracted by region_extract_rg.sbatch
RG_REGIONS = ["lung", "abdomen", "mediastinum", "heart", "bone", "esophagus", "pleura", "trachea and bronchie", "breast", "thyroid"]
N_TRAIN, N_TEST_MEDREG = 1038, 2000
REGION = re.compile(r"<region>(.*?)</region>")
BOX = re.compile(r"<box>\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]</box>")


def wj(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def raw_radgenome(split):
    import csv
    sp = "train" if split == "train" else "validation"
    tpl = {t: json.load(open(f"{RG}/qa_templates/{t}_template.json"))[t] for t in ["presence", "abnormality", "size"]}
    rng = random.Random(0)
    rows = []
    for t in ["presence", "abnormality", "size"]:
        for r in csv.DictReader(open(f"{RG}/radgenome_files/{sp}_vqa_{t}.csv")):
            reg = r["Anatomy"]
            if reg not in RG_REGIONS:
                continue
            ab = r.get("Finding") or r.get("Abnormality") or ""
            q = rng.choice(tpl[t]).format(abnormality=ab, region=reg)
            a = {"presence": r.get("Presence", ""), "abnormality": r.get("Abnormality", ""), "size": r.get("Size", "")}[t]
            rows.append({"volume": r["Volumename"], "region": reg, "qtype": t, "question": q, "answer": a})
    return rows


def raw(ds, split):
    if ds == "radgenome":
        return raw_radgenome(split)
    if ds == "mecovqa_region":
        z = zipfile.ZipFile(f"{RD}/mecovqa/MeCoVQA_gdrive.zip")
        name = "MeCoVQA/train/MeCoVQA-Region.json" if split == "train" else "MeCoVQA/test/MeCoVQA_Region_VQA_test.json"
        return json.load(z.open(name))
    return rj(f"{RD}/medreginstruct/MedRegInstruct/{split}/region2text.jsonl")


def stage_lists():
    pats = []
    for ds in DS:
        for split in ["train", "test"]:
            rows = raw(ds, split)
            rng = random.Random(0)
            n = N_TRAIN if split == "train" else (len(rows) if ds == "mecovqa_region" else N_TEST_MEDREG)
            if ds == "radgenome":
                rows.sort(key=lambda r: (r["volume"], r["region"], r["qtype"], r["question"]))
            rows = rng.sample(rows, min(n, len(rows)))
            out = []
            if ds == "radgenome":
                out = [dict(id=f"{ds}_{split}_{i}", **r) for i, r in enumerate(rows)]
                wj(f"{OUT}/{ds}/raw_{split}.jsonl", out)
                vols = sorted({r["volume"] for r in out})
                with open(f"{OUT}/radgenome_{split}_volumes.txt", "w") as f:
                    f.write("\n".join(vols) + "\n")
                print(ds, split, len(out), "questions on", len(vols), "volumes")
                continue
            for i, r in enumerate(rows):
                q, a = r["conversations"][0]["value"], r["conversations"][1]["value"]
                img = os.path.basename(r["image"])
                it = {"id": f"{ds}_{split}_{i}", "img_name": img, "question_raw": q, "answer": a}
                pats.append(f"*/images/{img}")
                if ds == "mecovqa_region":
                    mk = os.path.basename(REGION.search(q).group(1))
                    it["mask_name"] = mk
                    pats.append(f"*/masks/{mk}")
                out.append(it)
            wj(f"{OUT}/{ds}/raw_{split}.jsonl", out)
            print(ds, split, len(out), "questions")
    pats = sorted(set(pats))
    with open(f"{OUT}/region_extract_list.txt", "w") as f:
        f.write("\n".join(pats) + "\n")
    print(len(pats), "file patterns ->", f"{OUT}/region_extract_list.txt")


def find(name, kind):
    hits = glob.glob(f"{EXT}/**/{kind}/{name}", recursive=True)
    return hits[0] if hits else None


def rg_volume(name):
    stem = name[:-len(".nii.gz")]
    sp, n, letter, _ = stem.split("_")
    return f"{RG}/{sp}_preprocessed/{sp}_{n}/{sp}_{n}{letter}/{name}"


def rg_slice(name, region):
    """axial slice where the region mask is largest, rotated 180 deg, windowed -> (uint8 HxW image, bool HxW mask)."""
    import nibabel as nib
    stem = name[:-len(".nii.gz")]
    m = np.asarray(nib.load(f"{RG_MASK}/seg_{stem}/{region}.nii.gz").dataobj) > 0
    k = int(m.sum((0, 1)).argmax())
    v = np.asarray(nib.load(rg_volume(name)).dataobj)[:, :, k].T[::-1, ::-1]
    mk = m[:, :, k].T[::-1, ::-1]
    lv, wd = (-600, 1500) if region in ("lung", "pleura", "trachea and bronchie") else (400, 1800) if region == "bone" else (40, 400)
    img = (np.clip((v - (lv - wd / 2)) / wd, 0, 1) * 255).astype(np.uint8)
    return img, mk


def build_radgenome():
    from PIL import Image
    os.makedirs(f"{OUT}/radgenome/slices", exist_ok=True)
    for split in ["train", "test"]:
        rows, miss = [], 0
        for it in rj(f"{OUT}/radgenome/raw_{split}.jsonl"):
            try:
                img, mk = rg_slice(it["volume"], it["region"])
            except Exception:  # noqa: BLE001  (missing volume or mask)
                miss += 1; continue
            ys, xs = np.nonzero(mk)
            if not len(xs):
                miss += 1; continue
            p = f"{OUT}/radgenome/slices/{it['id']}.png"
            Image.fromarray(img).convert("RGB").save(p)
            rows.append(dict(id=it["id"], image=it["id"], path=p, question=it["question"], answer=it["answer"],
                             answer_type="CLOSED" if it["qtype"] == "presence" else "OPEN", modality="ct",
                             qtype=it["qtype"], box_px=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))
        wj(f"{OUT}/radgenome/built_{split}.jsonl", rows)
        print("radgenome", split, len(rows), "built,", miss, "missing volume/mask")


def stage_build():
    from PIL import Image
    if os.path.isdir(RG_MASK):
        build_radgenome()
    for ds in [d for d in DS if d != "radgenome"]:
        for split in ["train", "test"]:
            rows, miss = [], 0
            for it in rj(f"{OUT}/{ds}/raw_{split}.jsonl"):
                ip = find(it["img_name"], "images")
                if ip is None:
                    miss += 1; continue
                W, H = Image.open(ip).size
                q = it["question_raw"].replace("<image>\n", "").replace("<image>", "").strip()
                if ds == "mecovqa_region":
                    mp = find(it["mask_name"], "masks")
                    if mp is None:
                        miss += 1; continue
                    m = np.array(Image.open(mp)) > 0
                    if m.ndim == 3:
                        m = m.any(-1)
                    ys, xs = np.nonzero(m)
                    if not len(xs):
                        miss += 1; continue
                    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    nb = [round(1000 * box[0] / W), round(1000 * box[1] / H), round(1000 * box[2] / W), round(1000 * box[3] / H)]
                    q = REGION.sub(f"<box>[[{nb[0]}, {nb[1]}, {nb[2]}, {nb[3]}]]</box>", q)
                else:
                    b = [int(x) for x in BOX.search(q).groups()]
                    box = [b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000]
                rows.append(dict(id=it["id"], image=it["id"], path=ip, question=q, answer=it["answer"],
                                 answer_type="OPEN", modality=it["img_name"].split("_")[0], box_px=box))
            wj(f"{OUT}/{ds}/built_{split}.jsonl", rows)
            print(ds, split, len(rows), "built,", miss, "missing image/mask")


def stage_sam3():
    import torch
    from pathlib import Path
    from PIL import Image
    repo = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
    sys.path[:0] = [repo, f"{repo}/inference"]
    import sam3_inference
    sam3_inference.SAM3_ROOT = Path(repo)
    m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
        "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0])
    m.load_model()
    for ds in [d for d in DS if os.path.exists(f"{OUT}/{d}/built_test.jsonl")]:
        d = f"{OUT}/{ds}/gtbox"
        os.makedirs(f"{d}/masks", exist_ok=True)
        os.makedirs(f"{OUT}/{ds}/jpg", exist_ok=True)
        for split in ["train", "test"]:
            rows, empty = [], 0
            for r in rj(f"{OUT}/{ds}/built_{split}.jsonl"):
                f = f"{d}/masks/{r['image']}.npz"
                pil = Image.open(r["path"]).convert("RGB")
                W, H = pil.size
                jpg = f"{OUT}/{ds}/jpg/{r['id']}.jpg"
                if not os.path.exists(jpg):
                    pil.save(jpg, format="JPEG")  # MediX-protocol image, as test 6 (SLAKE medix JPEGs)
                if not os.path.exists(f):
                    x0, y0, x1, y1 = r["box_px"]
                    with torch.inference_mode():
                        st = m.encode_image(np.asarray(pil))
                        pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W))
                    pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                    if pm.shape != (H, W):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                    np.savez_compressed(f, masks=pm[None], labels=np.array(["region"]), src=np.array(["gtbox"]))
                ok = bool(np.load(f)["masks"][0].any())
                empty += not ok
                rows.append(dict(r, medix_id=r["id"], jpg=jpg, terms=["region"],
                                 box_idx=[0] if ok else [], boxes=[["region", "gtbox"]] if ok else []))
            wj(f"{d}/questions_{split}.jsonl", rows)
            if split == "test":
                wj(f"{OUT}/{ds}/questions_test.jsonl", rows)
            print(ds, split, len(rows), "questions,", empty, "empty SAM3 masks (no region for those)")


if __name__ == "__main__":
    {"lists": stage_lists, "build": stage_build, "sam3": stage_sam3}[sys.argv[1]]()
