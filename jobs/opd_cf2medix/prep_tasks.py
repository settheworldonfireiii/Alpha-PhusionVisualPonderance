# copied from /scratch.global/radke149/opd_cf2medix/scripts/prep_tasks.py on 2026-12-18
"""Train prompts and MediX-protocol test items for VQA-RAD (rad_vqa), PathVQA (path_vqa) and PMC-VQA (pmc_vqa), for
OPD ClinFusion -> Qwen3-VL-30B-A3B base, the same way SLAKE was prepared.

Test items: MediX-R1's own loader (tasks.yaml, split test), saved as JPEG like slake_compare.py's prep ->
  slake_compare/medix_<task>/medix_items.jsonl (+ clin_items.jsonl empty, so slake_compare's embed only does these).
Train prompts: the same loader on split train (VQA-RAD, PathVQA), or PMC-VQA v2 train_2.csv formatted exactly like
MediX's pmc_vqa test questions ("<question>\n\nChoices:\nA. ..."; answer = text of the right choice).
Leakage guards: a train row is dropped when its image is pixel-identical to a test image (all tasks), and for PMC-VQA
also when its PMC article appears in the test set. Prompts are shuffled (seed 0) and capped at 20 x 512 = 10,240.
-> opd_cf2medix/data/train_prompts_<task>.jsonl, images in opd_cf2medix/data/imgs_<task>/.
"""
import csv
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import zipfile

from PIL import Image

W = "/scratch.global/radke149/slake_compare"
R = "/scratch.global/radke149/opd_cf2medix"
CAP = int(os.environ.get("PREP_CAP", 20 * 512))  # PREP_CAP=0: no cap
KEEP_TEST_IMAGES = os.environ.get("KEEP_TEST_IMAGES") == "1"  # 1: keep train rows whose image is also a test image
SUFFIX = os.environ.get("PREP_SUFFIX", "")  # written to train_prompts_<task><SUFFIX>.jsonl
TEST_WRITE = os.environ.get("PREP_TEST_WRITE", "1") == "1"  # 0: hash the test images without rewriting medix_<task>/
spec = importlib.util.spec_from_file_location("mu", f"{W}/MediX-R1/eval/utils.py")
mu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mu)
import yaml  # noqa: E402

os.chdir(f"{W}/MediX-R1/eval")
CFG = yaml.safe_load(open("tasks.yaml"))["vlm"]


def samples(task, split):
    """MediX-R1's samples one at a time. rad_vqa / path_vqa have no choices: MediX's question is the raw question and
    its id is <task>_<row index>, so iterating the split in order gives the same items without holding every image in
    memory. pmc_vqa (test only) goes through MediX's own loader."""
    if task == "pmc_vqa":
        yield from mu.load_dataset_with_params(dict(CFG[task], split=split), task)
        return
    from datasets import load_dataset
    cfg = CFG[task]
    assert cfg["choices_column"] == [] and isinstance(cfg["question_column"], str)
    for c, x in enumerate(load_dataset(cfg["path"], split=split)):
        yield {"id": f"{task}_{c}", "image": x["image"].convert("RGB"), "question": str(x[cfg["question_column"]]).strip(),
               "answer": str(x[cfg["answer_column"]]).strip()}


def phash(img):
    return hashlib.sha1(img.convert("RGB").tobytes()).hexdigest()


def closed(ans):
    return str(ans).strip().lower() in ("yes", "no")


def test_items(task):
    out = f"{W}/medix_{task}"
    os.makedirs(f"{out}/medix_imgs", exist_ok=True)
    rows, hashes = [], set()
    for s in samples(task, "test"):
        p = f"{out}/medix_imgs/{s['id']}.jpg"
        if TEST_WRITE:
            s["image"].save(p, format="JPEG")
        hashes.add(phash(s["image"]))
        rows.append({"id": s["id"], "question": s["question"], "answer": s["answer"], "image": p})
    if TEST_WRITE:
        with open(f"{out}/medix_items.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        open(f"{out}/clin_items.jsonl", "w").close()
    print(task, "test items", len(rows), "distinct test images", len(hashes), flush=True)
    return rows, hashes


def save_train(task, rows):
    random.Random(0).shuffle(rows)
    rows = rows[:CAP] if CAP else rows
    with open(f"{R}/data/train_prompts_{task}{SUFFIX}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(task, "train prompts written", len(rows), "closed", sum(r["answer_type"] == "CLOSED" for r in rows),
          "distinct images", len({r["image"] for r in rows}), flush=True)


def hf_train(task, test_hashes):
    d = f"{R}/data/imgs_{task}"
    os.makedirs(d, exist_ok=True)
    rows, drop, seen = [], 0, {}
    for s in samples(task, "train"):
        h = phash(s["image"])
        if h in test_hashes:
            drop += 1
            if not KEEP_TEST_IMAGES:
                continue
        if h not in seen:
            seen[h] = f"{d}/{h}.png"
            if not os.path.exists(seen[h]):
                s["image"].convert("RGB").save(seen[h])
        rows.append({"id": f"{task}_train_{len(rows)}", "image": seen[h], "question": s["question"],
                     "answer": s["answer"], "lang": "en", "answer_type": "CLOSED" if closed(s["answer"]) else "OPEN"})
    print(task, "train rows", len(rows), "image in test", drop, "(kept)" if KEEP_TEST_IMAGES else "(dropped)", flush=True)
    save_train(task, rows)


def pmc_train(test_rows, test_hashes):
    src = f"{R}/data/pmc_src"
    d = f"{R}/data/imgs_pmc_vqa"
    os.makedirs(d, exist_ok=True)
    test_q = {re.sub(r"\s+", " ", r["question"].split("\n\nChoices:")[0]).strip().lower() for r in test_rows}
    test_art = {re.match(r"(PMC\d+)", r["Figure_path"]).group(1)
                for r in csv.DictReader(open(f"{src}/test_clean.csv"))}
    rows = list(csv.DictReader(open(f"{src}/train_2.csv")))
    random.Random(0).shuffle(rows)
    z = zipfile.ZipFile(f"{src}/images_2.zip")
    names = {os.path.basename(n): n for n in z.namelist() if not n.endswith("/")}
    out, drop_art, drop_img, missing = [], 0, 0, 0
    for r in rows:
        if len(out) >= CAP:
            break
        art = re.match(r"(PMC\d+)", r["Figure_path"]).group(1)
        if art in test_art:
            drop_art += 1
            continue
        n = names.get(r["Figure_path"])
        if n is None:
            missing += 1
            continue
        p = f"{d}/{r['Figure_path']}"
        if not os.path.exists(p):
            with z.open(n) as fz, open(p, "wb") as fo:
                fo.write(fz.read())
        img = Image.open(p)
        if phash(img) in test_hashes:
            drop_img += 1
            continue
        opts = [re.sub(r"^\s*[A-D]\s*:\s*", "", r[f"Choice {k}"]).strip() for k in "ABCD"]
        q = r["Question"].strip() + "\n\nChoices:" + "".join(f"\n{k}. {o}" for k, o in zip("ABCD", opts))
        ans = opts["ABCD".index(r["Answer"].strip())]
        out.append({"id": f"pmc_vqa_train_{r['index']}", "image": p, "question": q, "answer": ans, "lang": "en",
                    "answer_type": "CLOSED"})
    print("pmc_vqa kept", len(out), "dropped: article in test", drop_art, "image in test", drop_img,
          "image missing", missing, "question text also in test", sum(
              re.sub(r"\s+", " ", o["question"].split("\n\nChoices:")[0]).strip().lower() in test_q for o in out),
          flush=True)
    save_train("pmc_vqa", out)


for task in sys.argv[1:] or ["rad_vqa", "path_vqa", "pmc_vqa"]:
    rows, hs = test_items(task)
    if task == "pmc_vqa":
        pmc_train(rows, hs)
    else:
        hf_train(task, hs)
