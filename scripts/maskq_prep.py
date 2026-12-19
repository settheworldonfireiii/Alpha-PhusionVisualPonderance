"""User 08/12: test-6 replica on the OTHER SLAKE questions (no disease box: test 6 used the 233 test questions with one),
on VQA-RAD and on PathVQA, with PREDICTED masks, two versions: 'box' (box from the best box producer -> mask by the best
box-prompted masker) and 'word' (mask by the best text-prompted model). This script: questions + mask-model items.

Region of a question = the terms of seg_viz/scripts/prompts.py's lexicon (organs, structures, lesions; longest match,
crude plural fold) found in the QUESTION only (never the answer). Questions with no term are left out (no region),
as test 6 left out questions with no disease box.
  slake_other: SLAKE English questions, all modalities, with no disease box (disease_sel); image = source.jpg (train and
               test, as test 6); test generation uses the MediX JPEG (medix_id / jpg), as test 6.
  rad_vqa:     train = opd_cf2medix/data/train_prompts_rad_vqa_all.jsonl (1,793), test = MediX items (451).
  path_vqa:    train = train_prompts_path_vqa_full.jsonl (19,654), test = MediX items (6,719).
               Test JPEGs (one per question) are grouped by identical bytes: image key = first JPEG of the group.
Out data/maskq/<ds>/: questions_{train,test}.jsonl {id, image (key), path, question, answer, answer_type, modality,
terms, [medix_id, jpg]} and items_{train,test}.jsonl {id: key, image: path, prompts: terms of the image's questions}.
python maskq_prep.py   (any env with PIL)"""
import collections
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = "/scratch.global/radke149/mask_protocol"
OUT = os.environ.get("MASKQ_ROOT", f"{M}/data/maskq")
W = "/scratch.global/radke149/slake_compare"
R = "/scratch.global/radke149/opd_cf2medix/data"

_src = open("/scratch.global/radke149/seg_viz/scripts/prompts.py").read().split("def load")[0]
_ns = {}
exec(_src, _ns)
find_terms = _ns["find_terms"]


def closed(a):
    return "CLOSED" if str(a).strip().lower() in ("yes", "no") else "OPEN"


def slake_other():
    import disease_sel as S
    medix = [json.loads(l) for l in open(f"{W}/slake_results/medix_items.jsonl")]
    out = {}
    for sp in ["train", "test"]:
        qs = S.questions(sp)
        if sp == "test":
            assert len(medix) == len(qs) and all(m["question"] == q["question"] for m, q in zip(medix, qs))
        rows = []
        for k, q in enumerate(qs):
            if q["boxes"]:
                continue  # test 6's questions
            t = find_terms(q["question"])
            if not t:
                continue
            r = {"id": f"slake_{q['id']}", "image": q["image"], "path": f"{M}/data/slake/imgs/{q['image']}/source.jpg",
                 "question": q["question"], "answer": q["answer"], "answer_type": q["answer_type"],
                 "modality": q["modality"], "terms": t}
            if sp == "test":
                r.update(medix_id=medix[k]["id"], jpg=medix[k]["image"])
            rows.append(r)
        out[sp] = rows
    return out


def vqa(task, train_file):
    out = {"train": [], "test": []}
    for r in map(json.loads, open(f"{R}/{train_file}")):
        t = find_terms(r["question"])
        if t:
            out["train"].append({"id": r["id"], "image": os.path.splitext(os.path.basename(r["image"]))[0], "path": r["image"],
                                 "question": r["question"], "answer": r["answer"],
                                 "answer_type": r.get("answer_type") or closed(r["answer"]), "modality": "-", "terms": t})
    first = {}
    for r in map(json.loads, open(f"{W}/medix_{task}/medix_items.jsonl")):
        t = find_terms(r["question"])
        if not t:
            continue
        h = hashlib.md5(open(r["image"], "rb").read()).hexdigest()
        key = first.setdefault(h, "t_" + os.path.splitext(os.path.basename(r["image"]))[0])
        out["test"].append({"id": r["id"], "image": key, "path": r["image"], "question": r["question"], "answer": r["answer"],
                            "answer_type": closed(r["answer"]), "modality": "-", "terms": t,
                            "medix_id": r["id"], "jpg": r["image"]})
    return out


def main():
    for ds, data in [("slake_other", slake_other()), ("rad_vqa", vqa("rad_vqa", "train_prompts_rad_vqa_all.jsonl")),
                     ("path_vqa", vqa("path_vqa", "train_prompts_path_vqa_full.jsonl"))]:
        D = f"{OUT}/{ds}"
        os.makedirs(D, exist_ok=True)
        keys = {sp: {r["image"] for r in rows} for sp, rows in data.items()}
        assert not keys["train"] & keys["test"], (ds, "image keys shared by train and test")
        for sp, rows in data.items():
            with open(f"{D}/questions_{sp}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            items = {}
            for r in rows:
                it = items.setdefault(r["image"], {"id": r["image"], "image": r["path"], "prompts": []})
                it["prompts"] += [t for t in r["terms"] if t not in it["prompts"]]
            with open(f"{D}/items_{sp}.jsonl", "w") as f:
                f.writelines(json.dumps(it) + "\n" for it in items.values())
            c = collections.Counter(t for r in rows for t in r["terms"])
            print(f"{ds} {sp}: {len(rows)} questions, {len(items)} images, {sum(len(i['prompts']) for i in items.values())} "
                  f"(image, term) pairs; top terms {c.most_common(8)}", flush=True)


if __name__ == "__main__":
    main()
