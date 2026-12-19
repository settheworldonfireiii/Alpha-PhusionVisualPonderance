"""User 08/12, SLAKE-other / VQA-RAD / PathVQA mask tests: build the per-image mask files of the two versions from the raw
model outputs (data/maskq/<ds>/raw/<source>/<split>/<key>.npz, run_<source>.py formats) and data/maskq/choice.json.
  word: the chosen text model's mask of each term (word_model).
  box : per term, boxes from the first source of the order that gives one (SLAKE: yolo_ft first, then box_rank[0],
        box_rank[1]; other datasets: box_rank[0], box_rank[1]); a text model's box = bounding box of its mask for the
        term; YOLO / MedROV give one box per matched class ('lung' -> both lungs). Each box -> the chosen box-prompted
        masker (box prompt only), one mask per box.
Out data/maskq/<ds>/<version>/masks/<key>.npz {masks [n,H,W] bool, labels (term), src} and
questions_{train,test}.jsonl = the prep rows + box_idx (rows of the npz whose term is one of the question's terms and
whose mask is not empty) + boxes [[term, src]]; questions with no non-empty mask keep box_idx = [] (skipped by training
and by the test, as test 6 skipped questions without a box).
python -I maskq_assemble.py --ds rad_vqa --version box  (env: medsam3 for masker medsam3*, segviz for sam_vith; word: any)"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

D0 = os.environ.get("MASKQ_ROOT", "/scratch.global/radke149/mask_protocol/data/maskq")
B = "/scratch.global/radke149/seg_viz"
CKPT_FT = "/scratch.global/radke149/mask_protocol/runs/medsam3_slake2d_box/checkpoints/checkpoint.pt"
BOXONLY = {"yolo_ft", "medrov"}


def bbox(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def load_raw(D, src, sp, key):
    f = f"{D}/raw/{src}/{sp}/{key}.npz"
    return np.load(f, allow_pickle=True) if os.path.exists(f) else None


def term_boxes(p, src, term, size):
    """Boxes (x0, y0, x1, y1) in image pixels that source src gives for term."""
    if p is None:
        return []
    pl = [str(x) for x in p["labels"]]
    if src in BOXONLY:
        return [tuple(int(round(float(v))) for v in p["boxes"][i]) for i, x in enumerate(pl) if x == term]
    if term not in pl:
        return []
    m = p["masks"][pl.index(term)].astype(bool)
    if m.shape != (size[1], size[0]):
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    b = bbox(m)
    return [b] if b else []


class Masker:
    def __init__(self, name):
        self.name = name
        if name == "sam_vith":
            sys.path.insert(0, f"{B}/repos/MedCLIP-SAMv2/segment-anything")
            from segment_anything import sam_model_registry, SamPredictor
            self.pr = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{B}/ckpt/sam_vit_h_4b8939.pth").to("cuda"))
        else:
            import torch
            self.torch = torch
            R = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
            sys.path[:0] = [R, f"{R}/inference"]
            import sam3_inference
            from pathlib import Path
            sam3_inference.SAM3_ROOT = Path(R)
            ck = CKPT_FT if name == "medsam3_ft" else glob.glob(
                "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0]
            self.mm = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=ck)
            self.mm.load_model()

    def set_image(self, pil):
        self.HW = (pil.size[1], pil.size[0])
        if self.name == "sam_vith":
            self.pr.set_image(np.asarray(pil))
        else:
            with self.torch.inference_mode():
                self.st = self.mm.encode_image(np.asarray(pil))

    def __call__(self, b):
        H, W = self.HW
        if self.name == "sam_vith":
            mk, _, _ = self.pr.predict(box=np.array(b, float), multimask_output=False)
            return mk[0].astype(bool)
        with self.torch.inference_mode():
            pm = self.mm.predict_box(self.st, b, (H, W))
        if pm is None:
            return np.zeros((H, W), bool)
        pm = np.squeeze(pm).astype(bool)
        if pm.shape != (H, W):
            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
        return pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["slake_other", "rad_vqa", "path_vqa", "slake_dis"])
    ap.add_argument("--version", required=True, choices=["box", "word"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ch = json.load(open(f"{D0}/choice.json"))
    D = f"{D0}/{a.ds}"
    O = f"{D}/{a.version}"
    os.makedirs(f"{O}/masks", exist_ok=True)
    order = ((["yolo_ft"] if a.ds.startswith("slake") else []) + ch["box_rank"][:2]) if a.version == "box" else [ch["word_model"]]
    masker = Masker(ch["box_masker"]) if a.version == "box" else None
    json.dump({"version": a.version, "order": order, "masker": ch["box_masker"] if masker else None,
               "word_model": ch["word_model"]}, open(f"{O}/config.json", "w"), indent=1)
    for sp in ["train", "test"]:
        items = [json.loads(l) for l in open(f"{D}/items_{sp}.jsonl")]
        if a.limit:
            items = items[:a.limit]
        rows_of = {}
        srcs = collections.Counter()
        for it in items:
            f = f"{O}/masks/{it['id']}.npz"
            if not os.path.exists(f):
                pil = Image.open(it["image"]).convert("RGB")
                W, H = pil.size
                masks, labels, src = [], [], []
                if a.version == "word":
                    p = load_raw(D, order[0], sp, it["id"])
                    pl = [str(x) for x in p["labels"]] if p is not None else []
                    for t in it["prompts"]:
                        m = p["masks"][pl.index(t)].astype(bool) if t in pl else np.zeros((H, W), bool)
                        if m.shape != (H, W):
                            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                        masks.append(m); labels.append(t); src.append(order[0])
                else:
                    raws = {s: load_raw(D, s, sp, it["id"]) for s in order}
                    enc = False
                    for t in it["prompts"]:
                        for s in order:
                            bs = [b for b in term_boxes(raws[s], s, t, (W, H)) if b[2] > b[0] and b[3] > b[1]]
                            if bs:
                                break
                        for b in bs:
                            if not enc:
                                masker.set_image(pil); enc = True
                            masks.append(masker(b)); labels.append(t); src.append(s)
                        if not bs:
                            masks.append(np.zeros((H, W), bool)); labels.append(t); src.append("none")
                np.savez_compressed(f, masks=np.stack(masks), labels=np.array(labels), src=np.array(src))
            z = np.load(f, allow_pickle=True)
            ne = [bool(m.any()) for m in z["masks"]]
            rows_of[it["id"]] = [(str(l), str(s), e) for l, s, e in zip(z["labels"], z["src"], ne)]
            srcs.update(str(s) for s, e in zip(z["src"], ne) if e)
        out, n_with = [], 0
        for q in map(json.loads, open(f"{D}/questions_{sp}.jsonl")):
            if q["image"] not in rows_of:
                continue
            idx = [i for i, (l, s, e) in enumerate(rows_of[q["image"]]) if e and l in q["terms"]]
            q["box_idx"] = idx
            q["boxes"] = [[rows_of[q["image"]][i][0], rows_of[q["image"]][i][1]] for i in idx]
            n_with += bool(idx)
            out.append(q)
        with open(f"{O}/questions_{sp}.jsonl", "w") as fo:
            fo.writelines(json.dumps(q) + "\n" for q in out)
        print(f"{a.ds} {a.version} {sp}: {len(items)} images; non-empty masks by source {dict(srcs)}; "
              f"questions with >= 1 mask {n_with}/{len(out)}", flush=True)


if __name__ == "__main__":
    main()
