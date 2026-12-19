"""UPDATE user 11/12 ~20h30: NO detector comparison: ONE detector = the best of our other experiments (detector pilot
choice, data/bestdet/choice.json), fine-tuned on the RadGenome boxes below; no UniBiomed. 'select' then only reports
its box quality (val + test) and records it as the choice. The text below describes the first (superseded) plan.

RadGenome-ChestCT region test with PREDICTED boxes (user order 11/12: "comparaison avec les vrais détecteurs" +
"boîte prédite par le meilleur prédicteur de boîtes selon nos expériences"; user: RadGenome only, not MedReg/MeCoVQA,
whose box IS the question). RadGenome questions name their region in words ("... in the bone?"), so a detector has to
find it. region_test6 gave the stage the REFERENCE box (bounding box of the region mask on the slice) -> Medical-SAM3.
Here the box comes from a detector:
  candidates = the detector pilot's fine-tuned detectors (zzzx_ox_det_pilot recipe: 100 epochs, effective batch 16,
  seed 0, no horizontal flip), RE-TRAINED on RadGenome TRAIN-split region boxes (10 classes), + UniBiomed zero-shot
  (text prompt = region name -> mask -> bounding box), as in vindr_pred.
  Detector training images (train split volumes only, never validation = our test): user 11/12 "1 coupe / volume":
  ONE axial slice per volume, for the region of one of that volume's train questions drawn at random (seed 0), built
  exactly like the question slices (slice where that region's mask is largest, rotated 180 deg, that
  region's window); labels = boxes of every region whose mask is non-empty on that slice. 10% of the train volumes
  (seed 0) are held out: they select the best box producer (class-mean IoU of the top-confidence box of the question's
  region vs its reference box; vindr_pred rule) and are the detectors' val set.
  Comparison table: every candidate's IoU / Acc@0.5 on the held-out slices AND on the 1,997 test question slices
  (against the reference boxes of region_test6).
  Best candidate -> box -> Medical-SAM3 untuned (box prompt only, thr 0.1, best instance) -> mask -> test 6 exactly
  (stage trained on the 1,035 train questions with predicted masks, tested with predicted masks; as vindr_pred / z98).
  A question whose region is not found keeps no region (as vindr_pred). Train-question slices come from train volumes
  the detectors were trained on (in-sample boxes, as vindr_pred).

  python rg_det.py data      # any env with nibabel (slake-vllm): YOLO dataset + items
  python rg_det.py select    # any env: score det_*.json + UniBiomed -> choice.json + comparison table
  python rg_det.py masks     # env medsam3, 1 GPU: chosen boxes -> Medical-SAM3 -> data/maskq/radgenome_pred/box
"""
import collections, glob, json, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = "/scratch.global/radke149/mask_protocol"
SRC = f"{M}/data/maskq/radgenome"
OUT = f"{M}/data/maskq/radgenome_pred"
B = "/scratch.global/radke149/seg_viz"
W = f"{B}/radgenome_det"          # DETPILOT_W: slake.yaml (10 RadGenome classes) + yolo_data
P = f"{B}/detpilot_radgenome"     # DETPILOT_P: detector work dir, det_*.json
D = f"{M}/data/rg_det"            # items, UniBiomed output, choice
RG_MASK = "/scratch.global/radke149/data/region_ds/radgenome/region_masks"
REGIONS = ["lung", "abdomen", "mediastinum", "heart", "bone", "esophagus", "pleura", "trachea and bronchie", "breast", "thyroid"]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def window(region):
    return (-600, 1500) if region in ("lung", "pleura", "trachea and bronchie") else (400, 1800) if region == "bone" else (40, 400)


def stage_data():
    import nibabel as nib
    import region_prep as RP
    from PIL import Image
    raw = {r["id"]: r for sp in ["train", "test"] for r in rj(f"{SRC}/raw_{sp}.jsonl")}
    built_tr = rj(f"{SRC}/built_train.jsonl")
    vols = sorted({raw[r["id"]]["volume"] for r in built_tr})
    random.Random(0).shuffle(vols)
    held = set(vols[:max(1, len(vols) // 10)])
    names = {i: n for i, n in enumerate(REGIONS)}
    import yaml
    os.makedirs(W, exist_ok=True)
    yaml.safe_dump({"path": f"{W}/yolo_data", "train": "train/images", "val": "val/images", "names": names},
                   open(f"{W}/slake.yaml", "w"), sort_keys=False)  # file name kept: the pilot adapters read <W>/slake.yaml
    val_items, n_img = [], collections.Counter()
    rng = random.Random(0)
    for v in vols:
        sp = "val" if v in held else "train"
        os.makedirs(f"{W}/yolo_data/{sp}/images", exist_ok=True); os.makedirs(f"{W}/yolo_data/{sp}/labels", exist_ok=True)
        stem = v[:-len(".nii.gz")]
        masks = {}
        for r in REGIONS:
            f = f"{RG_MASK}/seg_{stem}/{r}.nii.gz"
            if os.path.exists(f):
                masks[r] = np.asarray(nib.load(f).dataobj) > 0
        vol = np.asarray(nib.load(RP.rg_volume(v)).dataobj)
        qreg = sorted({raw[q["id"]]["region"] for q in built_tr if raw[q["id"]]["volume"] == v} & {r for r, m in masks.items() if m.any()})
        pick = rng.choice(qreg) if qreg else None  # user 11/12: ONE slice per volume (the region of one of its questions)
        for r, m in masks.items():
            if r != pick:
                continue
            k = int(m.sum((0, 1)).argmax())
            s = vol[:, :, k].T[::-1, ::-1]
            lv, wd = window(r)
            img = (np.clip((s - (lv - wd / 2)) / wd, 0, 1) * 255).astype(np.uint8)
            H, Wd = img.shape
            name = f"{stem}__{r.replace(' ', '_')}"
            p = f"{W}/yolo_data/{sp}/images/{name}.png"
            Image.fromarray(img).convert("RGB").save(p)
            lines, gt = [], {}
            for c, r2 in enumerate(REGIONS):
                if r2 not in masks:
                    continue
                mk = masks[r2][:, :, k].T[::-1, ::-1]
                ys, xs = np.nonzero(mk)
                if not len(xs):
                    continue
                b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                gt[r2] = b
                lines.append(f"{c} {(b[0] + b[2]) / 2 / Wd:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / Wd:.6f} {(b[3] - b[1]) / H:.6f}")
            open(f"{W}/yolo_data/{sp}/labels/{name}.txt", "w").write("\n".join(lines) + "\n")
            n_img[sp] += 1
            if sp == "val":
                val_items.append({"id": f"val:{name}", "image": p, "prompts": [r], "target": r, "gt_box": gt[r]})
    items = list(val_items)
    for sp, tag in [("train", "trainq"), ("test", "test")]:
        for q in rj(f"{SRC}/built_{sp}.jsonl"):
            r = raw[q["id"]]["region"]
            items.append({"id": f"{tag}:{q['id']}", "image": q["path"], "prompts": [r], "target": r, "gt_box": q["box_px"]})
    wj(f"{D}/items.jsonl", items)
    print("detector images:", dict(n_img), "| volumes train/held-out:", len(vols) - len(held), len(held),
          "| items: val", len(val_items), "trainq", sum(i["id"].startswith("trainq:") for i in items),
          "test", sum(i["id"].startswith("test:") for i in items))


def iou(a, b):
    if a is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def det_box(dets, target):
    c = [d for d in dets if d["name"] == target]
    return max(c, key=lambda d: d["conf"])["box"] if c else None


def uni_box(item_id, target):
    f = f"{D}/unibiomed/{item_id}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    for lab, m in zip(z["labels"], z["masks"]):
        if str(lab) == target and m.any():
            ys, xs = np.nonzero(m)
            return [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
    return None


def candidates():
    c = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{P}/det_*.json"))}
    out = {n: (lambda it, d=d: det_box(d.get(it["id"], []), it["target"])) for n, d in c.items()}
    if glob.glob(f"{D}/unibiomed/*.npz"):
        out["unibiomed_zeroshot"] = lambda it: uni_box(it["id"], it["target"])
    return out


def stage_select():
    items = rj(f"{D}/items.jsonl")
    cands = candidates()
    rep = {}
    for n, f in cands.items():
        rep[n] = {}
        for part in ["val", "test"]:
            per = collections.defaultdict(list)
            for it in items:
                if it["id"].split(":")[0] == part:
                    per[it["target"]].append(iou(f(it), it["gt_box"]))
            allv = [v for vs in per.values() for v in vs]
            rep[n][part] = {"class_mean_iou": float(np.mean([np.mean(v) for v in per.values()])),
                            "question_mean_iou": float(np.mean(allv)), "acc_at_0.5": float(np.mean([v >= 0.5 for v in allv])),
                            "found": float(np.mean([v > 0 for v in allv])), "n": len(allv)}
    best = max(rep, key=lambda n: rep[n]["val"]["class_mean_iou"])
    json.dump({"choice": best, "report": rep}, open(f"{D}/choice.json", "w"), indent=1)
    print("Box producers on RadGenome (reference = bounding box of the region mask on the slice). val = held-out 10% of the"
          " train volumes (selection); test = the 1,997 test question slices (information only).")
    print(f"{'producer':<22} {'val cls-IoU':>11} {'val q-IoU':>9} {'val Acc.5':>9} | {'test cls-IoU':>12} {'test q-IoU':>10} {'test Acc.5':>10} {'test found':>10}")
    for n, r in sorted(rep.items(), key=lambda x: -x[1]["val"]["class_mean_iou"]):
        v, t = r["val"], r["test"]
        print(f"{n:<22} {v['class_mean_iou']:11.3f} {v['question_mean_iou']:9.3f} {v['acc_at_0.5']:9.3f} | "
              f"{t['class_mean_iou']:12.3f} {t['question_mean_iou']:10.3f} {t['acc_at_0.5']:10.3f} {t['found']:10.3f}")
    print("CHOICE:", best, f"(held-out val, class-mean IoU; n val {rep[best]['val']['n']})")


def stage_masks():
    import torch
    from pathlib import Path
    from PIL import Image
    ch = json.load(open(f"{D}/choice.json"))["choice"]
    f = candidates()[ch]
    items = {it["id"]: it for it in rj(f"{D}/items.jsonl")}
    repo = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
    sys.path[:0] = [repo, f"{repo}/inference"]
    import sam3_inference
    sam3_inference.SAM3_ROOT = Path(repo)
    m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
        "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0])
    m.load_model()
    os.makedirs(f"{OUT}/box/masks", exist_ok=True)
    for sp, tag in [("train", "trainq"), ("test", "test")]:
        rows, nobox = [], 0
        for q in rj(f"{SRC}/gtbox/questions_{sp}.jsonl"):
            it = items[f"{tag}:{q['id']}"]
            b = f(it)
            ok = False
            if b is not None:
                fn = f"{OUT}/box/masks/{q['id']}.npz"
                if not os.path.exists(fn):
                    pil = Image.open(q["path"]).convert("RGB"); Wd, H = pil.size
                    with torch.inference_mode():
                        st = m.encode_image(np.asarray(pil))
                        pm = m.predict_box(st, (int(b[0]), int(b[1]), max(int(b[0]) + 1, int(round(b[2]))),
                                                max(int(b[1]) + 1, int(round(b[3])))), (H, Wd))
                    pm = np.zeros((H, Wd), bool) if pm is None else np.squeeze(pm).astype(bool)
                    if pm.shape != (H, Wd):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((Wd, H), Image.NEAREST)) > 0
                    np.savez_compressed(fn, masks=pm[None], labels=np.array(["region"]), src=np.array([ch]))
                ok = bool(np.load(fn)["masks"][0].any())
            nobox += not ok
            rows.append(dict(q, pred_box=b, box_idx=[0] if ok else [], boxes=[["region", ch]] if ok else []))
        wj(f"{OUT}/box/questions_{sp}.jsonl", rows)
        if sp == "test":
            wj(f"{OUT}/questions_test.jsonl", rows)
        print(sp, len(rows), "questions,", nobox, "without a predicted region (no box or empty mask); producer", ch)


if __name__ == "__main__":
    {"data": stage_data, "select": stage_select, "masks": stage_masks}[sys.argv[1]]()
