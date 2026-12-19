# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_masks.py on 2026-12-18
"""User 12/12: compare the detector-pilot boxes not only by IoU but by their BIAS (systematic shift / size error) and by the
MASKS they produce. Same SLAKE test CT/MRI items as the pilot (seg_viz/data/slakedet_items.jsonl, 57 images, GT masks).
Detectors = every fine-tuned file scored by detpilot_common.report (detpilot/det_*_ft.json + slake_det/det_yolo_ft.json +
slake_det/det_medrov_ft.json). Box per (image, class) = best-confidence box of that class (same rule as the pilot report and
as bestdet.py / test 6). Reference row 'gt_box' = the GT box(es) of the class (one Medical-SAM3 call per GT box, union).

  bias   (CPU): per GT box, offset of the predicted box centre from the GT centre in units of GT width / height (signed
         mean = systematic shift, |.| mean = typical shift), log size ratio (signed = too big/too small, |.| = size error).
  sam    (env medsam3, 1 GPU): box -> Medical-SAM3 untuned checkpoint_2D, box prompt only, thr 0.1, best instance
         (exactly the test-6 / z98 / bestdet mask step) -> data/out/medsam3_box_pilot_<det>/slakedet/<id>.npz
  report (CPU): Dice vs GT mask (missing box = Dice 0) + mask-centroid shift vs GT-mask centroid -> results/detpilot_masks_report.txt
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
B = "/scratch.global/radke149/seg_viz"
sys.path.insert(0, f"{B}/scripts")
import slake_det as SD  # noqa: E402  gt(img) -> (GT boxes, label map), NAME2C

ITEMS = [json.loads(l) for l in open(f"{B}/data/slakedet_items.jsonl")]


def det_files():
    fs = sorted(glob.glob(f"{B}/detpilot/det_*_ft.json")) + [f"{B}/slake_det/det_yolo_ft.json", f"{B}/slake_det/det_medrov_ft.json"]
    return {os.path.basename(f)[4:-5]: f for f in fs if os.path.exists(f)}


def best(ds, n):
    c = [x for x in ds if x["name"].lower() == n.lower()]
    return max(c, key=lambda x: x["conf"])["box"] if c else None


def prompt_boxes(name, dets, it, n):
    if name == "gt_box":
        return [g for m, g in SD.gt(it["id"])[0] if m == n]
    b = best(dets.get(it["id"], []), n)
    return [b] if b is not None else []


def bias():
    L = ["Box bias vs GT boxes (per GT box; offsets in units of GT width/height; size = log(pred/GT), +0.69 = twice as big).",
         f"{'detector':<14}{'found':>6}{'dx':>7}{'dy':>7}{'med dx':>7}{'med dy':>7}{'|shift|':>8}{'far':>6}{'far1':>6}{'logW':>7}{'logH':>7}{'|logW|':>7}{'|logH|':>7}{'meanIoU':>8}"]
    for name, f in det_files().items():
        d = json.load(open(f)); r = []
        for it in ITEMS:
            gb = SD.gt(it["id"])[0]
            for n, g in gb:
                if n not in it["prompts"]:
                    continue
                b = best(d.get(it["id"], []), n)
                single = sum(m == n for m, _ in gb) == 1
                if b is None:
                    r.append(None); continue
                gw, gh = g[2] - g[0], g[3] - g[1]; bw, bh = b[2] - b[0], b[3] - b[1]
                dx = ((b[0] + b[2]) - (g[0] + g[2])) / 2 / gw; dy = ((b[1] + b[3]) - (g[1] + g[3])) / 2 / gh
                r.append((dx, dy, np.hypot(dx, dy), np.log(max(bw, 1) / gw), np.log(max(bh, 1) / gh), SD.iou(b, g), single))
        a = np.array([x for x in r if x is not None])
        iou_all = np.mean([0.0 if x is None else x[5] for x in r])
        L.append(f"{name:<14}{len(a):>3}/{len(r):<3}{a[:,0].mean():7.3f}{a[:,1].mean():7.3f}{np.median(a[:,0]):7.3f}{np.median(a[:,1]):7.3f}{np.median(a[:,2]):8.3f}{np.mean(a[:,2] > .5):6.3f}{np.mean(a[a[:,6] == 1][:,2] > .5):6.3f}"
                 f"{a[:,3].mean():7.3f}{a[:,4].mean():7.3f}{np.abs(a[:,3]).mean():7.3f}{np.abs(a[:,4]).mean():7.3f}{iou_all:8.3f}")
    L.append("dx/dy: signed mean centre shift (+ = right/down); med dx/dy: signed median; |shift|: MEDIAN centre distance; far: share of found boxes whose centre is > 0.5 GT size away; far1: same, only GT boxes whose class has ONE box in the image "
             "(57/200 GT boxes share their class with another box of the same image, e.g. two kidneys or several lesions: one best box cannot match both); found boxes only except meanIoU (miss = 0).")
    return L


def sam():
    R = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"; sys.path[:0] = [R, f"{R}/inference"]
    import sam3_inference; from pathlib import Path; sam3_inference.SAM3_ROOT = Path(R)
    mm = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
        "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0]); mm.load_model()
    runs = {"gt_box": None, **{k: json.load(open(f)) for k, f in det_files().items()}}
    for it in ITEMS:
        pil = Image.open(it["image"]).convert("RGB"); w, h = pil.size; st = mm.processor.set_image(pil)
        for name, dets in runs.items():
            O = f"{B}/data/out/medsam3_box_pilot_{name}/slakedet"; os.makedirs(O, exist_ok=True)
            if os.path.exists(f"{O}/{it['id']}.npz"):
                continue
            masks = []
            for n in it["prompts"]:
                mk = np.zeros((h, w), bool)
                for b in prompt_boxes(name, dets, it, n):
                    pm = mm.predict_box(st, tuple(int(round(v)) for v in b), (h, w))
                    if pm is not None:
                        pm = np.squeeze(pm).astype(bool)
                        if pm.shape != (h, w):
                            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
                        mk |= pm
                masks.append(mk)
            np.savez_compressed(f"{O}/{it['id']}.npz", labels=np.array(it["prompts"]), masks=np.stack(masks))
    print("sam done", list(runs))


def centroid(m):
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) else None


def report():
    L = bias() + ["", "Masks: box -> Medical-SAM3 (untuned, box only, thr 0.1) vs GT mask (Dice per (image, class); no box/empty = 0).",
                  "mask shift = distance between predicted- and GT-mask centroids / GT-mask bbox diagonal (median, non-empty masks).",
                  f"{'detector':<14}{'pairs':>6}{'Dice':>7}{'clsDice':>8}{'Dice>=.7':>9}{'mask shift':>11}"]
    for name in ["gt_box", *det_files()]:
        D = f"{B}/data/out/medsam3_box_pilot_{name}/slakedet"
        if not os.path.isdir(D):
            L.append(f"{name:<14} not run"); continue
        per, sh = {}, []
        for it in ITEMS:
            _, lab = SD.gt(it["id"]); f = f"{D}/{it['id']}.npz"
            p = np.load(f, allow_pickle=True) if os.path.exists(f) else None
            for n in it["prompts"]:
                g = lab == SD.NAME2C[n]; pm = None
                if p is not None and n in list(p["labels"]):
                    pm = p["masks"][list(p["labels"]).index(n)]
                    if pm.shape != g.shape:
                        pm = np.array(Image.fromarray(pm.astype(np.uint8)).resize(g.shape[::-1], Image.NEAREST)).astype(bool)
                per.setdefault(n, []).append(0.0 if pm is None else 2 * (pm & g).sum() / max(1, pm.sum() + g.sum()))
                cg, cp = centroid(g), (centroid(pm) if pm is not None else None)
                if cg and cp:
                    ys, xs = np.nonzero(g); diag = np.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1)
                    sh.append(np.hypot(cp[0] - cg[0], cp[1] - cg[1]) / diag)
        a = [x for v in per.values() for x in v]
        L.append(f"{name:<14}{len(a):6d}{np.mean(a):7.3f}{np.mean([np.mean(v) for v in per.values()]):8.3f}"
                 f"{np.mean(np.array(a) >= .7):9.3f}{np.median(sh) if sh else float('nan'):11.3f}")
    os.makedirs(f"{B}/results", exist_ok=True)
    open(f"{B}/results/detpilot_masks_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    {"bias": lambda: print("\n".join(bias())), "sam": sam, "report": report}[sys.argv[1]]()
