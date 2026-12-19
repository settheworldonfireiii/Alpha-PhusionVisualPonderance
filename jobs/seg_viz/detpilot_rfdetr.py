# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_rfdetr.py on 2026-12-18
"""RF-DETR (Roboflow `rfdetr`, Apache-2.0) adapter for the detector pilot, see detpilot_common.py for the contract.
Env: /scratch.global/radke149/seg_viz/envs/rfdetr (torch 2.6.0+cu124, rfdetr 1.13.1 [train,loggers]).

Dataset: detpilot/rfdetr_ds/{train,valid,test} -> symlinks to detpilot/coco/{train,val,val}. Category ids 0..38 are
contiguous, sorted and all kept by rfdetr's filter_parent_categories (supercategory 'slake' names no category), so the
library's label index == COCO category id == slake.yaml index: no remap / background class needed in the export
(rfdetr's head adds its own no-object slot internally).

  python detpilot_rfdetr.py train     # RF-DETR-L (rf-detr-large-2026.pth, COCO) fine-tune, 100 ep, seed 0, 1-4 GPUs, eff. batch 16
  python detpilot_rfdetr.py detect    # best (EMA, val mAP) checkpoint -> detpilot/det_rfdetr_l_ft.json, conf >= 0.05
  python detpilot_rfdetr.py check     # CPU smoke test: dataset label map, model build, 1-image forward (no training)
(zeroshot dropped by user order.)
"""
import json, os, sys
B = "/scratch.global/radke149/seg_viz"; P = os.environ.get("DETPILOT_P", f"{B}/detpilot")
sys.path.insert(0, f"{B}/scripts")
import detpilot_common as C

DS = f"{P}/rfdetr_ds"; OUT = f"{P}/rfdetr_l_ft"
WEIGHTS = f"{P}/weights/rf-detr-large-2026.pth"          # COCO-pretrained RF-DETR-L, pre-downloaded
CONF = 0.05
# Train-time resize: the default CPU aug backend uses albumentations (antialias-free) when rfdetr[augment] is
# installed, torchvision resize otherwise; predict() must match (see RFDETR.predict docstring).
try:
    import albumentations  # noqa: F401
    ANTIALIAS = False
except ImportError:
    ANTIALIAS = True


def _check_labels():
    from rfdetr.datasets.coco import filter_parent_categories, annotated_category_ids
    nm = C.names()
    for sp in ["train", "valid"]:
        d = json.load(open(f"{DS}/{sp}/_annotations.coco.json"))
        kept = filter_parent_categories(d["categories"], annotated_category_ids(d))
        m = {int(c["id"]): k for k, c in enumerate(kept)}
        assert all(m[i] == i for i in m) and [kept[i]["name"] for i in range(len(kept))] == [nm[i] for i in range(len(nm))], sp
        print(sp, len(d["images"]), "images", len(d["annotations"]), "boxes; label index == category id == slake.yaml, n =", len(kept))
    return len(nm)


def train():
    from rfdetr import RFDETRLarge
    _check_labels()
    import torch
    # 1, 2 or 4 visible GPUs (CUDA_VISIBLE_DEVICES); per-GPU batch 4, grad accum so that 4 * n * accum = 16 (effective
    # batch 16 = the library's recommended fine-tune setting, so its default lr applies unchanged). n > 1 -> DDP.
    n = torch.cuda.device_count(); assert n in (1, 2, 4), f"need 1, 2 or 4 GPUs, got {n}"
    m = RFDETRLarge(pretrain_weights=WEIGHTS)
    m.train(dataset_dir=DS, output_dir=OUT, aug_config={},  # user 10/12: no horizontal flip (18 Left/Right classes)
            epochs=100, batch_size=4, grad_accum_steps=16 // (4 * n), seed=0,
            num_workers=4, accelerator="gpu", devices=n, strategy="ddp" if n > 1 else "auto",
            tensorboard=True, progress_bar=None)


def _load_ft(device):
    from rfdetr import RFDETR
    ck = f"{OUT}/checkpoint_best_total.pth"
    m = RFDETR.from_checkpoint(ck, device=device)
    nm = C.names()
    cn = list(m.class_names) if not isinstance(m.class_names, dict) else [m.class_names[k] for k in sorted(m.class_names)]
    assert cn[:len(nm)] == [nm[i] for i in range(len(nm))], (cn, nm)
    return m, nm


def detect():
    from PIL import Image
    import torch
    m, nm = _load_ft("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for it in C.items():
        im = Image.open(it["image"]).convert("RGB")
        d = m.predict(im, threshold=CONF, antialias=ANTIALIAS, include_source_image=False)
        res[it["id"]] = [{"name": nm[int(c)], "conf": float(s), "box": [float(v) for v in b]}
                         for b, s, c in zip(d.xyxy, d.confidence, d.class_id) if int(c) in nm]
    json.dump(res, open(C.out_json(f"{P}/det_rfdetr_l_ft.json"), "w"))
    print(len(res), "items,", sum(map(len, res.values())), "boxes ->", f"{P}/det_rfdetr_l_ft.json")


def check():
    """CPU smoke test (no training): label map, model build with a 39-class head, dataset load, 1 forward + predict."""
    import torch
    from PIL import Image
    from rfdetr import RFDETRLarge
    torch.set_num_threads(2)
    n = _check_labels()
    m = RFDETRLarge(pretrain_weights=WEIGHTS, num_classes=n, device="cpu")
    print("built, resolution", m.model_config.resolution, "num_classes", m.model_config.num_classes)
    from rfdetr.datasets.coco import CocoDetection
    ds = CocoDetection(f"{DS}/valid", f"{DS}/valid/_annotations.coco.json", transforms=None)
    img, tgt = ds[0]
    print("dataset ok:", len(ds), "items; first labels", tgt["labels"].tolist() if hasattr(tgt, "__getitem__") and "labels" in tgt else tgt)
    it = C.items()[0]; im = Image.open(it["image"]).convert("RGB")
    d = m.predict(im, threshold=0.0, antialias=ANTIALIAS, include_source_image=False)
    print("predict ok:", it["id"], im.size, len(d), "dets; max box", d.xyxy.max(0) if len(d) else None, "classes<", n)


if __name__ == "__main__":
    {"train": train, "detect": detect, "check": check}[sys.argv[1]]()
