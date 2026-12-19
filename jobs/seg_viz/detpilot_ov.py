# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_ov.py on 2026-12-18
"""Detector pilot (user order 10/12): LLMDet (CVPR 2025, Swin-L) fine-tuned on the SLAKE COCO export, then detect.

Scope (user, 10/12): only LLMDet, fine-tuned. No zero-shot runs, no MM-Grounding-DINO / Co-DINO / OWLv2.

Recipe: LLMDet's detector IS an MM-Grounding-DINO (identical architecture; the LLM only adds caption losses during
LLMDet's own pre-training and is not part of the detector). LLMDet ships no downstream fine-tuning config, so the
maintained MMDetection 3.3.0 MM-Grounding-DINO custom-COCO fine-tuning recipe is used
(configs/mm_grounding_dino/brain_tumor/grounding_dino_swin-t_finetune_8xb4_50e_brain_tumor.py: AdamW lr 1e-4,
wd 1e-4, backbone lr x0.1, grad clip 0.1, multiscale 480-800 short side / random-crop branch, MultiStep x0.1 at 80%
of the schedule), applied to the Swin-L architecture (configs/mm_grounding_dino/grounding_dino_swin-l_pretrain_all.py,
same as LLMDet configs/grounding_dino_swin_l.py) initialised from LLMDet large.pth (HF fushh7/LLMDet, Apache-2.0)
with the LLM / connector weights stripped. Text prompt = the 39 SLAKE class names (CocoDataset return_classes).
Changes vs the recipe: 100 epochs (no RepeatDataset), effective batch 16 = per-GPU batch x gradient accumulation on
one GPU, seed 0, val (COCO bbox mAP on detpilot/coco/val) every epoch, best checkpoint kept, and RandomFlip OFF by
default (horizontal flips swap Left/Right anatomy, 18 of the 39 classes are Left/Right; LLMDet's own training config
also has RandomFlip commented out). --flip restores the recipe's RandomFlip(0.5).

Env: /scratch.global/radke149/seg_viz/envs/detov_mm (python 3.10, torch 2.1.0+cu121, mmcv 2.1.0 prebuilt CUDA-op
wheel, mmengine, mmdet 3.3.0 editable from seg_viz/repos/mmdetection). Every subcommand re-execs itself in that env.

  python detpilot_ov.py prep   llmdet          # strip LLM weights -> ckpt/detov/llmdet_large_det.pth (CPU, once)
  python detpilot_ov.py config llmdet [--bs 4] [--flip] [--amp]   # write detpilot/mmdet/llmdet_l_slake.py
  python detpilot_ov.py train  llmdet [--bs 4] [--flip] [--amp]   # fine-tune (GPU) -> detpilot/mmdet/work_llmdet/
  python detpilot_ov.py detect llmdet [--thr 0.05]                # best ckpt -> detpilot/det_llmdet_ft.json
  python detpilot_ov.py check  llmdet          # CPU smoke test: config + dataset load, model build, ckpt load, 1 fwd
"""
import argparse, glob, json, os, subprocess, sys

B = "/scratch.global/radke149/seg_viz"; P = os.environ.get("DETPILOT_P", f"{B}/detpilot"); MM = f"{B}/repos/mmdetection"
ENV_PY = f"{B}/envs/detov_mm/bin/python"
CK = f"{B}/ckpt/detov"
MODELS = {"llmdet": dict(base=f"{MM}/configs/mm_grounding_dino/grounding_dino_swin-l_pretrain_all.py",
                         raw=f"{CK}/llmdet_large.pth", ckpt=f"{CK}/llmdet_large_det.pth",
                         cfg=f"{P}/mmdet/llmdet_l_slake.py", work=f"{P}/mmdet/work_llmdet")}
LLM_PREFIXES = ("lmm.", "connector.", "region_connector.", "ref_point_head.")  # top-level ref_point_head = LLMDet region-query
# branch for the LLM (the detector's own is decoder.ref_point_head); not part of MM-Grounding-DINO
EFF_BATCH, EPOCHS, SEED = 16, 100, 0

def _reexec():
    if os.path.realpath(sys.executable) != os.path.realpath(ENV_PY) and os.environ.get("DETOV_NO_REEXEC") != "1":
        os.execv(ENV_PY, [ENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
    os.environ.setdefault("HF_HOME", "/scratch.global/radke149/fastdllm/hf_cache")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"           # login profile sets 1; hf_transfer is not installed
    if MM not in sys.path: sys.path.insert(0, MM)

def names():
    import yaml
    n = yaml.safe_load(open(os.environ.get("DETPILOT_W", f"{B}/slake_det") + "/slake.yaml"))["names"]
    return tuple(n[i] for i in sorted(n))

def prep(m):
    import torch
    d = MODELS[m]
    if os.path.exists(d["ckpt"]): print("exists", d["ckpt"]); return
    c = torch.load(d["raw"], map_location="cpu", mmap=True)
    sd = {k: v for k, v in c["state_dict"].items() if not k.startswith(LLM_PREFIXES)}
    print(f"kept {len(sd)} / {len(c['state_dict'])} tensors (dropped LLM/connector keys)")
    torch.save({"state_dict": sd, "meta": {"source": d["raw"], "note": "LLMDet large detector-only"}}, d["ckpt"] + ".tmp")
    os.replace(d["ckpt"] + ".tmp", d["ckpt"])

def build_cfg(m, bs=4, flip=False, amp=False):
    from mmengine.config import Config
    d = MODELS[m]; cls = names()
    assert EFF_BATCH % bs == 0, "per-GPU batch must divide 16"
    cfg = Config.fromfile(d["base"])
    cfg.model.backbone.init_cfg = None                       # weights come from load_from (as in LLMDet's config)
    scales = [(s, 1333) for s in range(480, 801, 32)]
    train_pipeline = [
        dict(type="LoadImageFromFile"), dict(type="LoadAnnotations", with_bbox=True),
        *([dict(type="RandomFlip", prob=0.5)] if flip else []),
        dict(type="RandomChoice", transforms=[
            [dict(type="RandomChoiceResize", scales=scales, keep_ratio=True)],
            [dict(type="RandomChoiceResize", scales=[(400, 4200), (500, 4200), (600, 4200)], keep_ratio=True),
             dict(type="RandomCrop", crop_type="absolute_range", crop_size=(384, 600), allow_negative_crop=True),
             dict(type="RandomChoiceResize", scales=scales, keep_ratio=True)]]),
        dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor", "flip",
                                              "flip_direction", "text", "custom_entities"))]
    test_pipeline = [
        dict(type="LoadImageFromFile", backend_args=None, imdecode_backend="pillow"),
        dict(type="FixScaleResize", scale=(800, 1333), keep_ratio=True, backend="pillow"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor", "text",
                                              "custom_entities", "tokens_positive"))]
    meta = dict(classes=cls)
    ds = lambda sp, pipe, test: dict(type="CocoDataset", data_root=f"{P}/coco/", metainfo=meta, return_classes=True,
                                     ann_file=f"{sp}/_annotations.coco.json", data_prefix=dict(img=f"{sp}/"),
                                     pipeline=pipe, test_mode=test,
                                     **({} if test else dict(filter_cfg=dict(filter_empty_gt=False, min_size=32))))
    cfg.train_pipeline = train_pipeline; cfg.test_pipeline = test_pipeline
    cfg.train_dataloader = dict(batch_size=bs, num_workers=4, persistent_workers=True,
                                sampler=dict(type="DefaultSampler", shuffle=True),
                                batch_sampler=dict(type="AspectRatioBatchSampler"),
                                dataset=ds("train", train_pipeline, False))
    cfg.val_dataloader = dict(batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
                              sampler=dict(type="DefaultSampler", shuffle=False), dataset=ds("val", test_pipeline, True))
    cfg.test_dataloader = cfg.val_dataloader
    cfg.val_evaluator = dict(type="CocoMetric", ann_file=f"{P}/coco/val/_annotations.coco.json", metric="bbox",
                             format_only=False)
    cfg.test_evaluator = cfg.val_evaluator
    cfg.optim_wrapper = dict(type="AmpOptimWrapper" if amp else "OptimWrapper",
                             optimizer=dict(type="AdamW", lr=1e-4, weight_decay=1e-4),
                             clip_grad=dict(max_norm=0.1, norm_type=2),
                             accumulative_counts=EFF_BATCH // bs,
                             paramwise_cfg=dict(custom_keys={"absolute_pos_embed": dict(decay_mult=0.),
                                                             "backbone": dict(lr_mult=0.1)}))
    cfg.param_scheduler = [dict(type="MultiStepLR", begin=0, end=EPOCHS, by_epoch=True,
                                milestones=[int(EPOCHS * 0.8)], gamma=0.1)]
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=EPOCHS, val_interval=1)
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=EFF_BATCH)
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=10, max_keep_ckpts=1,
                                        save_best="coco/bbox_mAP", rule="greater")
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=10)
    cfg.randomness = dict(seed=SEED, deterministic=False)
    cfg.load_from = d["ckpt"]; cfg.resume = False
    cfg.work_dir = d["work"]
    os.makedirs(os.path.dirname(d["cfg"]), exist_ok=True)
    cfg.dump(d["cfg"]); print("wrote", d["cfg"], f"(bs {bs} x accum {EFF_BATCH // bs}, flip={flip}, amp={amp})")
    return d["cfg"]

def train(m, a):
    c = build_cfg(m, a.bs, a.flip, a.amp)
    os.makedirs(MODELS[m]["work"], exist_ok=True)
    cmd = [ENV_PY, f"{MM}/tools/train.py", c, "--work-dir", MODELS[m]["work"]] + (["--resume"] if a.resume else [])
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd, env={**os.environ, "PYTHONPATH": MM + os.pathsep + os.environ.get("PYTHONPATH", "")}))

def best_ckpt(m):
    w = MODELS[m]["work"]
    b = sorted(glob.glob(f"{w}/best_coco_bbox_mAP_epoch_*.pth"), key=os.path.getmtime)
    if not b: sys.exit(f"no best checkpoint in {w}")
    return b[-1]

def detect(m, a):
    import torch
    from mmdet.apis import init_detector, inference_detector
    from detpilot_common import items
    cls = names(); ck = a.ckpt or best_ckpt(m)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = init_detector(MODELS[m]["cfg"], ck, device=dev)
    its = items()[:a.limit] if a.limit else items()
    out = {}
    for k, it in enumerate(its):
        with torch.no_grad():
            r = inference_detector(model, it["image"], text_prompt=cls, custom_entities=True).pred_instances
        keep = r.scores >= a.thr
        out[it["id"]] = [{"name": cls[int(l)], "conf": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
                         for b, s, l in zip(r.bboxes[keep].cpu(), r.scores[keep].cpu(), r.labels[keep].cpu())]
        if k % 10 == 0: print(k, it["id"], len(out[it["id"]]), "boxes", flush=True)
    f = a.out or os.environ.get("DETPILOT_OUT", f"{P}/det_{m}_ft.json")
    json.dump(out, open(f, "w")); print("wrote", f, "from", ck)

def check(m, a):
    """CPU smoke test, no training: config + dataset load, model build, ckpt load (key report), 1 forward."""
    import torch
    torch.set_num_threads(2); os.environ["PYTHONUNBUFFERED"] = "1"
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmdet.registry import DATASETS, MODELS as MR
    from mmdet.apis import inference_detector
    c = Config.fromfile(build_cfg(m, a.bs, a.flip, a.amp)); init_default_scope("mmdet")
    for sp in ("train_dataloader", "val_dataloader"):
        dset = DATASETS.build(c[sp].dataset); x = dset[0]
        print(sp, len(dset), "imgs; sample text[:3]:", x["data_samples"].text[:3], "gt boxes:",
              len(x["data_samples"].gt_instances), "img", tuple(x["inputs"].shape))
    model = MR.build(c.model); model.eval()
    ck = load_checkpoint(model, MODELS[m]["ckpt"], map_location="cpu", strict=False, logger="current")
    sd = ck["state_dict"]; mk = set(model.state_dict())
    print("ckpt keys missing in model:", [k for k in sd if k not in mk][:10])
    print("model keys missing in ckpt:", [k for k in mk if k not in sd][:10])
    sys.stdout.flush()
    c.test_dataloader.dataset.pipeline[1]["scale"] = (320, 533)   # login-node CPU budget: tiny input for the smoke test
    model.cfg = c
    from detpilot_common import items
    it = items()[0]
    with torch.no_grad():
        r = inference_detector(model, it["image"], text_prompt=names(), custom_entities=True).pred_instances
    o = r.scores.argsort(descending=True)[:5]
    print("1-image forward", it["id"], "GT:", it["prompts"], "top5:",
          [(names()[int(r.labels[i])], round(float(r.scores[i]), 3), [round(float(v)) for v in r.bboxes[i]]) for i in o])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "config", "train", "detect", "check"])
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--bs", type=int, default=4, help="per-GPU batch; grad accumulation = 16 / bs")
    ap.add_argument("--flip", action="store_true", help="recipe RandomFlip(0.5) (off by default: Left/Right classes)")
    ap.add_argument("--amp", action="store_true", help="AmpOptimWrapper (recipe default is fp32)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _reexec(); sys.path.insert(0, f"{B}/scripts")
    {"prep": lambda: prep(a.model), "config": lambda: build_cfg(a.model, a.bs, a.flip, a.amp),
     "train": lambda: train(a.model, a), "detect": lambda: detect(a.model, a), "check": lambda: check(a.model, a)}[a.cmd]()
