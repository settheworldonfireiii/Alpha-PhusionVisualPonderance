# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_detr.py on 2026-12-18
"""Detector pilot (user order 10/12): DETR-family detectors fine-tuned on the SLAKE COCO export of detpilot_common.py.
Zero-shot and D-FINE were dropped by the user (scope changes 10/12): only `train` and `detect` for deimv2 / dinov3l.

  deimv2  = DEIMv2-X (DINOv3 ViT-S+/16 + STA, repos/DEIMv2, configs/deimv2/deimv2_dinov3_x_coco.yml), init = DEIMv2-X COCO
            (HF Intellindust/DEIMv2_DINOv3_X_COCO, converted to detpilot/weights/deimv2_x_coco.pth)
  dinov3l = DEIMv2-X recipe with the DINOv3 backbone switched from ViT-S+/16 to ViT-L/16 (facebook/dinov3-vitl16-pretrain-lvd1689m,
            24 blocks, dim 1024; STA adapter taps blocks [11,17,23] = same relative depth as X's [5,8,11] of 12; the 1x1
            projection convs take 1024+2*64 / 1024+4*64 channels -> hidden 256, built automatically from embed_dim).
            Encoder/decoder/heads random init (no detection pretraining exists for this combination).

Common: num_classes 39 (category ids 0..38 = slake.yaml), 100 epochs, seed 0, batch 16 on one GPU (no DDP), AMP,
framework lrs unchanged, val = detpilot/coco/val (32 images), best checkpoint = the framework's best val COCO AP50:95
(best_stg2.pth if written, else best_stg1.pth; stg2 is only written when it beats the global best).

  python detpilot_detr.py prep  <model>          # weights (DINOv3 ViT-L: download gated HF repo + convert)  [CPU ok]
  python detpilot_detr.py check <model>          # CPU: config parses, dataset loads, model builds, 1 forward
  python detpilot_detr.py train <model> [--no-grad-ckpt]
  python detpilot_detr.py detect <model>         # -> detpilot/det_<model>_ft.json
"""
import argparse, json, os, sys
os.environ.setdefault("HF_HOME", "/scratch.global/radke149/fastdllm/hf_cache")
B = "/scratch.global/radke149/seg_viz"; P = os.environ.get("DETPILOT_P", f"{B}/detpilot"); R = f"{B}/repos"; WT = f"{P}/weights"
FW = {"deimv2": "deimv2", "dinov3l": "deimv2"}          # model -> framework dir under detpilot/
REPO = {"deimv2": f"{R}/DEIMv2"}
EPOCHS, BS, SEED = 100, 16, 0
DINOV3L_HF = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINOV3L_PTH = f"{WT}/dinov3_vitl16_pretrain_lvd1689m.pth"
INIT = {"deimv2": f"{WT}/deimv2_x_coco.pth", "dinov3l": None}

# DINOv3 ViT-L/16 architecture (facebookresearch/dinov3 hub `dinov3_vitl16`), in DEIMv2's backbone config format
VITL16 = {"img_size": 224, "patch_size": 16, "in_chans": 3, "pos_embed_rope_base": 100,
          "pos_embed_rope_normalize_coords": "separate", "pos_embed_rope_rescale_coords": 2, "pos_embed_rope_dtype": "fp32",
          "embed_dim": 1024, "depth": 24, "num_heads": 16, "ffn_ratio": 4, "qkv_bias": True, "drop_path_rate": 0.0,
          "layerscale_init": 1.0e-05, "norm_layer": "layernormbf16", "ffn_layer": "mlp", "ffn_bias": True, "proj_bias": True,
          "n_storage_tokens": 4, "mask_k_bias": True, "pretrained": True, "weights": None, "compact_arch_name": "vitl",
          "check_hash": False}


def data(sp):
    """Images from the shared export; annotations = a per-framework copy with annotation ids shifted +1 (the shared export
    starts at id 0, which COCO eval treats as 'unmatched' -> would skew the val AP that picks the best checkpoint)."""
    src = f"{P}/coco/{sp}/_annotations.coco.json"; dst = f"{P}/deimv2/{sp}_annotations_id1.coco.json"
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True); d = json.load(open(src))
        for a in d["annotations"]: a["id"] += 1
        json.dump(d, open(dst, "w"))
    return {"img_folder": f"{P}/coco/{sp}/", "ann_file": dst}


def out_dir(model):
    return f"{P}/{FW[model]}/out_{model}"


def write_cfg(model):
    """Per-model YAML in detpilot/<framework>/, including the repo config by absolute path, overriding only data/schedule."""
    import yaml
    c = {"__include__": [f"{R}/DEIMv2/configs/deimv2/deimv2_dinov3_x_coco.yml"],
         # repo X: 58 ep, flat_epoch 29 (=4+50//2), no_aug_epoch 8, aug policy [4,29,50], mixup [4,29], stop 50
         # -> 100 ep: flat 50, no_aug 8, policy [4,50,92], mixup [4,50], copyblend [4,92], stop 92
         "epoches": EPOCHS, "flat_epoch": 50, "no_aug_epoch": 8,
         # repo warmup_iter 2000 exceeds the whole run (1800 iters) -> 1 epoch (18 iters at batch 16 / 296 images)
         "warmup_iter": 18,
         "train_dataloader": {"total_batch_size": BS,
                              "dataset": {**data("train"), "transforms": {"policy": {"epoch": [4, 50, 92]}}},
                              "collate_fn": {"mixup_epochs": [4, 50], "stop_epoch": 92, "copyblend_epochs": [4, 92]}},
         "DINOv3STAs": {"weights_path": None}}
    # user decision 10/12: no horizontal flip (18/39 classes are Left/Right pairs) -> repo X train ops minus RandomHorizontalFlip
    import yaml as _y
    ops = _y.safe_load(open(f"{R}/DEIMv2/configs/deimv2/deimv2_dinov3_x_coco.yml"))["train_dataloader"]["dataset"]["transforms"]["ops"]
    c["train_dataloader"]["dataset"]["transforms"]["ops"] = [o for o in ops if "flip" not in o["type"].lower()]
    assert len(c["train_dataloader"]["dataset"]["transforms"]["ops"]) == len(ops) - 1
    if model == "dinov3l":
        c["DINOv3STAs"] = {"name": "dinov3_vitl16", "weights_path": DINOV3L_PTH, "interaction_indexes": [11, 17, 23]}
    c.update({"num_classes": len(yaml.safe_load(open(os.environ.get("DETPILOT_W", f"{B}/slake_det") + "/slake.yaml"))["names"]), "remap_mscoco_category": False, "output_dir": out_dir(model),
              "checkpoint_freq": 1000, "print_freq": 6})
    c["val_dataloader"] = {"total_batch_size": BS, "dataset": data("val")}
    d = f"{P}/{FW[model]}"; os.makedirs(d, exist_ok=True)
    f = f"{d}/{model}_slake.yml"; yaml.safe_dump(c, open(f, "w"), sort_keys=False)
    return f


def setup(model):
    """Import the framework (DEIMv2 package `engine`) and register ViT-L/16 for dinov3l."""
    repo = REPO[FW[model]]; sys.path.insert(0, repo)
    os.makedirs(f"{P}/{FW[model]}", exist_ok=True); os.chdir(f"{P}/{FW[model]}")   # stray relative outputs land here
    from engine.misc import dist_utils; from engine.core import YAMLConfig; from engine.solver import TASKS
    from engine.backbone.dinov3 import vision_transformer as VT
    VT.configs["dinov3_vitl16"] = dict(VITL16, weights=VT.Weights.LVD1689M)
    return dist_utils, YAMLConfig, TASKS


def grad_ckpt(cfg):
    """Activation checkpointing over the 24 ViT-L blocks (memory only; numerically the same model)."""
    import torch.utils.checkpoint as cp
    import torch
    for blk in cfg.model.backbone.dinov3.blocks:
        f = blk.forward
        blk.forward = (lambda x, r=None, f=f: cp.checkpoint(f, x, r, use_reentrant=False)
                       if torch.is_grad_enabled() else f(x, r))


# ---------------------------------------------------------------- weights
def prep(model):
    import torch
    os.makedirs(WT, exist_ok=True)
    if model == "deimv2" and not os.path.exists(INIT["deimv2"]):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download("Intellindust/DEIMv2_DINOv3_X_COCO", "model.safetensors", local_dir=f"{WT}/deimv2_x_hf"))
        torch.save({"model": sd}, INIT["deimv2"]); print("wrote", INIT["deimv2"], len(sd), "tensors")
    if model == "dinov3l" and not os.path.exists(DINOV3L_PTH):
        # gated repo: needs the licence accepted on the HF account whose token is in $HF_HOME
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download(DINOV3L_HF, "model.safetensors"))
        torch.save(convert_vitl(sd), DINOV3L_PTH); print("wrote", DINOV3L_PTH)


def convert_vitl(sd, name="dinov3_vitl16"):
    """HF -> original keys, strictly checked against DEIMv2's own DinoVisionTransformer (RoPE `periods` buffer is
    deterministic from base=100 and is not stored by HF: taken from the freshly built model)."""
    setup("dinov3l")
    from engine.backbone.dinov3 import vision_transformer as VT
    vit = VT.DinoVisionTransformer(name=name); tpl = vit.state_dict()
    o = hf2meta(sd, depth=VT.configs[name]["depth"]); o["rope_embed.periods"] = tpl["rope_embed.periods"]
    bad = [k for k in tpl if k not in o or o[k].shape != tpl[k].shape]; extra = [k for k in o if k not in tpl]
    assert not bad and not extra, (bad[:10], extra[:10])
    vit.load_state_dict(o, strict=True)
    return o


def hf2meta(sd, depth=24):
    """transformers DINOv3ViTModel state dict -> original facebookresearch/dinov3 keys (what DEIMv2's DinoVisionTransformer loads)."""
    import torch
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    o = {"cls_token": sd["embeddings.cls_token"], "storage_tokens": sd["embeddings.register_tokens"],
         "mask_token": sd["embeddings.mask_token"].reshape(1, -1),
         "patch_embed.proj.weight": sd["embeddings.patch_embeddings.weight"],
         "patch_embed.proj.bias": sd["embeddings.patch_embeddings.bias"],
         "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}
    for i in range(depth):
        h, m = f"layer.{i}.", f"blocks.{i}."
        q, k, v = (sd[f"{h}attention.{n}_proj.weight"] for n in "qkv")
        o[m + "attn.qkv.weight"] = torch.cat([q, k, v], 0)
        qb, vb = sd[f"{h}attention.q_proj.bias"], sd[f"{h}attention.v_proj.bias"]
        o[m + "attn.qkv.bias"] = torch.cat([qb, torch.zeros_like(qb), vb], 0)          # K bias is masked to 0 (mask_k_bias)
        o[m + "attn.qkv.bias_mask"] = torch.cat([torch.ones_like(qb), torch.zeros_like(qb), torch.ones_like(vb)], 0)
        for a, b in [("attention.o_proj", "attn.proj"), ("norm1", "norm1"), ("norm2", "norm2"),
                     ("mlp.up_proj", "mlp.fc1"), ("mlp.down_proj", "mlp.fc2")]:
            for t in ["weight", "bias"]:
                o[f"{m}{b}.{t}"] = sd[f"{h}{a}.{t}"]
        o[m + "ls1.gamma"] = sd[f"{h}layer_scale1.lambda1"]; o[m + "ls2.gamma"] = sd[f"{h}layer_scale2.lambda1"]
    return o


# ---------------------------------------------------------------- train / detect
def train(model, ckpt=True):
    prep(model)
    if model == "dinov3l" and not os.path.exists(DINOV3L_PTH):
        sys.exit(f"missing {DINOV3L_PTH} (gated {DINOV3L_HF}: accept the licence, then rerun prep)")
    f = write_cfg(model); dist_utils, YAMLConfig, TASKS = setup(model)
    dist_utils.setup_distributed(0, "builtin", seed=SEED)
    kw = {"seed": SEED, "use_amp": True, "output_dir": out_dir(model)}
    if INIT[model]: kw["tuning"] = INIT[model]
    cfg = YAMLConfig(f, **kw)
    if model == "dinov3l" and ckpt: grad_ckpt(cfg)
    print("cfg:", cfg.__dict__)
    TASKS[cfg.yaml_cfg["task"]](cfg).fit()
    dist_utils.cleanup()


def best_ckpt(model):
    for n in ["best_stg2.pth", "best_stg1.pth"]:
        if os.path.exists(f"{out_dir(model)}/{n}"): return f"{out_dir(model)}/{n}"
    sys.exit(f"no best checkpoint in {out_dir(model)}")


def build_infer(model, ckpt_path=None, device="cuda"):
    import torch
    f = write_cfg(model); _, YAMLConfig, _ = setup(model)
    cfg = YAMLConfig(f)
    cfg.yaml_cfg["DINOv3STAs"]["weights_path"] = None   # weights come from the checkpoint
    m = cfg.model
    if ckpt_path:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(st["ema"]["module"] if "ema" in st else st["model"])
    m = m.deploy().to(device); post = cfg.postprocessor.deploy().to(device)
    ops = cfg.yaml_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]
    norm = next(((o["mean"], o["std"]) for o in ops if o["type"] == "Normalize"), None)
    size = cfg.yaml_cfg.get("eval_spatial_size", [640, 640])
    return m, post, size, norm


def preprocess(path, size, norm, device):
    import torch, torchvision.transforms as T
    from PIL import Image
    im = Image.open(path).convert("RGB"); w, h = im.size
    t = [T.Resize(tuple(size)), T.ToTensor()] + ([T.Normalize(*norm)] if norm else [])
    return T.Compose(t)(im)[None].to(device), torch.tensor([[w, h]], device=device)


def detect(model, conf=0.05):
    import torch, yaml
    nm = yaml.safe_load(open(os.environ.get("DETPILOT_W", f"{B}/slake_det") + "/slake.yaml"))["names"]
    its = [json.loads(l) for l in open(os.environ.get("DETPILOT_ITEMS", f"{B}/data/slakedet_items.jsonl"))]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = best_ckpt(model); print("checkpoint", ck)
    m, post, size, norm = build_infer(model, ck, dev)
    res = {}
    with torch.no_grad():
        for it in its:
            x, wh = preprocess(it["image"], size, norm, dev)
            lab, box, sc = post(m(x), wh)
            res[it["id"]] = [{"name": nm[int(l)], "conf": float(s), "box": [float(v) for v in b]}
                             for l, b, s in zip(lab[0].tolist(), box[0].tolist(), sc[0].tolist()) if s >= conf]
    out = os.environ.get("DETPILOT_OUT", f"{P}/det_{model}_ft.json"); json.dump(res, open(out, "w")); print("wrote", out, sum(map(len, res.values())), "boxes")


def check(model):
    """CPU smoke test: config parses, train/val datasets load, model builds (+ init weights load), 1 forward on 1 image."""
    import torch
    torch.set_num_threads(2)
    prep(model)
    f = write_cfg(model); dist_utils, YAMLConfig, _ = setup(model)
    cfg = YAMLConfig(f)
    if model == "dinov3l" and not os.path.exists(DINOV3L_PTH): cfg.yaml_cfg["DINOv3STAs"]["weights_path"] = None
    print("epochs", cfg.yaml_cfg.get("epochs", cfg.yaml_cfg.get("epoches")), "num_classes", cfg.yaml_cfg["num_classes"])
    for sp in ["train_dataloader", "val_dataloader"]:
        cfg.yaml_cfg[sp]["num_workers"] = 0
        dl = getattr(cfg, sp); ds = dl.dataset
        img, tgt = ds[0]
        print(sp, "batch", dl.batch_size, "images", len(ds), "sample", tuple(img.shape), "labels", tgt["labels"].tolist())
    m = cfg.model
    print("params %.1fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
    if INIT[model]:
        st = torch.load(INIT[model], map_location="cpu", weights_only=False)
        sd = st["ema"]["module"] if "ema" in st else st["model"]; cur = m.state_dict()
        ok = [k for k in cur if k in sd and sd[k].shape == cur[k].shape]
        print(f"init {os.path.basename(INIT[model])}: {len(ok)}/{len(cur)} tensors match,",
              "mismatched:", [k for k in cur if k in sd and sd[k].shape != cur[k].shape][:8],
              "missing:", [k for k in cur if k not in sd][:8])
        m.load_state_dict({k: sd[k] for k in ok}, strict=False)
    if model == "dinov3l":
        print("dinov3 embed_dim", m.backbone.dinov3.embed_dim, "blocks", len(m.backbone.dinov3.blocks),
              "proj convs", [tuple(c.weight.shape) for c in m.backbone.convs])
    m.eval(); post = cfg.postprocessor.deploy()
    if model == "dinov3l" and os.path.exists(DINOV3L_PTH):
        # converted backbone == the HF reference model (same 224px input, last block patch tokens after the final norm)
        from transformers import AutoModel
        hf = AutoModel.from_pretrained(DINOV3L_HF).eval(); x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            a = hf(pixel_values=x).last_hidden_state[:, 5:]
            b = m.backbone.dinov3.get_intermediate_layers(x, n=[23])[0]
        print("ViT-L vs HF: max|diff| %.2e, cos %.6f" % ((a - b).abs().max(), torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0)))
        del hf
    ops = cfg.yaml_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]
    norm = next(((o["mean"], o["std"]) for o in ops if o["type"] == "Normalize"), None)
    it = json.loads(open(f"{B}/data/slakedet_items.jsonl").readline())
    x, wh = preprocess(it["image"], cfg.yaml_cfg.get("eval_spatial_size", [640, 640]), norm, "cpu")
    with torch.no_grad():
        lab, box, sc = post(m.deploy()(x), wh)
    print("forward ok:", it["id"], "orig", wh.tolist(), "top3", list(zip(lab[0][:3].tolist(), [round(v, 3) for v in sc[0][:3].tolist()],
                                                                       [[round(v) for v in b] for b in box[0][:3].tolist()])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "check", "train", "detect"])
    ap.add_argument("model", choices=["deimv2", "dinov3l"])
    ap.add_argument("--no-grad-ckpt", action="store_true", help="dinov3l: disable activation checkpointing")
    a = ap.parse_args()
    {"prep": lambda: prep(a.model), "check": lambda: check(a.model), "detect": lambda: detect(a.model),
     "train": lambda: train(a.model, not a.no_grad_ckpt)}[a.cmd]()
