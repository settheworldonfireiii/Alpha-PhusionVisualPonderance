import sys, json, torch, time
sys.path.insert(0, "/scratch.global/radke149/rad3d/repos/describe-anything")
S="/scratch.global/radke149/fastdllm/hf_cache/hub/models--nvidia--DAM-3B/snapshots/0797bedd98d645cd021379a4661ee233da279bba"
from transformers import PretrainedConfig
from dam.model.multimodal_encoder.builder import build_vision_tower, build_context_provider
t=time.time()
raw = json.load(open(f"{S}/config.json"))
cfg = PretrainedConfig(**raw); cfg.resume_path = S; cfg.model_dtype = "torch.float32"
print(cfg.mm_vision_select_layer, cfg.mm_vision_select_feature, flush=True)
vt = build_vision_tower(f"{S}/vision_tower", cfg); cp = build_context_provider(f"{S}/context_provider", cfg)
print(type(vt).__name__, sum(p.numel() for p in vt.parameters())/1e6, type(cp).__name__, sum(p.numel() for p in cp.parameters())/1e6, vt.dtype, time.time()-t, flush=True)
print(vt.image_processor.size, vt.image_processor.image_mean, cp.config.context_provider_type, cp.config.context_image_as_queries, getattr(cp,'treat_image_as_cimage',None), flush=True)
x = torch.randn(1, 8, 384, 384)
with torch.no_grad():
    f = vt(x[:, :4]); print('full feats', f.shape, flush=True)
    c = cp(cimage_full_features=f, cimage_concatenated=x, vision_tower=vt); print('ctx feats', c.shape, time.time()-t, flush=True)
