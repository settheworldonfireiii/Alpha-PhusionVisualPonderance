# copied from /scratch.global/radke149/slake_compare/slake_compare.py on 2026-12-18
#!/usr/bin/env python
"""SLAKE: Hulu-Med-30A3 vs ClinFusion-8B vs MediX-R1-30B, under the ClinFusion and the MediX-R1 protocols.

Both protocols run through the official code of their repos (loaders, prompts, judges), not re-implementations.

  ClinFusion protocol  2,094 SLAKE test questions (EN + ZH). Closed questions become A/B multiple choice with a
                       strict <answer>X</answer> prompt, scored by rule (regex fallback on). Open questions get a
                       "concise, direct answer" prompt and an LLM judge (the paper used GPT-4.1).
                       Greedy decoding, up to 4096 new tokens, images resized into [32, 1024] px.
  MediX-R1 protocol    1,061 English test questions, raw question, no system prompt, greedy, up to 2048 tokens,
                       image sent as JPEG. Text after </think> is judged by Qwen3-14B (3 rounds, majority vote).

All three models generate in vLLM. ClinFusion-8B is a stock Qwen3-VL-8B language model behind a custom fused vision
stack (Qwen3-VL ViT + DINOv2 + ConvNeXt), so:
  repack  puts ClinFusion's language model + lm_head into a stock Qwen3-VL-8B-Instruct checkpoint vLLM can load;
  embed   runs ClinFusion's own vision code once per distinct image and saves the fused embeddings
          ([tokens, 4 x 4096] = main | 3 deepstack levels, the layout vLLM's Qwen3-VL expects);
  gen     feeds those embeddings to vLLM (enable_mm_embeds); the stock ViT in the repacked checkpoint never runs.
Note: ClinFusion's own HF adapter never sets do_sample=False, so it inherits Qwen3-VL's default sampling
(T 0.7, top-k 20, top-p 0.8) despite temperature 0 in its config. Here ClinFusion is decoded greedily, like the others.

Setup:
  git clone https://github.com/alibaba-damo-academy/ClinFusion
  git clone https://github.com/mbzuai-oryx/MediX-R1
  cd ClinFusion && git lfs pull --include eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl
  ClinFusion env (embed stage only): follow ClinFusion/README.md (encoders, Qwen3-VL-8B-Instruct and ClinFusion-8B
                   under ClinFusion/cache/models/)
  vLLM env (everything else): pip install -r MediX-R1/eval/requirements.txt vllm nibabel scipy   (wget and unzip on
                   PATH; nibabel/scipy because ClinFusion's image utils and Qwen-VL wrapper import them)

Run everything (ClinFusion judge = GPT-4.1 through OpenAI; see --clin-judge/--clin-judge-url to change it):
  OPENAI_API_KEY=... python slake_compare.py all --clin-root ClinFusion --medix-root MediX-R1 \
      --py-vllm /envs/vllm/bin/python --py-clin /envs/clinfusion/bin/python --tp 2
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODELS = {
    "hulu": "ZJU-AI4H/Hulu-Med-30A3",
    "medix": "MBZUAI/MediX-R1-30B",
    "clinfusion": "cache/models/ClinFusion-8B",  # relative to --clin-root, where ClinFusion's code expects it
}
PORT = 8005  # MediX-R1's generate()/evaluate() hard-code localhost:8005 for both candidate and judge


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clin_rel(it):  # ClinFusion's image paths are mm_data/slake/imgs/<SLAKE name>
    return it["images_path"][0].split("mm_data/slake/imgs/")[1]


def clin_key(it):
    return "clin/" + clin_rel(it)


def medix_key(path):  # same image -> same JPEG bytes, so this dedupes the 1,061 questions to ~96 images
    return "medix/" + hashlib.sha1(open(path, "rb").read()).hexdigest()


def slake_imgs(a):  # MediX-R1's loader unzips SLAKE's imgs.zip here; same files as ClinFusion's mm_data/slake/imgs
    return os.path.join(a.medix_root, "eval", "tmp", "slake", "imgs")


def medix_utils(a):
    return load_file("medix_utils", os.path.join(a.medix_root, "eval", "utils.py"))


def medix_samples(a, mu):
    """MediX-R1's own SLAKE loader: English test split; downloads imgs.zip into MediX-R1/eval/tmp/slake."""
    import yaml
    cwd = os.getcwd()
    os.chdir(os.path.join(a.medix_root, "eval"))
    cfg = yaml.safe_load(open("tasks.yaml"))["vlm"]["slake_vqa"]
    samples = mu.load_dataset_with_params(cfg, "slake_vqa")
    os.chdir(cwd)
    return samples


def clin_evaluator(a, judge=False):
    if judge:
        assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY for the ClinFusion judge (EMPTY for a local server)"
    else:
        os.environ.setdefault("OPENAI_API_KEY", "unused")  # their APIWrapper demands a key even just to build prompts
    mod = load_file("clin_eval", os.path.join(a.clin_root, "eval/Evaluation/evaluators/evaluator_general.py"))
    return mod.Evaluator({"model_path": a.clin_judge, "base_url": a.clin_judge_url,
                          "use_regex_fallback": True, "use_llm_fallback": False})  # their shipped evaluator config


@contextlib.contextmanager
def vllm_server(a, model):
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(PORT),
           "--tensor-parallel-size", str(a.tp), "--max-model-len", "16384", "--max-num-seqs", "256",
           "--gpu-memory-utilization", "0.9", "--trust-remote-code"]
    log = open(os.path.join(a.out, "vllm_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
    try:
        while True:
            assert proc.poll() is None, f"vLLM server for {model} exited, see {log.name}"
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5)
                break
            except OSError:
                time.sleep(10)
        yield
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()


def prep(a):
    mu = medix_utils(a)
    samples = medix_samples(a, mu)
    img_dir = os.path.join(a.out, "medix_imgs")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for s in samples:
        path = os.path.join(img_dir, s["id"] + ".jpg")
        s["image"].save(path, format="JPEG")  # the same encoding MediX-R1 applies before sending to the server
        rows.append({"id": s["id"], "question": s["question"], "answer": s["answer"], "image": path})
    write_jsonl(os.path.join(a.out, "medix_items.jsonl"), rows)

    src = os.path.join(a.clin_root, "eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl")
    assert not open(src).read(40).startswith("version https://git-lfs"), "run git lfs pull in ClinFusion (see top)"
    write_jsonl(os.path.join(a.out, "clin_items.jsonl"), [r for r in read_jsonl(src) if r["source"] == "slake"])


def repack(a):
    """Stock Qwen3-VL-8B-Instruct checkpoint with ClinFusion's language model and lm_head swapped in.
    Its ViT weights are the stock ones: vLLM needs them to load and profile, but never uses them for our requests."""
    import shutil
    from safetensors.torch import load_file as load_st, save_file
    base = os.path.join(a.clin_root, "cache/models/Qwen3-VL-8B-Instruct")
    clin = os.path.join(a.clin_root, MODELS["clinfusion"])
    dst = os.path.join(a.out, "clinfusion_vllm")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(base):  # config, tokenizer, chat template, processor: what ClinFusion's adapter loads too
        if os.path.isfile(os.path.join(base, f)) and not f.startswith("model"):
            shutil.copy(os.path.join(base, f), dst)
    weight_map = {}
    for tag, src, keep in (("base", base, ("model.visual.",)), ("clin", clin, ("model.language_model.", "lm_head."))):
        index = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
        for shard in sorted(set(index.values())):
            t = {k: v for k, v in load_st(os.path.join(src, shard)).items() if k.startswith(keep)}
            if t:
                save_file(t, os.path.join(dst, f"{tag}-{shard}"), metadata={"format": "pt"})
                weight_map.update(dict.fromkeys(t, f"{tag}-{shard}"))
    json.dump({"metadata": {}, "weight_map": weight_map}, open(os.path.join(dst, "model.safetensors.index.json"), "w"))


def clin_model(a, max_new_tokens):
    sys.path.insert(0, os.path.join(a.clin_root, "eval"))
    from InferenceEngine.models.custom import CustomWrapper
    os.chdir(a.clin_root)  # the adapter loads cache/models/... relative to the repo root
    return CustomWrapper(MODELS["clinfusion"],
                         {"model_definition_path": "custom_model/medevalkit_adapter_qwen3_vl.py"},
                         {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": max_new_tokens})


def embed(a):
    """One forward of ClinFusion's own fused vision stack per distinct input image (ClinFusion env)."""
    import inspect
    import torch
    from PIL import Image
    ad = clin_model(a, max_new_tokens=1).model_adapter  # their loader; only the vision path is used below
    vis, improc = ad.llm.model, ad.processor.image_processor
    args = set(inspect.signature(vis.get_image_features).parameters)
    from InferenceEngine.models.utils import read_image, image_resize
    todo = {}
    for it in read_jsonl(os.path.join(a.out, "clin_items.jsonl")):  # ClinFusion protocol: their read + resize
        todo.setdefault(clin_key(it), lambda p=os.path.join(slake_imgs(a), clin_rel(it)): image_resize(read_image(p), 32, 1024))
    for s in read_jsonl(os.path.join(a.out, "medix_items.jsonl")):  # MediX protocol: the JPEG it would send
        todo.setdefault(medix_key(s["image"]), lambda p=s["image"]: Image.open(p).convert("RGB"))
    out = {}
    with torch.no_grad():
        for k, load in todo.items():
            px = improc(images=[load()], return_tensors="pt")
            assert {"pixel_values_dinov2", "pixel_values_convnext"} <= set(px), "ClinFusion processor dropped its encoders"
            main, deep = vis.get_image_features(**{n: v.to(ad.device) for n, v in px.items() if n in args})
            out[k] = (torch.cat([main[0], *deep], -1).to(torch.bfloat16).cpu(), px["image_grid_thw"])
    torch.save(out, os.path.join(a.out, "clinfusion_embeds.pt"))


def clin_vllm_generate(a, pairs, max_tokens):
    """ClinFusion's language model in vLLM, fed ClinFusion's fused image embeddings. pairs = [(prompt, image key)]."""
    import torch
    from vllm import LLM, SamplingParams
    emb = torch.load(os.path.join(a.out, "clinfusion_embeds.pt"))
    llm = LLM(model=os.path.join(a.out, "clinfusion_vllm"), enable_mm_embeds=True, limit_mm_per_prompt={"image": 1},
              max_model_len=8192, tensor_parallel_size=a.tp, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()  # Qwen3-VL-8B-Instruct's template: image first, then text, as in ClinFusion's adapter
    reqs = [{"prompt": tok.apply_chat_template([{"role": "user", "content": [{"type": "image"},
                                                                            {"type": "text", "text": p}]}],
                                               tokenize=False, add_generation_prompt=True),
             "multi_modal_data": {"image": {"image_embeds": emb[k][0], "image_grid_thw": emb[k][1]}}}
            for p, k in pairs]
    outs = llm.generate(reqs, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens))
    return [o.outputs[0].text.strip() for o in outs]


def gen_medix(a, out):
    if a.model == "clinfusion":
        items = read_jsonl(os.path.join(a.out, "medix_items.jsonl"))
        res = clin_vllm_generate(a, [(s["question"], medix_key(s["image"])) for s in items], 2048)
    else:
        mu = medix_utils(a)
        items = medix_samples(a, mu)
        with vllm_server(a, MODELS[a.model]), ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda s: mu.generate(s, MODELS[a.model]), items))
    write_jsonl(out, [{"id": s["id"], "question": s["question"], "answer": s["answer"], "response": r}
                      for s, r in zip(items, res)])


def gen_clin(a, out):
    sys.path.insert(0, os.path.join(a.clin_root, "eval"))
    ev = clin_evaluator(a)
    items = [ev.get_prompt(it, it["eval_method"]) for it in read_jsonl(os.path.join(a.out, "clin_items.jsonl"))]
    if a.model == "clinfusion":
        texts = clin_vllm_generate(a, [(it["eval_details"]["messages"]["prompt"], clin_key(it)) for it in items], 4096)
    else:
        from InferenceEngine.models.utils import read_image, image_resize
        from InferenceEngine.models.qwenvl import QwenVLWrapper
        model = QwenVLWrapper(MODELS[a.model],
                              {"gpus_per_worker": a.tp, "max_model_len": 8192, "gpu_memory_utilization": 0.95,
                               "max_image_num": 10, "distributed_executor_backend": "mp"},
                              {"temperature": 0.0, "top_p": 1.0, "max_tokens": 4096})
        texts = []
        for i in range(0, len(items), 256):
            texts += model.generate([{"messages": {"prompt": it["eval_details"]["messages"]["prompt"],
                                                   "image": [image_resize(read_image(os.path.join(slake_imgs(a), clin_rel(it))), 32, 1024)]}}
                                     for it in items[i:i + 256]])
    for it, text in zip(items, texts):
        it["eval_details"]["model_generation"] = text
    write_jsonl(out, items)


def judge(a):
    gens = {m: os.path.join(a.out, f"{m}_{a.protocol}_gen.jsonl") for m in MODELS}
    gens = {m: p for m, p in gens.items() if os.path.exists(p)}
    if a.protocol == "medix":
        mu = medix_utils(a)

        def one(s):
            for _ in range(3):  # MediX-R1 re-queues failed judgements; three tries here, then counted as failed
                try:
                    return mu.evaluate(s, a.medix_judge, a.medix_judge_server)["score"]
                except Exception:
                    pass
            return None

        local = a.medix_judge_server == "local"
        with vllm_server(a, a.medix_judge) if local else contextlib.nullcontext():
            for m, p in gens.items():
                rows = read_jsonl(p)
                with ThreadPoolExecutor(a.workers) as ex:
                    for r, sc in zip(rows, ex.map(one, rows)):
                        r["score"] = sc
                write_jsonl(os.path.join(a.out, f"{m}_medix_eval.jsonl"), rows)
    else:
        ev = clin_evaluator(a, judge=True)
        for m, p in gens.items():
            with ThreadPoolExecutor(a.workers) as ex:
                rows = list(ex.map(lambda it: ev.eval(it, it["eval_method"]), read_jsonl(p)))
            write_jsonl(os.path.join(a.out, f"{m}_clin_eval.jsonl"), rows)


def report(a):
    def acc(rows):
        return f"{100 * sum(rows) / len(rows):5.1f} ({len(rows)})" if rows else "   -"

    print(f"\n{'model':<11}| MediX-R1 protocol, EN | ClinFusion protocol: all     EN           ZH"
          f"           EN closed    EN open    | failures (MediX / ClinFusion)")
    summary = {}
    for m in MODELS:
        pm, pc = (os.path.join(a.out, f"{m}_{p}_eval.jsonl") for p in ("medix", "clin"))
        med = read_jsonl(pm) if os.path.exists(pm) else []
        cli = read_jsonl(pc) if os.path.exists(pc) else []
        cacc = lambda f: [r["eval_details"].get("evaluation_metrics", {}).get("accuracy", 0.0) for r in cli if f(r)]
        cols = {"medix_en": [1.0 if r["score"] else 0.0 for r in med],
                "clin_all": cacc(lambda r: True),
                "clin_en": cacc(lambda r: r["language"] == "english"),
                "clin_zh": cacc(lambda r: r["language"] == "chinese"),
                "clin_en_closed": cacc(lambda r: r["language"] == "english" and r["eval_method"] == "mcq"),
                "clin_en_open": cacc(lambda r: r["language"] == "english" and r["eval_method"] == "open")}
        fails = (sum(r["score"] is None for r in med),
                 sum(("format_error" in r["eval_details"]) or ("judge_error" in r["eval_details"]) for r in cli))
        print(f"{m:<11}| {acc(cols['medix_en']):<22} | {acc(cols['clin_all']):<12} {acc(cols['clin_en']):<12} "
              f"{acc(cols['clin_zh']):<12} {acc(cols['clin_en_closed']):<12} {acc(cols['clin_en_open']):<10} | "
              f"{fails[0]} / {fails[1]}")
        summary[m] = {k: (sum(v) / len(v) if v else None) for k, v in cols.items()} | {"failures": fails}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print("Accuracy in %, number of questions in brackets. ClinFusion 'failures' = format or judge errors "
          "(format errors still go through the regex fallback).")


def run_all(a):
    me = os.path.abspath(__file__)
    common = ["--clin-root", a.clin_root, "--medix-root", a.medix_root, "--out", a.out, "--tp", str(a.tp),
              "--workers", str(a.workers), "--medix-judge", a.medix_judge, "--medix-judge-server",
              a.medix_judge_server, "--clin-judge", a.clin_judge, "--clin-judge-url", a.clin_judge_url]
    run = lambda py, *args: subprocess.run([py, me, *args, *common], check=True)  # one process per stage frees GPUs
    run(a.py_vllm, "prep")
    run(a.py_vllm, "repack")
    run(a.py_clin, "embed")
    for m in MODELS:
        for p in ("medix", "clin"):
            run(a.py_vllm, "gen", "--model", m, "--protocol", p)
    for p in ("medix", "clin"):
        run(a.py_vllm, "judge", "--protocol", p)
    report(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["all", "prep", "repack", "embed", "gen", "judge", "report"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--protocol", choices=["medix", "clin"])
    ap.add_argument("--clin-root", default="ClinFusion")
    ap.add_argument("--medix-root", default="MediX-R1")
    ap.add_argument("--out", default="slake_results")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size for vLLM models and the judge")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--py-vllm", default=sys.executable, help="python of the vLLM environment")
    ap.add_argument("--py-clin", default=sys.executable, help="python of the ClinFusion environment (embed only)")
    ap.add_argument("--medix-judge", default="Qwen/Qwen3-14B")
    ap.add_argument("--medix-judge-server", default="local", choices=["local", "openrouter"])
    ap.add_argument("--clin-judge", default="gpt-4.1-2025-04-14")
    ap.add_argument("--clin-judge-url", default="https://api.openai.com/v1")
    a = ap.parse_args()
    a.clin_root, a.medix_root, a.out = map(os.path.abspath, (a.clin_root, a.medix_root, a.out))
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "gen":
        out = os.path.join(a.out, f"{a.model}_{a.protocol}_gen.jsonl")
        (gen_medix if a.protocol == "medix" else gen_clin)(a, out)
    else:
        {"all": run_all, "prep": prep, "repack": repack, "embed": embed, "judge": judge, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
