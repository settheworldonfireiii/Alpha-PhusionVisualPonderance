"""User 15/12: "essayer sur tous les tests ou on a reussi ou tombe, avec MedSigLIP a la place d'AlphaCLIP et cote a cote".

Every AlphaCLIP stage test is replayed with the SAME data, regions, recipe and seed (read from the AlphaCLIP run's args.json);
only the region encoder changes (medsig_stage.py):
  medsig = MedSigLIP in place of AlphaCLIP        both = AlphaCLIP + MedSigLIP side by side
One configuration per test = the AlphaCLIP configuration and seed already kept, or the best one on the test
(user 13/12 rule). DISCLOSED: that choice favours AlphaCLIP, the new encoders get one run of the same seed.

  python medsig_run.py plan      # list the tests, references found / missing
  python medsig_run.py run       # inside a 4-GPU job: train + generate everything missing, longest training first
                                 # exit 0 = all done, 75 = not enough time left (the job script re-queues), 1 = failure
  python medsig_run.py report    # after the judge
Not replayed (disclosed): the LoRA + trained-AlphaCLIP grid (job 70), the other configurations / seeds of 97, 97 bis,
cascade, any-box, transfer, and the first z98 'box' versions superseded by the best-detector re-run.
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

M = "/scratch.global/radke149/mask_protocol"
RU, RE, DA = f"{M}/runs", f"{M}/results", f"{M}/data"
OUTR, OUTE, LOG = f"{RU}/medsig", f"{RE}/medsig", f"{M}/logs/medsig"
PY = "/scratch.global/radke149/envs/slake-clinfusion/bin/python"
VARIANTS = ["medsig", "both"]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ev(p):
    return {r["id"]: (1.0 if r["score"] else 0.0) for r in rj(p)}


def best(pattern, base=None):
    """Best AlphaCLIP result file among a glob; questions without a stage answer count as ClinFusion alone."""
    b = ev(base) if base and os.path.exists(base) else {}
    fs = [f for f in glob.glob(pattern)]
    return max(sorted(fs), key=lambda f: sum({**b, **ev(f)}.values())) if fs else None


def tests():
    T = []

    def add(name, run, alpha, base, **kw):  # kw: env, gen (extra gen arguments), init (test name), only_gen
        T.append(dict(name=name, run=run, alpha=alpha, base=base, **kw))
    sb = f"{RE}/slake_stageonly/base_medix_eval.jsonl"
    add("test6", f"{RU}/alpha_vector", f"{RE}/slake_box/alpha_vector_medix_eval.jsonl", f"{RE}/slake_box/base_medix_eval.jsonl")
    for ds in ["slake_other", "rad_vqa", "path_vqa"]:
        add(f"z98_word_{ds}", f"{RU}/maskq_{ds}_word", f"{RE}/maskq/{ds}/word_medix_eval.jsonl", f"{RE}/maskq/{ds}/base_medix_eval.jsonl")
        add(f"z98_box_{ds}", f"{RU}/bestdet/maskq_{ds}_box", f"{RE}/maskq_bestdet/{ds}/box_medix_eval.jsonl",
            f"{RE}/maskq_bestdet/{ds}/base_medix_eval.jsonl")
    add("vindr_gt", f"{RU}/vindr_alpha_vector", f"{RE}/vindr_box/vindr_alpha_vector_medix_eval.jsonl", f"{RE}/vindr_box/base_medix_eval.jsonl")
    add("vindr_pred", f"{RU}/vindr_pred_alpha", f"{RE}/vindr_pred/alpha_medix_eval.jsonl", f"{RE}/vindr_pred/base_medix_eval.jsonl")
    for ds in ["mecovqa_region", "medreg_r2t", "radgenome"]:
        add(f"region_{ds}", f"{RU}/region_{ds}", f"{RE}/region/{ds}/alpha_medix_eval.jsonl", f"{RE}/region/{ds}/base_medix_eval.jsonl")
    add("radgenome_pred", f"{RU}/radgenome_pred_alpha", f"{RE}/radgenome_pred/alpha_medix_eval.jsonl", f"{RE}/region/radgenome/base_medix_eval.jsonl")
    # 97 (stage only): best source / regions pair
    g = ["--test-src", "pred"]
    add("97_mix_named", f"{RU}/stage_mix_named", f"{RE}/slake_stageonly/stage_mix_named_pred_medix_eval.jsonl", sb, gen=g)
    for nm, d, r, e in [("97bis", "m97b", RU, "m97b"), ("97bis_bestdet", "m97b_bestdet", f"{RU}/bestdet", "m97b_bestdet")]:
        f = best(f"{RE}/{e}/m97b_v2_pred_all_s?_pred_medix_eval.jsonl")
        n = os.path.basename(f)[:-len("_pred_medix_eval.jsonl")] if f else "m97b_v2_pred_all_s1"
        add(nm, f"{r}/{n}", f, sb, env={"SLAKE_QDIR": f"{DA}/{d}/q_v2_all", "SLAKE_GTDIR": f"{DA}/{d}/gt"}, gen=g)
    top = json.load(open(f"{DA}/transfer/top6.json"))[0]
    c = f"casc_{top['cfg']}_s{top['seed']}"
    add("cascade", f"{RU}/cascade/{c}", f"{RE}/cascade/{c}_pred_medix_eval.jsonl", sb, env={"SLAKE_QDIR": f"{DA}/cascade/q_{top['cfg']}"}, gen=g)
    add("cascade_no_fallback", None, f"{RE}/cascade_allq/allq_{top['cfg']}_s{top['seed']}_pred_medix_eval.jsonl", sb,
        env={"SLAKE_QDIR": f"{DA}/cascade/allq_{top['cfg']}"}, gen=g, only_gen="cascade")
    f = best(f"{RE}/cascade/casc_any_t*_s?_pred_medix_eval.jsonl", sb)
    if f:
        n = os.path.basename(f)[:-len("_pred_medix_eval.jsonl")]
        add("anybox", f"{RU}/cascade/{n}", f, sb, env={"SLAKE_QDIR": f"{DA}/cascade/q_{re.match('casc_(.+)_s[0-9]+$', n).group(1)}"}, gen=g)
    for v, d, gn in [("box", "slake_dis", "box"), ("word", "slake_dis", "word"), ("cropbox", "slake_dis_cropbox", "crop"), ("cropword", "slake_dis_cropword", "crop")]:
        add(f"organq_{v}", f"{RU}/organq_{v}", f"{RE}/organq/{d}/{gn}_medix_eval.jsonl", f"{RE}/organq/{d}/base_medix_eval.jsonl")
    b6 = f"{RE}/slake_box/base_medix_eval.jsonl"
    for det in ["yolovindr_ft", "deimv2_ft"]:
        dd = f"{DA}/slake_xray_det/{det}"
        f = best(f"{RE}/slake_xray_det/{det}_s?_medix_eval.jsonl", b6)
        n = os.path.basename(f)[:-len("_medix_eval.jsonl")] if f else f"{det}_s0"
        add(f"xray_{det}", f"{RU}/slake_xray_det/{n}", f, b6)
        add(f"xray_{det}_test6weights", None, f"{RE}/slake_xray_det/{det}_t6w_medix_eval.jsonl", b6, only_gen="test6",
            env={"EVALBOX_ANY_RUN": "1", "EVALBOX_BOXMASK_DIR": f"{dd}/masks"}, maskq=dd)
    tg = f"{DA}/lora_control/targets.json"  # winners of the transfer test, picked by lora_control.py
    for ds in ["rad_vqa", "path_vqa"]:
        w = next((t["winner"] for t in json.load(open(tg)) if t["name"] == f"transfer_{ds}"), None) if os.path.exists(tg) else None
        base = f"{RE}/transfer/{ds}/base_full_medix_eval.jsonl"
        if w is None:
            add(f"transfer_{ds}", f"{RU}/transfer/{ds}/(winner unknown yet)", None, base); continue
        e = f"{RE}/transfer/{ds}/{w}_medix_eval.jsonl"
        k, src, cfg, s = re.match(r"(noft|ft)_(a|b)_(.+?)_s([0-9]+)", w).groups()
        dd = f"{DA}/maskq_bestdet/{ds}/box" if src == "a" else f"{DA}/transfer/{ds}/b_{cfg}"
        stage = "cascade" if f"casc_{cfg}_s{s}" == c else f"transfer_{ds}_stage"
        if stage != "cascade":  # the winner starts from another cascade stage: replay that stage first
            add(stage, f"{RU}/cascade/casc_{cfg}_s{s}", f"{RE}/cascade/casc_{cfg}_s{s}_pred_medix_eval.jsonl", sb,
                env={"SLAKE_QDIR": f"{DA}/cascade/q_{cfg}"}, gen=g)
        if k == "noft":
            add(f"transfer_{ds}", None, e, base, only_gen=stage, maskq=dd, env={"EVALBOX_ANY_RUN": "1", "EVALBOX_BOXMASK_DIR": f"{dd}/masks"})
        else:
            add(f"transfer_{ds}", f"{RU}/transfer/{ds}/{w}", e, base, init=stage)
    return T


def missing(t):
    need = [t["alpha"], t["base"]] + ([f"{t['run']}/args.json"] if t["run"] else [])
    return [str(p) for p in need if not p or not os.path.exists(p)]


def hours(t):
    try:
        return max(r.get("sec", 0) for r in rj(f"{t['run']}/train_log.jsonl")) / 3600
    except Exception:
        return 0.0


def rundir(t, v):
    return f"{OUTR}/{v}/{t['only_gen'] if t.get('only_gen') else t['name']}"


def genfile(t, v, kind="gen"):
    src = "_pred" if t.get("gen") else ""
    return f"{OUTE}/{t['name']}__{v}{src}_medix_{kind}.jsonl"


def train_cmd(t, v):
    a = json.load(open(f"{t['run']}/args.json"))
    out = rundir(t, v)
    com = ["--out", out, "--encoder", "alpha", "--alpha-feat", v]
    for k in ["epochs", "bs", "accum", "lr_stage", "lr_lora", "warmup", "seed", "max_steps"]:
        com += ["--" + k.replace("_", "-"), str(a[k])]
    if "train_src" in a:  # train_dam_lora.py run (97, 97 bis, cascade, any-box)
        assert a["encoder"] == "alpha" and not a["lora"] and not a["alpha_trainable"], a
        com += ["--no-lora", "--freeze-alpha", "--pred-dir", a["pred_dir"], "--mix-seed", str(a["mix_seed"])]
        for k in ["train_src", "regions", "max_regions"]:
            com += ["--" + k.replace("_", "-"), str(a[k])]
        return [PY, f"{M}/scripts/train_dam_lora.py"] + com, out
    assert a.get("encoder", "alpha") == "alpha" and not a["lora"], a
    ds = a.get("dataset", "slake")
    com += ["--dataset", ds, "--boxmask-dir", a["boxmask_dir"]]
    if ds == "maskq":
        com += ["--maskq-dir", a["maskq_dir"]]
    if t.get("init"):
        com += ["--init", f"{OUTR}/{v}/{t['init']}/trainable.pt"]
    return [PY, f"{M}/scripts/train_alpha.py"] + com, out


def gen_cmd(t, v):
    n = f"{t['name']}__{v}"
    run = rundir(t, v)
    if t.get("gen"):
        a = json.load(open(f"{run}/args.json"))
        return [PY, f"{M}/scripts/eval_dam.py", "gen", "--run", run, "--name", n, "--out", OUTE, "--pred-dir", a["pred_dir"]] + t["gen"]
    a = json.load(open(f"{run}/args.json"))
    cmd = [PY, f"{M}/scripts/eval_box.py", "gen", "--variant", "alpha", "--run", run, "--name", n, "--out", OUTE]
    if t.get("maskq"):
        return cmd + ["--dataset", "maskq", "--maskq-dir", t["maskq"]]
    cmd += ["--dataset", a.get("dataset", "slake")]
    return cmd + (["--maskq-dir", a["maskq_dir"]] if a.get("dataset") == "maskq" else [])


def left():
    e = subprocess.check_output(["squeue", "-h", "-j", os.environ["SLURM_JOB_ID"], "-o", "%e"], text=True).strip()
    return time.mktime(time.strptime(e, "%Y-%m-%dT%H:%M:%S")) - time.time()


def run():
    T = tests()
    bad = {t["name"]: missing(t) for t in T if missing(t)}
    if bad:
        print("tests skipped, AlphaCLIP reference missing:", json.dumps(bad, indent=1), flush=True)
        skip = set(bad) | {t["name"] for t in T if t.get("init") in bad or t.get("only_gen") in bad}
        T = [t for t in T if t["name"] not in skip]
    for d in [OUTE, LOG] + [f"{OUTR}/{v}" for v in VARIANTS]:
        os.makedirs(d, exist_ok=True)
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    trained = lambda n, v: os.path.exists(f"{OUTR}/{v}/{n}/trainable.pt")  # noqa: E731
    jobs = []
    for v in VARIANTS:
        for t in T:
            if t["run"] and not trained(t["name"], v):
                jobs.append(dict(id=f"train_{t['name']}__{v}", t=t, v=v, kind="train", h=hours(t) or 0.3, after=t.get("init")))
            if not os.path.exists(genfile(t, v)):
                jobs.append(dict(id=f"gen_{t['name']}__{v}", t=t, v=v, kind="gen", h=0.3, after=t.get("only_gen") or t["name"]))
    print(f"{len(jobs)} steps to do, {sum(j['h'] for j in jobs):.1f} GPU-hours at AlphaCLIP speed (generation counted 0.3 h)", flush=True)
    free, active, failed, stop = list(gpus), [], [], False

    def start(j, gp, shard):
        t, v = j["t"], j["v"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gp), EVALBOX_OOM_RETRY="1", **t.get("env", {}))
        if j["kind"] == "train":
            cmd, out = train_cmd(t, v)
            os.makedirs(out, exist_ok=True)
            for f in glob.glob(f"{out}/train_log.jsonl"):
                os.remove(f)
            env.update(CF_CHUNK_ATTN="1", CF_ANSWER_LOGITS="1")
        else:
            cmd = gen_cmd(t, v)
        if shard:
            env.update(CF_SHARD="1", CF_CHUNK_ATTN="1")
        log = f"{LOG}/{j['id']}{'_2gpu' if shard else ''}.log"
        print(f"{time.strftime('%F %T')} start {j['id']} on {','.join(gp)}", flush=True)
        p = subprocess.Popen(cmd, cwd=M, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        active.append(dict(j, p=p, gp=gp, log=log, shard=shard))

    def ok(j):
        if j["p"].returncode:
            return False
        if j["kind"] == "train":
            return trained(j["t"]["name"], j["v"])
        f = genfile(j["t"], j["v"])
        if os.path.exists(f) and '"oom": true' in open(f).read():  # never score an out-of-memory placeholder
            os.remove(f)
            return False
        return os.path.exists(f)

    while jobs or active:
        for a in list(active):
            if a["p"].poll() is None:
                continue
            active.remove(a); free += a["gp"]
            if ok(a):
                print(f"{time.strftime('%F %T')} done {a['id']}", flush=True)
            elif not a["shard"] and a["t"].get("gen") is None and "OutOfMemory" in open(a["log"], errors="ignore").read() + ("OutOfMemory" if a["kind"] == "gen" and not a["p"].returncode else ""):
                print(f"out of memory: {a['id']} will be re-run on 2 GPUs", flush=True)
                jobs.insert(0, {**{k: a[k] for k in ["id", "t", "v", "kind", "h", "after"]}, "two": True})
            else:
                print(f"FAILED step {a['id']}, see {a['log']}", flush=True); failed.append(a["id"])
        jobs = [j for j in jobs if not any(f == f"train_{j['after']}__{j['v']}" for f in failed)]  # blocked by a failure
        if free and jobs and not stop:
            rem = left()
            ready = [j for j in jobs if not j["after"] or trained(j["after"], j["v"])]
            ready.sort(key=lambda j: (not j.get("two"), j["kind"] == "gen", -j["h"]))
            fit = [j for j in ready if j["h"] * 1.6 * 3600 + 5400 < rem]  # 60% margin + 1.5 h for what follows
            if ready and not fit and not active:
                stop = True
            for j in fit:
                n = 2 if j.get("two") else 1
                if len(free) < n:
                    if n == 2:
                        break  # wait for a second GPU
                    continue
                gp, free = free[:n], free[n:]
                jobs.remove(j); start(j, gp, bool(j.get("two")))
        if stop and not active:
            print(f"not enough time left for {len(jobs)} remaining steps", flush=True); sys.exit(75)
        time.sleep(20)
    if left() < 5400:  # the judge needs up to 1.5 h
        sys.exit(75)
    if failed or bad:
        print("failed steps:", failed, "skipped tests:", sorted(bad)); sys.exit(1)


def mc(w, l):
    n = w + l
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(w, l) + 1)) / 2 ** n) if n else 1.0


def report():
    L = ["MedSigLIP in place of AlphaCLIP (medsig) and side by side with it (both): same data, regions, recipe, seed.",
         "Accuracy on the questions the stage answers (n). W/L and p (exact McNemar): vs ClinFusion alone, then vs AlphaCLIP.",
         "One run per encoder; the AlphaCLIP configuration and seed were chosen as best on the test set, which favours AlphaCLIP.", "",
         f"{'test':<30}{'n':>5}{'ClinF':>7}{'Alpha':>7} | {'medsig':>6} {'W/L vs ClinF':>13} {'p':>7} {'W/L vs Alpha':>13} {'p':>7} | {'both':>6} {'W/L vs ClinF':>13} {'p':>7} {'W/L vs Alpha':>13} {'p':>7}"]
    for t in tests():
        if missing(t):
            L.append(f"{t['name']:<30} reference missing"); continue
        b, a = ev(t["base"]), ev(t["alpha"])
        fs = {v: genfile(t, v, "eval") for v in VARIANTS}
        r = {v: ev(f) for v, f in fs.items() if os.path.exists(f)}
        ids = [i for i in a if i in b and all(i in x for x in r.values())]
        acc = lambda x: 100 * sum(x[i] for i in ids) / max(1, len(ids))  # noqa: E731
        s = f"{t['name']:<30}{len(ids):>5}{acc(b):>7.1f}{acc(a):>7.1f}"
        for v in VARIANTS:
            if v not in r:
                s += " |      -" + " " * 43; continue
            s += f" | {acc(r[v]):>6.1f}"
            for ref in (b, a):
                w, l = sum(r[v][i] > ref[i] for i in ids), sum(r[v][i] < ref[i] for i in ids)
                s += f" {f'{w}/{l}':>13} {mc(w, l):>7.2g}"
        L.append(s)
        if len(ids) != len(a):
            L.append(f"{'':<30} ({len(a) - len(ids)} AlphaCLIP-answered questions not common to all columns)")
    open(f"{OUTE}/report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def plan():
    T = tests()
    for t in T:
        print(f"{t['name']:<32} {hours(t):5.2f} h  {'gen only, weights of ' + t['only_gen'] if t.get('only_gen') else os.path.relpath(t['run'], RU)}",
              "  MISSING " + str([os.path.relpath(p, M) if p != "None" else "result" for p in missing(t)]) if missing(t) else "")
    print(f"{len(T)} tests, {sum(1 for t in T if t['run'])} trainings per variant, {sum(hours(t) for t in T if t['run']):.1f} GPU-h of training per variant")
    for t in T:
        if t["run"] and not missing(t):
            train_cmd(t, "medsig")  # argument check


if __name__ == "__main__":
    {"plan": plan, "run": run, "report": report}[sys.argv[1]]()
