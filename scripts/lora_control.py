"""LoRA control (user order 13/12), after the cascade and the transfer: ClinFusion fine-tuned with a LoRA, NO region, matched
to the best results. User answers: (1) targets = the best cascade stage AND the best transfer configuration (one per dataset,
VQA-RAD and PathVQA; chosen on ALL test questions); (2) training questions = BOTH a) the questions the winning configuration
sends to its stage and b) all training questions (SLAKE CT/MRI, or the whole VQA-RAD / PathVQA train); (3) LoRA sizes = BOTH
r 64 / alpha 128 (174.6 M, as nodam) and r 296 / alpha 592 (807.5 M ~ the stage's 808.6 M); (4) one seed = the seed that
produced the winning stage; (5) evaluation = BOTH same routing as the stage (LoRA on the questions the stage got, ClinFusion
alone elsewhere) and LoRA on all test questions. Recipe as the stage: lr 1e-4, 1 x 16, 130 steps (train_dam_lora --no-dam).
A transfer winner without fine-tuning was trained on SLAKE: its control is trained on SLAKE, tested on the target dataset.

  python lora_control.py pick    -> data/lora_control/targets.json (+ training question dirs)
  python lora_control.py report  -> results/lora_control/report.txt
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade as C  # noqa: E402
import transfer as TR  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
OUT = f"{M}/data/lora_control"
RES = f"{M}/results/lora_control"
SIZES = {"r64": (64, 128), "r296": (296, 592)}


def acc(d):
    return 100 * sum(d.values()) / len(d)


def transfer_scores(ds):
    """Every transfer result on ALL test questions: (score, name, routed ids)."""
    base = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f"{TR.RES}/{ds}/base_full_medix_eval.jsonl")}
    out = []
    for f in sorted(os.listdir(f"{TR.RES}/{ds}")):
        m = re.match(r"((?:noft|ft)_(a|b)_(.+?)_s([0-9]+)(?:_s([0-9]+))?)_medix_eval\.jsonl$", f)
        if not m:
            continue
        st = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f"{TR.RES}/{ds}/{f}")}
        sc = {i: st.get(i, b) for i, b in base.items()}
        out.append({"name": m.group(1), "src": m.group(2), "cfg": m.group(3), "stage_seed": int(m.group(4)),
                    "ft_seed": None if m.group(5) is None else int(m.group(5)), "acc_all": round(acc(sc), 2),
                    "routed": sorted(st)})
    return out


def stage_pick():
    os.makedirs(OUT, exist_ok=True)
    top = TR.top6()[0]  # best cascade stage (config x seed) on the 700 SLAKE CT/MRI questions
    cfg, seed = top["cfg"], top["seed"]
    slake_routed_train = f"{C.OUT}/q_{cfg}"
    targets = [{"name": "cascade", "test": "slake", "cfg": cfg, "seed": seed, "stage_acc_all": top["acc"],
                "train_a": slake_routed_train, "train_b": None,  # None = SLAKE CT/MRI train (slake_proc)
                "routed_test": f"{C.OUT}/q_{cfg}/questions_test.jsonl", "stage_eval": f"{C.RES}/casc_{cfg}_s{seed}_pred_medix_eval.jsonl"}]
    for ds in TR.DSS:
        res = transfer_scores(ds)
        if not res:
            continue
        b = max(res, key=lambda r: r["acc_all"])
        t = {"name": f"transfer_{ds}", "test": ds, "winner": b["name"], "cfg": b["cfg"], "stage_acc_all": b["acc_all"],
             "stage_eval": f"{TR.RES}/{ds}/{b['name']}_medix_eval.jsonl", "routed_ids": b["routed"]}
        if b["ft_seed"] is None:  # not fine-tuned: the stage was trained on SLAKE
            t.update(seed=b["stage_seed"], train_a=f"{C.OUT}/q_{b['cfg']}", train_b=None)
        else:  # fine-tuned on the dataset: control trained on the same dataset
            src = f"{M}/data/maskq_bestdet/{ds}/box" if b["src"] == "a" else f"{TR.OUT}/{ds}/b_{b['cfg']}"
            qa = f"{OUT}/{ds}_routed_train"
            C.wj(f"{qa}/questions_train.jsonl", [q for q in C.rj(f"{src}/questions_train.jsonl") if q["boxes"]])
            t.update(seed=b["ft_seed"], train_a=qa, train_b=f"{TR.OUT}/{ds}/full")
        targets.append(t)
    json.dump(targets, open(f"{OUT}/targets.json", "w"), indent=1)
    for t in targets:
        print({k: v for k, v in t.items() if k != "routed_ids"})


def stage_report():
    targets = json.load(open(f"{OUT}/targets.json"))
    lines = ["LoRA control (user 13/12): ClinFusion + LoRA, no region, same recipe and seed as the winning stage. "
             "'routed' = LoRA answers the questions the stage got, ClinFusion alone elsewhere; 'all' = LoRA answers every "
             "test question. Train a = the questions the winner sent to its stage; b = all training questions. Judge Qwen3-14B.", ""]
    for t in targets:
        if t["test"] == "slake":
            base = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(C.BASE)}
            ids_by_q = {(r["image"], r["question"]): r["id"] for r in C.rj(C.BASE)}
            routed = {ids_by_q.get((r["image"], r["question"])) for r in C.rj(t["routed_test"])} - {None}
        else:
            base = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f"{TR.RES}/{t['test']}/base_full_medix_eval.jsonl")}
            routed = set(t["routed_ids"])
        lines.append(f"== {t['name']}: winner {t.get('winner', t['cfg'] + '_s' + str(t['seed']))}, seed {t['seed']}; "
                     f"ClinFusion alone {acc(base):.1f}; winning stage (cascade scoring) {t['stage_acc_all']:.1f}; "
                     f"routed questions {len(routed)} / {len(base)}")
        for tr in ["a", "b"]:
            for sz in SIZES:
                f = f"{RES}/{t['name']}/lora_{tr}_{sz}_medix_eval.jsonl"
                if not os.path.exists(f):
                    lines.append(f"   train {tr} {sz:<5}  -"); continue
                lo = {r["id"]: (1.0 if r["score"] else 0.0) for r in C.rj(f)}
                r_ = {i: (lo.get(i, b) if i in routed else b) for i, b in base.items()}
                a_ = {i: lo.get(i, b) for i, b in base.items()}
                w, l, p = C.mcnemar(r_, base)
                lines.append(f"   train {tr} {sz:<5}  routed {acc(r_):5.1f} (W/L vs ClinFusion {w}/{l}, p {p:.2g})   all {acc(a_):5.1f}")
        lines.append("")
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/report.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"pick": stage_pick, "report": stage_report}[sys.argv[1]]()
