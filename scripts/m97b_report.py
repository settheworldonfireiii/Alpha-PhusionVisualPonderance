"""m97b report: per run x test source, accuracy (all / closed / open) on its own filtered test questions, split by
'YOLO found' (>= 1 YOLO box on the image for 'all', or for a named structure for 'named') / 'YOLO found nothing'; plus
ClinFusion alone (97's base generation, results/slake_stageonly/base_medix_eval.jsonl) on exactly the same questions.
python -I m97b_report.py"""
import json
import os

M = "/scratch.global/radke149/mask_protocol"
RES = os.environ.get("M97B_RES", f"{M}/results/m97b")
Q = os.environ.get("M97B_OUT", f"{M}/data/m97b")
BASE = f"{M}/results/slake_stageonly/base_medix_eval.jsonl"


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def acc(rs):
    v = [1.0 if r["score"] else 0.0 for r in rs]
    return f"{100 * sum(v) / len(v):5.1f}" if v else "   - "


def main():
    import statistics as st
    base = {(r["image"], r["question"]): r for r in rj(BASE)}
    hdr = f"{'run_testsrc':<34} {'subset':<11} {'all':>6} {'closed':>7} {'open':>6} {'n':>5} | {'base all':>8} {'closed':>7} {'open':>6}"
    print(hdr)
    agg = {}
    for f in sorted(os.listdir(RES)):
        if not f.endswith("_medix_eval.jsonl"):
            continue
        name = f[:-len("_medix_eval.jsonl")]  # m97b_<v>_<src>_<reg>_s<seed>_<testsrc>
        _, v, src, reg, seed, tsrc = name.split("_")
        qs = {(q["image"], q["question"]): q for q in rj(f"{Q}/q_{v}_{reg}/questions_test.jsonl")}
        rs = [r for r in rj(f"{RES}/{f}") if (r["image"], r["question"]) in qs]
        for sub, sel in [("all", lambda q: True), ("yolo_found", lambda q: q["yolo_found"]),
                         ("yolo_none", lambda q: not q["yolo_found"])]:
            s = [r for r in rs if sel(qs[(r["image"], r["question"])])]
            b = [base[(r["image"], r["question"])] for r in s if (r["image"], r["question"]) in base]
            cl = lambda x: [r for r in x if r["answer_type"] == "CLOSED"]
            op = lambda x: [r for r in x if r["answer_type"] == "OPEN"]
            print(f"{name:<34} {sub:<11} {acc(s):>6} {acc(cl(s)):>7} {acc(op(s)):>6} {len(s):>5} | "
                  f"{acc(b):>8} {acc(cl(b)):>7} {acc(op(b)):>6}")
            for part, x in [("all", s), ("closed", cl(s)), ("open", op(s))]:
                if x:
                    agg.setdefault((v, src, reg, tsrc, sub, part), []).append(100 * sum(bool(r["score"]) for r in x) / len(x))
    print("\nMean +- sd over seeds (n seeds):")
    print(f"{'config_testsrc':<30} {'subset':<11} {'all':>14} {'closed':>14} {'open':>14}")
    for key in sorted({k[:5] for k in agg}):
        cells = []
        for part in ["all", "closed", "open"]:
            x = agg.get(key + (part,), [])
            cells.append(f"{st.mean(x):5.1f} +- {st.stdev(x):4.1f} ({len(x)})" if len(x) > 1 else
                         (f"{x[0]:5.1f} (1)" if x else "-"))
        v, src, reg, tsrc, sub = key
        print(f"{'m97b_' + v + '_' + src + '_' + reg + '_' + tsrc:<30} {sub:<11} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14}")
    print("\nCounts (kept / excluded questions per variant x regions x split):")
    for k, c in json.load(open(f"{Q}/counts.json")).items():
        print(f"  {k:<18} {c}")


if __name__ == "__main__":
    main()
