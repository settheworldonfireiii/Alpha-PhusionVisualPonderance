"""Accuracy, won/lost and McNemar p of a run against ClinFusion alone, from two *_medix_eval.jsonl files.

Written 2026-12-18 for REPRODUCE.md: several won/lost counts and p values in results/TABLEAU_GLOBAL.md were computed
ad hoc (no script in the repo printed them). This tool recomputes them from the judged files. CPU only, stdlib only.

Scoring is the one used by every report script of the project: a question counts as right when its "score" field is
truthy (a failed judgement, score None, counts as wrong).

Question set (--mode):
  intersect (default)  questions present in BOTH files (what eval_box.py / maskq reports do: "questions every run
                       answered"; the stage file only holds the questions that got a region)
  fallback             every question of the BASE file; the run's answer where the run has the question, ClinFusion
                       alone's answer elsewhere (cascade / transfer scoring: "stage answer when the question gets >= 1
                       region, else ClinFusion alone")
Keys (--key): id (default) or imgq = (image, question), the key m97b_report.py uses.
--restrict FILE: keep only questions whose key is in FILE (a jsonl; key = its "medix_id" if present, else "id").
--filter FIELD=VALUE: keep only BASE rows whose FIELD equals VALUE (e.g. modality=X-Ray: the 151 X-ray questions of test 6).

p values printed (two-sided):
  p_chi2      McNemar chi-square WITHOUT continuity correction = erfc(|W-L| / sqrt(2 (W+L))) -- the variant of
              TABLEAU_GLOBAL.md and of most report scripts ("normal approx.")
  p_chi2_cc   McNemar chi-square WITH continuity correction ((|W-L| - 1)^2 / (W+L))
  p_exact     exact binomial McNemar test (results/slake_xray_det/report.txt uses this one)

usage: python tools/compare_eval.py --base B_eval.jsonl --run R_eval.jsonl [--mode fallback] [--key imgq] [--restrict Q.jsonl]
                                    [--filter modality=X-Ray]
"""
import argparse
import json
import math


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def key_of(r, how):
    return (r.get("image"), r.get("question")) if how == "imgq" else r["id"]


def exact_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    # two-sided exact binomial test, p = 0.5; summed in log space so large n does not overflow
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return min(1.0, 2 * tail)


def compare(base, run, mode="intersect", key="id", restrict=None):
    b = {key_of(r, key): bool(r["score"]) for r in base}
    a = {key_of(r, key): bool(r["score"]) for r in run}
    if mode == "fallback":
        ids = list(b)
        a = {i: a.get(i, b[i]) for i in ids}
    else:
        ids = [i for i in a if i in b]
    if restrict is not None:
        ids = [i for i in ids if i in restrict]
    w = sum(a[i] and not b[i] for i in ids)
    l = sum(b[i] and not a[i] for i in ids)
    n = len(ids)
    out = {"n": n, "base": 100 * sum(b[i] for i in ids) / max(1, n), "run": 100 * sum(a[i] for i in ids) / max(1, n),
           "won": w, "lost": l,
           "p_chi2": math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0,
           "p_chi2_cc": (math.erfc(math.sqrt(max(0.0, (abs(w - l) - 1) ** 2 / (w + l)) / 2)) if w + l else 1.0),
           "p_exact": exact_p(w, l)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="ClinFusion alone, *_medix_eval.jsonl")
    ap.add_argument("--run", required=True, help="stage (or control), *_medix_eval.jsonl")
    ap.add_argument("--mode", choices=["intersect", "fallback"], default="intersect")
    ap.add_argument("--key", choices=["id", "imgq"], default="id")
    ap.add_argument("--restrict", help="jsonl whose medix_id (or id) values define the question subset")
    ap.add_argument("--filter", help="FIELD=VALUE: keep only base rows with this field value, e.g. modality=X-Ray")
    a = ap.parse_args()
    restrict = None
    if a.restrict:
        restrict = {r.get("medix_id", r.get("id")) for r in rows(a.restrict)}
    base = rows(a.base)
    if a.filter:
        fk, fv = a.filter.split("=", 1)
        base = [r for r in base if str(r.get(fk)) == fv]
    o = compare(base, rows(a.run), a.mode, a.key, restrict)
    fmt = lambda p: f"{p:.3g}" if p > 0 else "<1e-300"  # float underflow for huge won/lost gaps
    print(f"n {o['n']}  ClinFusion alone {o['base']:.1f}  run {o['run']:.1f}  won {o['won']} lost {o['lost']}  "
          f"p_chi2 {fmt(o['p_chi2'])}  p_chi2_cc {fmt(o['p_chi2_cc'])}  p_exact {fmt(o['p_exact'])}")


if __name__ == "__main__":
    main()
