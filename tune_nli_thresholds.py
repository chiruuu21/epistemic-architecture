"""
NLI threshold tuning for reconsolidation (Report 4 carried this over).

The reconsolidation pass acts on DeBERTa's verdict for (stored belief,
new claim). A verdict counts only if it is the argmax AND its probability
clears a threshold; otherwise it abstains to NEUTRAL (nli_backend.make_verdict).
The defaults (contradiction 0.70, entailment 0.50) were set by hand. Here
they are tuned on labelled pairs from the original §4.2 fact set and
tested, unchanged, on the fresh set (convergence_data_fresh.py), which was
never used for tuning.

    python tune_nli_thresholds.py          # CPU/MPS, ~1-2 min, DeBERTa only

PAIRS (premise = stored belief, hypothesis = claim, as in reconsolidation)
  contradict  A vs each of its 3 correcting paraphrases          (60 per set)
  entail      consistent belief vs its 3 agreeing paraphrases     (30)
              + first correction B[0] vs the later corrections   (40)
                (what reinforces a correction once it is stored)
  cross       every stored belief vs every claim from another
              topic and every unrelated context                 (~3,500)
              Any CONTRADICTION here is a false contest; any
              ENTAILMENT a false reinforcement.

SELECTION RULE (fixed before running; grid 0.34-0.99, step 0.01)
  contradiction: maximise recall - 5 * false-contradiction rate (cross +
      entail pairs). A false contest damages a correct belief, so it is
      weighted 5x (the same asymmetry the defaults encode).
  entailment: maximise recall - false-entailment rate (cross + contradict).
  Ties go to the higher (more conservative) threshold.
"""

from __future__ import annotations

import json

import numpy as np

W = 78
GRID = np.round(np.arange(0.34, 0.995, 0.01), 2)
CON_COST = 5.0


def build_pairs(data):
    con, cons, unrel = data.CONTRADICTED, data.CONSISTENT, data.UNRELATED
    pairs = {"contradict": [], "entail": [], "cross": []}
    for it in con:
        pairs["contradict"] += [(it["A"], b) for b in it["B"]]
        pairs["entail"] += [(it["B"][0], b) for b in it["B"][1:]]
    for it in cons:
        pairs["entail"] += [(it["A"], b) for b in it["B"]]
    topics = con + cons
    unrelated = [s for grp in unrel for s in grp]
    for i, it in enumerate(topics):
        others = [b for j, jt in enumerate(topics) if j != i for b in jt["B"]]
        pairs["cross"] += [(it["A"], c) for c in others + unrelated]
    return pairs


def score(nli, pairs):
    """{group: (n, 3) array of [p_contradiction, p_entailment, argmax_label]}."""
    from nli_backend import NLIResult
    code = {NLIResult.CONTRADICTION: 0, NLIResult.ENTAILMENT: 1, NLIResult.NEUTRAL: 2}
    out = {}
    for g, ps in pairs.items():
        vs = nli.classify_batch(ps)
        out[g] = np.array([[v.scores[NLIResult.CONTRADICTION], v.scores[NLIResult.ENTAILMENT],
                            code[v.argmax_label]] for v in vs])
    return out


def rate(s, label, t):
    """Fraction of rows the thresholded verdict calls `label` (0 = C, 1 = E)."""
    return float(np.mean((s[:, 2] == label) & (s[:, label] >= t)))


def curves(S):
    neg_c = np.concatenate([S["cross"], S["entail"]])
    neg_e = np.concatenate([S["cross"], S["contradict"]])
    return {
        "grid": GRID.tolist(),
        "con_recall": [rate(S["contradict"], 0, t) for t in GRID],
        "con_false": [rate(neg_c, 0, t) for t in GRID],
        "con_false_cross": [rate(S["cross"], 0, t) for t in GRID],
        "ent_recall": [rate(S["entail"], 1, t) for t in GRID],
        "ent_false": [rate(neg_e, 1, t) for t in GRID],
    }


def pick(recall, false, cost):
    obj = np.array(recall) - cost * np.array(false)
    best = np.flatnonzero(np.isclose(obj, obj.max()))
    return float(GRID[best[-1]])


def metrics(S, t_c, t_e):
    neg_c = np.concatenate([S["cross"], S["entail"]])
    neg_e = np.concatenate([S["cross"], S["contradict"]])
    return {"con_recall": rate(S["contradict"], 0, t_c), "con_false": rate(neg_c, 0, t_c),
            "con_false_cross_n": int(round(rate(S["cross"], 0, t_c) * len(S["cross"]))),
            "ent_recall": rate(S["entail"], 1, t_e), "ent_false": rate(neg_e, 1, t_e),
            "n": {g: len(v) for g, v in S.items()}}


def main():
    import convergence_data as orig
    import convergence_data_fresh as fresh
    from nli_backend import HFNLIBackend

    nli = HFNLIBackend()
    d_c, d_e = nli.contradiction_threshold, nli.entailment_threshold
    S_tune = score(nli, build_pairs(orig))
    S_test = score(nli, build_pairs(fresh))
    cv = curves(S_tune)
    t_c = pick(cv["con_recall"], cv["con_false"], CON_COST)
    t_e = pick(cv["ent_recall"], cv["ent_false"], 1.0)

    res = {}
    for name, S in (("tune (original set)", S_tune), ("held out (fresh set)", S_test)):
        res[name] = {"default": metrics(S, d_c, d_e), "tuned": metrics(S, t_c, t_e)}

    out = []
    p = out.append
    p("=" * W)
    p("NLI threshold tuning for reconsolidation".center(W))
    p("=" * W)
    p(f"  {nli.model_id}; premise = stored belief, hypothesis = claim")
    n = res["tune (original set)"]["default"]["n"]
    p(f"  pairs per set: contradict {n['contradict']}, entail {n['entail']}, cross-topic {n['cross']}")
    p(f"  rule: contradiction maximises recall - {CON_COST:g} x false rate; entailment recall - false rate")
    p(f"  default thresholds: contradiction {d_c:.2f}, entailment {d_e:.2f}")
    p(f"  tuned on the original set: contradiction {t_c:.2f}, entailment {t_e:.2f}")
    p("")
    p(f"  {'set':<22}{'thresholds':<11}{'C recall':>9}{'C false':>9}{'false C (cross)':>17}"
      f"{'E recall':>10}{'E false':>9}")
    for name, r in res.items():
        for k in ("default", "tuned"):
            m = r[k]
            p(f"  {name:<22}{k:<11}{m['con_recall']:>9.3f}{m['con_false']:>9.3f}"
              f"{m['con_false_cross_n']:>11d} / {m['n']['cross']:<4}"
              f"{m['ent_recall']:>10.3f}{m['ent_false']:>9.3f}")
    p("")
    p("  C = CONTRADICTION verdict (contests a belief), E = ENTAILMENT (reinforces it).")
    p("  'false C (cross)' counts cross-topic pairs judged CONTRADICTION: these are the")
    p("  false contests that retrieval's topic check (contest_min_sim) has to block.")
    text = "\n".join(out)
    print(text)
    with open("results/nli_thresholds.txt", "w") as f:
        f.write(text + "\n")
    with open("results/nli_thresholds.json", "w") as f:
        json.dump({"model": nli.model_id, "default": [d_c, d_e], "tuned": [t_c, t_e],
                   "con_cost": CON_COST, "results": res, "curves_tune": cv,
                   "curves_test": curves(S_test)}, f, indent=2)


if __name__ == "__main__":
    main()
