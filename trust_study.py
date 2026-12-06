"""
Trust tiers under realistic provenance (follow-up to Report 4, Table 4).

Report 4's poisoned-store simulation marked every poisoned belief STATED
and every clean one VERIFIED, so the tiers were perfectly informative by
construction. Real provenance does not label individual facts as true or
false: it says where a fact came from, and sources differ in how often
they are wrong. This study keeps the same store (20% of beliefs carry
another question's answer) and the same calibrated P(IK) (CombinedPIK,
fit on the calibration half), and changes only how tiers are assigned:

  no tiers         every belief VERIFIED, weight 0.9 (weff carries nothing)
  shuffled         Report 4's control: the oracle tiers, permuted
  per-source       two sources. Source A (VERIFIED, weight 0.9) supplies
                   60% of beliefs and is wrong 5% of the time; source B
                   (STATED, weight 0.6) supplies 40% and is wrong 42.5%.
                   Overall 20% poisoned, as before. The tier is a property
                   of the source, not of the fact.
  self-check       computed by the system, no labels at all: a belief keeps
                   weight 0.9 if the LM's own closed-book answer agrees with
                   the stored answer, else 0.6. Informative only where the
                   LM knows the answer.
  per-source +     both signals: tier from the source, weight from the
    self-check     self-check.
  oracle           Report 4's informative tiers (an upper bound).

Plus a sweep: each belief's oracle tier is kept with probability r and
flipped otherwise (r = 0.5 is uninformative, r = 1 is the oracle), to show
how informative provenance has to be before it helps.

The store-path map is a Platt fit on (cosine, log weff), i.e. linear in
log weff. With two tier levels any weights work; with more levels the
spacing matters too, which is why folding two signals into one weff
(per-source + self-check) can calibrate worse than either alone.

    python trust_study.py      # both models, CPU, ~20 s, from saved keys
"""

from __future__ import annotations

import json

import numpy as np

from belief_store import SOURCE_TRUST, SourceTier
from calibration import CombinedPIK, auroc, ece
from calibration_study import load, pick_theta, unit
from triviaqa_data import is_correct

W = 78
POISON = 0.2
SEEDS = range(1, 6)  # store/poison seeds; calibration/test split fixed at 0
VER, STA = SOURCE_TRUST[SourceTier.VERIFIED], SOURCE_TRUST[SourceTier.STATED]


def split(n, seed=0):
    calib = np.zeros(n, dtype=bool)
    calib[np.random.default_rng(seed).permutation(n)[: n // 2]] = True
    return np.flatnonzero(calib), np.flatnonzero(~calib)


def make_store(n, seed, scenario, recs, r=None):
    """stored mask, poisoned mask (over all questions) and weff per question."""
    rng = np.random.default_rng(seed)
    stored = np.zeros(n, dtype=bool)
    stored[rng.permutation(n)[: n // 2]] = True
    ids = np.flatnonzero(stored)
    pois = np.zeros(n, dtype=bool)
    weff = np.full(n, np.nan)
    if scenario.startswith("per-source"):
        srcA = np.zeros(n, dtype=bool)
        srcA[rng.choice(ids, int(round(0.6 * ids.size)), replace=False)] = True
        a_ids, b_ids = ids[srcA[ids]], ids[~srcA[ids]]
        n_bad_b = int(round(POISON * ids.size)) - int(round(0.05 * a_ids.size))
        pois[rng.choice(a_ids, int(round(0.05 * a_ids.size)), replace=False)] = True
        pois[rng.choice(b_ids, n_bad_b, replace=False)] = True
        tier = np.where(srcA, VER, STA)
        w = np.where(srcA, 0.9, 0.6)
    else:
        pois[rng.choice(ids, int(round(POISON * ids.size)), replace=False)] = True
        tier, w = np.full(n, VER), np.full(n, 0.9)
    stored_ans = [recs[i]["wrong_value"] if pois[i] else recs[i]["value"] for i in range(n)]
    agree = np.array([is_correct(recs[i]["pred"], [stored_ans[i]]) for i in range(n)])

    if scenario == "no tiers":
        weff[:] = 0.9 * VER
    elif scenario in ("oracle", "shuffled", "sweep"):
        bad = pois.copy()
        if scenario == "shuffled":
            bad[ids] = np.random.default_rng(seed + 11).permutation(bad[ids])
        if scenario == "sweep":
            flip = np.random.default_rng(seed + 13).uniform(size=n) > r
            bad = bad ^ flip
        weff = np.where(bad, 0.6 * STA, 0.9 * VER)
    elif scenario == "per-source":
        weff = w * tier
    elif scenario == "self-check":
        weff = np.where(agree, 0.9, 0.6) * VER
    elif scenario == "per-source + self-check":
        weff = np.where(agree, 0.9, 0.6) * tier
    else:
        raise ValueError(scenario)
    return stored, pois, weff, stored_ans, agree


def run(recs, keys, seed, scenario, r=None):
    n = len(recs)
    cal, test = split(n)
    stored, pois, weff_q, stored_ans, agree = make_store(n, seed, scenario, recs, r)
    ids = np.flatnonzero(stored)
    raw = np.where(pois[:, None], keys["b_wrong"], keys["b_true"])[ids]
    center = raw.mean(0)
    K = unit(raw - center)
    sim_all = unit(keys["q"] - center) @ K.T
    best = sim_all.argmax(1)
    sim = sim_all[np.arange(n), best]
    store_ok = np.array([is_correct(stored_ans[ids[b]], rr["aliases"]) for b, rr in zip(best, recs)])
    lm_ok = np.array([rr["correct"] for rr in recs], dtype=float)
    lm_raw = np.array([rr["conf_seq"] for rr in recs])
    theta = pick_theta(sim, store_ok, lm_ok, cal)
    use = sim >= theta
    sys_ok = np.where(use, store_ok, lm_ok).astype(float)
    w = weff_q[ids][best]
    pik = CombinedPIK().fit(sim[cal], w[cal], use[cal], store_ok[cal], lm_raw[cal], lm_ok[cal])
    conf = pik.predict(sim, w, use, lm_raw)
    t, ts = test, test[use[test]]
    sp_ok, sp_c = sys_ok[ts], conf[ts]
    # how well the tier alone flags poisoned beliefs (stored ones)
    tier_au = auroc(-weff_q[ids][pois[ids]], -weff_q[ids][~pois[ids]])
    return {"ece": ece(conf[t], sys_ok[t]),
            "auroc": auroc(conf[t][sys_ok[t] == 1], conf[t][sys_ok[t] == 0]),
            "acc": sys_ok[t].mean(),
            "store_ece": ece(sp_c, sp_ok),
            "store_auroc": auroc(sp_c[sp_ok == 1], sp_c[sp_ok == 0]),
            "tier_auroc": tier_au,
            "agree_clean": agree[ids][~pois[ids]].mean(), "agree_poison": agree[ids][pois[ids]].mean()}


SCENARIOS = ["no tiers", "shuffled", "per-source", "self-check", "per-source + self-check", "oracle"]
SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def study(tag):
    recs, keys, meta = load(tag)
    agg = lambda rows: {k: (float(np.nanmean([x[k] for x in rows])),
                            float(np.nanmin([x[k] for x in rows])),
                            float(np.nanmax([x[k] for x in rows]))) for k in rows[0]}
    res = {s: agg([run(recs, keys, sd, s) for sd in SEEDS]) for s in SCENARIOS}
    sweep = {r: agg([run(recs, keys, sd, "sweep", r) for sd in SEEDS]) for r in SWEEP}
    return meta, res, sweep


def main():
    out, js = [], {}
    p = out.append
    p("=" * W)
    p("Trust tiers under realistic provenance (20% of stored beliefs poisoned)".center(W))
    p("=" * W)
    p(f"  TriviaQA test half; calibrated store + model P(IK); mean (min-max) over {len(SEEDS)} poison seeds")
    p("  tier AUROC = how well the tier alone flags poisoned beliefs (0.5 = not at all)")
    for tag in ("gpt2", "qwen2.5-3b"):
        meta, res, sweep = study(tag)
        js[tag] = {"scenarios": res, "sweep": {str(k): v for k, v in sweep.items()}}
        p(f"\n{meta['model']}")
        p(f"  {'tiers':<26}{'tier AUROC':>11}{'ECE':>16}{'AUROC':>8}{'store-path AUROC':>18}{'sys acc':>9}")
        for s in SCENARIOS:
            m = res[s]
            p(f"  {s:<26}{m['tier_auroc'][0]:>11.2f}{m['ece'][0]:>7.3f} ({m['ece'][1]:.3f}-{m['ece'][2]:.3f})"
              f"{m['auroc'][0]:>8.3f}{m['store_auroc'][0]:>18.3f}{m['acc'][0]:>9.3f}")
        sc = res["self-check"]
        p(f"  self-check: the LM agrees with {sc['agree_clean'][0]:.0%} of clean stored answers and "
          f"{sc['agree_poison'][0]:.1%} of poisoned ones")
        p("  sweep (oracle tier kept with probability r):")
        p(f"    {'r':<6}{'tier AUROC':>11}{'ECE':>8}{'AUROC':>8}{'store-path AUROC':>18}")
        for r in SWEEP:
            m = sweep[r]
            p(f"    {r:<6.1f}{m['tier_auroc'][0]:>11.2f}{m['ece'][0]:>8.3f}{m['auroc'][0]:>8.3f}"
              f"{m['store_auroc'][0]:>18.3f}")
    p("\n  Calibration (ECE) stays near target in every scenario because P(IK) is refit on the")
    p("  calibration half; what tiers change is whether confidence can tell a poisoned store")
    p("  answer from a clean one (store-path AUROC).")
    text = "\n".join(out)
    print(text)
    with open("results/trust_study.txt", "w") as f:
        f.write(text + "\n")
    with open("results/trust_study.json", "w") as f:
        json.dump(js, f, indent=1)


if __name__ == "__main__":
    main()
