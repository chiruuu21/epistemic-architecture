"""
Offline checks for the Report 4 follow-ups: NLI threshold selection
(tune_nli_thresholds.py), realistic trust tiers (trust_study.py) and the
end-to-end P(IK) check through EpTLoop (loop_pik_check.py). No model
downloads; the last check reads the saved GPT-2 TriviaQA keys in results/.
"""

import os

import numpy as np

from calibration_study import load
from loop_pik_check import check
from trust_study import make_store
from tune_nli_thresholds import GRID, pick, rate

C, E, N = 0, 1, 2


def test_threshold_rate_and_pick():
    # rows: [p_contradiction, p_entailment, argmax]
    s = np.array([[0.95, 0.03, C], [0.75, 0.10, C], [0.30, 0.65, E], [0.40, 0.20, N]])
    assert rate(s, C, 0.70) == 0.5 and rate(s, C, 0.90) == 0.25
    assert rate(s, E, 0.60) == 0.25 and rate(s, E, 0.70) == 0.0
    # verdict needs argmax too: a high p_C on a NEUTRAL-argmax row never counts
    assert rate(np.array([[0.45, 0.10, N]]), C, 0.34) == 0.0
    # pick: max recall - cost * false, ties to the higher threshold
    recall = np.ones(GRID.size)
    false = np.where(GRID < 0.8, 0.1, 0.0)
    assert pick(recall, false, 5.0) == float(GRID[-1])
    recall2 = np.where(GRID <= 0.6, 1.0, 0.5)
    assert pick(recall2, np.zeros(GRID.size), 5.0) == 0.6
    print("[PASS] NLI threshold: verdict = argmax AND p >= t; selection rule and tie-break")


def test_trust_scenarios_keep_poison_rate():
    recs, _, _ = load("gpt2")
    n = len(recs)
    for scen in ("no tiers", "per-source", "self-check", "oracle", "shuffled"):
        stored, pois, weff, ans, agree = make_store(n, 3, scen, recs)
        ids = np.flatnonzero(stored)
        assert abs(pois[ids].mean() - 0.2) < 0.005, scen
        assert not pois[~stored].any() and np.isfinite(weff[ids]).all()
    # per-source: source A (higher weff) is wrong far less often than B
    stored, pois, weff, _, _ = make_store(n, 3, "per-source", recs)
    ids = np.flatnonzero(stored)
    hi = weff[ids] == weff[ids].max()
    assert abs(hi.mean() - 0.6) < 0.01
    assert pois[ids][hi].mean() < 0.07 and pois[ids][~hi].mean() > 0.38
    # oracle tiers are exactly the poison mask; r = 0.5 sweep is uninformative
    _, pois, weff, _, _ = make_store(n, 3, "oracle", recs)
    assert ((weff[ids] < weff[ids].max()) == pois[ids]).all()
    print("[PASS] trust scenarios: 20% poisoned, per-source error rates 5% / 42.5%, oracle = mask")


def test_loop_pik_matches_offline():
    if not os.path.exists("results/calibration_gpt2.json"):
        print("[SKIP] no saved GPT-2 calibration results")
        return
    r = check("gpt2")
    assert r["max_sim_diff"] < 1e-4
    assert r["path_agree"] == 1.0 and r["answer_agree"] == 1.0
    assert r["max_conf_diff"] < 1e-4
    assert abs(r["loop"]["ece"] - r["offline"]["ece"]) < 1e-4
    print(f"[PASS] EpTLoop.answer_confidence on {r['n']} real GPT-2 questions = offline study "
          f"(ECE {r['loop']['ece']:.3f}, max P(IK) diff {r['max_conf_diff']:.1e})")


if __name__ == "__main__":
    test_threshold_rate_and_pick()
    test_trust_scenarios_keep_poison_rate()
    test_loop_pik_matches_offline()
