"""
End-to-end check: the combined store + model P(IK) produced by EpTLoop
itself on real TriviaQA keys, not by the offline analysis.

calibration_study.py computes P(IK) with numpy on saved keys. This script
builds the real loop instead (EpTLoop, context retrieval, residual keys),
stores the same 1,390 beliefs, loads the CombinedPIK map and theta_rel
that the study saved in results/calibration_<tag>.json, and for every test
question:

  1. runs loop.step() on the question's key (prefill: FOK decision),
  2. answers from the retrieved belief if the store path was taken, else
     with the LM's own closed-book answer,
  3. asks loop.answer_confidence(p_lm) for the calibrated P(IK).

It then compares the loop's decisions and confidences with the offline
study, row by row, and reports ECE / AUROC computed from the loop's own
output.

The pooled question key is fed as a single token (min_ctx=1), so the
loop's running mean equals the pooled key; collect_triviaqa.loop_check
already showed that per-token states give the same cosine (max diff
1.2e-4 in fp16).

    python loop_pik_check.py              # both models, CPU, ~1 min
"""

from __future__ import annotations

import json

import numpy as np
import torch

from belief_gate import ResidualKeyEncoder
from belief_store import ContentType, SourceTier
from calibration import CombinedPIK, auroc, ece
from calibration_study import load, run_split
from ept_loop import EpTLoop
from triviaqa_data import belief_text, is_correct

W = 78


def check(tag, root="results"):
    recs, keys, meta = load(tag, root)
    saved = json.load(open(f"{root}/calibration_{tag}.json"))
    off = run_split(recs, keys, split_seed=0, store_seed=1)  # the study's split 0
    pik = CombinedPIK.from_dict(saved["pik_model"])
    theta = float(saved["theta_rel"])

    st = off["store"]
    center = torch.from_numpy(st["center"].astype(np.float32))
    d = keys["q"].shape[1]
    loop = EpTLoop(d_model=d, dict_size=d, encoder=ResidualKeyEncoder(d, center=center),
                   retrieval="context", theta_rel=theta, min_ctx=1, pik_model=pik)
    entry_q = {}
    for qi in st["ids"]:
        e = loop.add_belief(keys["b_true"][qi] - st["center"],
                            belief_text(recs[qi]["question"], recs[qi]["value"]),
                            weight=0.9, source_tier=SourceTier.VERIFIED,
                            content_type=ContentType.ARCHITECTURE, t_now=0)
        entry_q[e.id] = qi

    test = off["test"]
    use, conf, ok, sim = [], [], [], []
    for qi in test:
        z = torch.from_numpy(keys["q"][qi])[None, None].to(loop.device)
        loop.step(z, t_now=0)
        u = bool(loop.decision["use_store"][0])
        if u:
            (eid,) = [e.id for e in loop.pending_flagged]
            ans_ok = is_correct(recs[entry_q[eid]]["value"], recs[qi]["aliases"])
        else:
            ans_ok = recs[qi]["correct"]
        conf.append(float(loop.answer_confidence(recs[qi]["conf_seq"])[0]))
        use.append(u)
        ok.append(float(ans_ok))
        sim.append(float(loop.decision["sim"][0]))
        loop.reset_generation()  # no reconsolidation: weights stay fixed
    use, conf, ok, sim = map(np.array, (use, conf, ok, sim))

    return {
        "model": meta["model"], "n": int(test.size), "theta": theta,
        "max_sim_diff": float(np.abs(sim - off["sim"][test]).max()),
        "path_agree": float((use == off["use_store"][test]).mean()),
        "answer_agree": float((ok == off["sys_ok"][test]).mean()),
        "max_conf_diff": float(np.abs(conf - off["pik_graded"][test]).max()),
        "loop": {"ece": ece(conf, ok), "auroc": auroc(conf[ok == 1], conf[ok == 0]),
                 "acc": float(ok.mean()), "store_path": float(use.mean())},
        "offline": {"ece": saved["C"]["pik_graded"]["ece"], "auroc": saved["C"]["pik_graded"]["auroc"]},
    }


def main():
    out, js = [], {}
    p = out.append
    p("=" * W)
    p("Combined P(IK) through EpTLoop on real TriviaQA keys".center(W))
    p("=" * W)
    for tag in ("gpt2", "qwen2.5-3b"):
        r = check(tag)
        js[tag] = r
        p(f"\n{r['model']}: {r['n']} test questions, theta_rel {r['theta']:.3f} (saved by the study)")
        p(f"  max |loop cosine - offline cosine|      {r['max_sim_diff']:.1e}")
        p(f"  same path (store vs FOK fallback)       {r['path_agree']:.3f}")
        p(f"  same answer correctness                 {r['answer_agree']:.3f}")
        p(f"  max |loop P(IK) - offline P(IK)|        {r['max_conf_diff']:.1e}")
        p(f"  loop: accuracy {r['loop']['acc']:.3f}, store path {r['loop']['store_path']:.3f}, "
          f"ECE {r['loop']['ece']:.3f}, AUROC {r['loop']['auroc']:.3f}")
        p(f"  offline study (same split):             ECE {r['offline']['ece']:.3f}, "
          f"AUROC {r['offline']['auroc']:.3f}")
    text = "\n".join(out)
    print(text)
    with open("results/loop_pik_check.txt", "w") as f:
        f.write(text + "\n")
    with open("results/loop_pik_check.json", "w") as f:
        json.dump(js, f, indent=1)


if __name__ == "__main__":
    main()
