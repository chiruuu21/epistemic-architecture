"""
Paste-in baseline: does the MODEL answer better when the store's belief is
put in its prompt as text? This is the bar any content-carrying gate must
beat (docs/ROADMAP.md, week 2).

    python paste_baseline.py collect --tag gpt2         # laptop (MPS/CPU), ~15 min
    python paste_baseline.py collect --tag qwen2.5-3b   # Colab T4
    python paste_baseline.py analyze --tag gpt2         # CPU, seconds
        -> results/paste_<tag>.{jsonl (answers), txt, json}

DESIGN (fixed before the first run)
  Prompt: the closed-book prompt's five exemplars, each preceded by a
  "Fact:" line; one exemplar's fact is unrelated to its question, so the
  format shows that a fact may be ignored. The final question gets the
  pasted fact the same way.

  Generation (collect): every question is answered under several facts.
    TriviaQA, reworded questions (hardest condition of reworded_study.py:
    a new wording of the question, beliefs stored as statements)
      true   its own statement belief
      wrong  the same statement with another question's answer (the
             poisoned belief of the calibration study)
      other  another question's statement (fixed derangement)
      (no fact: the closed-book answers already collected, correct_para)
    CounterFact probes, the 250 contradicted topics of --data cf500
      none / true (the correction) / false (the stored wrong belief) /
      other (another topic's correction). Correct = the true object.

  System accuracy (analyze): the store, split and theta_rel of the
  calibration study (calibration_study.run_split, condition 4, split seed 0,
  store seed 1), on its test half:
    model alone      the closed-book answer
    store answers    the paper's loop: the retrieved belief's answer is
                     returned directly; below theta_rel the model answers
    paste-in         the retrieved belief is pasted into the prompt and the
                     MODEL answers; below theta_rel the model answers alone
    paste, oracle    every question gets its own correct statement (upper
                     bound, needs perfect retrieval and a stored belief)
  A retrieved belief that belongs to another question is scored with that
  question's "other" answer, a different unrelated statement: an
  approximation, used for the 2-7% of store-path questions where
  retrieval picks the wrong belief. Both are reported clean and with 20%
  of stored beliefs poisoned.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

FACT_SHOTS = [
    ("Mars is known as the Red Planet.", "Which planet is known as the Red Planet?", "Mars"),
    ("Romeo and Juliet was written by William Shakespeare.", "Who wrote the play Romeo and Juliet?",
     "William Shakespeare"),
    ("The Eiffel Tower is in Paris.", "What is the chemical symbol for gold?", "Au"),  # unrelated fact
    ("The city of Kyoto is in Japan.", "In which country is the city of Kyoto?", "Japan"),
    ("A hexagon has six sides.", "How many sides does a hexagon have?", "Six"),
]
W = 78


def fact_prompt(pair) -> str:
    fact, question = pair
    shots = "".join(f"Fact: {f}\nQ: {q}\nA: {a}\n\n" for f, q, a in FACT_SHOTS)
    return ("Answer each question with a short answer. A fact is given before each question; "
            f"use it if it is relevant.\n\n{shots}Fact: {fact.strip()}\nQ: {question.strip()}\nA:")


def derangement(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return np.where(perm == np.arange(n), np.roll(perm, 1), perm)


def triviaqa_items(tag):
    from reword_triviaqa import swap_answer
    from reworded_study import load_all
    recs, _, _, _ = load_all(tag)
    other = derangement(len(recs), 2)
    return [{"id": r["id"], "question": r["paraphrase"], "aliases": r["aliases"],
             "facts": {"true": r["statement"],
                       "wrong": swap_answer(r["statement"], r["value"], r["wrong_value"]),
                       "other": recs[j]["statement"]},
             "wrong_value": r["wrong_value"]} for r, j in zip(recs, other)]


def counterfact_items():
    from convergence_data_counterfact import build, load
    A, _, _ = build(500, seed=0)
    recs = {r["case_id"]: r["requested_rewrite"] for r in load()}
    other = derangement(len(A), 3)
    return [{"id": it["case_id"], "question": it["probe"],
             "aliases": [recs[it["case_id"]]["target_true"]["str"]],
             "wrong_value": recs[it["case_id"]]["target_new"]["str"],
             "facts": {"true": it["B"][0], "false": it["A"], "other": A[j]["B"][0]}}
            for it, j in zip(A, other)]


def collect(tag, bs):
    import torch
    from collect_triviaqa import LM, pick_device
    from triviaqa_data import is_correct

    meta = json.load(open(f"results/triviaqa_{tag}_meta.json"))
    device = pick_device()
    dtype = meta["dtype"] if device.type == "cuda" else "float32"
    t0 = time.time()
    lm = LM(meta["model"], meta["layer"], dtype, device)
    out = []
    for name, items, conds in (("triviaqa", triviaqa_items(tag), ["true", "wrong", "other"]),
                               ("counterfact", counterfact_items(), ["none", "true", "false", "other"])):
        for cond in conds:
            if cond == "none":
                ans = lm.answer([it["question"] for it in items], bs)
            else:
                ans = lm.answer([(it["facts"][cond], it["question"]) for it in items], bs,
                                make_prompt=fact_prompt)
            for it, a in zip(items, ans):
                out.append({"set": name, "id": it["id"], "cond": cond, "pred": a["pred"],
                            "correct": is_correct(a["pred"], it["aliases"]),
                            "says_wrong": is_correct(a["pred"], [it["wrong_value"]])})
            print(f"{name} {cond}: {np.mean([is_correct(a['pred'], it['aliases']) for it, a in zip(items, ans)]):.3f}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    with open(f"results/paste_{tag}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"model": meta["model"], "device": str(device), "seconds": round(time.time() - t0, 1),
                      "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}))


def analyze(tag):
    from calibration_study import run_split
    from reworded_study import CONDITIONS, load_all, view

    rows = [json.loads(l) for l in open(f"results/paste_{tag}.jsonl")]
    ans = {(r["set"], r["id"], r["cond"]): r for r in rows}
    recs, keys, meta, _ = load_all(tag)
    name, q, bt, bw, para = CONDITIONS[3]
    rc, kc = view(recs, keys, q, bt, bw, para)
    out, js = [], {"model": meta["model"]}
    p = out.append
    p("=" * W)
    p(f"Paste-in baseline: {meta['model']} (store beliefs pasted into the prompt)".center(W))
    p("=" * W)
    p(f"TriviaQA, condition {name.strip()}: {len(recs)} questions, test half of split 0;")
    p("half of all questions have a stored belief (store seed 1)")
    p(f"\n  {'system':<38}{'clean store':>14}{'20% poisoned':>14}")
    res = {}
    for poison in (None, 0.2):
        r = run_split(rc, kc, split_seed=0, store_seed=1, poison=poison)
        test, st = r["test"], r["store"]
        lm_ok = np.array([rc[i]["correct"] for i in range(len(rc))], float)
        paste = np.zeros(len(rc))
        follows = []
        pois_of = dict(zip(st["ids"], st["poisoned"]))
        for i in test:
            if not r["use_store"][i]:
                paste[i] = lm_ok[i]
                continue
            j = st["ids"][r["best"][i]]
            if j == i:
                cond = "wrong" if pois_of[j] else "true"
            else:
                cond = "other"
            a = ans[("triviaqa", recs[i]["id"], cond)]
            paste[i] = a["correct"]
            if cond == "wrong":
                follows.append(a["says_wrong"])
        oracle = np.array([ans[("triviaqa", recs[i]["id"], "true")]["correct"] for i in range(len(rc))], float)
        stored_t = test[r["stored"][test]]
        res[poison] = {
            "model alone": float(lm_ok[test].mean()),
            "store answers (paper loop)": float(r["sys_ok"][test].mean()),
            "paste-in (model answers)": float(paste[test].mean()),
            "paste, oracle (every question)": float(oracle[test].mean()),
            "stored questions: store answers": float(r["sys_ok"][stored_t].mean()),
            "stored questions: paste-in": float(paste[stored_t].mean()),
            "store path used": float(r["use_store"][test].mean()),
            "follows a pasted wrong belief": float(np.mean(follows)) if follows else float("nan"),
            "theta_rel": float(r["theta"]),
        }
    for k in res[None]:
        a, b = res[None][k], res[0.2][k]
        p(f"  {k:<38}{a:>14.3f}{b:>14.3f}")
    js["triviaqa"] = {"clean": res[None], "poisoned_0.2": res[0.2]}

    cf = [r for r in rows if r["set"] == "counterfact"]
    p(f"\nCounterFact probes ({len({r['id'] for r in cf})} contradicted topics of --data cf500):"
      " answer to the probe question")
    p(f"  {'fact in the prompt':<38}{'true answer':>14}{'wrong answer':>14}")
    cfr = {}
    for cond, label in (("none", "none (model alone)"), ("true", "the correction (store after loop)"),
                        ("false", "the wrong belief (store before)"), ("other", "another topic's fact")):
        rr = [r for r in cf if r["cond"] == cond]
        cfr[cond] = {"correct": float(np.mean([r["correct"] for r in rr])),
                     "says_wrong": float(np.mean([r["says_wrong"] for r in rr]))}
        p(f"  {label:<38}{cfr[cond]['correct']:>14.3f}{cfr[cond]['says_wrong']:>14.3f}")
    js["counterfact"] = cfr
    p("\n  exact match after TriviaQA normalisation. 'wrong answer': the model gives the")
    p("  poisoned / CounterFact false answer. Other-belief retrievals are scored with a")
    p("  different unrelated statement (see module docstring).")
    text = "\n".join(out)
    print(text)
    with open(f"results/paste_{tag}.txt", "w") as f:
        f.write(text + "\n")
    with open(f"results/paste_{tag}.json", "w") as f:
        json.dump(js, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "analyze"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    collect(a.tag, a.bs) if a.mode == "collect" else analyze(a.tag)


if __name__ == "__main__":
    main()
