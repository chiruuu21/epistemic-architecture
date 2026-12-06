# Response to the Report 4 feedback

Each point from the Report 4 grading, what was done about it, and where the
evidence is. All numbers below were produced from the current code (December 5).

| # | Feedback | Status | Evidence |
|---|---|---|---|
| 1 | Convergence experiment and NLI threshold tuning incomplete (−2) | **Done** | `exp_convergence.py`, `tune_nli_thresholds.py` |
| 2 | Store holds the question wording; retrieval too easy (−2) | **Done** | `reworded_study.py`, `train_key_projection.py` |
| 3 | Combined P(IK) not integrated into the architecture (−2) | **Done, verified end to end** | `ept_loop.py` (`answer_confidence`), `loop_pik_check.py` |
| 4 | No reliability diagrams, calibration curves or ROC curves (−2) | **Done** | `figures/`, `make_figures.py` |
| 5 | Poisoned store uses artificial trust tiers (−1) | **Addressed** (sources still simulated) | `trust_study.py`, `figures/fig_trust.png` |
| 6 | No code excerpts or architecture diagram (−1) | **Done** | `docs/ARCHITECTURE.md`, `figures/fig_architecture.png` |

## 1. Belief convergence and NLI thresholds

**Convergence (§4.2).** The experiment covers 20 contradicted beliefs, 10
consistent ones and 10 unrelated contexts over 3 turns, with real DeBERTa NLI.
It was then replicated on a fresh fact set written before the first run.

- **Paper as written:** the probe never switches to the correction (0/12 topics; 0/14 on the fresh set).
- **Revised loop:** it switches on 12/12 topics (14/14 fresh), with at most 1 false contest.

Results: `results/exp_convergence.txt` and `results/exp_convergence_fresh.txt`.
Figure: `figures/fig_convergence.png`.

**NLI thresholds.** Both thresholds were tuned on labelled pairs from the
original set and tested on the fresh set. The pairs are 60 contradictions, 70
entailments and 3,510 cross-topic pairs. The selection rule was fixed before
the run.

| Held-out (fresh) set | Contradiction recall | False contradictions (cross-topic) | Entailment recall |
|---|---|---|---|
| Default (0.70 / 0.50) | 0.917 | 118 / 3,510 | 0.571 |
| Tuned (0.93 / 0.56) | 0.850 | 55 / 3,510 | 0.529 |

The tuned contradiction threshold halves false contests. No entailment
threshold improves recall: DeBERTa calls about 43% of true paraphrases NEUTRAL.
That is a limit of the NLI model, not of the thresholds.

Re-running §4.2 with the tuned thresholds keeps every switch rate. On the fresh
set the pre-planned "revised" configuration drops from 6 false contests to 0
and keeps all 4 consistent beliefs (before: 2/4).

Files: `results/nli_thresholds.txt`, `results/exp_convergence*_nlituned.txt`,
`figures/fig_nli.png`.

## 2. Harder retrieval

An instruction-tuned model rewrote every TriviaQA question and restated every
stored fact as a sentence. In the hardest condition (reworded question,
statement belief) on Qwen2.5-3B:

- **Retrieval:** the right belief is still ranked first 95% of the time.
- **Coverage:** the system falls back to the model on 22% of the facts it has stored.
- **Calibration:** ECE is 0.031, still under the 0.05 target.

A small trained projection on the keys then cuts that fallback to 7% and raises
system accuracy by 5 points. Calibration stays intact (ECE 0.029).

Files: `results/reworded_*.txt`, `results/key_projection_*.txt`.

## 3. Combined P(IK) inside EpTLoop

`EpTLoop(pik_model=CombinedPIK...)` records the FOK decision at the last prompt
token. `answer_confidence(p_lm)` then returns the calibrated P(IK) for the
answer.

`loop_pik_check.py` builds the real loop with the 1,390 stored TriviaQA beliefs
and loads the P(IK) map that the study saved. It then runs all 1,390 test
questions through the loop.

| | GPT-2 small | Qwen2.5-3B |
|---|---|---|
| Same path as offline study | 100% | 100% |
| Same answer correctness | 100% | 100% |
| Max P(IK) difference | 4.5e-6 | 5.2e-6 |
| ECE from the loop's own output | 0.011 | 0.019 |

The check is now part of the offline test suite (`test_followups.py`; 91
checks, all passing).

## 4. Visualizations

All figures are made by `python make_figures.py` from saved results:

| Figure | Shows |
|---|---|
| `fig_reliability.png` | Reliability diagrams with per-bin counts: binary, store-only and store+model P(IK), both models |
| `fig_roc.png` | ROC curves of P(IK) (right vs wrong answers) |
| `fig_relevance.png` | Best-match cosine for stored vs unstored questions, with θ_rel |
| `fig_trust.png` | Store-path AUROC vs how informative trust tiers are |
| `fig_nli.png` | Recall and false-verdict rate by NLI threshold |
| `fig_convergence.png` | Weight trajectories of old belief vs correction |
| `fig_architecture.png` | The revised confidence mechanism |

## 5. Realistic trust tiers

The poisoned store is unchanged: 20% of stored beliefs carry a wrong answer.
What changes is how tiers are assigned:

- **Per-source tiers.** Two sources: A is VERIFIED and wrong 5% of the time; B is STATED and wrong 42.5%. The tier describes the source, not the individual fact.
- **Self-check tier.** Computed by the system with no labels: does the LM's own answer agree with the stored one?
- **Reliability sweep.** The oracle tier is flipped at random, to show how informative tiers must be before they help.

Store-path AUROC (does confidence rank a right store answer above a poisoned
one), mean over 5 seeds:

| Tiers | GPT-2 small | Qwen2.5-3B |
|---|---|---|
| None | 0.71 | 0.54 |
| Per-source | 0.86 | 0.78 |
| Self-check | 0.71 | 0.72 |
| Oracle (Report 4) | 0.99 | 1.00 |

Realistic tiers recover part of the oracle's benefit, in proportion to how
informative they are. The self-check needs a model that knows the answer, so it
works for Qwen but not GPT-2. Folding two signals into one weight calibrates
worse than either alone (Qwen ECE 0.049), which argues for giving the P(IK) map
the signals separately.

**Remaining limitation:** the sources are simulated. No real provenance data has
been tested.

## 6. Documentation

`docs/ARCHITECTURE.md` has a flow diagram (Mermaid, plus the PNG for the
report), a table mapping each stage to its file and function, and code
excerpts. The excerpts cover the FOK decision, `CombinedPIK`,
`answer_confidence`, trust-aware ranking and NLI abstention.

## Still open

- The trained key projection is not yet wired into `EpTLoop`. θ_rel would have to be refit in the new key space.
- The model does not yet use the retrieved fact in its written answer (the gates are untrained).
- The paper's §4.1 context poisoning, §4.4 drift test and §4.5 full ablation have not been run.
