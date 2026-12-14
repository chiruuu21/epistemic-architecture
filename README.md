# EpstLoop

An implementation and test of the **EpistemicTransformer (EpT)** proposal
("Closing the Epistemic Loop"). EpT adds three mechanisms to a language
model:

1. a **Belief Store**: facts with trust tiers, decay and state, gated into the model's activations;
2. a **Feeling-of-Knowing (FOK) gate**: confidence decides whether the model answers from the store or falls back;
3. **selective reconsolidation**: a retrieved belief is checked against new evidence and strengthened, contested or replaced, while competing beliefs are suppressed (RIF).

The models stay frozen. The loop reads (and can optionally write) the
residual stream of GPT-2 small (layer 8) or Qwen2.5-3B (layer 24).

## Status against the paper

| Paper | Status |
|---|---|
| §3.1 Belief Store | Built. Paper fixes: CONTESTED is penalised instead of zeroed, RIF has a floor, decay units are days |
| §3.3 Belief Gate | Retrieval works with residual keys (SAE keys are worse, see Results). Gates are untrained |
| §3.4 FOK gate | Trigger built. Confidence revised to **store + model** (`calibration.CombinedPIK`, in the loop as `EpTLoop.answer_confidence`, verified end to end by [`loop_pik_check.py`](loop_pik_check.py)). The Quiet-STaR thought step is a placeholder |
| §3.5 Reconsolidation + RIF | Built with real DeBERTa-v3 NLI, plus revisions (below). NLI thresholds tuned: [`tune_nli_thresholds.py`](tune_nli_thresholds.py) |
| §4.2 Belief convergence | **Done**: [`exp_convergence.py`](exp_convergence.py) |
| §4.3 FOK calibration | **Done** on TriviaQA: [`calibration_study.py`](calibration_study.py) |
| §4.1 Context poisoning, §4.4 Drift, §4.5 full ablation | Not started. §4.1 needs trained gates |

Architecture, with a diagram and code excerpts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Figures (reliability diagrams, ROC curves, trust, NLI, convergence): [figures/](figures/), made by [`make_figures.py`](make_figures.py).

## Results

**§4.3 Calibration** (TriviaQA, 1,390 held-out questions per model;
[results/calibration_*.txt](results/))

| Confidence | GPT-2 small ECE (AUROC) | Qwen2.5-3B ECE (AUROC) |
|---|---|---|
| Paper's binary P(IK) | 0.024 (0.88) | 0.335 (0.81) |
| Store-only, graded | 0.027 (0.98) | 0.082 (0.83) |
| **Store + model, per path** | **0.011 (0.98)** | **0.019 (0.95)** |

The target was ECE < 0.05. It is only met once P(IK) also takes the
model's own answer probability, because the store cannot see what the
model already knows from its weights.

*Correction (Nov 21):* the 3,000-question sample contained 220 questions
twice, because TriviaQA's `rc.nocontext` validation split lists them twice.
A duplicate could be stored while its twin counted as "not stored", and
could sit in both the calibration and test halves. The analysis now keeps
one copy of each (2,780 questions). The table above is the corrected one;
before the fix the last row read 0.021 / 0.012. No conclusion changes.

**§4.3 under hard retrieval** (reworded TriviaQA, 2,597 questions, 1,299 held out;
[results/reworded_*.txt](results/))

In the table above each belief is stored as "question + answer" and looked
up with the same question. Here an instruction-tuned model
(Qwen2.5-3B-Instruct, [`reword_triviaqa.py`](reword_triviaqa.py))
paraphrases every question and restates every fact as a sentence; 93% pass
the automatic checks. [`reworded_study.py`](reworded_study.py) then crosses
the two query wordings with the two belief wordings.

| Qwen2.5-3B | Top-1 retrieval | Falls back on a stored fact | System accuracy (LM alone) | Per-path ECE (AUROC) |
|---|---|---|---|---|
| Same question → question + answer belief | 0.998 | 2% | 0.746 (0.526) | 0.020 (0.95) |
| Reworded question → question + answer belief | 0.955 | 17% | 0.646 (0.473) | 0.033 (0.91) |
| Same question → statement belief | 0.977 | 15% | 0.704 (0.526) | 0.031 (0.92) |
| **Reworded question → statement belief** | **0.949** | **22%** | **0.642 (0.473)** | **0.031 (0.90)** |

- **Calibration holds.** In the hardest condition per-path P(IK) stays under the 0.05 target for both models (GPT-2 small: 0.027, AUROC 0.89; five-split means 0.026 and 0.023). The paper's binary P(IK) (0.284) and store-only P(IK) (0.080) still miss it on Qwen.
- **Retrieval degrades, and the cost is coverage.** The right belief is still ranked first 95% of the time, but its match is weaker (mean cosine 0.91 → 0.68), so the system falls back to the model on 22% of the facts it has stored. The store's accuracy gain over the model alone shrinks from 22 to 17 points.
- **Transfer depends on the model.** With the threshold and P(IK) map fit on the easy wording and used unchanged on the hardest, Qwen stays calibrated (ECE 0.030) but uses the store for only 42% of stored facts. GPT-2 small does not transfer (ECE 0.166): it needs calibration data in the wording it will see.
- Caveats: the paraphrases are moderate rewordings (mean content-word overlap 0.57; 6% are near-identical), written by a sibling of the model under test. Qwen's own accuracy drops from 0.529 to 0.483 on them, so some changed the question's meaning or difficulty.

**Trained addresses** (the first trained component;
[`train_key_projection.py`](train_key_projection.py), [results/key_projection_*.txt](results/))

The keys were raw mean hidden states, never trained to put a question near
its answer. A small linear map on the keys (the models stay frozen) is
trained with a contrastive loss on a third of the reworded questions and
tested on the rest, through the unchanged calibration study. Criteria were
fixed before the first run. Hardest condition, mean over three train/test
splits:

| Reworded question → statement belief | Top-1 | Falls back on a stored fact | Falls back when nothing is stored | System accuracy | Per-path ECE |
|---|---|---|---|---|---|
| Qwen2.5-3B, raw keys | 0.965 | 21% | 91% | 0.652 | 0.038 |
| Qwen2.5-3B, **trained keys** | **0.989** | **7%** | 94% | **0.706** | 0.029 |
| GPT-2 small, raw keys | 0.930 | 1% | 15% | 0.490 | 0.031 |
| GPT-2 small, **trained keys** | **0.977** | 2% | **54%** | **0.520** | 0.022 |

- Qwen passes all four criteria: the coverage loss from rewording is cut by two thirds and system accuracy rises 5 points, with calibration intact and no harm to the easy condition.
- GPT-2 fails the coverage criterion as written, because its baseline already almost never fell back on stored facts. Its error was the opposite one (answering from the store when nothing relevant was stored), and that improves from 15% to 54% correct rejections.
- **Out of domain** (GPT-2): on the 60 hand-written convergence topics, which share nothing with TriviaQA, the same map raises a probe question's match to its belief from cosine 0.44 to 0.58 and related-vs-unrelated AUROC from 0.968 to 0.998.
- Caveats: test questions were reworded by the same model as the training ones; the out-of-domain check has not been run for Qwen (needs a GPU). The GPT-2 map is now used inside `EpTLoop` for §4.2 (below).

**§4.2 Convergence** (20 contradicted beliefs, 10 consistent beliefs, 10
unrelated contexts, 3 turns; [results/exp_convergence.txt](results/exp_convergence.txt))

| Config | Switch to correction (t3)\* | Successors per belief | False contests |
|---|---|---|---|
| Paper as written | **0 / 12** | 3.0 (duplicates) | 3 |
| + trust-aware retrieval | 11 / 12 | 1.0 | 8 |
| Revised (pre-planned) | 11 / 12 | 1.0 | 8 |
| Revised + lineage ranking + RIF floor + contest gate *(post hoc)* | **12 / 12** | 1.0 | **1** |

\* Of the 12 topics whose probe question reaches the belief at all.

- **As written, the paper's loop never converges.** A correction is stored at the same concept address as the belief it contests. Cosine retrieval then ties, and the old belief keeps winning. Trust-aware retrieval is the fix that matters most.
- **NLI cannot judge whether two sentences are on the same topic.** DeBERTa-v3-base labels about 4% of completely unrelated pairs CONTRADICTION. Key cosine separates same-topic from cross-topic evidence at AUROC 0.99, so retrieval has to vouch for the topic before NLI may contest anything (`contest_min_sim`).
- **RIF taxes bystanders.** In this key space every belief's 5 nearest neighbours sit near cosine 0.6, so the paper's RIF lowers unrelated beliefs on every retrieval. A competitor floor (`rif_min_sim`) limits it to real competitors.
- The post-hoc settings were chosen on this fact set, so they were re-tested on a **fresh set** ([`convergence_data_fresh.py`](convergence_data_fresh.py): 20 + 10 + 10 new facts, written with pass criteria before the first run, settings unchanged; `python exp_convergence.py --data fresh`, [results](results/exp_convergence_fresh.txt)). All criteria pass. Paper as written: 0/14. Revised + lineage + RIF floor + gate: 14/14 switched, 0 false contests, 4/4 consistent beliefs kept. The pre-planned "revised" config again crossed topics (6 false contests, 2 of 4 consistent beliefs lost), confirming lineage ranking is needed. The contest gate never fired on this set, so lineage ranking alone was enough here and the gate is not yet shown to help beyond the original set.

**Trained keys inside the loop** (`--keys projected`; [results](results/exp_convergence_projkeys.txt), [fresh](results/exp_convergence_fresh_projkeys.txt)).
The GPT-2 key projection, trained on TriviaQA only, is applied inside `EpTLoop` (`ResidualKeyEncoder(projection=...)`). Thresholds were re-fit with the rules already used for raw keys, on the separate 50+50 prompt set ([`analysis_heldout.py --keys projected`](results/analysis_heldout_projected.txt)): θ_rel = 75th percentile of unrelated prompts' best match (0.608 → 0.523); contest gate = the highest unrelated match (this rule gives 0.697 for raw keys, the 0.70 used above; 0.635 for projected). The rule was fixed before the convergence runs. On that set, related-vs-unrelated AUROC rises from 0.843 to 0.887. Config "revised + lineage + RIF floor + gate":

| | Original set, raw → trained keys | Fresh set, raw → trained keys |
|---|---|---|
| Topics the probe reaches | 12 → **20** / 20 | 14 → **19** / 20 |
| Probe answers with the correction (t3) | 12 → **20** | 14 → **19** |
| Retrievals triggered by the 30 unrelated contexts | 11 → **3** | 12 → 9 |
| Consistent beliefs kept | 3/4 → **9/9** reached | 4/4 → **9/9** reached |
| False contests | 1 → **0** | 0 → 0 |

On the fresh set one probe question retrieves another topic's belief. The paper's unrevised loop still does not converge with trained keys (1/20 and 2/19 switched), so the retrieval revisions remain necessary. The tuned NLI thresholds give the same picture (`--keys projected --nli tuned`).

**Scale-up: CounterFact, 200 and 500 topics** ([`convergence_data_counterfact.py`](convergence_data_counterfact.py), [`key_variants.py`](key_variants.py), [bench](results/key_variants_gpt2.txt)).
The same experiment, built from CounterFact (Meng et al., 2022): half the topics hold a wrong belief, a quarter hold a correct one, and a quarter are unrelated sentences in the same patterns. Pass criteria were fixed before the first run. With sentence-average keys the loop still corrects every topic it reaches, but **33–35% of contexts cause false contests**. The keys capture the sentence pattern ("The headquarters of … is in …"), not the subject. The new key adds the vector at the subject's last token (found automatically, [`key_parts.py`](key_parts.py)) to the sentence average, and trains a projection on hard pairs (same pattern, different subject; 3,000 CounterFact subjects not used for testing). Thresholds are fit on a separate 200-topic set. "Rule C" optionally retrieves only beliefs that name the context's subject. Config "revised + lineage + RIF floor + gate":

| Keys | Topics | Reached | Switched (t3) | False contests | Correct beliefs kept | Criteria |
|---|---|---|---|---|---|---|
| sentence average | 200 | 89/100 | 1.00 | 207 / 600 | 29/44 | 2 of 4 |
| TriviaQA projection | 200 | 100/100 | 1.00 | 200 / 600 | 29/49 | 2 of 4 |
| **mean + subject, hard-trained** | 200 | 99/100 | 1.00 | **2** / 600 | 48/49 | **4 of 4** |
| **mean + subject, hard-trained** | 500 | 244/250 | 0.99 | **13** / 1,500 | 118/122 | **4 of 4** |
| same + rule C | 500 | 242/250 | 0.99 | **3** / 1,500 | 121/123 | **4 of 4** |
| Qwen2.5-3B, mean + subject, hard-trained | 200 | 92/100 | 1.00 | **0** / 600 | 49/49 | **4 of 4** |
| Qwen2.5-3B, same | 500 | 233/250 | 0.99 | **13** / 1,500 | 118/123 | **4 of 4** |
| Qwen2.5-3B, same + rule C | 500 | 233/250 | 0.99 | **5** / 1,500 | 121/124 | **4 of 4** |

The first rows are GPT-2 small. Qwen2.5-3B (layer 24) uses vectors saved by `collect_key_parts.py` on Colab (notebook §9), centred on the training sentences' average because it has no `b_dec`; then `key_variants.py --tag qwen2.5-3b` and `exp_convergence.py --model qwen2.5-3b`. The same key wins the retrieval bench on both models ([Qwen bench](results/key_variants_qwen2.5-3b.txt)). Qwen reaches slightly fewer topics (233 vs 244 of 250), so the larger model does not give better keys here. The paper's unrevised loop still does not converge with the new keys (switch 0.04–0.10 on both models).

**Combined P(IK) inside the loop** ([`loop_pik_check.py`](loop_pik_check.py), [results](results/loop_pik_check.txt)).
The real `EpTLoop` holds the 1,390 stored TriviaQA beliefs and loads the P(IK) map and θ_rel saved by the study. It then answers the 1,390 test questions. Its decisions and answers match the offline study on every question, and its P(IK) is within 5e-6. ECE from the loop's own output: 0.011 (GPT-2 small), 0.019 (Qwen2.5-3B).

**Trust tiers under realistic provenance** ([`trust_study.py`](trust_study.py), [results](results/trust_study.txt), [figure](figures/fig_trust.png)).
Report 4's poisoned-store test marked each poisoned belief by hand. Here the tier comes from the *source* instead. Source A is VERIFIED and wrong 5% of the time; source B is STATED and wrong 42.5%; overall 20% of beliefs are poisoned, as before. A second tier is computed by the system itself: does the LM's own answer agree with the stored one? The table gives store-path AUROC (does P(IK) rank a right store answer above a poisoned one?), as the mean over 5 seeds:

| Tiers | GPT-2 small | Qwen2.5-3B |
|---|---|---|
| none | 0.71 | 0.54 |
| per-source | 0.86 | 0.78 |
| self-check (LM agreement) | 0.71 | 0.72 |
| oracle (Report 4) | 0.99 | 1.00 |

Realistic tiers recover part of the oracle's benefit, in proportion to how informative they are (the sweep in the figure). The self-check works only when the LM knows the answer (Qwen, not GPT-2). Folding both signals into one weff calibrates worse (Qwen ECE 0.049) than either alone, because the store map is linear in log weff.

**NLI threshold tuning** ([`tune_nli_thresholds.py`](tune_nli_thresholds.py), [results](results/nli_thresholds.txt), [figure](figures/fig_nli.png)).
Thresholds were tuned on the original §4.2 pairs and tested on the fresh set, with the rule fixed before the run. Contradiction goes from 0.70 to 0.93: false contradictions on cross-topic pairs fall from 118 to 55 of 3,510 (held out), and recall from 0.92 to 0.85. No entailment threshold helps: about 43% of true paraphrases stay NEUTRAL. Re-running §4.2 with the tuned thresholds (`--nli tuned`) keeps every switch rate. On the fresh set it cuts the "revised" config's false contests from 6 to 0 and keeps 4/4 consistent beliefs (was 2/4). The tuned thresholds are opt-in.

**Retrieval** (GPT-2 layer 8, 50 paraphrase queries): residual−b_dec keys
get 0.78 top-1, versus 0.50 for pretrained SAE codes.

## Revisions to the paper

All of them are options. The defaults reproduce the paper, so every
revision can be ablated.

| Option | Where | What it changes |
|---|---|---|
| `rank="trust"` / `"lineage"` | `BeliefStore`, `BeliefGate`, `EpTLoop` | Retrieval prefers the higher-weff version of a belief; `lineage` never crosses topics |
| `claim_tier` | `finish_generation` | A correction inherits the evidence's tier (the paper always uses INFERRED) |
| `eta_contest` | `EpTLoop` | Contradiction also weakens the contested belief |
| `dedup_successors` | `EpTLoop` | Repeated contradiction reinforces the existing correction instead of duplicating it |
| `supersede` | `EpTLoop` | CONTESTED → SUPERSEDED once the correction is confirmed and outweighs it (the paper never enters this state) |
| `rif_min_sim` | `EpTLoop` | RIF only inhibits neighbours above this similarity |
| `contest_min_sim` | `EpTLoop` | A contradiction only contests when the retrieval match is this strong |
| `pik_model` + `answer_confidence()` | `EpTLoop` | Calibrated store + model P(IK) |
| `confidence="graded"` | `BeliefGate` | P(IK) rises smoothly with match quality |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_all_tests.py            # 99 offline checks, ~14 s, no downloads
python exp_convergence.py          # §4.2, ~30 s on a laptop CPU (GPT-2 + DeBERTa)
python calibration_study.py --tag qwen2.5-3b   # §4.3, CPU, from saved keys
python smoke_test_lm_loop.py       # full loop on real GPT-2 hidden states
python loop_pik_check.py           # combined P(IK) through EpTLoop, both models
python trust_study.py              # realistic trust tiers, from saved keys
python tune_nli_thresholds.py      # NLI thresholds (DeBERTa, CPU, ~1.5 min)
python exp_convergence.py --nli tuned [--data fresh]
python analysis_heldout.py --keys projected   # θ_rel and contest gate for trained keys
python exp_convergence.py --keys projected [--data fresh] [--nli tuned]
mkdir -p data/counterfact && curl -sSL -o data/counterfact/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json
python key_variants.py             # key bench on CounterFact, ~4 min
python exp_convergence.py --data cf500 --keys hard [--rule-c]
python make_figures.py             # figures/*.png (needs matplotlib)
```

`collect_triviaqa.py` and `reword_triviaqa.py` are the only GPU steps. They run on a Colab T4 through
[`EpstLoop_colab.ipynb`](EpstLoop_colab.ipynb) and save per-question
records and hidden-state keys to `results/`. Everything else runs on a
laptop CPU.

## Layout

| File | Role |
|---|---|
| `belief_store.py` | Entries, trust, decay, states, retrieval ranking, RIF |
| `belief_gate.py` | Concept keys (SAE or residual), token/context retrieval, gating |
| `fok_gate.py` | FOK trigger and placeholder thought step |
| `reconsolidation.py` | NLI-driven update, revisions, RIF call |
| `ept_loop.py` | Driver: per-pass gating, post-generation reconsolidation, P(IK) |
| `nli_backend.py` | DeBERTa NLI with label-map checks and asymmetric abstention |
| `claim_extraction.py` | Heuristic generation → per-belief claims |
| `lm_hook.py`, `sae_loader.py` | GPT-2 residual hooks; pretrained SAE / b_dec centre |
| `calibration.py`, `calibration_study.py` | ECE/AUROC/Platt, `CombinedPIK`, §4.3 |
| `reword_triviaqa.py`, `reworded_study.py` | Reworded questions and statement beliefs; §4.3 under hard retrieval |
| `train_key_projection.py` | Trained linear map on the keys (contrastive), with held-out and out-of-domain checks |
| `convergence_data.py`, `exp_convergence.py` | §4.2 fact set and experiment |
| `convergence_data_fresh.py` | §4.2 held-out replication set (`--data fresh`) |
| `analysis_*.py` | Retrieval and FOK analyses from Reports 3–4 |
| `loop_pik_check.py` | Combined P(IK) produced by `EpTLoop` on real TriviaQA keys vs the offline study |
| `trust_study.py` | Poisoned store with per-source and self-computed trust tiers |
| `tune_nli_thresholds.py` | NLI threshold selection (tune on original §4.2 pairs, test on fresh) |
| `make_figures.py` | All report figures, from saved results |
| `docs/ARCHITECTURE.md` | Architecture diagram and code excerpts |

## Known limitations

- Gates are untrained. Gate mode changes the model's output, but not usefully yet.
- The thought step is an MLP placeholder, not Quiet-STaR.
- On TriviaQA each stored belief contains its question's wording, so retrieval is easy (top-1 ≈ 1.00). The reworded study measures the harder case.
- In §4.2 with raw keys, probe questions reach only 12 of the 20 topics at θ_rel 0.608 (20/20 with trained keys, 19/20 on the fresh set). Paraphrased evidence is often judged NEUTRAL by NLI (entailment recall 0.57 at any threshold), so corrections are reinforced about half the time.
- The trust study's sources are simulated (two sources with chosen error rates); no real provenance data has been tested.
