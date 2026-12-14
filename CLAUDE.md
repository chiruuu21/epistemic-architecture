# EpstLoop: briefing for Claude

Chirag Dhungana's senior-seminar research project (advisor Dr. Ning Zhang). It
implements and tests the "Epistemic Transformer" (EpT) proposal: a belief store
attached to a frozen language model, with trust tiers, decay, NLI-driven
reconsolidation (correcting beliefs from evidence), RIF, and a calibrated P(IK).
Repo: github.com/chiruuu21/epistemic-architecture. The final report was
submitted; work continues until about **18 April 2027**.

## How to work with Chirag (follow strictly)
- **Answers as short as possible, in plain language.** No unrequested
  background or option surveys. Go into detail only when he asks.
- **After any development, report two short parts:** *Results*, and *Code
  changes* (file → what it does → how it works). Use light terminology but
  complete mechanics.
- **Explain a step briefly and get a yes before starting it.** He decides
  scope.
- **Keep him on track with [docs/ROADMAP.md](docs/ROADMAP.md):** at the start of
  each session, compare today's date with the plan, say whether he is on track,
  tick boxes only when a "Done when" passes, add a line to the Progress log,
  and flag work that drifts off the plan.
- **Commit and push only when he asks.** Work lives on branch `richer-keys`;
  he has had finished work fast-forwarded to `main`, because Colab pulls
  `main`. Never commit `paper/` (his draft), the stray file `-`, `*.docx`, or
  `data/`.
- **Research hygiene, which the project depends on:** fix pass criteria
  *before* the first run and say so; fit thresholds only on separate
  calibration data, never on test sets; report failures plainly.

## Machines
- **Laptop:** M1 with 8 GB, `.venv/bin/python`. It runs GPT-2 small (live) and
  all analysis.
- **GPU:** Colab T4 via [EpstLoop_colab.ipynb](EpstLoop_colab.ipynb). The
  notebook clones or pulls `main`, so code must be pushed first. Give Chirag
  the step-by-step cells to run. Use `HF_HOME=/content/hf_local` (the Drive HF
  cache corrupted downloads before). Large outputs go to Drive, and he
  downloads them into `data/` or `results/`.
- **Datasets:** `data/` (git-ignored). CounterFact:
  `mkdir -p data/counterfact && curl -sSL -o data/counterfact/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json`.
  The Qwen vectors are in `data/key_parts_qwen2.5-3b.npz`, made by
  `collect_key_parts.py` on Colab.
- **Tests:** `python run_all_tests.py` runs 99 offline checks and must stay
  green.

## State as of 13 Dec 2026
Done (details in README.md and results/):
1. **Trained keys in the loop** (`--keys projected`). Probe reach on the
   hand-written convergence sets went from 12 to 20 of 20 (original set) and
   from 14 to 19 of 20 (fresh set).
2. **Scale-up on CounterFact,** 200 and 500 topics
   (`convergence_data_counterfact.py`).
   - *Failure:* sentence-average keys cause false contests on 33–35% of
     contexts, because they encode the sentence pattern rather than the
     subject.
   - *Fix:* mean + subject-token keys (`key_parts.py`), with projections
     trained on hard pairs (`key_variants.py`), plus optional rule C
     (same-subject filter; `BeliefStore` `allow`, `EpTLoop.observe_key`).
   - *Result:* all 4 pre-fixed criteria pass at 200 and 500 topics, on both
     GPT-2 and Qwen2.5-3B. The paper's unrevised loop still does not converge.
3. **Paste-in baseline,** GPT-2 only (`paste_baseline.py`,
   results/paste_gpt2.txt).
   - *TriviaQA:* model alone 5.3%, the store returning its answer 46.1%,
     paste-in 20.3%.
   - *CounterFact probes:* the pasted correction raises true answers from 24%
     to 73%; a pasted wrong belief gets copied 58% of the time.

## Open items, in order
1. **Everything up to the paste-in baseline is committed** (13 Dec 2026).
2. **Qwen paste-in run:** push, then Chirag runs notebook §10. Then
   `python paste_baseline.py analyze --tag qwen2.5-3b` with
   `results/paste_qwen2.5-3b.jsonl` downloaded from Drive.
3. **Gate design** ([docs/GATE_DESIGN.md](docs/GATE_DESIGN.md)): **approved by
   Chirag on 13 Dec 2026; engineering in progress.** In short: inject the
   belief's saved attention keys and values (Memory³-style) and add a trained
   bias `b = g(sim, log weff)` to attention on memory positions; the model
   stays frozen. The key competitor is paste-in with the trust level written
   into the text.
   - Chirag found the paste-in idea hard to picture. Explain it with the real
     prompt and outputs (the Joost Swarte example: no fact → "French";
     correction pasted → "Dutch"; wrong belief pasted → "French").
4. **Then, per the roadmap:** context poisoning (§4.1), 100-turn drift (§4.4),
   and the full ablation. Checkpoints: 17 Jan, 14 Feb, 14 Mar (experiments
   freeze), then the write-up in `paper/ept_v2_draft.md`.

## Map of the code
- `belief_store.py`, `belief_gate.py`, `ept_loop.py`, `reconsolidation.py`,
  `nli_backend.py`, `fok_gate.py`: the system.
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has a diagram and excerpts.
- `exp_convergence.py`: §4.2. Options: `--data original|fresh|cf200|cf500`,
  `--keys raw|projected|hard`, `--rule-c`, `--model gpt2|<saved tag>`,
  `--nli tuned`.
- `calibration_study.py`, `reworded_study.py`, `train_key_projection.py`:
  TriviaQA calibration and trained keys.
- `collect_triviaqa.py`, `collect_key_parts.py`, `paste_baseline.py collect`:
  the GPU steps (Colab).
