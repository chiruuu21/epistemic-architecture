# EpstLoop Roadmap (December 2026 to April 2027)

The project has about four months left: **14 December 2026 to about 18 April 2027**.
The aim is to answer the question the final report left open, which is whether the
loop makes the model *generate* better answers. The final weeks go to turning the
results into a finished paper.

How to use this file:
- Tick a box when its "Done when" test passes, not when the code is written.
- Add one line to the Progress log at the end of each work session.
- If a week slips, move the dates in the plan. Do not drop the checkpoints.

Where steps run: **Laptop** means the M1, using GPT-2 small. **Colab** means a T4 with
15 GB, using Qwen2.5-3B. See the resource notes at the end of this file.

---

## Month 1: make the model use stored facts (14 Dec to 17 Jan)

### Week 1 (14 to 20 Dec): trained keys in the loop. Laptop.
- [x] Load the trained key projection (`results/key_projection_*.npz`) into `EpTLoop`
      as an option of the key encoder.
- [x] Refit θ_rel in the new key space. The current 0.608 is for raw keys.
- [x] Rerun `exp_convergence.py` on the original and fresh fact sets with projected keys.
- [x] Add a test for the projected-key path to `run_all_tests.py`.
- **Done when:** results files show how many of the 20 topics the probe questions
  reach (it is 12 to 14 with raw keys), and every test passes.

### Week 2 (21 to 27 Dec): paste-in baseline and gate design. Colab and laptop.
- [ ] Write the baseline script. It retrieves the top belief, puts its text in the
      prompt, and has Qwen answer.
- [ ] Run it on the 1,390 TriviaQA test questions on Colab, for GPT-2 and for Qwen. *(GPT-2 done on the laptop; Qwen: notebook §10)*
- [x] Write `docs/GATE_DESIGN.md`, one page covering: how belief content enters the
      model (for example injected key-value tensors), what is trained, the loss, the
      data split, and the success criteria, all fixed before the first run.
- **Done when:** the baseline's accuracy is recorded in `results/`, and Chirag has
  approved the gate design.

### Week 3 (28 Dec to 3 Jan): holiday buffer
- [ ] Catch up on anything left over from weeks 1 and 2.

### Week 4 (4 to 10 Jan): build the gate on GPT-2. Laptop.
- [ ] Implement the content-carrying gate, with the language model frozen.
- [ ] Train it on GPT-2 small on the laptop.
- [ ] Add tests: the gate turned off must give the same output as the plain model.
- **Done when:** GPT-2 with the gate answers stored facts more often than GPT-2 alone.

### Week 5 (11 to 17 Jan): first Qwen run. Colab.
- [ ] Do a 10-minute speed and memory test on the T4 and record the real numbers.
- [ ] Run the first full training of the gate on Qwen.

### ✅ Checkpoint 1 (17 Jan)
- Is the gate better than the paste-in baseline, equal to it, or worse?
- If it is worse, decide whether to change the design or to report the negative
  result and move on. Do not spend more than one extra week on this.

---

## Month 2: train the gate and run the missing experiments (18 Jan to 14 Feb)

### Week 6 (18 to 24 Jan): finish gate training. Colab.
- [ ] Train with 3 seeds and save checkpoints to Drive.
- **Done when:** the gate's accuracy and calibration have mean and range over the 3 seeds.

### Week 7 (25 to 31 Jan): context poisoning (§4.1). Colab.
- [ ] Build the set: a wrong document early in the context, the correct one late.
- [ ] Run 4 setups (model alone, paste-in, gate, gate plus trust tiers), each with
      and without the wrong document.
- **Done when:** a results table and a figure exist.

### Week 8 (1 to 7 Feb): drift over 100 turns (§4.4). Laptop, then Colab.
- [ ] 20 topics over 100 turns, with all 20 topics batched at each turn.
- [ ] Compare the paper's rules with our fixes, 3 seeds each.
- **Done when:** a plot shows each topic's belief accuracy over the turns.

### Week 9 (8 to 14 Feb): full ablation. Colab.
- [ ] Run one table that compares the model alone, plain retrieval (paste-in), and
      the full system with each part removed in turn: no trust tiers, no RIF, no
      reconsolidation, no gate.
- **Done when:** the table is in `results/` and summarised in the README.

### ✅ Checkpoint 2 (14 Feb)
- Every experiment the proposal promised has a result.
- Choose 2 or 3 extensions for month 3 from the list below.

---

## Month 3: extensions, pick 2 or 3 (15 Feb to 14 Mar)

- [ ] **A bigger model:** repeat the main results on an 8B model, such as
      Llama-3-8B, which the proposal named. This needs an L4 or A100, so get
      Colab Pro for that month.
- [ ] **A second dataset:** run the calibration study on HotpotQA.
- [ ] **A real thought step:** replace the placeholder reasoning module and test
      whether "think more when unsure" helps.
- [ ] **Real trust sources:** test trust tiers with real source data instead of
      simulated sources.
- [ ] **A stronger NLI model:** catch more paraphrases, which raises entailment recall.
- [ ] Small item: check how well Qwen's trained key projection works on facts outside
      TriviaQA, which needs a few minutes on the GPU.

### ✅ Checkpoint 3 (14 Mar)
- All experiments are frozen. No new experiments after this date, only reruns.

---

## Month 4: write it up (15 Mar to 18 Apr)

- [ ] Weeks 14 and 15: update `paper/ept_v2_draft.md` with every new result and figure.
- [ ] Week 16: clean up the repo so that one command reproduces each result, and
      update the README and `docs/ARCHITECTURE.md`.
- [ ] Weeks 17 and 18: buffer for reruns, feedback and final edits.

---

## Resource notes

The following are estimates from model sizes and earlier T4 run times, not
measurements.

| Item | GPU memory | Time on a T4 (Qwen2.5-3B) |
|---|---|---|
| Paste-in baseline | about 7 GB | about 20 min |
| Gate training | about 8 to 10 GB | about 1 h per run, about 3 h for 3 seeds |
| Context poisoning | about 7.5 GB | about 1.5 to 2 h |
| Drift, batched | about 7 GB | about 2 h |
| Ablation | about 7 GB | about 1 to 1.5 h |

- Gate training only fits on the T4 with these settings: fp16 for the model, fp32
  for the gate with a gradient scaler, gradient checkpointing, and the loss
  computed on answer tokens only.
- Free Colab can disconnect, so save results and checkpoints to Drive every few minutes.
- An 8B model needs about 16 GB just for its weights, so it needs an L4 or A100.

---

## Progress log

| Date | What was done | Next |
|---|---|---|
| 13 Dec 2026 | Report 4 feedback merged to `main`. Final report written. Roadmap created. | Week 1: trained keys in the loop |
| 13 Dec 2026 | Week 1 done early. Trained keys in the loop: θ_rel 0.608 → 0.523 and contest gate 0.70 → 0.635, both re-fit on the 50+50 set. Probe reach went from 12 to 20 of 20 topics (original set) and from 14 to 19 of 20 (fresh set); all 95 tests pass. | Week 2: paste-in baseline and gate design |
| 13 Dec 2026 | **Detour (agreed, capped at 2 weeks): scale-up before the baseline.** CounterFact sets with 200 and 500 topics. With sentence-average keys, the 200-topic run fails the side-effect criteria: 33–35% of contexts trigger false contests, because keys capture the sentence pattern rather than the subject. Fixes built: a subject part for keys, a projection trained on hard pairs, rule C, and saved-vector support for Qwen. Retrieval bench (500 topics): own topic found 99.7%, wrong topic 3.9%, and 0.3% with rule C. | Full-loop runs with the new keys; Qwen vectors on Colab (notebook §9) |
| 13 Dec 2026 | Full loop with the new keys passes all 4 criteria at 200 topics (2 false contests out of 600 contexts) and at 500 topics (13 out of 1,500, or 3 with rule C). The paper's unrevised loop still does not converge. | Qwen vectors (Colab §9), then the same runs on Qwen |
| 13 Dec 2026 | Qwen2.5-3B: the same keys pass all 4 criteria at 200 topics (0 false contests) and at 500 topics (13 false contests, or 5 with rule C). Scale-up detour finished, inside its 2-week cap. | Week 2: paste-in baseline and gate design |
| 13 Dec 2026 | Paste-in baseline on GPT-2: TriviaQA 20.3% (the store returning its answer: 46.1%; model alone: 5.3%). CounterFact: the pasted correction gives 73% true answers (24% with no fact); a pasted wrong belief is copied 58% of the time. Gate design written and waiting for Chirag's review. CLAUDE.md handoff added. | Qwen paste-in (§10); gate design review |
