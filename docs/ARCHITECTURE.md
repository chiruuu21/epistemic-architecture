# EpstLoop architecture

This document describes how the implemented system works and where it departs
from the EpT proposal. Every excerpt is copied from the repository; the file
and function are named above each one.

![Revised confidence mechanism](../figures/fig_architecture.png)

## 1. One question, end to end

```mermaid
flowchart LR
    P[Prompt] --> LM[Frozen LM<br/>residual stream<br/>GPT-2 L8 / Qwen L24]
    LM --> K[Concept key<br/>running mean of states − centre]
    K --> S[(Belief Store<br/>cosine top-1<br/>rank: cosine / trust / lineage)]
    S -->|best cos, weff| F{FOK trigger<br/>cos ≥ θ_rel?}
    F -->|yes| SP[Store path:<br/>answer = retrieved belief]
    F -->|no| LP[FOK path:<br/>LM answers alone, p_lm]
    SP -->|cos, weff| PIK[Combined P(IK)<br/>CombinedPIK]
    LP -->|p_lm| PIK
    SP --> G[Generated text]
    LP --> G
    G --> N[NLI DeBERTa<br/>belief vs claim]
    N -->|ENTAILMENT| R[reinforce]
    N -->|CONTRADICTION, topic vouched| C[contest + successor<br/>→ supersede]
    C --> RIF[RIF on close competitors]
```

| Stage | File | Key entry point |
|---|---|---|
| Residual hook | `lm_hook.py`, `collect_triviaqa.py` | `GPT2Activations.resid`, `LM.token_states` |
| Concept key | `belief_gate.py` | `ResidualKeyEncoder`, `BeliefGate._forward_context` |
| Store, ranking, decay, RIF | `belief_store.py` | `BeliefStore.query_batch`, `_select` |
| FOK trigger | `ept_loop.py` | `EpTLoop.step` (records `self.decision`) |
| Combined P(IK) | `calibration.py`, `ept_loop.py` | `CombinedPIK`, `EpTLoop.answer_confidence` |
| NLI verdicts | `nli_backend.py` | `HFNLIBackend.classify_batch`, `make_verdict` |
| Reconsolidation | `reconsolidation.py` | `run_reconsolidation_pass` |

## 2. The revised confidence mechanism (paper §3.4)

**The paper:** P(IK) = weff of the retrieved belief, or 0 when FOK fires. That
has two values, so it cannot be calibrated. It also sees only the store, so it
misses everything the LM already knows from its weights. On Qwen2.5-3B it
gives ECE 0.335.

**The revision:** the trigger stays store-based, because it fires mid-network
before any answer exists. The confidence is computed after the answer, from the
path that produced it.

### 2.1 Recording the decision at the last prompt token

`ept_loop.py`, `EpTLoop.step`:

```python
prefill = self.belief_gate._ctx_n == 0
z_gated, weff, flagged = self.belief_gate(z_attn, t_now=t_now)
if prefill and self.belief_gate.retrieval == "context":
    # the FOK decision point: last prompt token, before any
    # generated token enters the running mean.
    g = self.belief_gate
    self.decision = {
        "sim": g.last_sim[:, -1].copy(),
        "weff": g.last_nearest_weff[:, -1].copy(),
        "use_store": g.last_relevant[:, -1].copy(),
    }
```

### 2.2 The per-path map

`calibration.py`, `CombinedPIK`. The store path uses
`sigmoid(a·cos + b·log weff + c)`; the FOK path uses Platt scaling on the LM's
own answer probability:

```python
def fit(self, sim, weff, use_store, store_ok, lm_prob, lm_ok):
    use_store = np.asarray(use_store, dtype=bool).ravel()
    feats = self._store_feats(sim, weff)
    self.store_map = PlattScaler(l2=self.l2).fit(
        feats[use_store], np.asarray(store_ok, dtype=np.float64).ravel()[use_store])
    self.lm_map = PlattScaler(l2=self.l2).fit(
        logit(lm_prob), np.asarray(lm_ok, dtype=np.float64).ravel())
    return self

def predict(self, sim, weff, use_store, lm_prob):
    use_store = np.asarray(use_store, dtype=bool).ravel()
    p_store = self.store_map.predict(self._store_feats(sim, weff))
    p_lm = self.lm_map.predict(logit(lm_prob))
    return np.where(use_store, p_store, p_lm)
```

### 2.3 Inside the loop

`ept_loop.py`, `EpTLoop.answer_confidence`:

```python
d = self.decision
lm = np.broadcast_to(np.asarray(lm_prob, dtype=np.float64), d["sim"].shape)
return self.pik_model.predict(d["sim"], d["weff"], d["use_store"], lm)
```

The map is fit once on a calibration split (`calibration_study.py`). It is saved
to `results/calibration_<model>.json` and loaded with `CombinedPIK.from_dict`.

**Verified end to end** (`loop_pik_check.py`, `results/loop_pik_check.txt`):
the real `EpTLoop` holds the 1,390 stored TriviaQA beliefs and runs each of the
1,390 test questions. For every question it takes the same path and gets the
same answer correctness as the offline study, and its P(IK) is within 5e-6.
ECE from the loop's own output is 0.011 on GPT-2 small and 0.019 on Qwen2.5-3B,
the same as the study.

## 3. Trust-aware retrieval (paper §3.1, needed for §4.2)

A correction is stored at the same concept address as the belief it contests,
so plain cosine retrieval ties and the old belief keeps winning. With
`rank="lineage"`, trust decides only between versions of the same belief.

`belief_store.py`, `BeliefStore._select`:

```python
if rank == "lineage":
    roots = self._roots(entries)
    near = roots[None, :] == roots[best_idx][:, None]
elif rank == "trust":
    near = sim >= (best_sim[:, None] - rank_margin)
# weff first; cosine only breaks exact weff ties
score = np.where(near, weff_all[None, :] + 1e-6 * sim, -np.inf)
return np.argmax(score, axis=1), best_sim
```

`best_sim`, the top cosine, still decides relevance (the FOK trigger). The
ranking changes only which entry answers.

## 4. NLI verdicts and thresholds (paper §3.5)

`nli_backend.py`, `make_verdict`. A verdict counts only if it is the argmax
*and* clears its threshold; otherwise it abstains to NEUTRAL:

```python
threshold = {
    NLIResult.CONTRADICTION: contradiction_threshold,
    NLIResult.ENTAILMENT: entailment_threshold,
    NLIResult.NEUTRAL: 0.0,
}[argmax]
if confidence < threshold:
    return NLIVerdict(label=NLIResult.NEUTRAL, ..., abstained=True)
```

`tune_nli_thresholds.py` tunes both thresholds on labelled pairs from the
original §4.2 fact set and tests them on the fresh set. The selection rule was
fixed before the run. Contradiction goes from 0.70 to **0.93**: false
contradictions on cross-topic pairs fall from 118 to 55 of 3,510 on the
held-out set, while recall goes from 0.92 to 0.85. Entailment goes from 0.50 to
0.56, a negligible change: about 43% of true paraphrases are judged NEUTRAL at
any threshold, so this is a limit of the NLI model, not of tuning. With the
tuned thresholds (`exp_convergence.py --nli tuned`), every configuration still
switches to the correction. On the fresh set the pre-planned "revised" config
goes from 6 false contests to 0 and keeps 4/4 consistent beliefs (before:
2/4). The tuned thresholds are opt-in; the defaults are unchanged.

## 5. Where the code departs from the paper

Every revision is an option, so the defaults reproduce the paper and each one
can be ablated. The README's "Revisions to the paper" table lists them.

## 6. Reproducing every figure and table

```bash
python run_all_tests.py                    # 91 offline checks
python calibration_study.py --tag qwen2.5-3b
python loop_pik_check.py                   # P(IK) through EpTLoop
python trust_study.py                      # realistic trust tiers
python tune_nli_thresholds.py              # needs DeBERTa (CPU)
python exp_convergence.py --nli tuned [--data fresh]
python make_figures.py                     # figures/*.png
```
