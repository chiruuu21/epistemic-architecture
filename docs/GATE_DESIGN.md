# Content-carrying gate: design (for approval before any code)

## The question
Does the model **answer better because of what the store believes**, in a way
that pasting the belief into the prompt (`paste_baseline.py`) cannot match?

Pasting text has one clear weakness: the model cannot see how much the store
trusts the belief. A pasted poisoned fact looks the same as a verified one.
The gate's job is to bring in the belief **and its trust**.

## Mechanism: injected memory with a trained trust gate
1. **Memory.** For each belief, run its sentence through the frozen model once
   and keep the attention keys and values at every layer (the format the
   proposal specified, as in Memory³). These are stored with the belief.
2. **Injection.** When the store retrieves a belief for a question, its saved
   keys and values are placed in front of the question's, like a prompt
   prefix that is never written out as text.
3. **Gate.** A small trained function decides how much attention the question
   may pay to the injected memory. It adds a bias `b` to the attention scores
   on memory positions:
   `b = g(sim, log weff)`, a 2-input network with a separate output per layer
   and head. A large `b` means "use the memory"; a very negative `b` means
   "ignore it".
   - Trainable: about 2 × layers × heads + a few hundred numbers (GPT-2 about
     300, Qwen about 1,200). The language model stays frozen.

Untrained (`b = 0`), this behaves close to pasting the text. What training
adds is the use of trust: ignoring low-trust beliefs and relying on the
model's own knowledge instead.

## Training (frozen model)
- **Data:** the TriviaQA training third (never test questions) and the 3,000
  CounterFact training subjects. Each question is paired with its stored
  belief, which is correct or poisoned. Trust comes from realistic per-source
  tiers (`trust_study.py`: source A is reliable, source B is wrong 42.5% of
  the time), so the gate cannot be handed the right answer.
- **Loss:** next-token cross-entropy on the correct answer only.
- **Compute:** GPT-2 on the laptop. Qwen on a T4 in fp16, with the gate in
  fp32, gradient checkpointing, and loss on answer tokens only (about 8–10 GB,
  about 1 h per run).

## Compared on the same test questions (clean, and 20% poisoned)
| System | Uses belief content | Uses trust |
|---|---|---|
| Model alone | no | no |
| Store answers directly (paper loop) | the answer only | ranking only |
| Paste-in | yes, as text | no |
| Paste-in with trust written in ("Fact (source: low trust): …") | yes | as text |
| Injected memory, no gate (`b = 0`) | yes | no |
| **Injected memory + trained gate** | yes | **yes** |

The fourth row is the fair text baseline. If writing the trust level into the
prompt works as well as the gate, the gate is not needed, and we will report
that.

## Success criteria (fixed now)
1. **Clean store:** gate accuracy ≥ paste-in − 1 point.
2. **20% poisoned:** gate accuracy ≥ paste-in **+ 5 points**, and it repeats a
   poisoned answer less often.
3. **Against the fair text baseline:** criterion 2 also holds against paste-in
   with trust in text.
4. **CounterFact probes:** with the correction stored, the gate gives the true
   answer at least as often as paste-in.

## Order of work
1. Paste-in baseline (running now; Qwen next on Colab).
2. Injection with `b = 0` on GPT-2, checking that it matches paste-in.
3. Train the gate on GPT-2 (laptop), then on Qwen (Colab).
4. These runs then serve as the context-poisoning experiment (§4.1). Its
   remaining part is the late-correct / early-wrong document layout.
