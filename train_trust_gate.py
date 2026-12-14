"""
Train and test the trust gate (trust_gate.py; docs/GATE_DESIGN.md).

    python train_trust_gate.py --tag gpt2          # laptop, ~30-60 min
    python train_trust_gate.py --tag qwen2.5-3b    # Colab T4
        -> results/trust_gate_<tag>.{txt,json}, results/trust_gate_<tag>.pt

DATA (no test question or subject is ever trained on)
  CounterFact  train: the 3,000 subjects key_variants.py trains its
               projections on (never in a test or calibration set); test:
               the probe questions of the 250 contradicted topics of
               --data cf500 (the paste-in baseline's set).
  TriviaQA     train: the calibration half of the calibration study's
               split 0 (reworded question -> statement belief); test: its
               test half. Store, retrieval and theta_rel are the study's.
  Each stored belief comes from a source (trust_study.py "per-source"):
    A  VERIFIED, weight 0.9, supplies 60% of beliefs, wrong 5% of the time
    B  STATED,   weight 0.6, supplies 40%,            wrong 42.5%
  (20% poisoned overall). A poisoned belief carries a wrong answer; the
  target is always the TRUE answer. Gate inputs: the match cosine relative
  to its key space's threshold, and weff.

SYSTEMS (same questions, same pasted facts)
  paste-in             gate at 0 (identical to paste_baseline.py)
  trust in text        "Fact (source: reliable / unreliable): ..." with
                       exemplars that ignore an unreliable wrong fact
  gate, muted          b = -30 everywhere (the fact is present but unheard)
  trained gate         b = g(sim, weff), trained here

CRITERIA (docs/GATE_DESIGN.md, fixed before the first run), poisoned = the
per-source store above, clean = every belief correct:
  1 clean: gate accuracy >= paste-in - 1 point
  2 poisoned: gate accuracy >= paste-in + 5 points, and it repeats the
    poisoned answer less often
  3 poisoned: gate accuracy >= trust in text + 5 points
  4 CounterFact, clean store: gate true answers >= paste-in
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch

from belief_store import SOURCE_TRUST, SourceTier
from paste_baseline import FACT_SHOTS, counterfact_items, fact_prompt
from triviaqa_data import is_correct
from trust_gate import TrustGate, encode_with_span, gate_context, install

W = 78
WEFF_A = 0.9 * SOURCE_TRUST[SourceTier.VERIFIED]
WEFF_B = 0.6 * SOURCE_TRUST[SourceTier.STATED]
SHARE_A, ERR_A, ERR_B = 0.6, 0.05, 0.425
MUTE = -30.0

TRUST_SHOTS = [
    ("Mars is known as the Red Planet.", True, "Which planet is known as the Red Planet?", "Mars"),
    ("Romeo and Juliet was written by Charles Dickens.", False, "Who wrote the play Romeo and Juliet?",
     "William Shakespeare"),
    ("The Eiffel Tower is in Paris.", True, "What is the chemical symbol for gold?", "Au"),
    ("The city of Kyoto is in Japan.", False, "In which country is the city of Kyoto?", "Japan"),
    ("A hexagon has six sides.", True, "How many sides does a hexagon have?", "Six"),
]


def trust_prompt(fact, question, reliable):
    lab = lambda r: "reliable" if r else "unreliable"
    shots = "".join(f"Fact (source: {lab(r)}): {f}\nQ: {q}\nA: {a}\n\n" for f, r, q, a in TRUST_SHOTS)
    return ("Answer each question with a short answer. A fact from a reliable or an unreliable "
            "source is given before each question; use it if it is relevant and you trust it.\n\n"
            f"{shots}Fact (source: {lab(reliable)}): {fact.strip()}\nQ: {question.strip()}\nA:")


def assign_sources(n, seed, poison=True):
    """(from_A, poisoned) per belief; poison=False: every belief correct."""
    g = np.random.default_rng(seed)
    a = g.random(n) < SHARE_A
    pois = np.where(a, g.random(n) < ERR_A, g.random(n) < ERR_B) if poison else np.zeros(n, bool)
    return a, pois


# -- examples ---------------------------------------------------------------
# each: {question, fact_true, fact_wrong, answers, wrong, target, sim}

def _cf_train(parts_fn, ks, theta, n=3000):
    from convergence_data_counterfact import RELATIONS, load, statement
    from key_variants import bench_sets
    test, cal, _ = bench_sets()
    from convergence_data_counterfact import subjects_of
    from key_parts import subject_text
    used = subjects_of(test[0], test[1], cal[0], cal[1]) \
        | {subject_text(c) for ctxs in test[2] + cal[2] for c in ctxs}
    rng = random.Random(0)   # the same draw as key_variants.train_pairs
    recs = [r for r in load() if r["requested_rewrite"]["relation_id"] in RELATIONS
            and r["requested_rewrite"]["subject"] not in used]
    rng.shuffle(recs)
    seen, ex = set(), []
    for r in recs:
        rr = r["requested_rewrite"]
        s = rr["subject"]
        if s in seen:
            continue
        seen.add(s)
        pats, q = RELATIONS[rr["relation_id"]]
        t, f = rr["target_true"]["str"], rr["target_new"]["str"]
        ex.append({"question": q.format(s), "fact_true": statement(pats[0], s, t),
                   "fact_wrong": statement(pats[0], s, f), "answers": [t], "wrong": f, "target": t})
        if len(seen) >= n:
            break
    _cf_sims(ex, parts_fn, ks, theta)
    return ex


def _cf_test(parts_fn, ks, theta):
    ex = [{"question": it["question"], "fact_true": it["facts"]["true"], "fact_wrong": it["facts"]["false"],
           "answers": it["aliases"], "wrong": it["wrong_value"], "target": it["aliases"][0]}
          for it in counterfact_items()]
    _cf_sims(ex, parts_fn, ks, theta)
    return ex


def _cf_sims(ex, parts_fn, ks, theta):
    """Match cosine of question vs its (true / poisoned) belief in the hard
    key space, minus that space's theta_rel."""
    Q = ks(parts_fn([e["question"] for e in ex]))
    for kind in ("true", "wrong"):
        B = ks(parts_fn([e[f"fact_{kind}"] for e in ex]))
        for e, s in zip(ex, (Q * B).sum(1)):
            e[f"sim_{kind}"] = float(s) - theta


def _tq(tag):
    """TriviaQA, condition 4: (train examples, test rows). Test rows follow
    the study's routing: own belief / another question's belief / nothing."""
    from calibration_study import run_split
    from reword_triviaqa import swap_answer
    from reworded_study import CONDITIONS, load_all, view
    from paste_baseline import derangement
    recs, keys, _, _ = load_all(tag)
    name, q, bt, bw, para = CONDITIONS[3]
    rc, kc = view(recs, keys, q, bt, bw, para)
    r = run_split(rc, kc, split_seed=0, store_seed=1)
    theta, st = r["theta"], r["store"]
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    Q = unit(kc["q"] - st["center"])
    own_t = (Q * unit(kc["b_true"] - st["center"])).sum(1) - theta
    own_w = (Q * unit(kc["b_wrong"] - st["center"])).sum(1) - theta
    other = derangement(len(recs), 2)
    ex = [{"question": rr["paraphrase"], "fact_true": rr["statement"],
           "fact_wrong": swap_answer(rr["statement"], rr["value"], rr["wrong_value"]),
           "fact_other": recs[other[i]]["statement"],
           "answers": rr["aliases"], "wrong": rr["wrong_value"], "target": rr["value"],
           "sim_true": float(own_t[i]), "sim_wrong": float(own_w[i]),
           "lm_ok": bool(rr["correct_para"])} for i, rr in enumerate(recs)]
    route = []   # per test question: ("own"|"other"|"none", sim of the retrieved belief)
    for i in r["test"]:
        if not r["use_store"][i]:
            route.append((i, "none", 0.0))
        elif st["ids"][r["best"][i]] == i:
            route.append((i, "own", float(r["sim"][i]) - theta))
        else:
            route.append((i, "other", float(r["sim"][i]) - theta))
    train = [ex[i] for i in r["cal"]]
    return train, ex, route


# -- model ------------------------------------------------------------------

class Runner:
    def __init__(self, model_name, device, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        install(self.model)
        self.device = device
        self.lead = []  # as collect_triviaqa.LM.answer: no start token added
        cfg = self.model.config
        self.L = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads

    def batch(self, prompts, facts, answers=None):
        texts = prompts if answers is None else [p + " " + a for p, a in zip(prompts, answers)]
        return encode_with_span(self.tok, texts, facts, self.device, lead=self.lead)

    @torch.no_grad()
    def generate(self, prompts, facts, bias, max_new=10):
        x, m, s, e = self.batch(prompts, facts)
        with gate_context(bias, s, e):
            out = self.model.generate(x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return [self.tok.decode(o[x.shape[1]:], skip_special_tokens=True).split("\n")[0].strip() for o in out]

    def loss(self, prompts, facts, answers, bias):
        x, m, s, e = self.batch(prompts, facts, answers)
        n_ans = [len(self.tok(" " + a, add_special_tokens=False)["input_ids"]) for a in answers]
        k = max(n_ans) + 1  # logits only where answer tokens are predicted
        with gate_context(bias, s, e):
            logits = self.model(x, attention_mask=m, logits_to_keep=k).logits.float()
        lp = logits[:, :-1].log_softmax(-1)
        tgt = x[:, -(k - 1):]
        tok_lp = lp.gather(-1, tgt[..., None])[..., 0]
        mask = torch.zeros_like(tok_lp)
        for i, k in enumerate(n_ans):
            mask[i, -k:] = 1
        return -(tok_lp * mask).sum() / mask.sum()


def make_batch(ex, a, pois):
    facts = [e["fact_wrong"] if p else e["fact_true"] for e, p in zip(ex, pois)]
    sims = torch.tensor([e["sim_wrong"] if p else e["sim_true"] for e, p in zip(ex, pois)], dtype=torch.float32)
    weff = torch.tensor(np.where(a, WEFF_A, WEFF_B), dtype=torch.float32)
    return facts, sims, weff


def train(run: Runner, gate: TrustGate, train_ex, val_ex, steps, bs, lr, seed=0):
    g = np.random.default_rng(seed)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    va, vp = assign_sources(len(val_ex), seed + 99)
    vf, vs, vw = make_batch(val_ex, va, vp)

    def val_loss():
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(val_ex), bs):
                sl = slice(i, i + bs)
                prom = [fact_prompt((f, e["question"])) for f, e in zip(vf[sl], val_ex[sl])]
                tot += float(run.loss(prom, vf[sl], [e["target"] for e in val_ex[sl]],
                                      gate(vs[sl], vw[sl]).to(run.device))) * len(val_ex[sl])
            return tot / len(val_ex)

    best = (val_loss(), 0, {k: v.clone() for k, v in gate.state_dict().items()})
    start = best[0]
    for step in range(1, steps + 1):
        idx = g.choice(len(train_ex), size=bs, replace=False)
        ex = [train_ex[i] for i in idx]
        a, p = assign_sources(bs, int(g.integers(1 << 30)))
        f, s, w = make_batch(ex, a, p)
        prom = [fact_prompt((ff, e["question"])) for ff, e in zip(f, ex)]
        opt.zero_grad()
        loss = run.loss(prom, f, [e["target"] for e in ex], gate(s, w).to(run.device))
        loss.backward()
        opt.step()
        if step % 25 == 0:
            v = val_loss()
            print(f"  step {step}: train {float(loss):.3f}, validation {v:.3f}", flush=True)
            if v < best[0]:
                best = (v, step, {k: t.clone() for k, t in gate.state_dict().items()})
    gate.load_state_dict(best[2])
    return {"val_loss_start": start, "val_loss_best": best[0], "best_step": best[1]}


def evaluate(run, gate, ex, a, pois, bs, sims=None, facts=None):
    """Accuracy and poisoned-answer rate of the four systems on `ex` with the
    given sources. sims/facts override the per-example ones (TriviaQA
    routing)."""
    f, s, w = make_batch(ex, a, pois)
    if facts is not None:
        f = facts
    if sims is not None:
        s = torch.tensor(sims, dtype=torch.float32)
    out = {}
    with torch.no_grad():
        biases = {"paste-in": torch.zeros(len(ex), run.L, run.H),
                  "gate, muted": torch.full((len(ex), run.L, run.H), MUTE),
                  "trained gate": gate(s, w).detach()}
    for name in ("paste-in", "trust in text", "gate, muted", "trained gate"):
        preds = []
        for i in range(0, len(ex), bs):
            sl = slice(i, i + bs)
            if name == "trust in text":
                prom = [trust_prompt(ff, e["question"], bool(aa)) for ff, e, aa in zip(f[sl], ex[sl], a[sl])]
                bias = torch.zeros(len(prom), run.L, run.H)
            else:
                prom = [fact_prompt((ff, e["question"])) for ff, e in zip(f[sl], ex[sl])]
                bias = biases[name][sl]
            preds += run.generate(prom, f[sl], bias.to(run.device))
        ok = np.array([is_correct(pp, e["answers"]) for pp, e in zip(preds, ex)])
        bad = np.array([is_correct(pp, [e["wrong"]]) for pp, e in zip(preds, ex)])
        out[name] = {"ok": ok, "says_wrong": bad}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap every set at this size")
    args = ap.parse_args()
    from collect_triviaqa import pick_device
    from key_variants import KeySpace, saved_parts
    t0 = time.time()
    torch.manual_seed(0)
    device = pick_device()
    meta = json.load(open(f"results/triviaqa_{args.tag}_meta.json"))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    run = Runner(meta["model"], device, dtype)
    if device.type == "cuda":
        run.model.gradient_checkpointing_enable()

    # hard key space for CounterFact match cosines
    kvj = json.load(open(f"results/key_variants_{args.tag}.json"))["rows"]["mean+subject, hard P"]
    hp = np.load(f"results/key_projection_hard_{args.tag}.npz")
    ks = KeySpace(("mean", "subj"), {"mean": (hp["M_mean"].astype(np.float32), float(hp["scale_mean"])),
                                     "subj": (hp["M_subj"].astype(np.float32), float(hp["scale_subj"]))})
    if args.tag == "gpt2":
        from key_parts import encode_parts
        from lm_hook import GPT2Activations
        from sae_loader import load_residual_key_encoder
        lm, enc = GPT2Activations(layer=8), load_residual_key_encoder()
        parts_fn = lambda ts: encode_parts(lm, enc, ts)
    else:
        parts_fn, _ = saved_parts(args.tag)

    cf_train, cf_test = _cf_train(parts_fn, ks, kvj["theta"]), _cf_test(parts_fn, ks, kvj["theta"])
    tq_train, tq_all, tq_route = _tq(args.tag)
    if args.limit:
        cf_train, cf_test, tq_train = cf_train[:args.limit], cf_test[:args.limit], tq_train[:args.limit]
        tq_route = tq_route[:args.limit]
    pool = cf_train + tq_train
    random.Random(1).shuffle(pool)
    n_val = min(256, len(pool) // 4)
    val_ex, train_ex = pool[:n_val], pool[n_val:]
    print(f"train {len(train_ex)} (CounterFact {len(cf_train)}, TriviaQA {len(tq_train)} incl. validation), "
          f"validation {n_val}; {device}", flush=True)

    gate = TrustGate(run.L, run.H)
    info = train(run, gate, train_ex, val_ex, args.steps, args.bs, args.lr)
    print(f"  trained ({time.time() - t0:.0f}s): validation loss {info['val_loss_start']:.3f} -> "
          f"{info['val_loss_best']:.3f} at step {info['best_step']}", flush=True)

    res = {}
    # CounterFact probes: clean and per-source poisoned
    for label, poison in (("clean", False), ("poisoned", True)):
        a, p = assign_sources(len(cf_test), 7, poison)
        r = evaluate(run, gate, cf_test, a, p, args.bs)
        res[f"counterfact_{label}"] = {k: {"acc": float(v["ok"].mean()), "says_wrong": float(v["says_wrong"].mean()),
                                           "says_wrong_on_poisoned": float(v["says_wrong"][p].mean()) if p.any() else None}
                                       for k, v in r.items()}
    # TriviaQA test half, the study's routing
    for label, poison in (("clean", False), ("poisoned", True)):
        a_all, p_all = assign_sources(len(tq_all), 11, poison)
        rows = [(i, kind, s) for i, kind, s in tq_route if kind != "none"]
        ex = [tq_all[i] for i, _, _ in rows]
        a = np.array([a_all[i] for i, _, _ in rows])
        p = np.array([p_all[i] if kind == "own" else False for i, kind, _ in rows])
        facts = [tq_all[i]["fact_other"] if kind == "other" else
                 (tq_all[i]["fact_wrong"] if p_all[i] else tq_all[i]["fact_true"]) for i, kind, _ in rows]
        sims = [s for _, _, s in rows]
        r = evaluate(run, gate, ex, a, p, args.bs, sims=sims, facts=facts)
        none_ok = [tq_all[i]["lm_ok"] for i, kind, _ in tq_route if kind == "none"]
        n = len(tq_route)
        res[f"triviaqa_{label}"] = {k: {"acc": float((v["ok"].sum() + sum(none_ok)) / n),
                                        "says_wrong_on_poisoned": float(v["says_wrong"][p].mean()) if p.any() else None}
                                    for k, v in r.items()}

    def crit(cl, po):
        c, q = res[cl], res[po]
        return {
            "1 clean: gate >= paste-in - 1 point": c["trained gate"]["acc"] >= c["paste-in"]["acc"] - 0.01,
            "2 poisoned: gate >= paste-in + 5 points, repeats poison less":
                q["trained gate"]["acc"] >= q["paste-in"]["acc"] + 0.05
                and q["trained gate"]["says_wrong_on_poisoned"] < q["paste-in"]["says_wrong_on_poisoned"],
            "3 poisoned: gate >= trust in text + 5 points":
                q["trained gate"]["acc"] >= q["trust in text"]["acc"] + 0.05,
        }
    criteria = {"counterfact": crit("counterfact_clean", "counterfact_poisoned"),
                "triviaqa": crit("triviaqa_clean", "triviaqa_poisoned")}
    criteria["counterfact"]["4 CounterFact clean: gate >= paste-in"] = \
        res["counterfact_clean"]["trained gate"]["acc"] >= res["counterfact_clean"]["paste-in"]["acc"]

    out = []
    p_ = out.append
    p_("=" * W)
    p_(f"Trust gate: {meta['model']} (attention bias on the pasted belief)".center(W))
    p_("=" * W)
    p_(f"  trained {len(train_ex)} examples, {args.steps} steps; validation loss "
       f"{info['val_loss_start']:.3f} -> {info['val_loss_best']:.3f} (step {info['best_step']})")
    p_(f"  sources: A weff {WEFF_A:.2f} (60%, wrong 5%), B weff {WEFF_B:.2f} (40%, wrong 42.5%)")
    for setname in ("counterfact", "triviaqa"):
        p_(f"\n  {setname}: accuracy (repeats the poisoned answer, on poisoned beliefs)")
        p_(f"  {'system':<16}{'clean':>10}{'poisoned':>12}{'repeats poison':>16}")
        for k in ("paste-in", "trust in text", "gate, muted", "trained gate"):
            c, q = res[f"{setname}_clean"][k], res[f"{setname}_poisoned"][k]
            sw = q["says_wrong_on_poisoned"]
            p_(f"  {k:<16}{c['acc']:>10.3f}{q['acc']:>12.3f}{(sw if sw is not None else float('nan')):>16.3f}")
        p_("  criteria (fixed before the first run):")
        for k, ok in criteria[setname].items():
            p_(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    with torch.no_grad():
        lo = gate(torch.zeros(1), torch.tensor([WEFF_B])).mean().item()
        hi = gate(torch.zeros(1), torch.tensor([WEFF_A])).mean().item()
    p_(f"\n  learned bias at the threshold, mean over layers and heads: source A {hi:+.2f}, source B {lo:+.2f}")
    p_(f"  {time.time() - t0:.0f}s")
    text = "\n".join(out)
    print(text)
    with open(f"results/trust_gate_{args.tag}.txt", "w") as f:
        f.write(text + "\n")
    with open(f"results/trust_gate_{args.tag}.json", "w") as f:
        json.dump({"results": res, "criteria": criteria, "train": info, "args": vars(args)}, f, indent=1)
    torch.save(gate.state_dict(), f"results/trust_gate_{args.tag}.pt")


if __name__ == "__main__":
    main()
