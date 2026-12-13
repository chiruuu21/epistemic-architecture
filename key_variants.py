"""
Which concept key keeps topics apart at scale? A retrieval-only bench (no
NLI, no updates) on the CounterFact sets, GPT-2 small layer 8, laptop CPU.

    python key_variants.py            # ~4 min; results/key_variants_gpt2.{txt,json}
    python key_variants.py --tag qwen2.5-3b   # from data/key_parts_qwen2.5-3b.npz
        (collect_key_parts.py on Colab); no "every token" rows, which need
        per-token vectors

WHY
  exp_convergence.py --data cf200 fails its side-effect criteria: the
  sentence-average key is dominated by the sentence pattern, so a context
  about one subject retrieves another subject's belief stated in the same
  pattern, and NLI then contests it. This bench measures retrieval alone, so
  the key is judged before NLI errors are mixed in.

SETS (no subject in more than one)
  TEST   the 500-topic CounterFact set exp_convergence.py --data cf500 uses
  CAL    a 200-topic set, other subjects: thresholds are fit here only
  TRAIN  up to 3,000 further subjects: only the trained projections see them

KEYS COMPARED (all from the same GPT-2 layer-8 vectors, residual - b_dec)
  mean            average over all tokens (the current key)
  subject         the vector at the subject's last token (key_parts.py;
                  the subject is found automatically, never given)
  mean+subject    both parts; cosine = the average of the two cosines
  ...TriviaQA P   the projection from train_key_projection.py
  ...hard P       a projection trained HERE on hard pairs: same subject =
                  match, other subjects with the SAME relation = non-match
  + rule C        a belief may only be retrieved when the context names the
                  same subject (string match on find_subject), on top of
                  the threshold of the same key without the rule
  "every token" decides after every token from the 3rd on (how the loop
  works now); all other rows decide once, at the end of the sentence.
  (The two agree here: the running mean's best match is almost always at
  the sentence end, so the cross-talk is not caused by half-read prefixes.)

RULE (fixed before the first run)
  theta = the lowest threshold at which at most 2% of CAL contexts retrieve
  another topic's belief (pass criterion 3 of the CounterFact runs).
  contest gate (used by exp_convergence.py --keys hard) = the same at 1%. TEST is
  then scored at that theta:
    evidence hit   the context retrieves its own topic's belief
    cross-topic    the context retrieves any other topic's belief
    probe reach    the probe question's best match is its own belief
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch

from convergence_data_counterfact import RELATIONS, build, load, statement, subjects_of
from key_parts import encode_parts, subject_text
from train_key_projection import Projection

W = 78
MIN_CTX = 3
MAX_CROSS = 0.02
TAU = 0.05


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


# -- sets -----------------------------------------------------------------

def queries(A, C, U):
    """Stored beliefs and query texts with their own topic (-1 = none)."""
    beliefs = [it["A"] for it in A + C]
    q, own, kind = [], [], []
    for t, it in enumerate(A + C):
        for b in it["B"]:
            q.append(b); own.append(t); kind.append("evidence")
        q.append(it["probe"]); own.append(t); kind.append("probe")
    for ctxs in U:
        for c in ctxs:
            q.append(c); own.append(-1); kind.append("unrelated")
    return beliefs, q, np.array(own), np.array(kind)


def train_pairs(exclude: set[str], n_max: int = 3000, seed: int = 0):
    """{relation: [[sentences of subject 1], [sentences of subject 2], ...]}"""
    rng = random.Random(seed)
    recs = [r for r in load() if r["requested_rewrite"]["relation_id"] in RELATIONS
            and r["requested_rewrite"]["subject"] not in exclude]
    rng.shuffle(recs)
    seen, out = set(), {}
    for r in recs:
        rr = r["requested_rewrite"]
        s = rr["subject"]
        if s in seen:
            continue
        seen.add(s)
        pats, q = RELATIONS[rr["relation_id"]]
        sents = [statement(p, s, rr["target_true"]["str"]) for p in pats]
        sents += [statement(pats[0], s, rr["target_new"]["str"]), q.format(s)]
        out.setdefault(rr["relation_id"], []).append(sents)
        if len(seen) >= n_max:
            break
    return out


# -- keys -----------------------------------------------------------------

class KeySpace:
    """Turns encoded parts into one key per text. Cosine of two keys =
    the cosine of the mean parts, or the average of the mean-part and
    subject-part cosines."""

    def __init__(self, parts=("mean",), proj=None):
        self.parts, self.proj = parts, proj or {}

    def __call__(self, enc_out):
        vs = []
        for p in self.parts:
            x = enc_out[p]
            if p in self.proj:
                M, scale = self.proj[p]
                x = (x / scale) @ M
            vs.append(unit(x))
        return np.concatenate(vs, axis=1) / np.sqrt(len(vs))


def every_token_sims(tok_codes, K, proj=None):
    """Max over positions >= MIN_CTX of each belief's cosine with the
    running mean -- the loop's current behaviour -- plus the end-of-
    sentence top-1 for probe reach."""
    out = np.zeros((len(tok_codes), K.shape[0]), np.float32)
    for i, c in enumerate(tok_codes):
        c = c.astype(np.float32)
        run = np.cumsum(c, 0) / np.arange(1, len(c) + 1)[:, None]
        run = run[MIN_CTX - 1:] if len(c) >= MIN_CTX else run[-1:]
        if proj is not None:
            M, scale = proj
            run = (run / scale) @ M
        out[i] = (unit(run) @ K.T).max(0)
    return out


# -- training a projection on hard pairs -------------------------------------

def train_hard(X: dict, groups: dict, d: int, steps=600, lr=1e-3, lam=1e-3, bs=64, seed=0):
    """X[rel] = list of (n_sentences, d) arrays (one per subject). Batches
    hold subjects of ONE relation, so every negative has the same sentence
    pattern. Positive = another sentence of the same subject. 20% of
    subjects per relation are held out for early stopping."""
    g = np.random.default_rng(seed)
    torch.manual_seed(seed)
    fit, val = {}, {}
    for rel, subs in X.items():
        idx = g.permutation(len(subs))
        k = max(1, len(subs) // 5)
        val[rel] = [subs[i] for i in idx[:k]]
        fit[rel] = [subs[i] for i in idx[k:]]
    allv = np.concatenate([s for subs in fit.values() for s in subs])
    scale = float(np.linalg.norm(allv - allv.mean(0), axis=1).mean())
    P = Projection(d, "full")
    opt = torch.optim.Adam(P.parameters(), lr=lr)

    def batch_loss(subs, rng):
        if len(subs) < 2:
            return None
        pick = rng.choice(len(subs), size=min(bs, len(subs)), replace=False)
        a, b = [], []
        for i in pick:
            s = subs[i]
            j, k = rng.choice(len(s), size=2, replace=False)
            a.append(s[j]); b.append(s[k])
        a = torch.from_numpy(np.stack(a) / scale).float()
        b = torch.from_numpy(np.stack(b) / scale).float()
        pa = torch.nn.functional.normalize(P(a), dim=-1)
        pb = torch.nn.functional.normalize(P(b), dim=-1)
        logits = pa @ pb.T / TAU
        y = torch.arange(len(pick))
        return 0.5 * (torch.nn.functional.cross_entropy(logits, y)
                      + torch.nn.functional.cross_entropy(logits.T, y))

    def val_loss():
        rng = np.random.default_rng(123)
        with torch.no_grad():
            ls = [batch_loss(v, rng) for v in val.values()]
        ls = [float(x) for x in ls if x is not None]
        return float(np.mean(ls))

    rels = [r for r in fit if len(fit[r]) >= 2]
    best = (val_loss(), 0, {k: v.clone() for k, v in P.state_dict().items()})
    base = best[0]
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = 0.0
        for rel in g.choice(rels, size=4, replace=False):
            loss = loss + batch_loss(fit[rel], g)
        loss = loss / 4 + lam * P.penalty()
        loss.backward()
        opt.step()
        if step % 20 == 0:
            v = val_loss()
            if v < best[0]:
                best = (v, step, {k: t.clone() for k, t in P.state_dict().items()})
    P.load_state_dict(best[2])
    return P.matrix(), scale, {"val_loss": best[0], "val_loss_untrained": base, "step": best[1]}


# -- scoring --------------------------------------------------------------

def score(S, own, kind, rule_mask=None):
    """S: (n_queries, n_beliefs) similarity. Returns a function of theta."""
    if rule_mask is not None:
        S = np.where(rule_mask, S, -1.0)
    n_b = S.shape[1]
    own_mask = np.zeros_like(S, bool)
    has = own >= 0
    own_mask[np.flatnonzero(has), own[has]] = True
    other_max = np.where(own_mask, -1.0, S).max(1)
    own_sim = np.where(has, S[np.arange(len(S)), np.clip(own, 0, n_b - 1)], -1.0)
    top1 = S.argmax(1) == own

    def at(theta):
        ctx = kind != "probe"
        ev = kind == "evidence"
        pr = kind == "probe"
        return {"evidence_hit": float((own_sim[ev] >= theta).mean()),
                "cross_topic": float((other_max[ctx] >= theta).mean()),
                "probe_reach": float((top1[pr] & (own_sim[pr] >= theta)).mean()),
                "unrelated_flag": float((other_max[kind == "unrelated"] >= theta).mean())}
    return at, other_max


def fit_theta(S, own, kind, rule_mask=None, max_cross=MAX_CROSS):
    """Lowest theta with cross-topic rate <= max_cross on these contexts."""
    _, other_max = score(S, own, kind, rule_mask)
    ctx = other_max[kind != "probe"]
    return float(np.quantile(ctx, 1 - max_cross, method="higher")) + 1e-6


def bench_sets():
    """(test, cal, train): the same sets on every machine (all seeded)."""
    test = build(500, seed=0)
    test_unrel_subj = {subject_text(c) for ctxs in test[2] for c in ctxs}
    cal = build(200, seed=1, exclude=subjects_of(test[0], test[1]) | test_unrel_subj)
    used = subjects_of(test[0], test[1], cal[0], cal[1]) | test_unrel_subj \
        | {subject_text(c) for ctxs in cal[2] for c in ctxs}
    return test, cal, train_pairs(used)


def saved_parts(tag: str):
    """Parts saved by collect_key_parts.py, centred on its TRAIN centre.
    Returns parts_fn(texts, keep_tokens) -> {"mean", "subj", "has_subj"}."""
    z = np.load(f"data/key_parts_{tag}.npz")
    texts = json.loads(str(z["texts"]))
    pos = {t: i for i, t in enumerate(texts)}
    c = z["center"].astype(np.float32)
    mean, subj, has = z["mean"].astype(np.float32) - c, z["subj"].astype(np.float32) - c, z["has_subj"]

    def parts_fn(ts, keep_tokens=False):
        idx = np.array([pos[t] for t in ts])
        return {"mean": mean[idx], "subj": subj[idx], "has_subj": has[idx]}
    return parts_fn, json.loads(str(z["meta"]))


def main(tag="gpt2"):
    t0 = time.time()
    torch.manual_seed(0)
    if tag == "gpt2":
        from lm_hook import GPT2Activations
        from sae_loader import load_residual_key_encoder
        lm = GPT2Activations(layer=8)
        enc = load_residual_key_encoder()
        parts_fn = lambda ts, keep_tokens=False: encode_parts(lm, enc, ts, keep_tokens=keep_tokens)
        meta = {"model": "openai-community/gpt2", "layer": 8, "center": "b_dec"}
        d = lm.d_model
    else:
        parts_fn, meta = saved_parts(tag)
        d = None

    test, cal, tr = bench_sets()

    def encode_set(A, C, U):
        beliefs, q, own, kind = queries(A, C, U)
        eb = parts_fn(beliefs, keep_tokens=False)
        eq = parts_fn(q, keep_tokens=True)
        rule = np.array([[(subject_text(x) or "").lower() == (subject_text(b) or "~").lower()
                          for b in beliefs] for x in q])
        return {"eb": eb, "eq": eq, "own": own, "kind": kind, "rule": rule,
                "n_beliefs": len(beliefs), "n_q": len(q)}

    T, Cs = encode_set(*test), encode_set(*cal)

    # training data for the hard projections
    tr_texts, tr_index = [], {}
    for rel, subs in tr.items():
        for k, sents in enumerate(subs):
            tr_index[(rel, k)] = (len(tr_texts), len(sents))
            tr_texts += sents
    etr = parts_fn(tr_texts)
    d = d or etr["mean"].shape[1]
    hard, hard_info = {}, {}
    for part in ("mean", "subj"):
        X = {rel: [etr[part][tr_index[(rel, k)][0]:tr_index[(rel, k)][0] + tr_index[(rel, k)][1]]
                   for k in range(len(subs))] for rel, subs in tr.items()}
        M, scale, info = train_hard(X, tr, d)
        hard[part], hard_info[part] = (M, scale), info

    trivia = None
    if os.path.exists(f"results/key_projection_{tag}.npz"):
        z = np.load(f"results/key_projection_{tag}.npz")
        trivia = (z["M"].astype(np.float32), float(z["scale"]))

    variants = [
        ("mean, every token (current)", "every", None, False),
        ("mean", KeySpace(("mean",)), None, False),
        ("mean, TriviaQA P", KeySpace(("mean",), {"mean": trivia}), None, False),
        ("mean, hard P", KeySpace(("mean",), {"mean": hard["mean"]}), None, False),
        ("subject", KeySpace(("subj",)), None, False),
        ("subject, hard P", KeySpace(("subj",), {"subj": hard["subj"]}), None, False),
        ("mean+subject", KeySpace(("mean", "subj")), None, False),
        ("mean+subject, hard P", KeySpace(("mean", "subj"), hard), None, False),
        ("mean, every token + rule C", "every", "mean, every token (current)", True),
        ("mean+subject + rule C", KeySpace(("mean", "subj")), "mean+subject", True),
        ("mean+subject, hard P + rule C", KeySpace(("mean", "subj"), hard), "mean+subject, hard P", True),
    ]

    if "tokens" not in T["eq"]:  # saved parts: no per-token vectors
        variants = [v for v in variants if v[1] != "every"]
    if trivia is None:
        variants = [v for v in variants if "TriviaQA" not in v[0]]

    def sims(ks, D):
        if ks == "every":
            K = unit(D["eb"]["mean"])
            return every_token_sims(D["eq"]["tokens"], K)
        return ks(D["eq"]) @ ks(D["eb"]).T

    rows = {}
    for name, ks, base, rule in variants:
        Sc, St = sims(ks, Cs), sims(ks, T)
        # rule C is added on top of its key's own threshold: the rule alone
        # would otherwise set theta to -1 and do all the retrieval by itself
        theta = rows[base]["theta"] if base else fit_theta(Sc, Cs["own"], Cs["kind"])
        at_cal, _ = score(Sc, Cs["own"], Cs["kind"], Cs["rule"] if rule else None)
        at_test, _ = score(St, T["own"], T["kind"], T["rule"] if rule else None)
        # contest gate (fixed before the loop runs): half the cross-topic budget
        contest = rows[base]["theta_contest"] if base else fit_theta(Sc, Cs["own"], Cs["kind"], max_cross=MAX_CROSS / 2)
        rows[name] = {"theta": theta, "theta_contest": contest, "cal": at_cal(theta), "test": at_test(theta)}

    out = []
    p = out.append
    p("=" * W)
    p(f"Concept keys at scale: retrieval only ({meta['model'].split('/')[-1]} layer {meta['layer']}, CounterFact)".center(W))
    p(f"  centre: {meta['center']}")
    p("=" * W)
    p(f"  TEST: {T['n_beliefs']} stored beliefs, {T['n_q']} queries "
      f"(3 evidence + 1 probe per topic, 375 unrelated)")
    p(f"  CAL:  {Cs['n_beliefs']} beliefs, other subjects; theta = lowest with <= "
      f"{MAX_CROSS:.0%} cross-topic contexts on CAL")
    p(f"  TRAIN (hard projections): {sum(len(v) for v in tr.values())} subjects, "
      f"{len(tr_texts)} sentences")
    for part, info in hard_info.items():
        p(f"    hard P on {part}: validation loss {info['val_loss_untrained']:.3f} -> "
          f"{info['val_loss']:.3f} (step {info['step']})")
    p(f"\n  {'key':<32}{'theta':>7}{'evidence hit':>14}{'cross-topic':>13}{'unrelated':>11}{'probe reach':>13}")
    for name, r in rows.items():
        t = r["test"]
        p(f"  {name:<32}{r['theta']:>7.3f}{t['evidence_hit']:>14.3f}{t['cross_topic']:>13.3f}"
          f"{t['unrelated_flag']:>11.3f}{t['probe_reach']:>13.3f}")
    p("  evidence hit: evidence retrieves its own belief. cross-topic: share of contexts that")
    p("  retrieve another topic's belief (CAL target 0.02). unrelated: the same, for the")
    p("  375 unrelated contexts only. probe reach: the probe's best match is its own belief.")
    p(f"\n  {time.time() - t0:.0f}s")
    text = "\n".join(out)
    print(text)
    with open(f"results/key_variants_{tag}.txt", "w") as f:
        f.write(text + "\n")
    with open(f"results/key_variants_{tag}.json", "w") as f:
        json.dump({"meta": meta, "rows": rows, "hard_projection": hard_info, "max_cross": MAX_CROSS},
                  f, indent=1)
    np.savez_compressed(f"results/key_projection_hard_{tag}.npz",
                        M_mean=hard["mean"][0].astype(np.float16), scale_mean=np.float32(hard["mean"][1]),
                        M_subj=hard["subj"][0].astype(np.float16), scale_subj=np.float32(hard["subj"][1]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gpt2")
    main(ap.parse_args().tag)
