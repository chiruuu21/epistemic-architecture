"""
Offline checks for richer keys (key_parts.py, key_variants.py) and the
loop pieces they use (BeliefStore allow filter, EpTLoop.observe_key). No
model downloads.
"""

import numpy as np
import torch

from belief_gate import ResidualKeyEncoder
from belief_store import ContentType, SourceTier
from ept_loop import EpTLoop
from key_parts import find_subject, subject_text
from key_variants import KeySpace, fit_theta, score, unit


def test_find_subject():
    cases = {
        "The headquarters of Lenovo is in Beijing.": "Lenovo",
        "Where is Bank of America headquartered?": "Bank of America",
        "In Vaasa, an official language is Swedish.": "Vaasa",
        "Nicolaus Copernicus's area of work is astronomy.": "Nicolaus Copernicus",
        "Nokia 1100 is produced by Nokia.": "Nokia 1100",
        "What is the capital of France?": "France",
        "my grandmother bakes pies.": None,
    }
    for text, want in cases.items():
        assert subject_text(text) == want, (text, subject_text(text))
    s, e = find_subject("The headquarters of Lenovo is in Beijing.")
    assert (s, e) == (20, 26)
    print("[PASS] find_subject: names with joiners/digits/possessives; openers skipped; none -> None")


def test_keyspace_cosine_is_average_of_parts():
    g = np.random.default_rng(0)
    a = {"mean": g.normal(size=(1, 8)), "subj": g.normal(size=(1, 8))}
    b = {"mean": g.normal(size=(1, 8)), "subj": g.normal(size=(1, 8))}
    ks = KeySpace(("mean", "subj"))
    cos = lambda x, y: float((unit(x) @ unit(y).T)[0, 0])
    got = float((ks(a) @ ks(b).T)[0, 0])
    want = 0.5 * (cos(a["mean"], b["mean"]) + cos(a["subj"], b["subj"]))
    assert abs(got - want) < 1e-6 and abs(float((ks(a) @ ks(a).T)[0, 0]) - 1) < 1e-6
    print("[PASS] mean+subject key: cosine = average of the two parts' cosines")


def test_threshold_rule_and_scores():
    # 2 beliefs; queries: evidence for 0, evidence for 1, unrelated
    S = np.array([[0.9, 0.5], [0.4, 0.8], [0.3, 0.7]])
    own, kind = np.array([0, 1, -1]), np.array(["evidence", "evidence", "unrelated"])
    th = fit_theta(S, own, kind, max_cross=0.0)
    assert 0.7 < th < 0.7001  # must clear the unrelated query's 0.7
    at, _ = score(S, own, kind)
    r = at(th)
    assert r["evidence_hit"] == 1.0 and r["cross_topic"] == 0.0
    rule = np.array([[True, False], [False, True], [False, False]])
    r2, _ = score(S, own, kind, rule)
    assert r2(0.0)["cross_topic"] == 0.0
    print("[PASS] key bench: threshold = lowest with <= target cross-topic; rule C masks other subjects")


def _loop(d=16, theta=0.5):
    enc = ResidualKeyEncoder(d)
    return EpTLoop(d_model=d, encoder=enc, retrieval="context", theta_rel=theta, min_ctx=1)


def test_allow_filter_and_observe_key():
    d = 16
    g = torch.Generator().manual_seed(0)
    loop = _loop(d)
    toks = [torch.randn(5, d, generator=g) for _ in range(2)]
    texts = ["Lenovo is in Beijing.", "Annick Press is in Toronto."]
    ids = [loop.add_belief(t.mean(0).numpy(), txt, 0.9, SourceTier.VERIFIED,
                           ContentType.ARCHITECTURE, t_now=0).id for t, txt in zip(toks, texts)]
    # observe_key at the full-sentence key flags exactly what step() flags
    for i, t in enumerate(toks):
        loop.reset_generation()
        loop.step(t[None], t_now=1)
        via_step = [e.id for e in loop.pending_flagged]
        loop.reset_generation()
        loop.observe_key(t.mean(0).numpy(), t_now=1)
        assert [e.id for e in loop.pending_flagged] == [ids[i]], i
        assert ids[i] in via_step
    # allow filter: a rejected belief can neither answer nor be flagged
    loop.reset_generation()
    loop.observe_key(toks[0].mean(0).numpy(), t_now=1,
                     allow=lambda e: e.content_text.startswith("Annick"))
    assert ids[0] not in [e.id for e in loop.pending_flagged]
    hit = loop.store.peek(toks[0].mean(0).numpy(), 1, allow=lambda e: e.id == ids[1])
    assert hit is None or hit[0].id == ids[1]
    loop.reset_generation()
    print("[PASS] observe_key flags like step(); allow filter blocks rejected beliefs in query and peek")


if __name__ == "__main__":
    test_find_subject()
    test_keyspace_cosine_is_average_of_parts()
    test_threshold_rule_and_scores()
    test_allow_filter_and_observe_key()
