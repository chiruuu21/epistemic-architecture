"""
Offline checks for trained keys inside the loop (ResidualKeyEncoder with a
projection from train_key_projection.py). No model downloads: uses the saved
GPT-2 projection in results/ and synthetic residuals.
"""

import json
import os

import numpy as np
import torch

from belief_gate import ResidualKeyEncoder
from belief_store import ContentType, SourceTier
from ept_loop import EpTLoop

NPZ = "results/key_projection_gpt2.npz"


def _saved_projection():
    z = np.load(NPZ)
    return torch.from_numpy(z["M"].astype(np.float32)), float(z["scale"])


def test_identity_projection_is_raw():
    d = 16
    g = torch.Generator().manual_seed(0)
    c, z = torch.randn(d, generator=g), torch.randn(5, d, generator=g)
    raw = ResidualKeyEncoder(d, center=c)
    ident = ResidualKeyEncoder(d, center=c, projection=torch.eye(d), scale=1.0)
    assert raw.projection is None
    assert torch.allclose(raw(z), z - c) and torch.allclose(ident(z), raw(z))
    for bad in (torch.eye(d - 1), torch.ones(d)):
        try:
            ResidualKeyEncoder(d, center=c, projection=bad)
        except ValueError:
            continue
        raise AssertionError("wrong projection shape accepted")
    print("[PASS] projection: identity map = raw keys; wrong shapes refused")


def test_saved_projection_formula_and_linearity():
    if not os.path.exists(NPZ):
        print("[SKIP] no saved GPT-2 projection")
        return
    M, scale = _saved_projection()
    d = M.shape[0]
    g = torch.Generator().manual_seed(1)
    c, z = torch.randn(d, generator=g), torch.randn(7, d, generator=g) * 3
    enc = ResidualKeyEncoder(d, center=c, projection=M, scale=scale)
    assert torch.allclose(enc(z), ((z - c) / scale) @ M, atol=1e-5)
    # context retrieval keeps a running mean of per-token keys: exact only
    # because the map is linear (mean of projections = projection of mean)
    assert torch.allclose(enc(z).mean(0), enc(z.mean(0, keepdim=True))[0], atol=1e-4)
    print(f"[PASS] saved projection ({d}x{d}, scale {scale:.2f}): key = ((z - c) / s) @ M, linear")


def test_loop_retrieves_with_projected_keys():
    if not os.path.exists(NPZ):
        print("[SKIP] no saved GPT-2 projection")
        return
    M, scale = _saved_projection()
    d = M.shape[0]
    g = torch.Generator().manual_seed(2)
    c = torch.randn(d, generator=g)
    enc = ResidualKeyEncoder(d, center=c, projection=M, scale=scale)
    loop = EpTLoop(d_model=d, encoder=enc, retrieval="context", theta_rel=0.5, min_ctx=1)
    texts = [torch.randn(6, d, generator=g) * 2 + c for _ in range(3)]
    ids = [loop.add_belief(enc(t).mean(0).numpy(), f"belief {i}", 0.9, SourceTier.VERIFIED,
                           ContentType.ARCHITECTURE, t_now=0).id for i, t in enumerate(texts)]
    for i, t in enumerate(texts):
        loop.reset_generation()
        loop.step(t[None], t_now=1)  # the loop is fed raw residuals and encodes them itself
        assert [e.id for e in loop.pending_flagged] == [ids[i]], i
    loop.reset_generation()
    print("[PASS] EpTLoop with projected keys retrieves each belief from its own residuals only")


def test_saved_thresholds_come_from_heldout_set():
    path = "results/analysis_heldout_projected.json"
    if not os.path.exists(path):
        print("[SKIP] no projected-key threshold results")
        return
    th = json.load(open(path))
    lo, hi = th["theta_rel_heldout_range"]
    assert lo <= th["theta_rel"] <= hi and th["theta_rel"] < th["contest_min_sim"]
    # the convergence runs must use exactly these values (fit on the 50+50
    # prompt set), never values fit on the convergence facts
    for suf in ("", "_fresh"):
        f = f"results/exp_convergence{suf}_projkeys.json"
        if os.path.exists(f):
            r = json.load(open(f))
            assert r["theta_rel"] == th["theta_rel"] and r["contest_min_sim"] == th["contest_min_sim"], f
    print(f"[PASS] projected thresholds from the 50+50 set (theta_rel {th['theta_rel']:.3f}, "
          f"contest {th['contest_min_sim']:.3f}) are the ones the convergence runs used")


if __name__ == "__main__":
    test_identity_projection_is_raw()
    test_saved_projection_formula_and_linearity()
    test_loop_retrieves_with_projected_keys()
    test_saved_thresholds_come_from_heldout_set()
