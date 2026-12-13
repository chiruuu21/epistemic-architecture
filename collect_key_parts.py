"""
Collect sentence-average and subject-token vectors for every sentence the
CounterFact key experiments use, so they can run on a laptop for any model.
GPU step (Colab T4):

    python collect_key_parts.py --model Qwen/Qwen2.5-3B --tag qwen2.5-3b
        -> data/key_parts_qwen2.5-3b.npz  (~15-20 min on a T4)

Then, on the laptop:
    python key_variants.py --tag qwen2.5-3b
    python exp_convergence.py --model qwen2.5-3b --data cf200 --keys hard [--rule-c]

WHAT IS SAVED (per unique sentence, float16, NOT centred)
  mean      average over the sentence's tokens of the hidden state entering
            block `layer` (two thirds of the way through, as everywhere else)
  subj      the hidden state at the subject's last token (key_parts.py finds
            the subject automatically); the mean when no subject is found
  has_subj  whether a subject was found
  center    the CENTRE, fixed before any run: the average of the TRAIN
            sentences' mean vectors (key_variants.train_pairs). GPT-2 uses
            the SAE's b_dec, which Qwen does not have. TEST and CAL sentences
            never enter it.

Sentences: key_variants.bench_sets() (500-topic TEST, 200-topic CAL, TRAIN),
the 200-topic set exp_convergence.py --data cf200 uses, and the two
hand-written convergence sets. All built from seeds, so the laptop rebuilds
exactly the same lists.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from collect_triviaqa import pick_device
from key_parts import encode_parts


class HFModel:
    """The attributes key_parts.encode_parts reads, for any HF causal LM."""

    def __init__(self, name: str, layer: int | None, dtype: str, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dt = {"float16": torch.float16, "float32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dt).to(device).eval()
        n = self.model.config.num_hidden_layers
        self.layer = round(2 * n / 3) if layer is None else layer
        self.d_model = self.model.config.hidden_size
        # a start token to drop, as GPT-2's BOS (Qwen2.5 has no BOS: use EOS)
        self.bos_id = self.tokenizer.bos_token_id
        if self.bos_id is None:
            self.bos_id = self.tokenizer.eos_token_id

    @staticmethod
    def center(x):
        if not torch.isfinite(x).all():
            raise FloatingPointError("non-finite hidden states: rerun with --dtype float32")
        return x


class Identity(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, z):
        return z


def all_texts():
    from key_variants import bench_sets, queries
    from convergence_data_counterfact import build
    import convergence_data as d0
    import convergence_data_fresh as d1

    test, cal, tr = bench_sets()
    train = [s for subs in tr.values() for sents in subs for s in sents]
    other = []
    for A, C, U in (test, cal, build(200, seed=0), (d0.CONTRADICTED, d0.CONSISTENT, d0.UNRELATED),
                    (d1.CONTRADICTED, d1.CONSISTENT, d1.UNRELATED)):
        beliefs, q, _, _ = queries(A, C, U)
        other += beliefs + q
    return train, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    device = pick_device()
    lm = HFModel(args.model, args.layer, args.dtype, device)
    train, other = all_texts()
    texts = list(dict.fromkeys(train + other))  # unique, order kept
    print(f"{len(texts)} sentences ({len(set(train))} train), layer {lm.layer}, d {lm.d_model}, {device}")
    out = encode_parts(lm, Identity(device), texts, bs=args.bs)
    pos = {t: i for i, t in enumerate(texts)}
    center = out["mean"][[pos[t] for t in dict.fromkeys(train)]].mean(0)
    meta = {"model": args.model, "layer": lm.layer, "d": lm.d_model, "dtype": args.dtype,
            "center": "average of TRAIN sentence means (collect_key_parts.py)",
            "n": len(texts), "subject_found": float(out["has_subj"].mean()),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
            "seconds": round(time.time() - t0, 1)}
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(f"data/key_parts_{args.tag}.npz", texts=json.dumps(texts),
                        mean=out["mean"].astype(np.float16), subj=out["subj"].astype(np.float16),
                        has_subj=out["has_subj"], center=center.astype(np.float32),
                        meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
