"""
Richer concept keys: a SUBJECT part next to the whole-sentence average.

Why (exp_convergence.py --data cf200): the sentence-average key is dominated
by the sentence pattern. "The headquarters of Lenovo is in Beijing." and
"The headquarters of Annick Press is in Toronto." score cosine 0.86 -- above
every threshold -- because the shared words outnumber the names, and GPT-2
reads left to right, so the shared opening words have IDENTICAL vectors in
both sentences. The vector at the subject's last token ("Lenovo") carries
what the model knows about the subject (Meng et al., 2022, ROME), and
because GPT-2 never looks ahead it cannot see the object ("Beijing"): the
same subject with a different object keeps the same subject vector.

Subject finding is automatic, never given by the dataset:
    the subject = the first run of capitalised words (names may contain
    lower-case joiners like "of", "de" and digits like "Nokia 1100"),
    skipping sentence-opening words that are not names ("The", "In",
    "What", ...). If no capitalised run exists the subject part falls back
    to the whole-sentence average.

    find_subject("The headquarters of Lenovo is in Beijing.") -> "Lenovo"
    find_subject("Where is Bank of America headquartered?")   -> "Bank of America"
"""

from __future__ import annotations

import re

import numpy as np
import torch

OPENERS = {
    "The", "A", "An", "In", "On", "At", "Of", "For", "From", "By", "To", "With", "As",
    "What", "Which", "Who", "Whom", "Whose", "Where", "When", "Why", "How",
    "Is", "Was", "Are", "Were", "Did", "Does", "Do", "Can",
    "My", "Our", "Your", "His", "Her", "Their", "Its", "It", "This", "That", "These",
    "Those", "There", "Every", "Each", "Some", "Many", "Most", "All", "Tourists", "People",
}
JOINERS = {"of", "de", "del", "della", "da", "do", "dos", "das", "du", "des", "la", "le", "les",
           "von", "van", "der", "den", "the", "and", "&", "y", "e", "di", "al", "el", "bin", "ibn"}
WORD = re.compile(r"[\w'’.\-]+", re.UNICODE)


def _is_cap(w: str) -> bool:
    return w[:1].isupper() or w[:1].isdigit()


def find_subject(text: str) -> tuple[int, int] | None:
    """(start, end) character span of the subject, or None."""
    words = [(m.group(0).rstrip("."), m.start()) for m in WORD.finditer(text)]
    words = [(w, s) for w, s in words if w]
    i = 0
    while i < len(words):
        w, s = words[i]
        if _is_cap(w) and w not in OPENERS:
            j = i
            while j + 1 < len(words):
                nxt = words[j + 1][0]
                if _is_cap(nxt):
                    j += 1
                elif nxt in JOINERS and j + 2 < len(words) and _is_cap(words[j + 2][0]):
                    j += 2
                else:
                    break
            # strip a possessive "'s"
            end_w, end_s = words[j]
            end = end_s + len(end_w)
            if end_w.endswith(("'s", "’s")):
                end -= 2
            return s, end
        i += 1
    return None


def subject_text(text: str) -> str | None:
    sp = find_subject(text)
    return None if sp is None else text[sp[0]:sp[1]]


@torch.no_grad()
def encode_parts(lm, enc, texts: list[str], bs: int = 32, keep_tokens: bool = False):
    """Per text: the sentence-average key (as lm.concept_key) and the subject
    part (the encoded vector at the subject's last token). Batched, right
    padded (GPT-2 is causal, so padding cannot change real positions).

    Returns dict of numpy arrays: mean (n, d), subj (n, d), has_subj (n,),
    and, with keep_tokens, a list of per-token code arrays (S_i, d)."""
    tok = lm.tokenizer
    d = lm.d_model
    n = len(texts)
    mean = np.zeros((n, d), np.float32)
    subj = np.zeros((n, d), np.float32)
    has = np.zeros(n, bool)
    toks = [] if keep_tokens else None
    for s0 in range(0, n, bs):
        batch = texts[s0:s0 + bs]
        encs = [tok(t, return_offsets_mapping=True) for t in batch]
        ids = [[lm.bos_id] + e["input_ids"] for e in encs]
        m = max(map(len, ids))
        x = torch.full((len(ids), m), lm.bos_id, dtype=torch.long, device=lm.device)
        mask = torch.zeros((len(ids), m), dtype=torch.long, device=lm.device)
        for i, q in enumerate(ids):
            x[i, :len(q)] = torch.tensor(q, device=lm.device)
            mask[i, :len(q)] = 1
        h = lm.model(x, attention_mask=mask, output_hidden_states=True).hidden_states[lm.layer]
        for i, (t, e) in enumerate(zip(batch, encs)):
            L = len(e["input_ids"])
            c = enc(lm.center(h[i, 1:1 + L]).to(enc.device)).float().cpu().numpy()  # drop BOS
            mean[s0 + i] = c.mean(0)
            sp = find_subject(t)
            j = None
            if sp is not None:
                over = [k for k, (a, b) in enumerate(e["offset_mapping"]) if a < sp[1] and b > sp[0]]
                j = over[-1] if over else None
            if j is not None:
                subj[s0 + i] = c[j]
                has[s0 + i] = True
            else:
                subj[s0 + i] = c.mean(0)
            if keep_tokens:
                toks.append(c.astype(np.float16))
    out = {"mean": mean, "subj": subj, "has_subj": has}
    if keep_tokens:
        out["tokens"] = toks
    return out
