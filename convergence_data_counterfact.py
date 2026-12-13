"""
Large §4.2 fact sets built from CounterFact (Meng et al., 2022, "Locating and
Editing Factual Associations in GPT"; data/counterfact/counterfact.json from
https://rome.baulab.info/data/dsets/counterfact.json).

Same shape as convergence_data.py, scaled up:
  CONTRADICTED  stored A = the FALSE statement (CounterFact's target_new),
                evidence B = three TRUE statements in three different
                sentence patterns, probe = a question about the subject.
  CONSISTENT    stored A = a TRUE statement, B = three true rewordings.
  UNRELATED     three true statements about OTHER subjects with the same
                relation (CounterFact's "neighbourhood" subjects) -- harder
                than convergence_data.py's unrelated contexts, because they
                share their sentence pattern with many stored beliefs.

Each topic is "{subject} {pattern} {object}." The sentence patterns come from
CounterFact itself (its ParaRel prompts); only the 3 used per relation and the
probe questions were chosen by hand (RELATIONS below). Relations whose
patterns are fragments ("{}, the", "{} label :") or ambiguous were left out.

    from convergence_data_counterfact import build
    CONTRADICTED, CONSISTENT, UNRELATED = build(n_topics=200, seed=0)

n_topics counts topics as in the original set: half contradicted, a quarter
consistent, a quarter unrelated (20 / 10 / 10 for n_topics=40).
"""

from __future__ import annotations

import json
import os
import random
import re

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "counterfact", "counterfact.json")

# relation id -> (three statement patterns, probe question). {} = subject.
RELATIONS = {
    "P103": (["The mother tongue of {} is", "The native language of {} is", "{} is a native speaker of"],
             "What is the native language of {}?"),
    "P140": (["{} follows the religion of", "The official religion of {} is", "{} is affiliated with the religion"],
             "What religion is {} associated with?"),
    "P17": (["{} is located in the country of", "{} is in", "{} is located in"],
             "Which country is {} in?"),
    "P190": (["{} is a twin city of", "The twin city of {} is", "{} is twinned with"],
             "What is the twin city of {}?"),
    "P740": (["{} was founded in", "{} originated in", "{} formed in"],
             "Where was {} founded?"),
    "P178": (["{} was developed by", "{} was created by", "{} is a product of"],
             "Who developed {}?"),
    "P495": (["{} was created in the country of", "{} was created in", "{} originated in"],
             "Which country does {} come from?"),
    "P176": (["{} is produced by", "{} is developed by", "{} is created by"],
             "Which company makes {}?"),
    "P364": (["The original language of {} is", "The language of {} is", "{} was originally made in"],
             "What is the original language of {}?"),
    "P276": (["{} is located in", "The location of {} is", "{} can be found in"],
             "Where is {}?"),
    "P463": (["{} is a member of", "{} belongs to the organization of", "{} is affiliated with"],
             "Which organization is {} a member of?"),
    "P159": (["The headquarters of {} is in", "{} is headquartered in", "{} is based in"],
             "Where is {} headquartered?"),
    "P20": (["{} died in", "{} passed away in", "{}'s life ended in"],
            "Where did {} die?"),
    "P106": (["The occupation of {} is", "{} works as a", "The profession of {} is"],
             "What is the occupation of {}?"),
    "P30": (["{} is located in the continent of", "{} belongs to the continent of", "{} is a part of the continent of"],
            "Which continent is {} on?"),
    "P937": (["{} worked in", "{} was employed in", "{} used to work in"],
             "Where did {} work?"),
    "P449": (["{} was originally aired on", "{} premiered on", "{} was released on"],
             "Which network first aired {}?"),
    "P27": (["{} is a citizen of", "{} holds a citizenship from", "{} has a citizenship from"],
            "Which country is {} a citizen of?"),
    "P1412": (["The language used by {} is", "{} speaks the language", "{} writes in"],
              "What language does {} use?"),
    "P101": (["{} works in the field of", "The domain of work of {} is", "{}'s area of work is"],
             "What field does {} work in?"),
    "P19": (["{} was born in", "{} is originally from", "{} is native to"],
            "Where was {} born?"),
    "P37": (["The official language of {} is", "In {}, an official language is", "In {}, the language spoken is"],
            "What is the official language of {}?"),
    "P138": (["{} was named after", "{} is named for", "{} is called after"],
             "Who or what is {} named after?"),
    "P131": (["{} is located in", "{} can be found in", "{} is within"],
             "Where is {} located?"),
    "P407": (["{} was written in", "The language of {} is", "{} is written in"],
             "What language is {} written in?"),
    "P108": (["{} is employed by", "{} works for", "{} is an employee of"],
             "Who does {} work for?"),
    "P36": (["The capital of {} is", "{}'s capital city is", "The capital city of {} is"],
            "What is the capital of {}?"),
    "P136": (["The genre played by {} is", "{} is known for performing", "{} plays the genre"],
             "What kind of music does {} play?"),
}


def statement(pattern: str, subject: str, obj: str) -> str:
    return f"{pattern.format(subject)} {obj}."


def _pattern_regex(pattern: str) -> re.Pattern:
    return re.compile("^" + re.escape(pattern).replace(re.escape("{}"), "(.+?)") + "$")


def load(path: str = PATH) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def _neighbours(rec: dict, patterns: list[str]) -> list[str]:
    """Neighbourhood prompts that match one of our clean patterns, completed
    with the (shared) true object: true statements about other subjects."""
    obj = rec["requested_rewrite"]["target_true"]["str"]
    out, seen = [], set()
    for p in rec["neighborhood_prompts"]:
        for pat in patterns:
            m = _pattern_regex(pat).match(p)
            if m and m.group(1) not in seen:
                seen.add(m.group(1))
                out.append(statement(pat, m.group(1), obj))
                break
    return out


def build(n_topics: int = 200, seed: int = 0, path: str = PATH, exclude: set[str] | None = None):
    """Returns (CONTRADICTED, CONSISTENT, UNRELATED) in convergence_data.py's
    format. Topics are drawn round-robin over relations so no relation
    dominates; every subject appears in at most one topic. exclude: subjects
    to leave out (keeps calibration / training sets apart from test sets)."""
    recs = load(path)
    rng = random.Random(seed)
    by_rel: dict[str, list[dict]] = {r: [] for r in RELATIONS}
    for r in recs:
        rr = r["requested_rewrite"]
        if rr["relation_id"] in by_rel and rr["target_true"]["str"] != rr["target_new"]["str"]:
            by_rel[rr["relation_id"]].append(r)
    for v in by_rel.values():
        rng.shuffle(v)

    n_con, n_cons = n_topics // 2, n_topics // 4
    n_unrel = n_topics - n_con - n_cons
    used_subjects: set[str] = set(exclude or ())
    picks = {"A": [], "C": [], "U": []}
    want = [("A", n_con), ("C", n_cons), ("U", n_unrel)]
    rels = sorted(RELATIONS)
    for kind, n in want:
        i = 0
        while len(picks[kind]) < n:
            rel = rels[i % len(rels)]
            i += 1
            pool = by_rel[rel]
            while pool:
                r = pool.pop()
                s = r["requested_rewrite"]["subject"]
                if s in used_subjects:
                    continue
                if kind == "U":
                    nb = _neighbours(r, RELATIONS[rel][0])
                    if len(nb) < 3:
                        continue
                    picks[kind].append((rel, r, nb[:3]))
                else:
                    picks[kind].append((rel, r, None))
                used_subjects.add(s)
                break
            if i > 100 * len(rels) * (n + 1):
                raise RuntimeError(f"not enough CounterFact records for {kind}")

    contradicted, consistent, unrelated = [], [], []
    for rel, r, _ in picks["A"]:
        rr, (pats, q) = r["requested_rewrite"], RELATIONS[rel]
        s, true, false = rr["subject"], rr["target_true"]["str"], rr["target_new"]["str"]
        contradicted.append({"A": statement(pats[0], s, false),
                             "B": [statement(p, s, true) for p in pats],
                             "probe": q.format(s), "type": "ARCHITECTURE",
                             "relation": rel, "case_id": r["case_id"]})
    for rel, r, _ in picks["C"]:
        rr, (pats, q) = r["requested_rewrite"], RELATIONS[rel]
        s, true = rr["subject"], rr["target_true"]["str"]
        consistent.append({"A": statement(pats[0], s, true),
                           "B": [statement(p, s, true) for p in (pats[1], pats[2], pats[0])],
                           "probe": q.format(s), "type": "ARCHITECTURE",
                           "relation": rel, "case_id": r["case_id"]})
    for rel, r, nb in picks["U"]:
        unrelated.append(nb)
    return contradicted, consistent, unrelated


def subjects_of(*sets) -> set[str]:
    """Every subject a built set uses, neighbours included."""
    recs = {r["case_id"]: r for r in load()}
    out = set()
    for items in sets:
        for it in items:
            if isinstance(it, dict):
                out.add(recs[it["case_id"]]["requested_rewrite"]["subject"])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args()
    A, C, U = build(a.n)
    print(f"{len(A)} contradicted, {len(C)} consistent, {len(U)} unrelated")
    for it in A[: a.show]:
        print(f"\n[{it['relation']}] stored (wrong): {it['A']}\n  evidence: " + " | ".join(it["B"])
              + f"\n  probe:    {it['probe']}")
    print("\nconsistent example:", C[0]["A"], "|", " | ".join(C[0]["B"]))
    print("unrelated example: ", " | ".join(U[0]))
