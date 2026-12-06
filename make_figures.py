"""
Figures for the report, from saved results only (CPU, ~30 s).

    python make_figures.py      # writes figures/*.png

  fig_reliability.png   reliability diagrams: binary vs store-only vs store+model P(IK)
  fig_roc.png           ROC curves: does P(IK) rank right answers above wrong ones?
  fig_relevance.png     FOK relevance: best-match cosine, stored vs not stored, with theta_rel
  fig_trust.png         poisoned store: store-path AUROC vs how informative trust tiers are
  fig_nli.png           NLI threshold tuning: recall vs false-verdict rate by threshold
  fig_convergence.png   §4.2 weight trajectories, paper vs revised loop
  fig_architecture.png  the revised confidence path (FOK trigger + combined P(IK))

Inputs: results/triviaqa_*.{jsonl,npz} (via calibration_study.run_split),
results/trust_study.json, results/nli_thresholds.json,
results/exp_convergence*.json. Run trust_study.py and
tune_nli_thresholds.py first if those are missing.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from calibration import auroc, reliability
from calibration_study import load, run_split

# reference palette, first three categorical slots (validated all-pairs, light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
OUT = "figures"
MODELS = (("gpt2", "GPT-2 small"), ("qwen2.5-3b", "Qwen2.5-3B"))
PIKS = (("pik_binary", "Binary (paper)", ORANGE),
        ("pik_store_only", "Store only, graded", AQUA),
        ("pik_graded", "Store + model (revised)", BLUE))

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}")
    plt.close(fig)
    print(f"  {OUT}/{name}")


def roc(conf, y):
    order = np.argsort(-conf, kind="stable")
    y = y[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / (1 - y).sum()])
    return fpr, tpr


def splits():
    out = {}
    for tag, name in MODELS:
        recs, keys, meta = load(tag)
        out[tag] = run_split(recs, keys, split_seed=0, store_seed=1)
    return out


def fig_reliability(R):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    for j, (tag, name) in enumerate(MODELS):
        r, ax, axh = R[tag], axes[0, j], axes[1, j]
        t = r["test"]
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=GRAY)
        ax.text(0.97, 0.90, "perfect", color=INK2, ha="right", fontsize=8, rotation=40)
        edges = np.linspace(0, 1, 11)
        for k, (key, label, col) in enumerate(PIKS):
            rows = reliability(r[key][t], r["sys_ok"][t])
            conf = [x[3] for x in rows]
            acc = [x[4] for x in rows]
            from calibration import ece
            e = ece(r[key][t], r["sys_ok"][t])
            ax.plot(conf, acc, marker="o", ms=5, color=col, label=f"{label}  ECE {e:.3f}")
            axh.hist(r[key][t], bins=edges, histtype="step", lw=1.5, color=col)
        ax.set_title(f"{name} (test half, n={t.size})", fontsize=10, loc="left")
        ax.set_ylabel("Fraction correct")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=8)
        axh.set_xlabel("Confidence P(IK)")
        axh.set_ylabel("Questions")
        axh.set_yscale("log")
    fig.suptitle("Reliability diagrams: a calibrated confidence follows the diagonal",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_reliability.png")


def fig_roc(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (tag, name) in zip(axes, MODELS):
        r = R[tag]
        t = r["test"]
        y = r["sys_ok"][t]
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=GRAY)
        ax.text(0.62, 0.55, "chance", color=INK2, fontsize=8, rotation=40)
        for key, label, col in PIKS:
            c = r[key][t]
            fpr, tpr = roc(c, y)
            ax.plot(fpr, tpr, color=col, label=f"{label}  AUROC {auroc(c[y == 1], c[y == 0]):.2f}")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel("False positive rate (wrong answers ranked confident)")
        ax.set_ylabel("True positive rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("ROC curves of P(IK): ranking right answers above wrong ones (test half)",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_roc.png")


def fig_relevance(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (tag, name) in zip(axes, MODELS):
        r = R[tag]
        t = r["test"]
        st = r["stored"][t]
        s = r["sim"][t]
        bins = np.linspace(min(s.min(), 0), 1, 50)
        ax.hist(s[st], bins=bins, color=BLUE, alpha=0.75, label="belief stored")
        ax.hist(s[~st], bins=bins, color=ORANGE, alpha=0.75, label="nothing stored")
        ax.axvline(r["theta"], color=INK, lw=1.2, ls="--")
        ax.text(r["theta"], ax.get_ylim()[1] * 0.92, f" θ_rel {r['theta']:.2f}", fontsize=8)
        ax.set_title(f"{name}: relevance AUROC {auroc(s[st], s[~st]):.2f}", fontsize=10, loc="left")
        ax.set_xlabel("Best-match cosine at the last prompt token")
        ax.set_ylabel("Test questions")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("FOK trigger: below θ_rel the store has nothing relevant and the model answers alone",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_relevance.png")


def fig_trust():
    js = json.load(open("results/trust_study.json"))
    marks = {"no tiers": "o", "per-source": "s", "self-check": "^",
             "per-source + self-check": "D", "oracle": "*"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (tag, name) in zip(axes, MODELS):
        sw = js[tag]["sweep"]
        x = [sw[k]["tier_auroc"][0] for k in sw]
        y = [sw[k]["store_auroc"][0] for k in sw]
        ax.plot(x, y, color=GRAY, lw=1.5, marker=".", label="oracle tier, flipped at random")
        for s, m in marks.items():
            v = js[tag]["scenarios"][s]
            ax.plot(v["tier_auroc"][0], v["store_auroc"][0], m, ms=9 if m != "*" else 13,
                    color=BLUE, mec="white", mew=1.5, ls="none")
            off = (6, 6) if s == "self-check" else (6, -11)
            ax.annotate(s, (v["tier_auroc"][0], v["store_auroc"][0]), textcoords="offset points",
                        xytext=off, fontsize=8, color=INK2)
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlim(0.45, 1.12)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Store-path P(IK) AUROC\n(right store answer > poisoned one)")
    fig.supxlabel("How well the tier alone flags poisoned beliefs (AUROC; 0.5 = not at all)", fontsize=10)
    fig.suptitle("Poisoned store (20%): realistic trust tiers recover part of the oracle's benefit",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_trust.png")


def fig_nli():
    js = json.load(open("results/nli_thresholds.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, kind, title, (d, t) in ((axes[0], "con", "CONTRADICTION (contests a belief)",
                                     (js["default"][0], js["tuned"][0])),
                                    (axes[1], "ent", "ENTAILMENT (reinforces a belief)",
                                     (js["default"][1], js["tuned"][1]))):
        for cv, ls, setname in ((js["curves_tune"], "-", "tune set"), (js["curves_test"], ":", "held-out set")):
            g = cv["grid"]
            ax.plot(g, cv[f"{kind}_recall"], ls=ls, color=BLUE, label=f"recall, {setname}")
            ax.plot(g, cv[f"{kind}_false"], ls=ls, color=ORANGE, label=f"false-verdict rate, {setname}")
        ax.axvline(d, color=GRAY, lw=1)
        ax.axvline(t, color=INK, lw=1, ls="--")
        ax.text(d, 0.72, "default ", fontsize=8, color=INK2, ha="right")
        ax.text(t, 0.66, " tuned", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Threshold on the NLI probability")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("NLI thresholds: 0.93 halves false contests; no entailment threshold lifts recall",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_nli.png")


def fig_convergence():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (fn, title) in zip(axes, (("exp_convergence", "Original fact set"),
                                      ("exp_convergence_fresh", "Fresh (held-out) fact set"))):
        S = json.load(open(f"results/{fn}.json"))["summaries"]
        t = np.arange(4)
        for cfg, ls, lab in (("paper", ":", "paper as written"),
                             ("revised, both + gate", "-", "revised")):
            s = S[cfg]
            ax.plot(t, s["A_weff"], ls=ls, color=ORANGE, marker="o", ms=5,
                    label=f"old belief A, {lab}")
            ax.plot(t, s["succ_weff"], ls=ls, color=BLUE, marker="o", ms=5,
                    label=f"correction B, {lab}")
        ax.text(1.6, 0.5, "probe answers with the correction:\n"
                f"paper {S['paper']['switch_reach'][-1]:.0%},  revised {S['revised, both + gate']['switch_reach'][-1]:.0%}",
                fontsize=8, color=INK2)
        ax.set_xticks(t, ["t0", "turn 1", "turn 2", "turn 3"])
        ax.set_title(title, fontsize=10, loc="left")
    axes[0].set_ylabel("Mean effective weight")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Belief convergence: the correction must overtake the old belief to win retrieval",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_convergence.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#f4f4f4", edge=GRAY, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8,
                fontweight="bold" if bold else "normal", color=INK)

    def arrow(x0, y0, x1, y1, text=None, dx=0, dy=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                     color=INK2, lw=1.1))
        if text:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, fontsize=7.5, color=INK2, ha="center")

    box(1, 40, 13, 8, "Prompt\n(question)")
    box(19, 40, 18, 8, "Frozen LM\nresidual stream\n(GPT-2 L8 / Qwen L24)")
    box(42, 40, 24, 8, "Concept key\nmean hidden state − centre\n(optional trained map)")
    box(71, 40, 28, 8, "Belief Store\ncosine top-1 (trust / lineage)\nweff = w · trust · decay")
    arrow(14.5, 44, 18.5, 44)
    arrow(37.5, 44, 41.5, 44)
    arrow(66.5, 44, 70.5, 44)

    box(70, 27, 24, 7, "FOK trigger\nbest cosine ≥ θ_rel ?", fill="#eaf2fc", edge=BLUE, bold=True)
    arrow(85, 39.5, 82, 34.5, "sim, weff", dx=6, dy=0)
    box(42, 27, 22, 7, "FOK path\nmodel answers alone (p_lm)")
    box(70, 14, 24, 7, "Store path\nanswer = retrieved belief")
    arrow(69.5, 30.5, 64.5, 30.5, "no", dy=0.8)
    arrow(82, 26.5, 82, 21.5, "yes", dx=2.5, dy=-0.5)

    box(6, 10, 30, 15, "Combined P(IK)  (CombinedPIK)\n\nstore path:  σ(a·cos + b·log weff + c)\n"
        "FOK path:    σ(a'·logit p_lm + c')\n\nfit on a calibration split, used by\n"
        "EpTLoop.answer_confidence()", fill="#eaf2fc", edge=BLUE)
    arrow(41.5, 30.5, 36.5, 22, "p_lm", dx=-1, dy=1)
    arrow(69.5, 16, 36.5, 16, "cos, weff", dy=0.8)
    box(6, 30.5, 30, 6, "Paper (§3.4): P(IK) = weff or 0\nstore only → misses what the LM knows",
        fill="#fdf0e9", edge=ORANGE)
    ax.text(21, 27.6, "revised to ↓", ha="center", fontsize=8, color=INK2)

    box(6, 1, 93, 5.5, "After generation: NLI (DeBERTa, contradiction ≥ 0.93) → reinforce / contest / "
        "supersede; RIF on close competitors only", fill="#ffffff")
    ax.text(1, 52, "EpstLoop: revised confidence mechanism", fontsize=11, color=INK, fontweight="bold")
    save(fig, "fig_architecture.png")


def main():
    print("writing figures:")
    R = splits()
    fig_reliability(R)
    fig_roc(R)
    fig_relevance(R)
    fig_trust()
    fig_nli()
    fig_convergence()
    fig_architecture()


if __name__ == "__main__":
    main()
