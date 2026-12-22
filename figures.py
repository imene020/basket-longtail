"""Figures from results/results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
INK = "#1b1b1b"
ACCENT = "#1f6f8b"
WARN = "#b5543a"
MUTED = "#9aa5ad"

ORDER = ["global popularity", "personal frequency",
         "personal frequency + recency", "co-purchase graph",
         "implicit ALS", "personal + graph"]
SHORT = {"global popularity": "popularity", "personal frequency": "personal",
         "personal frequency + recency": "personal\n+ recency",
         "co-purchase graph": "co-purchase\ngraph",
         "implicit ALS": "ALS", "personal + graph": "personal\n+ graph"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.title.set_color(INK)
    ax.yaxis.label.set_color(INK)


def fig_inversion(d):
    main = d["main"]
    disc = d["discovery"]
    names = [n for n in ORDER if n in main]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=150)

    ax = axes[0]
    vals = [main[n]["recall@k"] for n in names]
    bars = ax.bar(range(len(names)), vals,
                  color=[ACCENT if v == max(vals) else MUTED for v in vals])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("recall@20")
    ax.set_title("The whole next basket\n(what gets reported)", fontsize=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                ha="center", fontsize=8, color=INK)
    style(ax)

    ax = axes[1]
    vals = [disc[n]["recall@k"] for n in names]
    bars = ax.bar(range(len(names)), vals,
                  color=[WARN if v == max(vals) else MUTED for v in vals])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("recall@20")
    ax.set_title("Items the customer has never bought\n(what the slot is for)",
                 fontsize=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}",
                ha="center", fontsize=8, color=INK)
    style(ax)

    fig.suptitle("Same models, opposite rankings", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(RES / "inversion.png")
    plt.close(fig)


def fig_repeat_split(d):
    main = d["main"]
    names = [n for n in ORDER if n in main]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=150)
    rep = [main[n]["recall@k_repeat_items"] for n in names]
    new = [main[n]["recall@k_new_items"] for n in names]
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], rep, 0.4, label="items bought before",
           color=ACCENT)
    ax.bar([i + 0.2 for i in x], new, 0.4, label="items never bought",
           color=WARN)
    ax.set_xticks(list(x))
    ax.set_xticklabels([SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("recall@20")
    ax.set_title("Where the headline number comes from")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "repeat_vs_new.png")
    plt.close(fig)


def fig_longtail(d):
    disc = d["discovery"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    for name, colour in (("global popularity", MUTED),
                         ("implicit ALS", ACCENT),
                         ("co-purchase graph", WARN)):
        if name not in disc:
            continue
        v = disc[name]["recall_by_popularity_decile"]
        ax.plot(range(10), [0 if x != x else x for x in v], "o-",
                color=colour, label=name)
    ax.set_xticks(range(10))
    ax.set_xlabel("item popularity decile  (0 = rarest, 9 = best-sellers)")
    ax.set_ylabel("recall@20 on new items")
    ax.set_title("Every method's gain lives in the best-seller decile")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "long_tail.png")
    plt.close(fig)


if __name__ == "__main__":
    d = json.load(open(RES / "results.json"))
    for fn in (fig_inversion, fig_repeat_split, fig_longtail):
        fn(d)
        print(f"  {fn.__name__}")
