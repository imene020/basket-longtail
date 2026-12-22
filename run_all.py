"""Run the bench. `python run_all.py [stage]`; stages: main, newonly, all."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from basket.data import (
    Data, interaction_matrix, load, popularity, split_repeat_new,
)
from basket.evaluate import basket_stats, evaluate
from basket.models import (
    ALS, Blend, CoPurchaseGraph, Popularity, PersonalRecency, PersonalTopK,
)

RES = Path(__file__).resolve().parent / "results"
K = 20
EVAL_USERS = 12_000
MIN_ITEM_COUNT = 20


def basket_item_matrix(hist, n_items: int) -> sp.csr_matrix:
    r, c, k = [], [], 0
    for baskets in hist:
        for b in baskets:
            r.append(np.full(len(b), k, dtype=np.int32))
            c.append(b)
            k += 1
    r = np.concatenate(r)
    c = np.concatenate(c)
    return sp.csr_matrix(
        (np.ones(len(r), dtype=np.float32), (r, c)), shape=(k, n_items)
    )


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    d: Data = load()
    hist, target = d.histories()
    repeats, news = split_repeat_new(hist, target)
    pop = popularity(hist, d.n_items)
    X = interaction_matrix(hist, d.n_items)
    B = basket_item_matrix(hist, d.n_items)
    keep = np.where(pop >= MIN_ITEM_COUNT)[0]
    print(f"  {len(hist):,} customers, {B.shape[0]:,} history baskets, "
          f"{len(keep):,} items in the graph  ({time.time() - t0:.0f}s)")

    out: dict = {
        "data": {
            "customers": len(hist),
            "history_baskets": int(B.shape[0]),
            "order_lines": int(B.nnz),
            "catalogue_items": int(d.n_items),
            "graph_items": int(len(keep)),
            "min_item_count_for_graph": MIN_ITEM_COUNT,
            "k": K,
            "eval_users": EVAL_USERS,
        },
        "baskets": basket_stats(target, repeats, news),
    }
    print("  " + json.dumps(out["baskets"]))

    print("building models ...")
    t = time.time()
    pop_model = Popularity(pop)
    personal = PersonalTopK(X)
    recency = PersonalRecency(hist, d.n_items)
    print(f"    personal models {time.time() - t:.0f}s")
    t = time.time()
    graph = CoPurchaseGraph(B, d.n_items, keep)
    print(f"    co-purchase graph {time.time() - t:.0f}s, "
          f"{graph.S.nnz:,} edges kept")
    t = time.time()
    als = ALS(X, factors=32, iters=6)
    print(f"    ALS {time.time() - t:.0f}s")

    models = [pop_model, personal, recency, graph, als,
              Blend(recency, graph, "personal + graph")]

    if stage in ("main", "all"):
        print("[main] whole next basket")
        out["main"] = {}
        for m in models:
            t = time.time()
            r = evaluate(m, hist, target, repeats, news, pop, k=K,
                         n_users=EVAL_USERS)
            out["main"][m.name] = r
            print(f"  {m.name:28s} recall@{K} {r['recall@k']:.4f}  "
                  f"repeat {r['recall@k_repeat_items']:.4f}  "
                  f"new {r['recall@k_new_items']:.4f}  ({time.time() - t:.0f}s)")

    if stage in ("newonly", "all"):
        print("[discovery] new items only, customer's own items removed")
        out["discovery"] = {}
        for m in models:
            t = time.time()
            r = evaluate(m, hist, target, repeats, news, pop, k=K,
                         n_users=EVAL_USERS, new_only=True)
            out["discovery"][m.name] = r
            print(f"  {m.name:28s} recall@{K} {r['recall@k']:.4f}  "
                  f"precision {r['precision@k']:.4f}  ({time.time() - t:.0f}s)")

    RES.mkdir(exist_ok=True)
    json.dump(out, open(RES / "results.json", "w"), indent=2, default=float)
    print(f"wrote results/results.json  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
