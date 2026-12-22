"""Metrics, and the breakdowns the headline metric hides."""
from __future__ import annotations

import numpy as np


def topk(scores: np.ndarray, k: int, exclude: np.ndarray | None = None) -> np.ndarray:
    s = scores
    if exclude is not None and len(exclude):
        s = s.copy()
        s[exclude] = -np.inf
    if k >= len(s):
        return np.argsort(-s)
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])]


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    if len(truth) == 0:
        return np.nan
    return float(np.isin(truth, pred).sum()) / len(truth)


def precision_at_k(pred: np.ndarray, truth: np.ndarray, k: int) -> float:
    if k == 0:
        return np.nan
    return float(np.isin(pred, truth).sum()) / k


def evaluate(
    model,
    hist: list[list[np.ndarray]],
    target: list[np.ndarray],
    repeats: list[np.ndarray],
    news: list[np.ndarray],
    popularity: np.ndarray,
    k: int = 20,
    n_users: int | None = None,
    new_only: bool = False,
) -> dict:
    """Recall and precision at k, overall and split by repeat vs new.

    With `new_only`, items the user has already bought are removed from the
    recommendation list before scoring, which is how a discovery slot actually
    works -- you do not fill it with the customer's own milk.
    """
    n = len(hist) if n_users is None else min(n_users, len(hist))
    deciles = _popularity_deciles(popularity)

    agg = {"recall": [], "precision": [], "recall_repeat": [],
           "recall_new": [], "hits_by_decile": np.zeros(10),
           "truth_by_decile": np.zeros(10)}

    for u in range(n):
        seen = np.unique(np.concatenate(hist[u])) if hist[u] else np.array([], int)
        s = model.score(u, seen)
        pred = topk(s, k, exclude=seen if new_only else None)

        truth = news[u] if new_only else target[u]
        agg["recall"].append(recall_at_k(pred, truth))
        agg["precision"].append(precision_at_k(pred, truth, k))
        if not new_only:
            agg["recall_repeat"].append(recall_at_k(pred, repeats[u]))
            agg["recall_new"].append(recall_at_k(pred, news[u]))

        if len(truth):
            d = deciles[truth]
            hit = np.isin(truth, pred)
            np.add.at(agg["truth_by_decile"], d, 1)
            np.add.at(agg["hits_by_decile"], d, hit.astype(float))

    out = {
        "recall@k": float(np.nanmean(agg["recall"])),
        "precision@k": float(np.nanmean(agg["precision"])),
        "k": k,
        "users": n,
    }
    if not new_only:
        out["recall@k_repeat_items"] = float(np.nanmean(agg["recall_repeat"]))
        out["recall@k_new_items"] = float(np.nanmean(agg["recall_new"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["recall_by_popularity_decile"] = list(
            np.where(agg["truth_by_decile"] > 0,
                     agg["hits_by_decile"] / np.maximum(agg["truth_by_decile"], 1),
                     np.nan)
        )
    return out


def _popularity_deciles(counts: np.ndarray) -> np.ndarray:
    """Decile 0 = rarest items, 9 = best-sellers."""
    order = np.argsort(counts)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    return np.minimum((ranks * 10) // len(order), 9).astype(np.int8)


def basket_stats(target, repeats, news) -> dict:
    sizes = np.array([len(t) for t in target])
    rep = np.array([len(r) for r in repeats])
    new = np.array([len(n) for n in news])
    total = max(sizes.sum(), 1)
    return {
        "mean_basket_size": float(sizes.mean()),
        "share_of_items_already_bought_by_that_customer": float(rep.sum() / total),
        "share_of_items_new_to_that_customer": float(new.sum() / total),
        "baskets_with_no_new_item": float((new == 0).mean()),
    }
