"""Recommenders, from the trivial baseline upwards.

Every model exposes `score(u)` returning a dense score vector over items for
user u, built only from that user's history and from training-set statistics.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Popularity:
    """Global best-sellers. The floor any method must clear."""

    name = "global popularity"

    def __init__(self, counts: np.ndarray) -> None:
        self.scores = counts.astype(np.float32)

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        return self.scores


class PersonalTopK:
    """What this customer buys most often.

    On repeat-heavy data this is not a baseline so much as the thing to beat,
    and most published gains do not beat it.
    """

    name = "personal frequency"

    def __init__(self, X: sp.csr_matrix) -> None:
        self.X = X.tocsr()

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        row = self.X[u]
        out = np.zeros(self.X.shape[1], dtype=np.float32)
        out[row.indices] = row.data
        return out


class PersonalRecency(PersonalTopK):
    """Personal frequency with a recency weight over baskets."""

    name = "personal frequency + recency"

    def __init__(self, hist: list[list[np.ndarray]], n_items: int,
                 half_life: float = 5.0) -> None:
        self.n_items = n_items
        self.weights: list[tuple[np.ndarray, np.ndarray]] = []
        for baskets in hist:
            acc: dict[int, float] = {}
            n = len(baskets)
            for i, b in enumerate(baskets):
                w = 0.5 ** ((n - 1 - i) / half_life)
                for p in b:
                    acc[int(p)] = acc.get(int(p), 0.0) + w
            if acc:
                items = np.fromiter(acc.keys(), dtype=np.int32, count=len(acc))
                vals = np.fromiter(acc.values(), dtype=np.float32, count=len(acc))
            else:
                items = np.array([], dtype=np.int32)
                vals = np.array([], dtype=np.float32)
            self.weights.append((items, vals))

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_items, dtype=np.float32)
        items, vals = self.weights[u]
        out[items] = vals
        return out


class CoPurchaseGraph:
    """Item-item recommendation over the co-purchase graph.

    The graph is built from training baskets only: an edge weight is the number
    of baskets containing both items, normalised so that popular items do not
    dominate every neighbourhood (cosine on the basket-incidence matrix).
    """

    name = "co-purchase graph"

    def __init__(self, B: sp.csr_matrix, n_items: int, keep: np.ndarray,
                 topk: int = 200, alpha: float = 0.5) -> None:
        # B is basket x item, binary.  `keep` restricts the graph to items with
        # enough purchases for a co-occurrence count to mean anything; the rest
        # score zero and fall back to whatever else the caller blends in.
        self.keep = keep
        self.inv_keep = -np.ones(n_items, dtype=np.int32)
        self.inv_keep[keep] = np.arange(len(keep), dtype=np.int32)
        Bk = B[:, keep].tocsc().astype(np.float32)
        counts = np.asarray(Bk.sum(axis=0)).ravel()
        self.counts = counts
        norm = np.power(np.maximum(counts, 1.0), alpha)
        S = (Bk.T @ Bk).tocsr()
        S.setdiag(0.0)
        S.eliminate_zeros()
        # Cosine-like normalisation, then keep the top-k neighbours per item.
        inv = sp.diags((1.0 / norm).astype(np.float32))
        S = (inv @ S @ inv).tocsr()
        self.S = _prune_rows(S, topk)
        self.n_items = n_items

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_items, dtype=np.float32)
        if len(history) == 0:
            return out
        items, counts = np.unique(history, return_counts=True)
        local = self.inv_keep[items]
        m = local >= 0
        if not m.any():
            return out
        v = sp.csr_matrix(
            (counts[m].astype(np.float32),
             (np.zeros(int(m.sum())), local[m])),
            shape=(1, len(self.keep)),
        )
        out[self.keep] = np.asarray((v @ self.S).todense()).ravel()
        return out


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren & Volinsky)."""

    name = "implicit ALS"

    def __init__(self, X: sp.csr_matrix, factors: int = 32, reg: float = 0.05,
                 alpha: float = 20.0, iters: int = 8, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        n_users, n_items = X.shape
        self.U = rng.normal(0, 0.01, (n_users, factors)).astype(np.float32)
        self.V = rng.normal(0, 0.01, (n_items, factors)).astype(np.float32)
        C = X.copy()
        C.data = 1.0 + alpha * np.log1p(C.data)
        Ct = C.T.tocsr()
        for _ in range(iters):
            self.U = _als_step(C, self.V, reg)
            self.V = _als_step(Ct, self.U, reg)
        self.n_items = n_items

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        return self.V @ self.U[u]


def _als_step(C: sp.csr_matrix, Y: np.ndarray, reg: float) -> np.ndarray:
    f = Y.shape[1]
    YtY = Y.T @ Y
    out = np.zeros((C.shape[0], f), dtype=np.float32)
    eye = np.eye(f, dtype=np.float32) * reg
    indptr, indices, data = C.indptr, C.indices, C.data
    for i in range(C.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            continue
        idx = indices[s:e]
        c = data[s:e]
        Yi = Y[idx]
        A = YtY + (Yi.T * (c - 1.0)) @ Yi + eye
        b = (Yi.T * c).sum(axis=1)
        out[i] = np.linalg.solve(A, b)
    return out


def _prune_rows(S: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep only the k largest entries in each row."""
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        s, e = S.indptr[i], S.indptr[i + 1]
        if e - s == 0:
            continue
        idx = S.indices[s:e]
        v = S.data[s:e]
        if len(v) > k:
            top = np.argpartition(-v, k)[:k]
            idx, v = idx[top], v[top]
        rows.append(np.full(len(idx), i, dtype=np.int32))
        cols.append(idx)
        vals.append(v)
    if not vals:
        # No co-occurrences survived: every item stands alone.
        return sp.csr_matrix(S.shape, dtype=np.float32)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=S.shape,
    )


class Blend:
    """Personal history first, then the graph for everything else.

    The ordering is the point: a production recommender almost always puts the
    customer's own staples on top, and whatever else it does is judged on what
    is left.
    """

    def __init__(self, personal, other, name: str) -> None:
        self.personal = personal
        self.other = other
        self.name = name

    def score(self, u: int, history: np.ndarray) -> np.ndarray:
        p = self.personal.score(u, history)
        o = self.other.score(u, history)
        o = o / (o.max() + 1e-9)
        return p + o * 0.999   # any personal item outranks any new one
