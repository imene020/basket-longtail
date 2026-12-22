"""Loading, user histories and the train/test split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

RES = Path(__file__).resolve().parent.parent / "results"


@dataclass
class Data:
    """Per-user baskets in chronological order, plus the product catalogue."""

    baskets: list[list[np.ndarray]]      # baskets[u] = list of product-id arrays
    user_ids: np.ndarray
    n_items: int
    product_name: np.ndarray
    product_dept: np.ndarray
    dept_name: dict[int, str]

    def histories(self) -> tuple[list[list[np.ndarray]], list[np.ndarray]]:
        """All baskets but the last (history), and the last one (target)."""
        hist = [b[:-1] for b in self.baskets]
        target = [b[-1] for b in self.baskets]
        return hist, target


def load(path: Path | None = None, min_orders: int = 4) -> Data:
    z = np.load(path or (RES / "baskets.npz"), allow_pickle=False)

    order_id = z["order_id"]
    user_id = z["user_id"]
    order_number = z["order_number"]
    line_order = z["line_order"]
    line_product = z["line_product"]

    # Map order -> row, then group line items by order.
    order_sort = np.argsort(order_id, kind="stable")
    sorted_orders = order_id[order_sort]
    pos = np.searchsorted(sorted_orders, line_order)
    ok = (pos < len(sorted_orders)) & (sorted_orders[np.minimum(
        pos, len(sorted_orders) - 1)] == line_order)
    rows = order_sort[pos[ok]]
    prods = line_product[ok]

    # Products are 1..49688; shift to 0-based.
    n_items = int(z["product_id"].max())
    prods = prods - 1

    # Sort line items by (order row), then split.
    line_sort = np.argsort(rows, kind="stable")
    rows_s = rows[line_sort]
    prods_s = prods[line_sort]
    bounds = np.searchsorted(rows_s, np.arange(len(order_id) + 1))
    per_order = [prods_s[bounds[i]:bounds[i + 1]] for i in range(len(order_id))]

    # Group orders by user, in order_number order.
    u_sort = np.lexsort((order_number, user_id))
    uid_s = user_id[u_sort]
    ubounds = np.searchsorted(uid_s, np.unique(uid_s))
    ubounds = np.append(ubounds, len(uid_s))
    users, baskets = [], []
    for i in range(len(ubounds) - 1):
        idx = u_sort[ubounds[i]:ubounds[i + 1]]
        b = [per_order[j] for j in idx]
        b = [x for x in b if len(x) > 0]
        if len(b) >= min_orders:
            users.append(int(uid_s[ubounds[i]]))
            baskets.append(b)

    dept_name = {int(i): str(n) for i, n in zip(z["dept_id"], z["dept_name"])}
    return Data(
        baskets=baskets,
        user_ids=np.asarray(users),
        n_items=n_items,
        product_name=z["product_name"],
        product_dept=z["product_dept"],
        dept_name=dept_name,
    )


def interaction_matrix(hist: list[list[np.ndarray]], n_items: int) -> sp.csr_matrix:
    """User x item counts over the history baskets only."""
    rows, cols = [], []
    for u, baskets in enumerate(hist):
        for b in baskets:
            rows.append(np.full(len(b), u, dtype=np.int32))
            cols.append(b)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    data = np.ones(len(r), dtype=np.float32)
    m = sp.coo_matrix((data, (r, c)), shape=(len(hist), n_items))
    return m.tocsr()


def popularity(hist: list[list[np.ndarray]], n_items: int) -> np.ndarray:
    counts = np.zeros(n_items, dtype=np.int64)
    for baskets in hist:
        for b in baskets:
            np.add.at(counts, b, 1)
    return counts


def split_repeat_new(
    hist: list[list[np.ndarray]], target: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Separate each target basket into items the user has bought before and
    items they have not.

    This is the split the headline metric hides.  A recommender that only
    reminds you of your own staples scores well overall and is worth nothing
    for discovery.
    """
    repeats, news = [], []
    for baskets, t in zip(hist, target):
        seen = np.unique(np.concatenate(baskets)) if baskets else np.array([], int)
        mask = np.isin(t, seen)
        repeats.append(t[mask])
        news.append(t[~mask])
    return repeats, news
