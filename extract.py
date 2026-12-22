"""Download the Instacart Market Basket data and build a compact next-basket set.

Instacart "The Instacart Online Grocery Shopping Dataset 2017", via the Hugging
Face mirror attik/Instacart-Market-Basket-Analysis: 3.2M real grocery orders
from ~200k anonymised customers, 49,688 products, ~32M order lines.

Writes results/baskets.npz and results/meta.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.csv as pacsv
from huggingface_hub import hf_hub_download

REPO = "attik/Instacart-Market-Basket-Analysis"
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data_raw"
RES = ROOT / "results"

N_USERS = 60_000          # sampled customers, for a run that fits in memory
SEED = 20261222


def fetch(name: str) -> Path:
    return Path(hf_hub_download(REPO, name, repo_type="dataset",
                                local_dir=str(RAW)))


def read(name: str, columns: list[str]):
    path = fetch(name)
    tbl = pacsv.read_csv(
        path,
        convert_options=pacsv.ConvertOptions(include_columns=columns),
    )
    return {c: tbl[c].to_numpy(zero_copy_only=False) for c in columns}


def main() -> None:
    RAW.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    print("orders ...")
    orders = read("orders.csv", [
        "order_id", "user_id", "eval_set", "order_number",
        "order_dow", "order_hour_of_day", "days_since_prior_order",
    ])
    print(f"  {len(orders['order_id']):,} orders")

    rng = np.random.default_rng(SEED)
    users = np.unique(orders["user_id"])
    keep_users = rng.choice(users, size=min(N_USERS, len(users)), replace=False)
    keep_users.sort()
    user_mask = np.isin(orders["user_id"], keep_users)
    print(f"  keeping {len(keep_users):,} of {len(users):,} customers")

    order_id = orders["order_id"][user_mask].astype(np.int64)
    user_id = orders["user_id"][user_mask].astype(np.int64)
    eval_set = np.asarray(orders["eval_set"], dtype=object)[user_mask]
    order_no = orders["order_number"][user_mask].astype(np.int32)
    dow = orders["order_dow"][user_mask].astype(np.int8)
    hour = orders["order_hour_of_day"][user_mask].astype(np.int8)
    gap = np.nan_to_num(
        orders["days_since_prior_order"][user_mask].astype(np.float32), nan=-1.0
    )
    del orders

    wanted = set(order_id.tolist())

    print("order lines (prior) ...")
    lines_o, lines_p, lines_c, lines_r = [], [], [], []
    for fname in ("order_products__prior.csv", "order_products__train.csv"):
        d = read(fname, ["order_id", "product_id", "add_to_cart_order",
                         "reordered"])
        oid = d["order_id"].astype(np.int64)
        m = np.fromiter((o in wanted for o in oid), dtype=bool, count=len(oid))
        lines_o.append(oid[m])
        lines_p.append(d["product_id"][m].astype(np.int32))
        lines_c.append(d["add_to_cart_order"][m].astype(np.int16))
        lines_r.append(d["reordered"][m].astype(np.int8))
        print(f"  {fname}: kept {int(m.sum()):,} of {len(oid):,} lines")
        del d

    line_order = np.concatenate(lines_o)
    line_product = np.concatenate(lines_p)
    line_cart = np.concatenate(lines_c)
    line_reordered = np.concatenate(lines_r)

    print("products ...")
    prods = read("products.csv", ["product_id", "product_name", "aisle_id",
                                  "department_id"])
    aisles = read("aisles.csv", ["aisle_id", "aisle"])
    depts = read("departments.csv", ["department_id", "department"])

    np.savez_compressed(
        RES / "baskets.npz",
        order_id=order_id, user_id=user_id, order_number=order_no,
        eval_set=eval_set.astype("U8"), dow=dow, hour=hour, gap=gap,
        line_order=line_order, line_product=line_product,
        line_cart=line_cart, line_reordered=line_reordered,
        product_id=prods["product_id"].astype(np.int32),
        product_name=prods["product_name"].astype("U128"),
        product_aisle=prods["aisle_id"].astype(np.int16),
        product_dept=prods["department_id"].astype(np.int16),
        aisle_id=aisles["aisle_id"].astype(np.int16),
        aisle_name=aisles["aisle"].astype("U64"),
        dept_id=depts["department_id"].astype(np.int16),
        dept_name=depts["department"].astype("U64"),
    )
    meta = {
        "source": "Instacart Online Grocery Shopping Dataset 2017",
        "mirror": REPO,
        "users_sampled": int(len(keep_users)),
        "orders": int(len(order_id)),
        "lines": int(len(line_order)),
        "products": int(len(prods["product_id"])),
        "seed": SEED,
    }
    json.dump(meta, open(RES / "meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
