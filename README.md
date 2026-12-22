# basket-longtail

**A grocery recommender's headline number is mostly the customer's own shopping list handed back to them. Measured on 9.1 million real Instacart order lines of purchase history.**

Next-basket recommendation is usually reported as recall@k over the whole basket. On real grocery data most of that basket is a repeat purchase, so the metric is dominated by items the customer would have bought anyway. This project measures how much of the reported performance is reminding, how much is discovery, and what the machine learning is actually worth once the two are separated.

## Data

The Instacart Online Grocery Shopping Dataset 2017, via the Hugging Face mirror `attik/Instacart-Market-Basket-Analysis`: 3.4M real orders from 206,209 anonymised customers. This project samples **60,000 customers** and keeps those with at least four orders.

| | |
|---|---|
| customers | 57,458 |
| history baskets | 903,077 |
| order lines | 9,116,793 |
| catalogue | 49,688 products |
| mean basket | 10.5 items |

The last basket of each customer is the target; everything before it is history. No item, customer or statistic crosses that boundary.

**The premise, measured:** **60.2%** of the items in a customer's next basket are things that customer has bought before. **39.8%** are new to them. And **18.9% of baskets contain nothing new at all** — for nearly a fifth of orders there is no discovery to get right.

## 1. The trivial baseline wins the reported metric

Five models, all built from the history baskets only: global popularity; personal purchase frequency; personal frequency with a recency half-life; an item-item co-purchase graph (cosine-normalised, top-200 neighbours, 4.6M edges over the 23,231 items with at least 20 purchases); and implicit-feedback ALS (32 factors, 6 iterations). Plus a blend that puts personal staples first and fills the rest from the graph — which is what a production ranker does.

| model | recall@20 | on repeat items | on new items |
|---|---|---|---|
| global popularity | 0.0969 | 0.1303 | 0.0526 |
| **personal frequency** | **0.4333** | 0.7076 | **0.0000** |
| **personal frequency + recency** | **0.4602** | **0.7498** | **0.0000** |
| co-purchase graph | 0.1398 | 0.1830 | 0.0681 |
| implicit ALS | 0.1772 | 0.2500 | 0.0669 |
| personal + graph | 0.4606 | 0.7399 | 0.0154 |

![repeat vs new](results/repeat_vs_new.png)

**Implicit ALS loses to "what this customer buys most often" by a factor of 2.6.** And the winning model scores **exactly zero** on items the customer has never bought — it cannot, by construction, since it only scores things already in their history. The blend adds 0.0004 recall over personal alone.

If you buy a recommender on this number, you are buying a reminder system.

## 2. Strip the repeats and the ranking inverts

Score only items the customer has never bought, with their own products removed from the slate — which is how a discovery slot actually works, since you do not fill it with their usual milk.

| model | recall@20 | precision@20 |
|---|---|---|
| global popularity | 0.0633 | 0.0127 |
| personal frequency | 0.0008 | 0.0002 |
| personal frequency + recency | 0.0008 | 0.0002 |
| co-purchase graph | 0.0831 | 0.0160 |
| **implicit ALS** | **0.0865** | **0.0163** |

![inversion](results/inversion.png)

**The order reverses completely.** The model that won by 2.6× now scores 0.0008 — a hundredth of popularity. ALS, which looked like a failure, beats best-sellers by **37%**, and the graph by 31%.

Same two models, same data, opposite conclusions. The only thing that changed is which question was asked, and the first question is the one that usually gets reported.

## 3. The gain is entirely in the best-seller decile

Recall on new items, broken down by how popular the target item is (decile 0 = rarest, 9 = best-sellers):

| model | 0–4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|
| global popularity | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.084 |
| implicit ALS | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.108** |
| co-purchase graph | 0.000 | **0.003** | **0.006** | **0.008** | **0.006** | 0.104 |

![long tail](results/long_tail.png)

**ALS's entire 37% advantage sits inside the top decile.** Outside it, ALS recovers nothing — it is a best-seller ranker with extra steps. The co-purchase graph is the only model here that reaches the mid-tail at all, and even then it recovers under 1% of those items.

So the three findings compose into one practical statement: on this data the reported metric measures reminding, the real discovery gain over best-sellers is about a third, and **nothing tested recovers the long tail**. A team that wants long-tail discovery cannot get it by swapping in a better collaborative filter; it needs a different kind of signal — content, substitution structure, or explicit exploration.

## Limitations

- One retailer, one market, 2017. Grocery is unusually repeat-heavy; the inversion will be milder in categories people buy once.
- The last basket is the target, so this measures next-order prediction, not long-run effect. No causal claim: nothing here says a recommendation *caused* a purchase.
- ALS at 32 factors and 6 iterations is a reasonable but untuned configuration. A tuned sequential model (GRU4Rec, SASRec, or a transformer over baskets) is the obvious next comparison, and the long-tail result is the one worth re-testing against it.
- The co-purchase graph is restricted to items with at least 20 purchases, so the rarest 26,457 products cannot be recommended by it at all. That is a design choice, and part of why the tail stays empty.
- Recall@20 only. Business value depends on margin and on substitution, neither of which is in this dataset.

## Run

```bash
pip install -e .
python extract.py          # downloads Instacart (~700 MB), writes results/baskets.npz
pytest -q                  # 17 tests
python run_all.py all      # ~4 minutes on 2 CPU cores
python figures.py
```

Data: Instacart Online Grocery Shopping Dataset 2017, released by Instacart for non-commercial research use.
