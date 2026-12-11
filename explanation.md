# AUDR: Explanation

> Companion document to `README.md`. Focus: **how the embedding is built**, with
> diagrams. Everything else from the research pass is retained at the end.

---

## 0. The one-sentence version

> Take 117 causal lag features. For each of `K` lookback horizons, ask *"how
> extreme is each feature right now, relative to its own recent history?"* :
> squash that into a sigmoid. Then collapse the 117 answers into `P` quantiles.
> Stack the `K` horizons. That is the embedding.

---

## 1. Where the embedding sits in the pipeline

```mermaid
flowchart LR
    A["Raw 1m OHLCV<br/>9 columns"] --> B["Causal lags<br/>117 columns"]
    B --> C["Rolling anchors<br/>K lookback windows"]
    C --> D["Sigmoid per feature<br/>117 values per anchor"]
    D --> E["Condense<br/>117 to P quantiles"]
    E --> F["Stack K anchors<br/>K x P vector"]
    F --> G["Embedding z"]
    G --> H1["FAISS retrieval head"]
    G --> H2["MLP regression head"]
```

Dimension flow, same pipeline:

```mermaid
flowchart LR
    A["n x 117"] --> B["n x 117<br/>repeated per anchor"]
    B --> C["n x P<br/>per anchor"]
    C --> D["n x K*P<br/>final embedding"]
```

---

## 2. Stage 1: Causal lag features

Nine raw columns. Each gets 12 lags at `k = 1, 6, 11, ... 56` minutes.

```mermaid
flowchart LR
    R1["open"] --> LAG
    R2["high"] --> LAG
    R3["low"] --> LAG
    R4["close"] --> LAG
    R5["volume"] --> LAG
    R6["quote_volume"] --> LAG
    R7["trades"] --> LAG
    R8["taker_buy_volume"] --> LAG
    R9["taker_buy_quote_volume"] --> LAG

    LAG["12 lags each<br/>x at t-1, t-6, ... t-56"] --> OUT["108 lag columns<br/>+ 9 raw = 117"]
```

Every column is `x_{t-k}` with `k >= 1`. No rolling stats, no diffs, no future
leakage. First 56 rows dropped.

---

## 3. Stage 2: Rolling anchors

An **anchor** is a lookback window `w`, measured in minutes, that ends at the
current minute `t`. The notebook uses several anchors at once: short ones
capture fast regime shifts, long ones capture slow ones.

```mermaid
flowchart TB
    T["t = now"]

    W1["anchor w1<br/>window t-360 to t<br/>6 hours"]
    W2["anchor w2<br/>window t-1440 to t<br/>1 day"]
    W3["anchor w3<br/>window t-10080 to t<br/>7 days"]

    W1 --> M1["mean1, std1"]
    W2 --> M2["mean2, std2"]
    W3 --> M3["mean3, std3"]

    M1 --> S["sigmoid per feature"]
    M2 --> S
    M3 --> S

    S --> OUT["117 sigmoid values<br/>per anchor"]
```

The anchors **nest**: every one ends at the same `t`, they only differ in how
far back they start.

```mermaid
flowchart LR
    A3["t - 10080<br/>7 days"] --> A2["t - 1440<br/>1 day"] --> A1["t - 360<br/>6 hours"] --> T["t"]
```

Anchor grids actually used:

| Notebook | `K` | Anchor grid | `P` | `EMB_DIM` |
|---|---|---|---|---|
| BTC 0.5 / -1 | 9 | `[0.25 ... 7]` days | 3 | 27 |
| BTC 1 / -2 | 9 | `[0.25 ... 7]` days | 3 | 27 |
| BTC 2 / -4 | 9 | `[0.25 ... 7]` days | 3 | 27 |
| ETH 1 / -2 | 22 | `[0.25 ... 45]` days | 3 | 66 |
| ETH 2 / -4 | 22 | `[0.25 ... 45]` days | 3 | 66 |
| SOL 1 / -2 | 25 | `geomspace(0.5, 45, 25)` | 1 | 25 |
| SOL 2 / -4 | 20 | `geomspace(0.1, 60, 20)` | 3 | 60 |

Geometric grids (SOL) put more resolution at short horizons, where regime
information decays fastest.

---

## 4. Stage 3: The rolling sigmoid

For each anchor `w` and each feature `d`, compute the rolling mean and std, then
squash the deviation through a sigmoid.

```mermaid
flowchart LR
    X["x at t, feature d"] --> SUB["x - mean"]
    MU["rolling mean<br/>over window w"] --> SUB

    SUB --> DIV["divide by T"]
    TT["T = max of tau*std and eps"] --> DIV

    DIV --> CL["clamp to -20 .. +20"]
    CL --> SIG["sigmoid"]
    SIG --> S["s in 0 .. 1"]
```

The formulas:

$$
\mu_{w,d}(t) = \frac{1}{w}\sum_{i=t-w}^{t-1} x_{i,d}
\qquad
\sigma_{w,d}(t) = \sqrt{\frac{1}{w}\sum_{i=t-w}^{t-1} x_{i,d}^2 - \mu_{w,d}(t)^2}
$$

The window is `[t-w, t-1]`: `w` terms, ending at the previous minute. The current
value `x_t` is deliberately excluded from its own baseline, so the deviation
`x_t - mu` is measured against history only.

$$
s_{w,d}(t) = \mathrm{sigmoid}\left(\mathrm{clamp}\left(\frac{x_{t,d} - \mu_{w,d}(t)}{T_{w,d}(t)}, -20, +20\right)\right)
$$

### Why prefix sums matter

Naively, each anchor costs `O(n * w * D)`. With two `cumsum` passes per feature
chunk, every anchor costs `O(n * D)`: the window length drops out entirely.

```mermaid
flowchart LR
    A["naive<br/>O(n * w * D)"] --> B["prefix sums<br/>O(n * D)"]
    B --> C["all K anchors<br/>one pass over data"]
```

Implementation details:

| Detail | Value | Why |
|---|---|---|
| Accumulation dtype | `float64` on CUDA/CPU, `float32` on MPS | MPS lacks some `float64` cumsum ops |
| Output dtype | `float16` | halves GPU memory for the anchor matrix |
| Feature chunk | 64 columns | bounds peak GPU memory |
| Anchor residency | one at a time | peak is `n x D`, not `n x D x K` |
| Cold start `t < w` | `mean <- x_t`, `std <- 1` | gives `sigmoid(0) = 0.5`, neutral not spurious |

---

## 5. Stage 4: Temperature smoothness

The temperature is **not a constant**. It is the anchor's own rolling standard
deviation, scaled by a tunable `tau`:

$$
T_{w,d}(t) = \max\left(\tau \cdot \sigma_{w,d}(t), \varepsilon\right),
\qquad \varepsilon = 10^{-6}
$$

Because `T` is proportional to `sigma`, the transform is **scale-free**: a
high-volatility feature and a low-volatility feature land on the same footing.
`tau` then controls only *how hard the saturation is*.

```mermaid
flowchart TB
    Z["z = (x - mean) / std"]

    Z --> T1["tau = 0.5<br/>arg = 2z<br/>sharp"]
    Z --> T2["tau = 2<br/>arg = 0.5z<br/>graded"]
    Z --> T3["tau = 4<br/>arg = 0.25z<br/>soft"]

    T1 --> O1["near 0 or 1<br/>high contrast, noisy"]
    T2 --> O2["spread across 0..1<br/>keeps magnitude"]
    T3 --> O3["near 0.5<br/>near-linear, heavy smoothing"]
```

| `tau` | Behaviour | Effect on embedding |
|---|---|---|
| 0.5 | `T` is half a sigma | near-binary, saturates, high contrast, noisy |
| 2 | `T` is two sigmas | graded, keeps magnitude information |
| 4 | `T` is four sigmas | near-linear in the z-score, heavy smoothing |

`tau` per notebook: `0.5` (BTC 0.5/1, ETH 1/2, ETH 2/4), `2` (BTC 2/4, SOL 2/4),
`4` (BTC 1/2, SOL 1/2).

### Worked example

Feature `close`, anchor `w = 1440` (1 day):

| Quantity | Value |
|---|---|
| `x_t` | 105,000 |
| `mean` | 100,000 |
| `std` | 2,000 |
| `z` | 2.5 |

With `tau = 0.5`:

| Step | Value |
|---|---|
| `T = 0.5 * 2000` | 1,000 |
| `arg = 5000 / 1000` | 5.0 |
| `sigmoid(5.0)` | **0.9933** |

With `tau = 4`:

| Step | Value |
|---|---|
| `T = 4 * 2000` | 8,000 |
| `arg = 5000 / 8000` | 0.625 |
| `sigmoid(0.625)` | **0.6514** |

Same market state. `tau` decides whether it reads as "almost certainly extreme"
or "mildly above average".

The `clamp(+-20)` exists because `sigma -> 0` on flat stretches would otherwise
overflow `exp`.

---

## 6. Stage 5: Vector condensation

This is the step that is easy to misread.

The sigmoid matrix for one anchor is `n x 117`: 117 numbers per minute. That is
too wide and highly redundant. It is condensed by taking **quantiles across the
117 features**, not across time.

```mermaid
flowchart TB
    subgraph ROW["one minute, one anchor"]
        direction LR
        F1["s_1"]
        F2["s_2"]
        F3["..."]
        F117["s_117"]
    end

    F1 --> Q
    F2 --> Q
    F3 --> Q
    F117 --> Q

    Q["quantile across the 117 features"]

    Q --> Q75["Q75"]
    Q --> Q85["Q85"]
    Q --> Q95["Q95"]

    Q75 --> P["P = 3 values"]
    Q85 --> P
    Q95 --> P
```

The operation is literally `torch.quantile(batch, q, dim=1)`: `dim=1` is the
feature axis.

### The most common misread

It is tempting to read this as a time-series quantile. It is not.

```mermaid
flowchart TB
    subgraph WRONG["WRONG: quantile across time"]
        direction LR
        W1["minute t-100<br/>s = 0.2"]
        W2["minute t-50<br/>s = 0.7"]
        W3["minute t<br/>s = 0.9"]
        W1 --> WQ["Q95 over time<br/>= one number<br/>per feature"]
        W2 --> WQ
        W3 --> WQ
    end

    subgraph RIGHT["RIGHT: quantile across features"]
        direction LR
        R1["feature 1<br/>s = 0.2"]
        R2["feature 2<br/>s = 0.7"]
        R3["feature 117<br/>s = 0.9"]
        R1 --> RQ["Q95 over features<br/>= one number<br/>per minute"]
        R2 --> RQ
        R3 --> RQ
    end
```

The right-hand version is what the code does. One minute in, one number out, per
percentile. The left-hand version would describe a single feature's history: the
opposite of what is wanted.

$$
e_{w,p}(t) = \mathrm{Quantile}_{p}\left(s_{w,1}(t), \ldots, s_{w,D}(t)\right),
\qquad p \in \mathrm{PERCENTILES}
$$

### Why the upper tail

`PERCENTILES = range(75, 105, 10)` gives Q75, Q85, Q95. The signal of interest is
*"how many features are unusually stretched"*: that lives in the tail, not the
median. A median of 0.5 tells you nothing; a Q95 of 0.98 tells you the top of the
cross-section is pinned.

### What one coordinate means

> "At this minute, at this horizon, the 95th-percentile feature is this extreme
> relative to its own recent history."

That is a single number describing the *shape* of the cross-sectional extremeness
distribution: not any individual feature.

---

## 7. Stage 6: Stacking the anchors

Each anchor contributes `P` numbers. Concatenate across `K` anchors.

```mermaid
flowchart LR
    A1["anchor 1<br/>Q75 Q85 Q95"] --> CAT
    A2["anchor 2<br/>Q75 Q85 Q95"] --> CAT
    A3["..."] --> CAT
    AK["anchor K<br/>Q75 Q85 Q95"] --> CAT

    CAT["concatenate"] --> Z["z in R^(K*P)"]
```

$$
z(t) = \left[ e_{w_1,\cdot}(t) \quad \Vert \quad e_{w_2,\cdot}(t) \quad \Vert \quad \cdots \quad \Vert \quad e_{w_K,\cdot}(t) \right]
$$

### What the final vector means

Each coordinate answers: *"how extreme is the upper tail of this feature set,
measured against the last `w` minutes?"*

Stacking `K` anchors gives a **multi-horizon profile**: the same minute described
simultaneously against several lookback horizons at once. The diagram below uses
illustrative horizons; the actual grids are `0.25 → 7` days (BTC), `0.25 → 45` days
(ETH), and geometric grids up to 45–60 days (SOL).

```mermaid
flowchart TB
    M["this minute"] --> H1["vs 6 hours ago"]
    M --> H2["vs 2 days ago"]
    M --> H3["vs 45 days ago"]
    H1 --> V["one profile vector"]
    H2 --> V
    H3 --> V
    V --> SIM["two minutes are similar<br/>if similar at EVERY horizon"]
```

That last point is the whole design intent: similarity is not "close in price",
it is "close in extremeness profile across all horizons at once".

---

## 8. The two decision heads

```mermaid
flowchart TB
    Z["embedding z"]

    Z --> F["FAISS head<br/>non-parametric"]
    Z --> M["MLP head<br/>parametric"]

    F --> F1["build class-1 bank<br/>y=1 and ratio > cutoff"]
    F1 --> F2["normalize L2<br/>IndexFlatIP"]
    F2 --> F3["top-K neighbours"]
    F3 --> F4["mean cosine distance"]
    F4 --> F5["sweep val percentile 0..49"]

    M --> M1["target = log down_hit / up_hit"]
    M1 --> M2["train on rows where<br/>both barriers resolved"]
    M2 --> M3["MLPRegressor"]
    M3 --> M4["predict, exponentiate"]
    M4 --> M5["sweep val percentile 80..100"]
```

| | FAISS | MLP |
|---|---|---|
| Signal | "is this minute near minutes that won decisively?" | "what ratio does this neighbourhood imply?" |
| Fits parameters | no | yes |
| Bank / target | class-1 rows with high ratio | log ratio over all resolved rows |
| Threshold | mean cosine distance | predicted ratio |
| Strength | near-perfect at tiny coverage | graceful degradation at usable coverage |
| Weakness | does not transfer across regimes | needs training, can underfit |

---

## 9. Notebook inventory

| Notebook | Symbol | Up | Down | Ratio | Heads |
|---|---|---|---|---|---|
| `notebooks/BTCUSDT _up_0.5% _down_-1%.ipynb` | BTCUSDT | +0.5% | -1.0% | 1:2 | MLP + FAISS |
| `notebooks/BTCUSDT _up_1% _down_-2%.ipynb` | BTCUSDT | +1.0% | -2.0% | 1:2 | FAISS only |
| `notebooks/BTCUSDT _up_2% _down_-4%.ipynb` | BTCUSDT | +2.0% | -4.0% | 1:2 | FAISS only |
| `notebooks/ETHUSDT _up_1% _down_-2%.ipynb` | ETHUSDT | +1.0% | -2.0% | 1:2 | MLP + FAISS |
| `notebooks/ETHUSDT _up_2% _down_-4%.ipynb` | ETHUSDT | +2.0% | -4.0% | 1:2 | MLP + FAISS |
| `notebooks/SOLUSDT _up_1% _down_-2%.ipynb` | SOLUSDT | +1.0% | -2.0% | 1:2 | MLP + FAISS |
| `notebooks/SOLUSDT _up_2% _down_-4%.ipynb` | SOLUSDT | +2.0% | -4.0% | 1:2 | MLP + FAISS |

Data: 1-minute OHLCV + taker flow, 2025-05-20 to 2026-10-22 (~520 days, ~586k
train rows). Public dataset:
[`abhinav70291/aurdr-datasets`](https://www.kaggle.com/datasets/abhinav70291/aurdr-datasets)
(one CSV per symbol; notebooks read from
`/kaggle/input/datasets/abhinav70291/aurdr-datasets/`).

Target creation: for each minute, barrier levels are set relative to that
minute's close (`close × (1 + up/100)` and `close × (1 + down/100)`), then the
next 43,200 minutes (`1440 × 30`, a 30-day lookahead) are scanned: `up_hit` is
the offset of the first later high reaching the upper level, `down_hit` the
offset of the first later low reaching the lower level. The scan stops when
both barriers are touched or the window ends; an untouched barrier stays at
`−1`. The label is `1` when the upper barrier is touched first (or the lower
never is), else `0`. See "Target creation: the 30-day lookahead" in
[README.md](./README.md) for the full description.

Split (fixed, time-ordered, no shuffling):

| Split | Window | Rows |
|---|---|---|
| train | `< 2026-07-01` | 586,024 |
| validation | `2026-07-01` to `2026-08-01` | 44,640 |
| test | `>= 2026-08-01`, minus last 43,200 rows | 116,640 |

The 43,200-row trim removes minutes whose 30-day lookahead has not resolved yet.

---

## 10. Results: FAISS vs MLP

Operating point: **validation coverage ~20%**, the common comparable point.
Test metrics are out-of-sample.

Coverage is the share of test minutes the detector acts on: `coverage = trades
taken / total test minutes`. The test split has 116,640 minutes, so a coverage
of 0.20 means roughly 23,300 trades.

Why precision under coverage, not accuracy or F1: AUDR is a detector that may
abstain on almost every minute, so accuracy (which rewards never firing) and
recall/F1 (which punish missed opportunities that cost nothing) both measure
the wrong thing. Expected profit per trade depends on precision alone, with
coverage setting how often that expectation is collected. See "Why precision
under coverage, not accuracy or F1" in [README.md](./README.md).

| Notebook | FAISS test prec | FAISS test cov | FAISS trades | MLP test prec | MLP test cov | MLP trades | Winner |
|---|---|---|---|---|---|---|---|
| BTC 0.5 / -1 | 0.7035 | 0.1664 | 19,664 | **0.7800** | 0.1974 | 23,329 | MLP |
| BTC 1 / -2 | 0.7388 | 0.1826 | 21,575 | not run | not run | not run | FAISS only |
| BTC 2 / -4 | **0.8429** | 0.1680 | 19,845 | not run | not run | not run | FAISS only |
| ETH 1 / -2 | 0.6385 | 0.0978 | 11,403 | **0.7161** | 0.4031 | 47,014 | MLP |
| ETH 2 / -4 | **0.8108** | 0.0849 | 9,901 | 0.7884 | 0.3697 | 43,126 | FAISS prec / MLP cov |
| SOL 1 / -2 | 0.7280 | 0.0740 | 8,631 | **0.7662** | 0.2949 | 34,393 | MLP |
| SOL 2 / -4 | **0.9716** | 0.0618 | 7,210 | 0.7784 | 0.3012 | 35,132 | FAISS prec / MLP cov |

Best-precision point per notebook (tightest usable threshold):

| Notebook | FAISS best (prec @ cov) | MLP best (prec @ cov) |
|---|---|---|
| BTC 0.5 / -1 | 0.7458 @ 0.0208 | **0.8565 @ 0.0326** |
| BTC 1 / -2 | **0.9976 @ 0.0035** | not run |
| BTC 2 / -4 | **0.8429 @ 0.1680** | not run |
| ETH 1 / -2 | 0.6541 @ 0.0061 | **0.7644 @ 0.1523** |
| ETH 2 / -4 | **0.8959 @ 0.0068** | 0.8243 @ 0.0759 |
| SOL 1 / -2 | 0.0000 @ 0.0046 (see gap 4) | **0.8540 @ 0.0775** |
| SOL 2 / -4 | **1.0000 @ 0.0025** | 0.7784 @ 0.3012 |

Base rate (train up-first fraction): **0.683** (BTC 0.5/1), **0.683** (ETH 1/2),
**0.680** (ETH 2/4), **0.686** (SOL 1/2), **0.696** (SOL 2/4). The operative
benchmark is the 66.7% break-even precision implied by the 1:2 payoff: see
"The 66% floor" in [README.md](./README.md).

### Reading the table

- **FAISS wins on precision at very low coverage.** When the neighbourhood is
  genuinely tight, retrieval is near-perfect (BTC 1/2: 0.998; SOL 2/4: 1.000).
  But coverage collapses below 1%: not tradeable.
- **MLP wins on precision-at-usable-coverage.** It degrades gracefully: at 20-40%
  coverage it holds 0.72-0.79 where FAISS has already fallen to 0.64-0.73.
- **FAISS does not generalise across regimes.** ETH 1/2: val 0.75 to test 0.64.
  SOL 1/2: val 0.90 to test 0.00 at the tightest thresholds. The class-1 bank is
  a snapshot of one regime.
- **The sub-1% barrier case is where the split shows.** The BTC 0.5/1 notebook
  carries the note: *"for thresholds where one of the barriers is sub 1%, it gets
  harder to use FAISS, but parametric learning helps."* The table confirms it :
  MLP beats FAISS by 7.6 pp at matched coverage.
- **FAISS's advantage grows with barrier width.** At 2%/4% the class-1 bank is
  sparse and highly selective, so retrieval is sharp (SOL 2/4: 0.97 at 6% cov).

---

## 11. Known gaps

| # | Issue | Where |
|---|---|---|
| 1 | BTC 1/2 and BTC 2/4 have **no MLP section**: FAISS only, and FAISS alone carries those notebooks. | `notebooks/BTCUSDT _up_1%`, `BTCUSDT _up_2%` |
| 2 | BTC 0.5/1 bank mask uses `y_ratio_train < RATIO_CUTOFF`; all other notebooks use `>`. Deliberate exploration: the high-ratio bank did not generalise val → test, so the low-ratio slice was tried. Still class-1 rows. | `notebooks/BTCUSDT _up_0.5%` cell 22 |
| 3 | `MAX_ITER` is small (2–50), every MLP emits `ConvergenceWarning`. Deliberate: more iterations overfit and generalise worse. | all MLP cells |
| 4 | SOL 1/2 FAISS collapses to 0.00 test precision at 1-2% val distance. Read as evidence, not noise: the embedding does not generalise for that pair, or the later period's regime changed drastically. Regime change is specific to the barrier pair. | `notebooks/SOLUSDT _up_1%` cell 22 |
| 5 | `TEMP_SCALE` and `PAST_DAYS` are empirical per-notebook choices, not swept. Small temperature = noisy, large = smooth; smoothing helps both FAISS and MLP until signal is smoothed away. Anchor grids are a starting setup. | all embedding cells |
| 6 | `L2_NORM = False` in the embedding builder. Experimental: not required for the MLP, but helps when directional behaviour is the target. FAISS normalises at index time regardless. | all |
| 7 | Test base rate not printed. Not needed: the benchmark is the 66.7% break-even precision from the 1:2 payoff, not the empirical base rate. | all |
| 8 | `RATIO_CUTOFF` varies from 1 to 9, producing banks from 395 to 343,290 rows. Empirical: high cutoff = strong behavioural separation from class 0. Bank size is a consequence, not a target. | all FAISS cells |

---

## 12. Suggested README structure

1. Title + one-line thesis (keep existing)
2. The Core Insight (keep existing)
3. Why the 1:2 Ratio Matters (keep existing)
4. What the Pipeline Actually Does: replace with sections 1-2 here
5. **Embedding Creation**: sections 2-7 here, with the diagrams
6. **Two Decision Heads**: section 8 here
7. **Results**: section 10 here
8. **Known Gaps**: section 11 here
9. Philosophy in One Sentence (keep existing)
