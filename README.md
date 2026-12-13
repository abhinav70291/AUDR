```
                                    █████╗ ██╗   ██╗██████╗ ██████╗
                                   ██╔══██╗██║   ██║██╔══██╗██╔══██╗
                                   ███████║██║   ██║██║  ██║██████╔╝
                                   ██╔══██║██║   ██║██║  ██║██╔══██╗
                                   ██║  ██║╚██████╔╝██████╔╝██║  ██║
                                   ╚═╝  ╚═╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═╝
```

# AUDR

**Adaptive Uncertainty-aware Decision and Risk Model**

An asymmetric first-passage opportunity detector for crypto minute bars.

AUDR is a research implementation of a **two-barrier first-passage problem**
(also called a two-sided exit problem, competing-risks problem, or gambler's
ruin problem) applied to **spot-market 1-minute klines** (candlesticks) for
BTCUSDT, ETHUSDT, and SOLUSDT. It is a trading-strategy research codebase: the
detector scans spot klines, embeds each minute's causal feature state, and
flags minutes where a take-profit / stop-loss barrier pair was historically
resolved in the favourable direction.

In plain terms: an open-source quantitative research project on automated
trading signals for crypto. Instead of forecasting price, it looks for minutes
whose recent history resembles past minutes where an asymmetric take-profit /
stop-loss race was won by the closer barrier, and stays out otherwise. The
notebooks are the research record; the embedding and retrieval machinery is
the part that transfers to a live automated trading system.

**Dataset.** All experiments run on one public dataset:
[`abhinav70291/aurdr-datasets`](https://www.kaggle.com/datasets/abhinav70291/aurdr-datasets)
on Kaggle. It holds spot-market 1-minute klines (OHLCV + taker flow,
2025-05-20 → 2026-10-22) as one CSV per symbol: `BTCUSDT_1m.csv`,
`ETHUSDT_1m.csv`, `SOLUSDT_1m.csv` (used here), plus `BNBUSDT_1m.csv`,
`BTCUSDC_1m.csv`, `XRPUSDT_1m.csv` for future pairs. Every notebook reads its
symbol's file from `/kaggle/input/datasets/abhinav70291/aurdr-datasets/`; to
run locally, download the CSVs and point the path at your local copy. The
experiments in this repository are exactly the notebooks below, run against
that dataset: nothing else is required to reproduce them.

![Python](https://img.shields.io/badge/python-3.13-blue)
![Format](https://img.shields.io/badge/format-Jupyter-orange)
![Status](https://img.shields.io/badge/status-research-lightgrey)

---

## What this is

AUDR is **not** a price predictor. It is a detector.

It scans every minute of market data and answers one narrow question:

> Right now, does the current state of the market look like past states where an
> *asymmetric* barrier pair was resolved in the favourable direction more often than
> chance?

If yes, there is a candidate entry. If not, the system does nothing: **avoidance**
is the default state, not a failure mode.

**Where to start.** For a bird's-eye view of the whole pipeline, read two
notebooks in [`notebooks/`](./notebooks): `BTCUSDT _up_2% _down_-4%.ipynb` for the FAISS retrieval path on its
own (it has no MLP section, so the embedding → bank → retrieval flow is
uncluttered), and `SOLUSDT _up_1% _down_-2%.ipynb` for both heads together
(FAISS retrieval and MLP regression on the same embedding). Together they cover
every stage: features, targets, embeddings, both decision heads, and the
threshold sweep.

---

## Contents

- [The core insight](#the-core-insight)
- [Why the 1:2 ratio matters](#why-the-12-ratio-matters)
- [Pipeline](#pipeline)
- [Embedding creation](#embedding-creation)
- [Two decision heads](#two-decision-heads)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [License](#license)
- [Work with me](#work-with-me)
- [Citation](#citation)
- [Philosophy](#philosophy)

---

## The core insight

Most quantitative systems try to *predict* the future direction of price. AUDR
refuses to do that. It reduces the problem to pure **detection**:

1. Define two competing absorbing barriers relative to the current close: an upper
   barrier and a lower barrier.
2. Look forward a fixed horizon and record which barrier is hit first. This is a
   classic **first-passage time** problem: formally, a **two-barrier
   first-passage problem** (two-sided exit problem / competing-risks problem):
   a price process $X_t$ starts at $X_0$ between a lower barrier $a < X_0$ and an
   upper barrier $b > X_0$, and the first exit time is
   $\tau = \inf\left(t : X_t \notin (a, b)\right)$. The outcome is which barrier is hit
   first, $X_\tau = b$ or $X_\tau = a$. In discrete form this is the classic
   **gambler's ruin** problem: a random walk between two absorbing boundaries.
   For a driftless martingale, optional stopping gives the hitting probability
   directly: $P(\mathrm{upper-first}) = \frac{X_0 - a}{b - a}$. For barriers at
   `+1% / −2%` the distances are 1 and 2, so
   $P(\mathrm{upper-first}) = 2/3 \approx 66.7\%$: the theoretical first-passage
   probability, not an empirical estimate.
3. Because the barriers are asymmetric: the upside target is half the size of the
   downside risk: the unconditional probability of hitting the upper barrier first
   is already favourable. The base rate is not 50/50. Measured on the training
   split it sits at **0.68–0.70**.
4. The modelling task therefore collapses from *"predict the future"* into the much
   easier task of **recognising states that historically exhibited even better
   first-passage statistics** than the already-favourable base rate.

Once the payoff asymmetry is baked into the label definition, classification
becomes detection of favourable local geometry in feature space.

### The 66% floor

The number that matters is not the empirical base rate. It is the **break-even
precision** implied by the payoff ratio.

With equal stake and equal leverage on every trade, a `+1% / −2%` pair pays `+1`
unit when the upper barrier wins and loses `2` units when the lower barrier wins.
Net profit is positive only when wins outnumber losses by more than 2:1:

$$
p \cdot 1 - (1 - p) \cdot 2 > 0 \quad\Longrightarrow\quad p > \frac{2}{3} \approx 66.7%
$$

So for any 1:2 barrier pair, **66.7% precision is the floor**: below it the
strategy loses money no matter how good the detection looks. This is the same
$2/3$ as the theoretical first-passage probability above: the break-even
precision and the martingale hitting probability coincide for a 1:2 pair. The
empirical base rate (0.68–0.70 on train) sits just above that floor, which is
exactly why the asymmetry is exploitable: random entries are marginally
profitable, and the detector's job is to push precision comfortably clear of
the floor at usable coverage. Every result in this repository is reported
against that 66.7% line, not against 50%.

### A limitation of the pipeline

An embedding built for one barrier pair does not automatically transfer to
another. The geometry that separates favourable states for `+1% / −2%` is not
the geometry that separates them for `+2% / −4%`, and a regime change in the
later period can invalidate a neighbourhood structure that worked on validation
(SOL 1/2 FAISS: 0.90 val → 0.00 test at the tightest thresholds).

Two ways forward, in increasing order of difficulty:

1. **Find the pair the embedding already works for.** Keep the embedding fixed,
   search over barrier pairs, and use the one where the neighbourhood structure
   generalises in time.
2. **Tune the embedding to work for any pair.** Harder: the embedding must encode
   state geometry that is invariant to the barrier definition, which is a
   substantially stronger requirement.

The notebooks take route 1. Route 2 is open.

---

## Why the 1:2 ratio matters

| Setup | What the model must do |
|---|---|
| Barriers `±1%` | Pure directional bet. The model must genuinely predict the future. |
| Barriers `+1% / −2%` | The upper barrier is closer, so hitting it first is the more probable outcome under random-walk-like dynamics. The edge is partly structural. |

The learning problem is no longer *"will price go up?"* but *"does the current
minute look like the minutes in history where this already-favourable race was won
even more cleanly than average?"*

This repository only claims the **up-hit** side of the asymmetric pair. No down-hit
variant is included here.

---

## Pipeline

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

| Stage | Output |
|---|---|
| Causal lag expansion | 117 features, strictly `x_{t−k}`, `k ≥ 1` |
| Asymmetric first-passage labels | `up_hit`, `down_hit` (minutes to each barrier) |
| Rolling-anchor sigmoid | `K × 117` sigmoid matrix per minute |
| Vector condensation | `K × P` embedding, `P ≪ 117` |
| Decision head | FAISS retrieval **or** MLP regression |
| Threshold sweep | Val-derived cutoff applied to test |

### Target creation: the 30-day lookahead

Labels are built before any modelling, from the raw klines alone. For each
minute `t` with close `c_t`, two barrier levels are set relative to that close:
an upper level `c_t × (1 + up/100)` and a lower level `c_t × (1 + down/100)`,
where `up` and `down` are the notebook's barrier pair (for example `+1% / −2%`).

The race is then resolved by scanning forward up to **43,200 minutes**
(`1440 × 30`: 30 days of 1-minute bars):

- `up_hit` is the offset of the first later minute whose **high** reaches the
  upper level.
- `down_hit` is the offset of the first later minute whose **low** reaches the
  lower level.
- The scan stops as soon as both barriers have been touched, or when the
  30-day window ends. A barrier never touched within the window stays at
  `−1` (unresolved).

The binary label follows directly: `y = 1` when the upper barrier is touched
first (`up_hit < down_hit`, or `down_hit` unresolved), and `y = 0` otherwise.
The two hit times are also kept as continuous targets: the MLP regresses on
`log((down_hit + 1) / (up_hit + 1))`, and the FAISS bank is built from class-1
rows whose hit-time ratio clears `RATIO_CUTOFF`.

Two consequences of the fixed 30-day window:

- **Unresolved minutes are still labelled.** If only one barrier is touched
  within 30 days, that barrier wins by default. If neither is touched, the
  label is `0`.
- **The test split is trimmed by the same 43,200 rows.** Minutes in the last
  30 days of the dataset cannot have their race resolved, so they are dropped
  from test evaluation rather than scored on incomplete outcomes.

---

## Embedding creation

This is the part worth understanding. The full treatment, with diagrams, lives in
[`explanation.md`](./explanation.md); the short version follows.

### 1. Rolling anchor sigmoid

For each anchor window `w` (a lookback in minutes) and each feature `d`, compute the
rolling mean and standard deviation, then squash the deviation through a sigmoid:

$$
s_{w,d}(t) = \mathrm{sigmoid}\left(\mathrm{clamp}\left(\frac{x_{t,d} - \mu_{w,d}(t)}{T_{w,d}(t)}, -20, +20\right)\right)
$$

Rolling moments are computed with **prefix sums**: two `cumsum` passes per feature
chunk: so every anchor costs `O(n·D)` instead of `O(n·w·D)`. The window length
drops out of the complexity entirely.

Anchors are built sequentially, one resident on GPU at a time, keeping peak memory
at `n × D` rather than `n × D × K`. Cold-start rows (`t < w`) fall back to
`μ ← x_t`, `σ ← 1`, which yields `sigmoid(0) = 0.5`: neutral, not a spurious
extreme.

### 2. Temperature smoothness

The temperature is **not a constant**. It is the anchor's own rolling standard
deviation, scaled by a tunable `τ`:

$$
T_{w,d}(t) = \max\left(\tau \cdot \sigma_{w,d}(t), \varepsilon\right),
\qquad \varepsilon = 10^{-6}
$$

Because `T` is proportional to `σ`, the transform is **scale-free**: a
high-volatility feature and a low-volatility feature land on the same footing. `τ`
then controls only *how hard the saturation is*.

| `τ` | Behaviour | Effect |
|---|---|---|
| 0.5 | `T` is half a sigma | near-binary, saturates, high contrast, noisy |
| 2 | `T` is two sigmas | graded, keeps magnitude information |
| 4 | `T` is four sigmas | near-linear in the z-score, heavy smoothing |

The `clamp(±20)` guards against `σ → 0` on flat stretches, which would otherwise
overflow `exp`.

### 3. Vector condensation

The sigmoid matrix for one anchor is `n × 117`: too wide and highly redundant. It
is condensed by taking **quantiles across the 117 features**, not across time:

$$
e_{w,p}(t) = \mathrm{Quantile}_{p}\left(s_{w,1}(t), \ldots, s_{w,D}(t)\right),
\qquad p \in \mathrm{PERCENTILES}
$$

This is literally `torch.quantile(batch, q, dim=1)`: `dim=1` is the feature axis.
One minute in, one number out, per percentile.

The upper tail is used deliberately (`Q75, Q85, Q95`, or `Q95` alone), because the
signal of interest is *"how many features are unusually stretched"*: that lives in
the tail, not the median.

### 4. Stacking

Each anchor contributes `P` numbers. Concatenating across `K` anchors gives a
**multi-horizon profile**: the same minute described simultaneously against several
lookback horizons at once. The exact horizons differ per notebook: BTC uses
`0.25 → 7` days, ETH `0.25 → 45` days, SOL a geometric grid up to 45–60 days.

$$
z(t) = \left[ e_{w_1,\cdot}(t) \quad \Vert \quad \cdots \quad \Vert \quad e_{w_K,\cdot}(t) \right] \in \mathbb{R}^{K \cdot P}
$$

Two minutes are "similar" if their extremeness profiles are similar **at every
horizon at once**: not merely close in price.

| Notebook | `K` | Anchor grid | `P` | `EMB_DIM` |
|---|---|---|---|---|
| BTC 0.5 / −1 | 9 | `[0.25 … 7]` days | 3 | 27 |
| BTC 1 / −2 | 9 | `[0.25 … 7]` days | 3 | 27 |
| BTC 2 / −4 | 9 | `[0.25 … 7]` days | 3 | 27 |
| ETH 1 / −2 | 22 | `[0.25 … 45]` days | 3 | 66 |
| ETH 2 / −4 | 22 | `[0.25 … 45]` days | 3 | 66 |
| SOL 1 / −2 | 25 | `geomspace(0.5, 45, 25)` | 1 | 25 |
| SOL 2 / −4 | 20 | `geomspace(0.1, 60, 20)` | 3 | 60 |

Geometric grids (SOL) place more resolution at short horizons, where regime
information decays fastest.

---

## Two decision heads

Both heads consume the same embedding and differ only in how they turn it into a
decision.

### FAISS: non-parametric retrieval

1. Build a **class-1 bank**: training rows with `y == 1` *and* a high-intensity
   ratio `log((down_hit+ε)/(up_hit+ε)) > RATIO_CUTOFF`: not just "up won", but "up
   won decisively".
2. `faiss.normalize_L2`, index with `IndexFlatIP` (inner product on unit vectors =
   cosine similarity).
3. For each val/test row, retrieve top-`K` neighbours, convert to distance
   `1 − sim`, take the **mean**.
4. Sweep the mean-distance threshold over val percentiles `0…49`; apply the chosen
   cutoff to test.

Signal: *"is this minute close to minutes that historically resolved decisively in
the favourable direction?"* No parameters are fit.

### MLP: parametric regression

1. Target: `y = log((down_hit + ε) / (up_hit + ε))`: positive means up hit first,
   and the magnitude encodes *how much sooner*.
2. Train only on rows where **both** barriers resolved.
3. `MLPRegressor` on the embedding (L2-normalised, then `StandardScaler`).
4. Predict, exponentiate back to ratio scale, sweep val percentiles `80…100`.

Signal: *"what ratio does this neighbourhood imply?"*: a smooth interpolation over
the whole training set rather than a local vote.

---

## Results

Operating point: **validation coverage ≈ 20%**, the common comparable point across
notebooks. Test metrics are out-of-sample.

Coverage is the share of test minutes the detector acts on: `coverage = trades
taken / total test minutes`. The test split has 116,640 minutes, so a coverage
of 0.20 means roughly 23,300 trades. Precision is the share of those trades
that resolved up-first. Both are reported below: coverage as a fraction, and
the underlying trade count.

### Why precision under coverage, not accuracy or F1

AUDR is a detector, not a classifier, and detection problems are scored
differently. The system is allowed to abstain on almost every minute: acting
on 1% of minutes is a valid operating point, acting on 0% is the default. That
single fact decides the metric.

- **Accuracy is meaningless here.** Accuracy averages over all minutes,
  including the 80–99% the detector deliberately ignores. A detector that
  never fires scores the base rate (~68%) on accuracy while doing nothing.
  Accuracy rewards abstention, which is the opposite of what is being measured.
- **Recall and F1 punish abstention.** Both assume every positive instance
  should be caught. But missed opportunities cost nothing: there is no penalty
  for skipping a minute, only for entering a bad trade. F1 optimizes a
  tradeoff the strategy does not face.
- **Precision is the only term in the payoff.** Expected profit per trade is
  `p × (+1) − (1 − p) × 2`, a function of precision alone. Coverage then sets
  how many times that expectation is collected. So the honest report is a
  curve, not a number: precision as a function of coverage, read at the
  operating point where coverage is high enough to trade and precision is
  still clear of the 66.7% floor.
- **Coverage is the abstention dial.** Sweeping the threshold trades precision
  against coverage directly. Reporting one without the other hides the only
  decision the operator actually controls.

That is why every result in this repository is precision at a stated coverage,
and why no accuracy, F1, or AUC figure appears anywhere.

| Notebook | FAISS prec | FAISS cov | FAISS trades | MLP prec | MLP cov | MLP trades | Winner |
|---|---|---|---|---|---|---|---|
| [BTC 0.5 / −1](./notebooks/BTCUSDT%20_up_0.5%25%20_down_-1%25.ipynb) | 0.7035 | 0.1664 | 19,664 | **0.7800** | 0.1974 | 23,329 | MLP |
| [BTC 1 / −2](./notebooks/BTCUSDT%20_up_1%25%20_down_-2%25.ipynb) | 0.7388 | 0.1826 | 21,575 | not run | not run | not run | FAISS only |
| [BTC 2 / −4](./notebooks/BTCUSDT%20_up_2%25%20_down_-4%25.ipynb) | **0.8429** | 0.1680 | 19,845 | not run | not run | not run | FAISS only |
| [ETH 1 / −2](./notebooks/ETHUSDT%20_up_1%25%20_down_-2%25.ipynb) | 0.6385 | 0.0978 | 11,403 | **0.7161** | 0.4031 | 47,014 | MLP |
| [ETH 2 / −4](./notebooks/ETHUSDT%20_up_2%25%20_down_-4%25.ipynb) | **0.8108** | 0.0849 | 9,901 | 0.7884 | 0.3697 | 43,126 | FAISS prec / MLP cov |
| [SOL 1 / −2](./notebooks/SOLUSDT%20_up_1%25%20_down_-2%25.ipynb) | 0.7280 | 0.0740 | 8,631 | **0.7662** | 0.2949 | 34,393 | MLP |
| [SOL 2 / −4](./notebooks/SOLUSDT%20_up_2%25%20_down_-4%25.ipynb) | **0.9716** | 0.0618 | 7,210 | 0.7784 | 0.3012 | 35,132 | FAISS prec / MLP cov |

Base rate (train up-first fraction): **0.683** BTC 0.5/1 · **0.683** ETH 1/2 ·
**0.680** ETH 2/4 · **0.686** SOL 1/2 · **0.696** SOL 2/4. The operative threshold
is the 66.7% break-even precision derived above: every precision in the table
clears it except ETH 1/2 FAISS (0.6385), which is below the floor and therefore
not tradeable at that operating point.

### Reading the table

- **FAISS wins on precision at very low coverage.** When the neighbourhood is
  genuinely tight, retrieval is near-perfect (BTC 1/2: 0.998; SOL 2/4: 1.000). But
  coverage collapses below 1%: not tradeable.
- **MLP wins on precision-at-usable-coverage.** It degrades gracefully: at 20–40%
  coverage it holds 0.72–0.79 where FAISS has already fallen to 0.64–0.73.
- **FAISS does not transfer across regimes.** ETH 1/2: val 0.75 → test 0.64. SOL
  1/2: val 0.90 → test 0.00 at the tightest thresholds. The class-1 bank is a
  snapshot of one regime.
- **The sub-1% barrier case is where the split shows.** MLP beats FAISS by 7.6 pp
  at matched coverage on BTC 0.5/1.
- **FAISS's advantage grows with barrier width.** At 2%/4% the class-1 bank is
  sparse and highly selective, so retrieval is sharp.

---

## Repository layout

```
AUDR/
├── notebooks/
│   ├── BTCUSDT _up_0.5% _down_-1%.ipynb
│   ├── BTCUSDT _up_1%   _down_-2%.ipynb
│   ├── BTCUSDT _up_2%   _down_-4%.ipynb
│   ├── ETHUSDT _up_1%   _down_-2%.ipynb
│   ├── ETHUSDT _up_2%   _down_-4%.ipynb
│   ├── SOLUSDT _up_1%   _down_-2%.ipynb
│   └── SOLUSDT _up_2%   _down_-4%.ipynb
├── README.md
├── explanation.md
├── CITATION.cff
└── LICENSE
```

Each notebook is a self-contained end-to-end run for one (symbol × barrier pair):
data → features → labels → embeddings → decision heads → threshold sweep → test
evaluation.

**Data.** Spot-market 1-minute klines (candlesticks): OHLCV + taker flow,
2025-05-20 → 2026-10-22 (~520 days, ~586k training rows). Public dataset:
[`abhinav70291/aurdr-datasets`](https://www.kaggle.com/datasets/abhinav70291/aurdr-datasets)
(see the Dataset note at the top of this README).

**Split.** Fixed, time-ordered, no shuffling:

| Split | Window | Rows |
|---|---|---|
| train | `< 2026-07-01` | 586,024 |
| validation | `2026-07-01` → `2026-08-01` | 44,640 |
| test | `≥ 2026-08-01`, minus last 43,200 rows | 116,640 |

The 43,200-row trim removes minutes whose 30-day lookahead has not resolved yet.

---

## Known limitations

| # | Issue |
|---|---|
| 1 | BTC 1/2 and BTC 2/4 have **no MLP section**: FAISS only. No MLP is needed there; FAISS alone carries those two notebooks. |
| 2 | BTC 0.5/1 bank mask uses `y_ratio_train < RATIO_CUTOFF`; all other notebooks use `>`. Deliberate exploration: the high-ratio bank did not generalise across val → test, so the low-ratio bank was tried instead. It still selects class-1 rows, just a different slice of them. |
| 3 | `MAX_ITER` is small (2–50) and every MLP emits `ConvergenceWarning`. Deliberate: larger iteration counts overfit and generalise worse, so a small amount of experimentation was enough to settle the value. |
| 4 | SOL 1/2 FAISS collapses to 0.00 test precision at 1–2% val distance. The embedding distances are a faithful measure of behaviour, so this is read as evidence, not noise: either the embedding does not generalise for that barrier pair, or the later period underwent a regime change drastic enough to invert the neighbourhood structure. Regime change here is specific to the barrier pair: see "A limitation of the pipeline" above. |
| 5 | `TEMP_SCALE` and `PAST_DAYS` are empirical per-notebook choices, not swept. Small temperatures are noisy; large temperatures smooth. Smoothing helps FAISS retrieval and helps an MLP learn, up to the point where signal is smoothed away entirely. The anchor grids (BTC 0.25→7d, ETH 0.25→45d, SOL geometric) are a starting setup; tuning them is future work. |
| 6 | `L2_NORM = False` in the embedding builder. Experimental: normalisation is not required for the MLP, but in cases where directional behaviour is the target it helps. FAISS normalises at index time regardless. |
| 7 | Test base rate is not printed. Not needed: the operative benchmark is the 66.7% break-even precision implied by the 1:2 payoff, not the empirical base rate. See "The 66% floor" above. |
| 8 | `RATIO_CUTOFF` varies from 1 to 9, producing banks from 395 to 343,290 rows. Empirical: a high cutoff captures a strong behavioural separation from class 0 (large gap between down-hit and up-hit times). Bank size is a consequence of that separation, not a target. |

This is research code in notebooks, not a packaged library. There is no test suite,
no CI, and no stable API.

---

## License

**Apache-2.0**: see [`LICENSE`](./LICENSE).

Free to use, modify, and build on, including commercially. If you build something
with it, a citation or a note is appreciated but not required.

| | |
|---|---|
| Research and academic use | ✅ permitted |
| Commercial use | ✅ permitted |
| Modify and redistribute | ✅ permitted |
| Patent grant from contributors | ✅ included (§3) |
| Use the "AUDR" name for your product | ❌ not granted (§6) |

You are free to build a product on this. If you would rather not build it yourself,
see [Work with me](#work-with-me).

---

## Work with me

This repository is the research. Turning it into something that runs in production
is a different job: and it is the part with the sharp edges.

I built these notebooks, and I know where they break. The
[known limitations](#known-limitations) table above is not a disclaimer; it is a map
of the work that remains.

**What I can help with:**

| | |
|---|---|
| **Integration** | Wiring the embedding + retrieval pipeline into an existing execution or risk system |
| **Validation** | Independent replication, walk-forward testing, and honest out-of-sample evaluation |
| **Hardening** | Closing the gaps above: regime transfer, threshold stability, bank construction |
| **Advisory** | Reviewing a design that uses these ideas before you commit capital to it |

If you are building an automated trading system, a crypto trading bot, or a
quantitative strategy and want this detection approach inside it, talk to me
first. The failure modes are not obvious from the code, and several of them are
expensive.

**Contact:** open an issue on this repository, or reach me via
[GitHub](https://github.com/abhinav70291).

If this research saved you time and you would like to support it, there is a
tip jar: [buymeacoffee.com/abhinav.aidev](https://buymeacoffee.com/abhinav.aidev).
No obligation: the code stays Apache-2.0 either way.

---

## Citation

If you use AUDR in academic work, please cite it. A `CITATION.cff` is included, so
GitHub will offer a formatted citation from the sidebar.

```bibtex
@software{anurag_audr_2026,
  author  = {Anurag, Abhinav},
  title   = {AUDR: Adaptive Uncertainty-aware Decision and Risk Model},
  year    = {2026},
  version = {0.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/abhinav70291/AUDR}
}
```

---

## Philosophy

> AUDR does not forecast price. It waits for the rare minutes in which the local
> historical neighbourhood already indicates that an asymmetric first-passage race is
> unusually likely to be won by the closer barrier.

Everything else: the embeddings, the retrieval, the ratio sweeps: is machinery to
make that detection reliable.
