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

If yes, there is a candidate entry. If not, the system does nothing — **avoidance**
is the default state, not a failure mode.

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

1. Define two competing absorbing barriers relative to the current close — an upper
   barrier and a lower barrier.
2. Look forward a fixed horizon and record which barrier is hit first. This is a
   classic **first-passage time** problem.
3. Because the barriers are asymmetric — the upside target is half the size of the
   downside risk — the unconditional probability of hitting the upper barrier first
   is already favourable. The base rate is not 50/50. Measured on the training
   split it sits at **0.68–0.70**.
4. The modelling task therefore collapses from *"predict the future"* into the much
   easier task of **recognising states that historically exhibited even better
   first-passage statistics** than the already-favourable base rate.

Once the payoff asymmetry is baked into the label definition, classification
becomes detection of favourable local geometry in feature space.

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

---

## Embedding creation

This is the part worth understanding. The full treatment, with diagrams, lives in
[`explanation.md`](./explanation.md); the short version follows.

### 1. Rolling anchor sigmoid

For each anchor window `w` (a lookback in minutes) and each feature `d`, compute the
rolling mean and standard deviation, then squash the deviation through a sigmoid:

$$
s_{w,d}(t) = \mathrm{sigmoid}\left(\mathrm{clamp}\left(\frac{x_{t,d} - \mu_{w,d}(t)}{T_{w,d}(t)},\ -20,\ +20\right)\right)
$$

Rolling moments are computed with **prefix sums** — two `cumsum` passes per feature
chunk — so every anchor costs `O(n·D)` instead of `O(n·w·D)`. The window length
drops out of the complexity entirely.

Anchors are built sequentially, one resident on GPU at a time, keeping peak memory
at `n × D` rather than `n × D × K`. Cold-start rows (`t < w`) fall back to
`μ ← x_t`, `σ ← 1`, which yields `sigmoid(0) = 0.5` — neutral, not a spurious
extreme.

### 2. Temperature smoothness

The temperature is **not a constant**. It is the anchor's own rolling standard
deviation, scaled by a tunable `τ`:

$$
T_{w,d}(t) = \max\big(\tau \cdot \sigma_{w,d}(t),\ \varepsilon\big),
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

The sigmoid matrix for one anchor is `n × 117` — too wide and highly redundant. It
is condensed by taking **quantiles across the 117 features**, not across time:

$$
e_{w,p}(t) = \mathrm{Quantile}_{p}\left(s_{w,1}(t), \ldots, s_{w,D}(t)\right),
\qquad p \in \mathrm{PERCENTILES}
$$

This is literally `torch.quantile(batch, q, dim=1)` — `dim=1` is the feature axis.
One minute in, one number out, per percentile.

The upper tail is used deliberately (`Q75, Q85, Q95`, or `Q95` alone), because the
signal of interest is *"how many features are unusually stretched"* — that lives in
the tail, not the median.

### 4. Stacking

Each anchor contributes `P` numbers. Concatenating across `K` anchors gives a
**multi-horizon profile** — the same minute described simultaneously against several
lookback horizons at once. The exact horizons differ per notebook: BTC uses
`0.25 → 7` days, ETH `0.25 → 45` days, SOL a geometric grid up to 45–60 days.

$$
z(t) = \left[\ e_{w_1,\cdot}(t) \quad \Vert \quad \cdots \quad \Vert \quad e_{w_K,\cdot}(t)\ \right] \in \mathbb{R}^{K \cdot P}
$$

Two minutes are "similar" if their extremeness profiles are similar **at every
horizon at once** — not merely close in price.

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

### FAISS — non-parametric retrieval

1. Build a **class-1 bank**: training rows with `y == 1` *and* a high-intensity
   ratio `log((down_hit+ε)/(up_hit+ε)) > RATIO_CUTOFF` — not just "up won", but "up
   won decisively".
2. `faiss.normalize_L2`, index with `IndexFlatIP` (inner product on unit vectors =
   cosine similarity).
3. For each val/test row, retrieve top-`K` neighbours, convert to distance
   `1 − sim`, take the **mean**.
4. Sweep the mean-distance threshold over val percentiles `0…49`; apply the chosen
   cutoff to test.

Signal: *"is this minute close to minutes that historically resolved decisively in
the favourable direction?"* No parameters are fit.

### MLP — parametric regression

1. Target: `y = log((down_hit + ε) / (up_hit + ε))` — positive means up hit first,
   and the magnitude encodes *how much sooner*.
2. Train only on rows where **both** barriers resolved.
3. `MLPRegressor` on the embedding (L2-normalised, then `StandardScaler`).
4. Predict, exponentiate back to ratio scale, sweep val percentiles `80…100`.

Signal: *"what ratio does this neighbourhood imply?"* — a smooth interpolation over
the whole training set rather than a local vote.

---

## Results

Operating point: **validation coverage ≈ 20%**, the common comparable point across
notebooks. Test metrics are out-of-sample.

| Notebook | FAISS prec | FAISS cov | MLP prec | MLP cov | Winner |
|---|---|---|---|---|---|
| BTC 0.5 / −1 | 0.7035 | 0.1664 | **0.7800** | 0.1974 | MLP |
| BTC 1 / −2 | 0.7388 | 0.1826 | TBD | TBD | — |
| BTC 2 / −4 | **0.8429** | 0.1680 | TBD | TBD | — |
| ETH 1 / −2 | 0.6385 | 0.0978 | **0.7161** | 0.4031 | MLP |
| ETH 2 / −4 | **0.8108** | 0.0849 | 0.7884 | 0.3697 | FAISS prec / MLP cov |
| SOL 1 / −2 | 0.7280 | 0.0740 | **0.7662** | 0.2949 | MLP |
| SOL 2 / −4 | **0.9716** | 0.0618 | 0.7784 | 0.3012 | FAISS prec / MLP cov |

Base rate (train up-first fraction): **0.683** BTC 0.5/1 · **0.683** ETH 1/2 ·
**0.680** ETH 2/4 · **0.686** SOL 1/2 · **0.696** SOL 2/4.

### Reading the table

- **FAISS wins on precision at very low coverage.** When the neighbourhood is
  genuinely tight, retrieval is near-perfect (BTC 1/2: 0.998; SOL 2/4: 1.000). But
  coverage collapses below 1% — not tradeable.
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
├── BTCUSDT _up_0.5% _down_-1%.ipynb
├── BTCUSDT _up_1%   _down_-2%.ipynb
├── BTCUSDT _up_2%   _down_-4%.ipynb
├── ETHUSDT _up_1%   _down_-2%.ipynb
├── ETHUSDT _up_2%   _down_-4%.ipynb
├── SOLUSDT _up_1%   _down_-2%.ipynb
├── SOLUSDT _up_2%   _down_-4%.ipynb
├── README.md
├── explanation.md
├── CITATION.cff
└── LICENSE
```

Each notebook is a self-contained end-to-end run for one (symbol × barrier pair):
data → features → labels → embeddings → decision heads → threshold sweep → test
evaluation.

**Data.** 1-minute OHLCV + taker flow, 2025-05-20 → 2026-10-22 (~520 days, ~586k
training rows), sourced from the Kaggle dataset `abhinav70291/aurdr-datasets`.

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
| 1 | BTC 1/2 and BTC 2/4 have **no MLP section** — FAISS only. Results table has TBD cells. |
| 2 | BTC 0.5/1 bank mask uses `y_ratio_train < RATIO_CUTOFF`; all other notebooks use `>`. Sign inconsistency — that bank selects *low*-intensity rows. |
| 3 | `MAX_ITER = 2` for most MLPs, producing `ConvergenceWarning`. Either intentional heavy regularisation or an unfinished sweep. |
| 4 | SOL 1/2 FAISS collapses to 0.00 test precision at 1–2% val distance. |
| 5 | `TEMP_SCALE` and `PAST_DAYS` are hand-tuned per notebook, not swept. No ablation table. |
| 6 | `L2_NORM = False` in the embedding builder; normalisation is applied later and inconsistently (FAISS normalises at index time, MLP uses `normalize` + `StandardScaler`). |
| 7 | Test base rate is not printed — only the train up-first fraction. Needed to judge lift. |
| 8 | `RATIO_CUTOFF` varies from 1 to 9, producing banks from 395 to 343,290 rows. Not comparable across notebooks. |

This is research code in notebooks, not a packaged library. There is no test suite,
no CI, and no stable API.

---

## License

**Apache-2.0** — see [`LICENSE`](./LICENSE).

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
is a different job — and it is the part with the sharp edges.

I built these notebooks, and I know where they break. The
[known limitations](#known-limitations) table above is not a disclaimer; it is a map
of the work that remains.

**What I can help with:**

| | |
|---|---|
| **Integration** | Wiring the embedding + retrieval pipeline into an existing execution or risk system |
| **Validation** | Independent replication, walk-forward testing, and honest out-of-sample evaluation |
| **Hardening** | Closing the gaps above — regime transfer, threshold stability, bank construction |
| **Advisory** | Reviewing a design that uses these ideas before you commit capital to it |

If you are applying this to a live system, talk to me first. The failure modes are
not obvious from the code, and several of them are expensive.

**Contact:** open an issue on this repository, or reach me via
[GitHub](https://github.com/abhinav70291).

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

Everything else — the embeddings, the retrieval, the ratio sweeps — is machinery to
make that detection reliable.
