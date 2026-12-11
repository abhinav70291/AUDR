# TBD: Open Questions for README

> Review doc. Answer inline under each **Your answer:** line, then hand back.
> Nothing here has been edited into [README.md](./README.md) yet.

---

## 1. Literal TBDs in the results table

[README.md](./README.md) lines 250–251:

| Notebook | FAISS prec | FAISS cov | MLP prec | MLP cov | Winner |
|---|---|---|---|---|---|
| BTC 1 / −2 | 0.7388 | 0.1826 | TBD | TBD |: |
| BTC 2 / −4 | **0.8429** | 0.1680 | TBD | TBD |: |

**Why missing:** both BTC notebooks import `MLPClassifier` but never use it. Their
cell structure goes embedding → FAISS directly, skipping the MLP block present in
the other five notebooks.

**Your answer:** No need. FAISS alone carries those two notebooks: no MLP required.

---

## 2. Missing numbers (not marked TBD, but absent)

| Item | Status |
|---|---|
| Test base rate, all 7 notebooks | Never printed: only train up-first fraction. Lift over base rate cannot be judged on test. |
| Train base rate, BTC 1/−2 and BTC 2/−4 | Not printed either (no MLP section = no print). The other five: 0.683 / 0.683 / 0.680 / 0.686 / 0.696. |
| BTC 1/−2, BTC 2/−4 MLP hyperparameters | Don't exist: nothing to report. |

**Your answer:** Base rates are not needed. What matters is base *precision*:
for any 1:2 barrier pair, break-even precision is 66.7% (need >2 correct per 1
incorrect at equal stake/leverage to be net positive). That floor is known for
every notebook and every result clears it except ETH 1/2 FAISS. Explain this in
the markdown. → Done: "The 66% floor" subsection added to README, base-rate line
in both files now points at it, limitation #7 rewritten.

---

## 3. Missing experiments behind the limitations table

| # | Gap | Concrete values found in notebooks |
|---|---|---|
| 5 | `TEMP_SCALE` hand-tuned, no ablation | BTC 0.5/1: 0.5 · BTC 1/2: 4 · BTC 2/4: 2 · ETH both: 0.5 · SOL 1/2: 4 · SOL 2/4: 2 |
| 5 | `PAST_DAYS` hand-tuned, no ablation | BTC: 0.25→7d (K=9) · ETH: 0.25→45d (K=22) · SOL 1/2: geomspace 0.5→45 (K=25) · SOL 2/4: geomspace 0.1→60 (K=20) |
| 3 | `MAX_ITER` convergence | BTC 0.5/1: 2 · ETH 1/2: 50 · ETH 2/4: 5 · SOL 1/2: 2 · SOL 2/4: 2: all five MLP notebooks emit `ConvergenceWarning` |
| 8 | `RATIO_CUTOFF` not comparable | 2 · 1.0 · 7.0 · 9 · 1 · 5 · 2 → banks of 135,886 · 341,486 · 675 · 395 · 343,290 · 57,852 · 264,780 rows |

**Your answer:** `TEMP_SCALE` is empirical: small = noisy, large = smooth, and
smoothing helps both FAISS and MLP until signal is smoothed away. `PAST_DAYS`
same: empirical base setup, tuning later. `MAX_ITER` can't be tuned much: more
iterations overfit and generalise worse, so a little experimentation suffices.
`RATIO_CUTOFF` = high intensity / large gap between down-hit and up-hit times;
empirically captures strong behavioural separation from class 0. → Done:
limitations #3, #5, #8 rewritten in both files.

---

## 4. Inconsistencies needing a decision, not data

| # | Issue | Decision needed |
|---|---|---|
| 2 | BTC 0.5/1 bank mask uses `< RATIO_CUTOFF`; all six others use `>` | Bug to fix, or deliberate variant? Its bank (135,886 rows) selects low-intensity rows, unlike every other notebook. |
| 6 | `L2_NORM=False` in builder; FAISS normalises at index time, MLP uses raw embeddings | Document as-is, or standardise? |
| 4 | SOL 1/2 FAISS → 0.00 test precision at tight thresholds | Unexplained anomaly. Needs investigation before any claim is made about it. |

**Your answer:** BTC 0.5/1 `<` is deliberate exploration: the high-ratio bank
didn't generalise val → test, so the low-ratio slice was tried (still class-1).
`L2_NORM=False` is experimental: not required for MLP, but helps when capturing
directional behaviour. SOL 1/2 FAISS 0.00 is real evidence, not noise: the
embedding distances faithfully measure behaviour, so either the embedding
doesn't generalise for that pair or the later period had a drastic regime
change: and regime change is specific to the barrier pair. Key point for the
intro: an embedding that works for one TP/SL pair may not work for another;
either find the pair the embedding works for, or tune the embedding to work for
any pair (harder problem). → Done: "A limitation of the pipeline" subsection
added to README intro; limitations #2, #4, #6 rewritten in both files.

---

## 5. Resolution options

| Option | What it does | Cost | Caveat |
|---|---|---|---|
| **A. Doc-only** | Replace TBD cells with "not run: FAISS only", add the config values from §3 above, keep limitations as-is | Minutes, no compute | Table stays incomplete, but honest |
| **B. Local rerun** | Rebuild BTC 1/2 + 2/4 embeddings from local data, run the missing MLP block | Hours of compute | Local `BTCUSDT_1m.csv` matches train/val counts exactly (586,024 / 44,640) but test is longer (118,159 trimmed vs 116,640): numbers would not be bit-identical to the notebooks |
| **C. Kaggle rerun** | Add MLP block to the two BTC notebooks, rerun there | Hours, GPU available | Bit-identical test set; modifies notebooks |

**Recommendation:** A now, C later if the MLP comparison for BTC matters. B is the
worst of both: real compute for numbers that don't match the published FAISS rows
beside them.

**Your answer (pick A / B / C, or a mix):** A: doc-only. Done: TBD cells →
"not run", limitations rewritten with rationale, 66% floor + pipeline-limitation
subsections added. No compute run, notebooks untouched.
