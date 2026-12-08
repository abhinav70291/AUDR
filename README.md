                                                                ```
                                                                    █████╗ ██╗   ██╗██████╗ ██████╗ 
                                                                   ██╔══██╗██║   ██║██╔══██╗██╔══██╗
                                                                   ███████║██║   ██║██║  ██║██████╔╝
                                                                   ██╔══██║██║   ██║██║  ██║██╔══██╗
                                                                   ██║  ██║╚██████╔╝██████╔╝██║  ██║
                                                                   ╚═╝  ╚═╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═╝
                                                                ```

# AUDR — Asymmetric First-Passage Opportunity Detector

AUDR is **not** a price predictor.

It is a **first-passage problem** detector that scans every minute of market data and answers a single, narrow question:

> Right now, does the current state of the market look like past states where an *asymmetric* barrier pair (up +1% / down –2%) was resolved in our favour more often than chance?

If the answer is yes, we have a high-certainty entry opportunity. If not, we do nothing.

## The Core Insight

Most quantitative trading systems try to *predict* the future direction of price. AUDR deliberately refuses to do that.

Instead it reduces the problem to pure **detection**:

1. Define two competing absorbing barriers relative to the current close:
   - Upper barrier: `+1%`
   - Lower barrier: `–2%`

2. Look forward a fixed horizon (here 30 days) and record which barrier is hit first. This is a classic **first-passage time** problem.

3. Because the barriers are asymmetric (the upside target is only half the size of the downside risk), the unconditional probability of hitting the upper barrier first is already statistically favourable. The base rate is no longer 50/50.

4. Therefore the modelling task collapses from “predict the future” into the much easier task of **recognising states that historically exhibited even better first-passage statistics** than the already-favourable base rate.

In other words: once the payoff asymmetry is baked into the label definition, classification becomes detection of favourable local geometry in feature space.

## Why the 1 : 2 Ratio Matters

- An up-hit claim with barriers of equal magnitude (±1%) is a pure directional bet. The model must genuinely predict the future.
- An up-hit claim with barriers +1% / –2% changes the mathematics. The process has a built-in statistical edge simply because the upper barrier is closer. Hitting the upper barrier first is the more probable outcome under random-walk-like dynamics (and under the empirical distribution of crypto returns).
- Consequently the learning problem is no longer “will price go up?” but “does the current minute look like the minutes in history where this already-favourable race was won even more cleanly than average?”

This is why AUDR only claims the **up-hit** side of the asymmetric pair. The symmetric experiment (down-hit first with –1% / +2%) does **not** produce usable edge; the geometry that favours the closer barrier does not transfer cleanly to the opposite direction.

## What the Pipeline Actually Does

1. **Feature construction**  
   Strictly causal lag features of OHLCV + trade flow. No future leakage.

2. **Rolling sigmoid embeddings**  
   For many past windows (from a few hours to ~45 days) we compute a temperature-scaled sigmoid of each feature relative to its own rolling mean and standard deviation. Percentiles of these sigmoid values become a compact embedding of “how extreme is the current state relative to its recent history?”

3. **Class-1 bank + FAISS retrieval**  
   We keep only the historical minutes that *did* hit the upper barrier first. At inference time we retrieve the K nearest neighbours of the current embedding from this pure class-1 bank (cosine similarity).

4. **Local first-passage statistics**  
   From the retrieved neighbours we extract the distribution of their actual up-hit and down-hit times. Simple summary features (percentiles, IQR ratios, median distance, etc.) become the final signal.

5. **Threshold sweep**  
   We look for regions of the retrieval feature space where precision is high and coverage is still usable. Those regions are the “opportunities” AUDR is willing to take.

## Philosophy in One Sentence

> We do not forecast price. We only wait for the rare minutes in which the local historical neighbourhood already tells us that an asymmetric first-passage race is unusually likely to be won by the closer barrier.

Everything else — the embeddings, the retrieval, the ratio sweeps — is just machinery to make that detection reliable.
