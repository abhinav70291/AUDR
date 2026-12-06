# AUDR
### Adaptive Uncertainty-Aware Decision and Risk Model

**AUDR** is an independent quantitative research project exploring how historical market analogues can be used to estimate directional confidence and uncertainty in financial markets.

Rather than relying exclusively on conventional prediction probabilities, AUDR investigates the structure of retrieved historical outcomes: how quickly price barriers were reached, how consistently similar market conditions resolved, and how uncertainty changes across different retrieval neighborhoods.

The objective is to develop a reusable framework for **uncertainty-aware market decisions**, with an emphasis on selective predictions, confidence calibration, and risk-aware filtering.

---

## 1. Motivation

A prediction alone does not describe the uncertainty surrounding it.

Two market observations may receive similar directional predictions while exhibiting very different historical behavior:

- One may closely resemble historical situations that resolved consistently.
- Another may retrieve similar situations with widely dispersed outcomes and resolution times.

AUDR investigates whether these differences can be quantified through historical retrieval and used to distinguish stronger decision opportunities from weaker ones.

The central research question is:

> Can the structure and outcome distribution of historical analogues provide a more reliable measure of directional confidence and uncertainty?

---

## 2. Core Approach

AUDR combines representation learning, similarity-based retrieval, and neighborhood outcome analysis.

### 2.1 Market Representation

Historical market observations are transformed into numerical embeddings representing their preceding market conditions.

The representations incorporate rolling historical information, including percentile-based features across multiple lookback windows.

The objective is to capture market regimes through their historical structure rather than relying only on individual indicators or recent price changes.

### 2.2 Historical Retrieval

For each observation, AUDR retrieves its nearest historical analogues from a reference dataset using cosine similarity.

The retrieved neighborhood provides a collection of historical outcomes against which the current observation can be evaluated.

Retrieval distance is retained as an independent measure of neighborhood similarity.

### 2.3 Outcome-Time Analysis

Beyond examining whether a historical analogue reached a particular price barrier, AUDR investigates **when** that event occurred.

For each retrieved observation, the framework retains:

- Upward barrier hit time
- Downward barrier hit time
- Retrieval distance
- Hit validity and missing-event information

This enables the analysis of outcome timing, dispersion, concentration, and relative resolution behavior.

### 2.4 Uncertainty Estimation

AUDR explores multiple neighborhood-level uncertainty measures, including:

- Hit-time percentiles
- Interquartile ranges
- Relative dispersion between upward and downward hit times
- Distance-conditioned outcome distributions
- Time-window hit fractions
- Relative concentration of competing outcomes

An example experimental measure compares the fraction of retrieved upward hit times occurring within \(x\) against the fraction of downward hit times occurring within \(2x\).

These measures are designed to characterize the structure of historical outcomes, not merely their majority class.

---

## 3. Decision and Risk Framework

AUDR investigates how retrieval quality and outcome uncertainty can be combined into selective decision rules.

A decision may depend on multiple conditions:

1. **Similarity:** Are the retrieved analogues sufficiently close?
2. **Outcome consistency:** Do their historical outcomes exhibit a coherent pattern?
3. **Resolution behavior:** Do favorable outcomes occur within a relatively concentrated time window?
4. **Uncertainty:** How dispersed are the competing outcome times?
5. **Selectivity:** Does applying the conditions improve precision without eliminating practically useful coverage?

The framework evaluates these decisions using:

| Metric | Purpose |
|---|---|
| Precision | Reliability of accepted predictions |
| Coverage | Fraction of observations accepted |
| Recall | Fraction of positive outcomes captured |
| Precision × Coverage | Joint measure of reliability and selectivity |
| Threshold transfer | Consistency of validation-derived rules on unseen data |

AUDR prioritizes selective decision quality over aggregate classification accuracy alone.

---

## 4. Experimental Methodology

Experiments use chronological data splits to preserve temporal ordering:

- **Training:** Historical reference observations and model development.
- **Validation:** Threshold derivation and experimental selection.
- **Testing:** Evaluation using thresholds transferred unchanged from validation.

Threshold sweeps examine how precision and coverage evolve as similarity and uncertainty constraints are relaxed.

Rather than reporting only isolated optimal thresholds, AUDR emphasizes the behavior of complete threshold curves and their consistency across validation and testing periods.

This helps investigate whether an observed relationship is transferable or merely specific to one sample.

---

## 5. Research Scope

The project investigates:

- Multi-market historical analogue retrieval
- Multi-scale market representations
- Barrier-based directional outcomes
- Neighborhood-level outcome distributions
- Hit-time uncertainty and relative concentration
- Retrieval-distance-conditioned decision rules
- Selective prediction and risk-aware filtering
- Validation-to-test transfer of decision thresholds

The current research includes experiments on cryptocurrency market data and multiple upward movement magnitudes.

The initial emphasis is on identifying conditions associated with upward barrier resolution. Broader directional decision-making requires separate evaluation.

---

## 6. Design Principles

AUDR is guided by several principles:

**Historical evidence over isolated predictions**

Evaluate the distribution of retrieved outcomes rather than relying exclusively on a single predicted probability.

**Uncertainty as a first-class variable**

Represent dispersion, timing, and consistency explicitly.

**Separation of similarity and confidence**

A close historical match does not automatically imply a reliable outcome.

**Chronological evaluation**

Derive decision thresholds from validation data and transfer them unchanged to testing.

**Selective decisions**

Allow the framework to abstain when historical evidence is insufficient.

**Reproducible experimentation**

Retain raw retrieval outputs and intermediate measurements so alternative uncertainty formulations can be evaluated without repeating expensive retrieval operations.

---

## 7. Project Status

AUDR is an ongoing independent quantitative research project.

Current work focuses on:

- Comparing retrieval neighborhood sizes
- Evaluating hit-time dispersion and percentile relationships
- Testing relative hit-time concentration measures
- Examining distance-conditioned precision and coverage
- Assessing uncertainty transfer between validation and test periods

The framework and its experimental conclusions are subject to revision as additional markets, periods, and decision formulations are evaluated.

Results should be interpreted as empirical research findings, not as evidence of guaranteed predictive performance.

---

## 8. Data and Reproducibility

The project aims to release processed research datasets and reusable experimental components where permitted by the relevant data-source terms.

Dataset documentation should specify:

- Market and exchange
- Sampling frequency
- Observation period
- Feature construction
- Barrier definitions
- Lookahead horizon
- Label semantics
- Chronological split boundaries
- Preprocessing and embedding configuration

Raw exchange data redistribution is not assumed. Processed datasets and derived features remain subject to applicable source terms and licensing restrictions.

---

## 9. Disclaimer

AUDR is an independent research project for quantitative analysis and experimentation.

It is not financial advice, an investment recommendation, or a guarantee of future market performance. Historical relationships may not persist under changing market conditions. Any practical deployment requires independent validation, transaction-cost analysis, and risk controls.

---

## 10. Project Name

**AUDR — Adaptive Uncertainty-Aware Decision and Risk Model**

A research framework for studying how historical similarity, outcome distributions, and uncertainty can inform selective decisions in financial markets.
