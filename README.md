# MarketRegimeDetector

### Market Regime Detection Using Gaussian Hidden Markov Models and Dynamic Portfolio Allocation

An academic Python project focused on financial time-series analysis, market regime detection, statistical modelling, and dynamic portfolio allocation.

---

## 1. Project Overview

This project aims to develop a quantitative framework for detecting different market regimes using Hidden Markov Models (HMMs) and exploiting the resulting regime probabilities to implement a dynamic portfolio allocation strategy.

Financial markets evolve through different conditions, characterised by changes in returns, volatility, and risk. These market conditions are not directly observable and cannot always be identified using fixed thresholds.

The project uses a Gaussian Hidden Markov Model to identify latent market states from historical financial data.

The initial detection model is trained on daily S&P 500 data, using two financial features:

- Daily logarithmic returns.
- Rolling historical volatility.

Once the market regimes have been identified, their statistical characteristics will be analysed to determine whether they correspond to distinct market environments.

The resulting regime probabilities will then be used to adjust portfolio allocations dynamically across a selection of ETFs.

The project is developed incrementally through ten main versions.

The main objectives are to:

- Collect and process historical financial data.
- Calculate relevant financial features.
- Train Gaussian Hidden Markov Models.
- Compare models with different numbers of hidden states.
- Identify and statistically analyse market regimes.
- Calculate filtered regime probabilities.
- Visualise market regimes and their transitions.
- Build a dynamic portfolio allocation framework.
- Backtest the resulting allocation strategy.
- Evaluate its performance and robustness against benchmark portfolios.

---

## 2. Project Roadmap

The project is divided into ten main development stages.

| Version | Main features | Status |
|---|---|---|
| V1 | Historical market data collection and management | Developed |
| V2 | Financial feature engineering | Developed |
| V3 | Gaussian Hidden Markov Model implementation | Developed |
| V4 | HMM model selection using AIC and BIC | Initial comparison completed |
| V5 | Statistical analysis and interpretation of market regimes | Planned |
| V6 | Market regime visualisation | Planned |
| V7 | ETF data collection and management | Planned |
| V8 | Dynamic portfolio allocation | Planned |
| V9 | Portfolio backtesting and performance evaluation | Planned |
| V10 | Walk-forward validation and robustness analysis | Planned |

Each version builds on the previous one while preserving the existing software architecture.

The development process follows four main stages:

- **V1–V4:** Development and selection of the market regime detection model.
- **V5–V6:** Statistical interpretation and visualisation of market regimes.
- **V7–V9:** Development and evaluation of the dynamic portfolio allocation strategy.
- **V10:** Validation and robustness analysis.

---

## 3. Market Data and Feature Engineering

### 3.1. Historical market data

The initial market regime detection model uses historical daily data from the S&P 500 index.

| Parameter | Value |
|---|---|
| Market index | S&P 500 |
| Yahoo Finance ticker | `^GSPC` |
| Data source | Yahoo Finance |
| Frequency | Daily |
| Initial period | January 2010 – December 2025 |
| Main price variable | Closing price |

The S&P 500 is used as the reference market for identifying broad equity market conditions.

The historical data are downloaded using the `yfinance` Python library.

### 3.2. Financial features

The initial HMM uses two observable variables:

\[
X_t =
\begin{bmatrix}
r_t \\
\sigma_t^{(20)}
\end{bmatrix}
\]

Where:

- \(r_t\): daily logarithmic return.
- \(\sigma_t^{(20)}\): rolling volatility calculated over 20 trading observations.

The objective is to describe market conditions through both return behaviour and volatility.

#### 3.2.1. Logarithmic returns

Daily logarithmic returns are calculated from consecutive closing prices:

\[
r_t = \ln\left(\frac{C_t}{C_{t-1}}\right)
\]

Where:

- \(C_t\): closing price at time \(t\).
- \(C_{t-1}\): closing price at time \(t-1\).

Logarithmic returns are used because they are additive over time:

\[
r_{t,t+n} = \sum_{i=1}^{n}r_{t+i}
\]

They also provide a convenient representation of relative price changes.

#### 3.2.2. Rolling volatility

Historical volatility is estimated using a rolling window of 20 daily returns.

First, the rolling mean is calculated:

\[
\bar r_t =
\frac{1}{20}
\sum_{i=0}^{19}r_{t-i}
\]

The rolling sample standard deviation is then:

\[
\sigma_t^{(20)}
=
\sqrt{
\frac{1}{19}
\sum_{i=0}^{19}
(r_{t-i}-\bar r_t)^2
}
\]

The volatility is expressed as a daily, non-annualised standard deviation.

The calculation uses the sample standard deviation, corresponding to `ddof=1` in pandas.

#### 3.2.3. Feature standardisation

The two features have different numerical scales.

To prevent one variable from dominating the estimation procedure, the features are standardised before training the HMM.

For each feature:

\[
Z_t = \frac{X_t-\mu}{s}
\]

Where:

- \(\mu\): estimated feature mean.
- \(s\): estimated feature standard deviation.
- \(Z_t\): standardised feature.

The scaling parameters must be estimated using training data only when performing chronological validation or backtesting.

This prevents future information from influencing the historical model estimation.

---

## 4. V1 – Market Data Collection and Management

The first version establishes the data collection and management framework.

Historical market data are downloaded from Yahoo Finance using `yfinance`.

The data loading component is responsible for:

- Downloading historical financial data.
- Handling download errors.
- Checking whether the returned dataset is empty.
- Logging the download process.
- Returning the historical observations as a pandas DataFrame.

The data management architecture separates data acquisition from data cleaning and storage.

This separation makes it possible to extend the project to additional financial instruments without modifying the existing data loading logic.

The initial dataset contains historical S&P 500 prices.

Additional ETF price data will be introduced in V7 for portfolio construction and backtesting.

---

## 5. V2 – Financial Feature Engineering

The second version introduces the financial variables used by the regime detection model.

Two independent components are responsible for calculating the initial features:

| Component | Responsibility |
|---|---|
| `LogReturns` | Calculates daily logarithmic returns |
| `RollingVolatility` | Calculates rolling historical volatility |
| `FeatureBuilder` | Combines the calculated features |
| `FeatureScaler` | Standardises the feature dataset |

The feature engineering process follows this sequence:

1. Retrieve the historical closing prices.
2. Calculate logarithmic returns.
3. Calculate rolling volatility.
4. Align the resulting time series.
5. Remove observations containing missing values.
6. Standardise the features before model training.

The resulting feature matrix is:

\[
X =
\begin{bmatrix}
r_1 & \sigma_1^{(20)} \\
r_2 & \sigma_2^{(20)} \\
\vdots & \vdots \\
r_T & \sigma_T^{(20)}
\end{bmatrix}
\]

Where \(T\) represents the number of valid observations.

The feature matrix is subsequently passed to the HMM training and prediction components.

---

## 6. V3 – Gaussian Hidden Markov Model

The third version introduces the market regime detection model.

A Hidden Markov Model is a statistical model in which the observed variables depend on an underlying sequence of hidden states.

The hidden states represent latent market regimes that cannot be directly observed.

### 6.1. Hidden market states

Let \(S_t\) represent the hidden market state at time \(t\).

The model assumes that:

\[
S_t \in \{1,2,\ldots,K\}
\]

Where \(K\) is the number of hidden states.

The hidden state sequence follows a first-order Markov process:

\[
P(S_t \mid S_{1:t-1})
=
P(S_t \mid S_{t-1})
\]

The transition probabilities are represented by a matrix:

\[
A =
\begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1K} \\
a_{21} & a_{22} & \cdots & a_{2K} \\
\vdots & \vdots & \ddots & \vdots \\
a_{K1} & a_{K2} & \cdots & a_{KK}
\end{bmatrix}
\]

Where:

\[
a_{ij}=P(S_t=j\mid S_{t-1}=i)
\]

Each row of the transition matrix satisfies:

\[
\sum_{j=1}^{K}a_{ij}=1
\]

### 6.2. Gaussian emission distributions

The observed feature vector is assumed to follow a multivariate Gaussian distribution conditional on the hidden state.

For state \(i\):

\[
X_t \mid S_t=i
\sim
\mathcal N(\mu_i,\Sigma_i)
\]

Where:

- \(\mu_i\): mean vector associated with state \(i\).
- \(\Sigma_i\): covariance matrix associated with state \(i\).

The emission probability density is:

\[
P(X_t\mid S_t=i)
=
\frac{1}
{(2\pi)^{d/2}\sqrt{|\Sigma_i|}}
\exp\left(
-\frac12
(X_t-\mu_i)^T
\Sigma_i^{-1}
(X_t-\mu_i)
\right)
\]

Where \(d\) is the number of observed features.

In the initial implementation:

\[
d=2
\]

The covariance structure is set to `full`, allowing the model to capture the relationship between returns and volatility within each state.

### 6.3. Model estimation

The model parameters are estimated using the Baum-Welch algorithm, an Expectation-Maximisation procedure.

The estimation process aims to maximise the likelihood of the observed feature sequence:

\[
\mathcal L(\theta)
=
\log P(X_{1:T}\mid\theta)
\]

Where \(\theta\) represents the HMM parameters:

\[
\theta=(\pi,A,\mu,\Sigma)
\]

The implementation uses:

`hmmlearn.hmm.GaussianHMM`

Initial model configuration:

| Parameter | Value |
|---|---|
| Model | Gaussian HMM |
| Covariance type | Full |
| Maximum iterations | 100 |
| Random state | 42 |
| Number of hidden states | Configurable |

### 6.4. HMM software components

The HMM implementation is divided into several components.

| Class | Responsibility |
|---|---|
| `HMM` | Initialises and stores the Gaussian HMM model |
| `HMMTrainer` | Trains the model using historical features |
| `HMMPredictor` | Calculates smoothed state probabilities |
| `HMMFilter` | Calculates filtered state probabilities |
| `ModelSelection` | Compares models using information criteria |

### 6.5. Model training

The `HMMTrainer` component receives the feature dataset and an HMM instance.

It converts the features into a NumPy array and trains the underlying Gaussian HMM.

The model parameters are estimated from the historical observations using the Baum-Welch algorithm.

### 6.6. Smoothed state probabilities

The `HMMPredictor` component uses the `predict_proba()` method provided by `hmmlearn`.

It calculates the smoothed probabilities:

\[
P(S_t=i\mid X_{1:T})
\]

These probabilities use the complete observation sequence, including observations occurring after time \(t\).

They are therefore useful for retrospective analysis and visualisation of historical market regimes.

The most likely state is obtained using:

\[
\hat S_t
=
\arg\max_i P(S_t=i\mid X_{1:T})
\]

### 6.7. Filtered state probabilities

The `HMMFilter` component implements the forward filtering procedure.

Unlike smoothed probabilities, filtered probabilities use only the observations available up to the current time:

\[
P(S_t=i\mid X_{1:t})
\]

The prediction step calculates:

\[
\bar{\alpha}_t(j)
=
\sum_{i=1}^{K}
\alpha_{t-1}(i)a_{ij}
\]

The update step incorporates the current observation:

\[
\alpha_t(j)
=
\frac{
P(X_t\mid S_t=j)\bar{\alpha}_t(j)
}{
\sum_{k=1}^{K}
P(X_t\mid S_t=k)\bar{\alpha}_t(k)
}
\]

Where:

- \(\bar{\alpha}_t(j)\): predicted probability of state \(j\).
- \(\alpha_t(j)\): filtered probability of state \(j\).
- \(a_{ij}\): transition probability from state \(i\) to state \(j\).

The resulting probabilities satisfy:

\[
\sum_{j=1}^{K}\alpha_t(j)=1
\]

Filtered probabilities are particularly important for the future portfolio allocation strategy because they do not require future observations.

---

## 7. V4 – HMM Model Selection

The fourth version introduces a model comparison framework.

The objective is to determine a suitable number of hidden states for the market regime detection model.

Several Gaussian HMMs are trained using different values of \(K\).

The initial comparison considers:

\[
K\in\{2,3,4\}
\]

### 7.1. Number of free parameters

For a Gaussian HMM with full covariance matrices, the number of free parameters is:

\[
p =
(K-1)
+
K(K-1)
+
Kd
+
\frac{Kd(d+1)}{2}
\]

The different terms correspond to:

- Initial state probabilities.
- Transition probabilities.
- Gaussian mean vectors.
- Gaussian covariance matrices.

For the initial model, \(d=2\).

| Number of states | Number of free parameters |
|---|---:|
| 2 | 13 |
| 3 | 23 |
| 4 | 35 |

### 7.2. Akaike Information Criterion

The Akaike Information Criterion penalises model complexity while rewarding higher likelihood.

\[
AIC=2p-2\mathcal L
\]

Where:

- \(p\): number of free parameters.
- \(\mathcal L\): maximised log-likelihood.

A lower AIC indicates a better trade-off between model fit and complexity.

### 7.3. Bayesian Information Criterion

The Bayesian Information Criterion introduces a penalty that depends on the number of observations.

\[
BIC=p\ln(T)-2\mathcal L
\]

Where:

- \(p\): number of free parameters.
- \(T\): number of observations.
- \(\mathcal L\): maximised log-likelihood.

A lower BIC indicates a better model according to this criterion.

### 7.4. Initial model comparison results

The first model comparison produced the following results:

| K | Log-Likelihood | AIC | BIC | Converged | Iterations |
|---:|---:|---:|---:|---|---:|
| 2 | -7805.94 | 15637.88 | 15719.75 | True | 17 |
| 3 | -6193.22 | 12432.43 | 12577.29 | True | 97 |
| 4 | -5326.34 | 10722.68 | 10943.11 | True | 38 |

### 7.5. Preliminary interpretation

Among the three tested configurations, the four-state model obtains the lowest AIC and BIC.

Therefore, \(K=4\) is the preferred candidate according to the initial information-criterion comparison.

However, this result does not establish that four states provide the best economically meaningful representation of market conditions.

Further analysis is required to evaluate:

- The statistical characteristics of each state.
- The stability of the estimated parameters.
- The frequency of each regime.
- The persistence of each regime.
- The economic interpretability of the resulting states.

The three-state model also converged after 97 iterations out of the 100 allowed iterations. Its convergence behaviour should be monitored in subsequent experiments.

The selected model will therefore remain subject to further statistical and economic validation.

---

## 8. V5 – Statistical Regime Analysis

The fifth version will focus on interpreting the hidden states identified by the HMM.

The hidden states are initially identified by numerical labels.

They are not automatically classified as bullish, bearish, or neutral regimes.

Their interpretation must be based on their estimated statistical characteristics.

### 8.1. Regime statistics

For each hidden state, the following indicators will be calculated:

- Mean daily return.
- Standard deviation of returns.
- Mean volatility.
- Return skewness.
- Return kurtosis.
- Number of observations.
- Percentage of total observations.

The objective is to identify the differences between the statistical distributions associated with each hidden state.

### 8.2. Transition matrix analysis

The estimated transition matrix describes the probability of moving from one regime to another.

\[
A=(a_{ij})
\]

The diagonal elements represent the probability of remaining in the same regime:

\[
a_{ii}=P(S_t=i\mid S_{t-1}=i)
\]

A high diagonal probability indicates a persistent regime.

### 8.3. Expected regime duration

Under a homogeneous first-order Markov model, the expected duration of state \(i\) is:

\[
D_i=\frac{1}{1-a_{ii}}
\]

Where:

- \(D_i\): expected duration in trading observations.
- \(a_{ii}\): probability of remaining in state \(i\).

This measure provides an estimate of regime persistence.

### 8.4. Regime classification

Once the statistical characteristics have been analysed, the hidden states may be assigned descriptive labels.

For example:

| Statistical characteristics | Possible interpretation |
|---|---|
| Positive average returns and low volatility | Bullish / Low-volatility |
| Negative average returns and high volatility | Bearish / High-volatility |
| Moderate returns and moderate volatility | Intermediate |
| Near-zero returns and low volatility | Stable |

These labels are illustrative.

The final classification will depend on the empirical characteristics of the estimated states.

---

## 9. V6 – Market Regime Visualisation

The sixth version will introduce visualisation tools for analysing the detected market regimes.

The main objective is to make the estimated states and their transitions easier to interpret.

Planned visualisations include:

- S&P 500 historical price series with detected regimes.
- Daily returns coloured according to the predicted state.
- Rolling volatility by market regime.
- Smoothed state probability curves.
- Filtered state probability curves.
- Hidden state transition matrix.
- Regime duration and frequency charts.
- Statistical comparison of the different states.

Both smoothed and filtered probabilities will be displayed where relevant.

Smoothed probabilities are useful for retrospective regime analysis, while filtered probabilities are more appropriate for evaluating information available at each historical date.

---

## 10. V7 – ETF Data Collection

The seventh version will extend the data collection framework to the financial instruments used in the portfolio strategy.

The initial investment universe will contain three ETFs:

| ETF | Asset class | Role in the portfolio |
|---|---|---|
| SPY | US equities | Equity exposure |
| TLT | Long-term US Treasury bonds | Long-duration bond exposure |
| SHY | Short-term US Treasury bonds | Short-duration and lower-duration exposure |

The ETF data will be downloaded independently from the S&P 500 index data used for regime detection.

The distinction is important because the S&P 500 index is used to identify market conditions, whereas the ETFs represent investable portfolio instruments.

The portfolio backtest will use ETF adjusted prices to account for distributions and other relevant price adjustments.

TLT should not automatically be considered a defensive asset in every market environment.

Its long duration makes it sensitive to changes in interest rates, which can result in losses during periods of rising yields.

---

## 11. V8 – Dynamic Portfolio Allocation

The eighth version will introduce a portfolio allocation strategy based on the estimated market regime probabilities.

The objective is to adjust portfolio weights according to the current market environment.

### 11.1. Regime-dependent allocation

Each market regime will be associated with a target portfolio allocation.

The initial allocation hypotheses are:

| Regime | SPY | TLT | SHY |
|---|---:|---:|---:|
| Favourable | 70% | 20% | 10% |
| Intermediate | 40% | 30% | 30% |
| Unfavourable | 10% | 30% | 60% |

These allocations are initial assumptions and will need to be evaluated through backtesting.

They are not intended to represent optimal portfolio weights.

### 11.2. Probabilistic allocation

Instead of relying exclusively on the most likely hidden state, the strategy will use the complete filtered probability distribution.

Let:

\[
P(S_t=i\mid X_{1:t})
\]

represent the probability of being in regime \(i\) at time \(t\).

Let \(w_i\) represent the target portfolio allocation associated with regime \(i\).

The resulting portfolio allocation is:

\[
w_t=
\sum_{i=1}^{K}
P(S_t=i\mid X_{1:t})w_i
\]

This approach produces a weighted combination of the allocations associated with the different regimes.

It avoids abrupt allocation changes caused by small variations in the most likely state.

### 11.3. Portfolio constraints

The allocation framework will ensure that portfolio weights satisfy the required constraints.

For a fully invested long-only portfolio:

\[
\sum_{i=1}^{N}w_{i,t}=1
\]

And:

\[
0\leq w_{i,t}\leq 1
\]

Additional constraints may be introduced to control:

- Maximum asset exposure.
- Minimum asset exposure.
- Portfolio turnover.
- Allocation changes between consecutive rebalancing dates.

---

## 12. V9 – Portfolio Backtesting

The ninth version will introduce the portfolio backtesting engine.

The objective is to evaluate whether the regime-based allocation strategy improves the risk-return profile of a portfolio compared with simpler investment strategies.

### 12.1. Portfolio return calculation

Let:

- \(w_{i,t}\): portfolio weight invested in asset \(i\).
- \(r_{i,t+1}\): return of asset \(i\) between \(t\) and \(t+1\).

The portfolio return is:

\[
r_{p,t+1}
=
\sum_{i=1}^{N}w_{i,t}r_{i,t+1}
\]

The portfolio value evolves according to:

\[
V_{t+1}
=
V_t(1+r_{p,t+1})
\]

Before transaction costs are incorporated.

### 12.2. Avoiding look-ahead bias

The portfolio allocation must only use information available at the time the investment decision is made.

The filtered regime probabilities are therefore used instead of smoothed probabilities.

The implementation must also respect the timing of the market data.

If the features for day \(t\) are calculated using the closing price of day \(t\), the resulting portfolio weights should normally be applied from day \(t+1\).

This prevents the strategy from using information that would not have been available when the portfolio decision was made.

### 12.3. Transaction costs

Portfolio rebalancing generates transaction costs.

The strategy will incorporate costs based on the amount of portfolio turnover.

A basic turnover measure is:

\[
Turnover_t
=
\sum_{i=1}^{N}
|w_{i,t}-w_{i,t-1}|
\]

Transaction costs can then be modelled as:

\[
Cost_t=c\cdot Turnover_t
\]

Where \(c\) represents the assumed transaction cost rate.

The exact convention used for turnover and transaction costs will be specified in the backtesting implementation.

### 12.4. Benchmark comparison

The dynamic allocation strategy will be compared against two reference portfolios:

| Benchmark | Description |
|---|---|
| Buy-and-Hold SPY | Portfolio fully invested in the S&P 500 ETF |
| Static 60/40 | Portfolio allocated between equities and bonds |

The objective is to determine whether the regime-based strategy provides an improvement over passive allocation approaches.

### 12.5. Performance metrics

The backtesting framework will calculate several performance indicators.

#### Compound Annual Growth Rate

\[
CAGR=
\left(
\frac{V_T}{V_0}
\right)^{\frac{252}{T}}-1
\]

Where:

- \(V_0\): initial portfolio value.
- \(V_T\): final portfolio value.
- \(T\): number of daily observations.

#### Annualised volatility

\[
\sigma_{ann}
=
\sigma_{daily}\sqrt{252}
\]

#### Sharpe ratio

\[
Sharpe=
\frac{R_p-R_f}{\sigma_{ann}}
\]

Where:

- \(R_p\): annualised portfolio return.
- \(R_f\): annual risk-free rate.
- \(\sigma_{ann}\): annualised portfolio volatility.

#### Sortino ratio

\[
Sortino=
\frac{R_p-R_f}{\sigma_{downside}}
\]

The downside deviation measures the volatility of returns below a specified target.

#### Maximum drawdown

The drawdown at time \(t\) is:

\[
DD_t=
\frac{V_t}{\max_{s\leq t}V_s}-1
\]

The maximum drawdown is:

\[
MDD=\min_t DD_t
\]

These indicators will be used to evaluate portfolio profitability, volatility, and downside risk.

---

## 13. V10 – Validation and Robustness Analysis

The tenth version will focus on validating the stability and reliability of the complete framework.

A strategy that performs well on a single historical sample may not remain effective under different market conditions.

Several validation procedures will therefore be implemented.

### 13.1. Chronological train-validation-test split

The dataset will be divided chronologically into separate periods.

| Dataset | Purpose |
|---|---|
| Training | Estimate the HMM parameters |
| Validation | Compare model configurations and strategy parameters |
| Test | Evaluate out-of-sample performance |

Random shuffling will not be used because it would break the chronological structure of financial time series.

### 13.2. Walk-forward validation

Walk-forward validation will evaluate the strategy over successive historical periods.

At each iteration:

1. Train the model using historical observations.
2. Estimate the model parameters.
3. Calculate filtered regime probabilities.
4. Generate portfolio allocations.
5. Evaluate the strategy on the subsequent period.
6. Move the evaluation window forward.

This procedure provides a more realistic representation of how the strategy could operate in practice.

### 13.3. Sensitivity analysis

The robustness analysis will evaluate the impact of different modelling choices.

Potential parameters to investigate include:

- Number of hidden states.
- Volatility window.
- Training window length.
- Model initialisation.
- Portfolio allocation assumptions.gti
- Rebalancing frequency.
- Transaction cost assumptions.

### 13.4. Strategy robustness

The final analysis will compare portfolio performance across different historical market environments.

The objective is to determine whether the allocation strategy provides consistent results rather than relying on a small number of favourable observations.

---

## 14. Software Architecture

The project is developed in Python using an object-oriented architecture.

The software is divided into independent modules according to their responsibilities.

The main components are:

| Module | Main responsibility |
|---|---|
| `config` | Stores global project parameters |
| `data` | Downloads, cleans, and manages financial data |
| `features` | Calculates and standardises financial features |
| `regime_detection` | Trains HMMs and estimates hidden market states |
| `regime_analysis` | Analyses the statistical characteristics of market regimes |
| `portfolio` | Defines portfolio structures and allocation rules |
| `backtesting` | Simulates portfolio performance |
| `validation` | Evaluates model and strategy robustness |
| `visualization` | Generates charts and performance visualisations |


### 14. Main class responsibilities

The main implemented and planned classes are:

| Class | Responsibility |
|---|---|
| `DataLoader` | Downloads historical market data |
| `DataCleaner` | Handles missing and invalid observations |
| `DataManager` | Manages the data processing workflow |
| `FeatureBuilder` | Constructs the HMM feature matrix |
| `FeatureScaler` | Standardises financial features |
| `HMM` | Initialises the Gaussian HMM |
| `HMMTrainer` | Trains the HMM |
| `HMMPredictor` | Calculates smoothed state probabilities |
| `HMMFilter` | Calculates filtered state probabilities |
| `ModelSelection` | Compares HMM configurations |
| `RegimeStatistics` | Calculates statistical regime characteristics |
| `RegimeClassifier` | Assigns descriptive regime labels |
| `TransitionAnalysis` | Analyses transition probabilities and persistence |
| `Allocation` | Calculates portfolio weights |
| `BacktestEngine` | Simulates portfolio performance |
| `PerformanceMetrics` | Calculates portfolio performance indicators |

---

## 15. Main Configuration Parameters

The main project parameters are centralised in the configuration module.

The initial configuration is based on the following assumptions:

| Parameter | Initial value |
|---|---|
| Market index | `^GSPC` |
| Data frequency | Daily |
| Start date | `2010-01-01` |
| End date | `2026-01-01` |
| Volatility window | 20 trading observations |
| Initial number of hidden states | 3 |
| Tested number of states | 2, 3, 4 |
| Covariance type | `full` |
| Maximum HMM iterations | 100 |
| Random state | 42 |
| Annualisation factor | 252 |

The number of hidden states is configurable and will be selected through model comparison and subsequent validation.

The initial ETF investment universe is:

```python
ASSETS = ["SPY", "TLT", "SHY"]
```

The portfolio allocation parameters will be introduced and adjusted during V8.

---

## 16. Building and Running the Project

### 16.1. Requirements

The project uses Python and several scientific computing libraries.

The main dependencies include:

- `numpy`
- `pandas`
- `yfinance`
- `hmmlearn`
- `scipy`
- `matplotlib`
- `pytest`

The complete dependency list is maintained in `requirements.txt`.

### 16.2. Installation

Clone the repository:

```bash
git clone <repository-url>
cd MarketRegimeDetector
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

On Windows:

```bash
.venv\Scripts\activate
```

On Linux and macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 16.3. Running the project

The project is currently developed incrementally through its Python modules and notebooks.

The main workflow consists of:

1. Downloading historical market data.
2. Cleaning and preparing the dataset.
3. Building the financial features.
4. Standardising the feature matrix.
5. Training Gaussian HMMs.
6. Comparing models with different numbers of hidden states.
7. Analysing the estimated market regimes.

The corresponding scripts and notebooks will progressively provide a unified execution workflow as development advances.

### 16.4. Running tests

The test suite can be executed using:

```bash
pytest
```

The current HMM implementation has passed the initial tests for:

- HMM training.
- Smoothed state prediction.
- Forward filtering.

The tests validate the current implementation and its expected outputs. They do not establish the economic effectiveness of the model or the future portfolio strategy.

---

## 17. Current Model Limitations

The current implementation relies on several simplifying assumptions.

### 17.1. Gaussian emission distributions

The HMM assumes that observations conditional on each hidden state follow a multivariate Gaussian distribution.

However, financial returns frequently exhibit:

- Fat tails.
- Skewness.
- Extreme observations.
- Time-varying volatility.

A Gaussian distribution may therefore provide an imperfect representation of financial return distributions.

Alternative emission distributions may be investigated in future versions.

### 17.2. Fixed number of hidden states

The number of hidden states must be specified before training.

AIC and BIC provide useful model selection criteria, but they do not guarantee that the selected states correspond to economically meaningful market regimes.

### 17.3. State label switching

The numerical labels assigned to hidden states have no intrinsic economic meaning.

Different model estimations may assign different numerical labels to statistically similar states.

Comparisons between model estimations must therefore rely on their estimated statistical characteristics rather than their state numbers alone.

### 17.4. Historical regime estimation

Smoothed state probabilities use the complete observation sequence.

They are therefore unsuitable for a realistic historical trading simulation if they are used as though they were available in real time.

Filtered state probabilities are required for the portfolio allocation strategy.

### 17.5. Market index versus investable assets

The S&P 500 index is used for market regime detection.

It is not itself the instrument used to implement the portfolio strategy.

The future backtesting framework will use ETF prices to represent investable assets.

### 17.6. Portfolio allocation assumptions

The initial regime-dependent portfolio weights are predefined assumptions.

They do not yet result from an optimisation procedure.

Their effectiveness must be evaluated using historical backtesting and out-of-sample validation.

### 17.7. Transaction costs and execution assumptions

The portfolio strategy has not yet been implemented.

Transaction costs, rebalancing constraints, and execution assumptions will therefore need to be explicitly defined before drawing conclusions about its performance.

These limitations provide a starting point for the future development and validation stages.

---

## 18. Future Developments

The next versions will focus on extending the statistical analysis and developing the portfolio allocation framework.

Planned developments include:

- Statistical characterisation of the detected regimes.
- Analysis of regime persistence and transition probabilities.
- Visualisation of smoothed and filtered state probabilities.
- Comparison of regime distributions.
- Collection of historical ETF data.
- Implementation of regime-dependent portfolio allocations.
- Probabilistic portfolio allocation.
- Portfolio rebalancing.
- Transaction cost modelling.
- Backtesting against passive benchmarks.
- Calculation of risk-adjusted performance indicators.
- Chronological train-validation-test procedures.
- Walk-forward validation.
- Sensitivity and robustness analysis.

Further statistical extensions may include:

- Student-t emission distributions.
- Gaussian mixture emission models.
- Alternative feature combinations.
- Additional volatility estimators.
- Alternative market indices and asset universes.

The ultimate objective is to build a complete framework capable of detecting latent market conditions and evaluating whether their estimated probabilities can improve dynamic portfolio allocation.

---

## 19. References

1. Rabiner, L. R. (1989). *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*. Proceedings of the IEEE, 77(2), 257–286.

2. Hamilton, J. D. (1989). *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*. Econometrica, 57(2), 357–384.

3. MacDonald, I. L. and Zucchini, W. (1997). *Hidden Markov and Other Models for Discrete-valued Time Series*. Chapman & Hall.

4. Cappé, O., Moulines, E. and Rydén, T. (2005). *Inference in Hidden Markov Models*. Springer.

5. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

6. Rabiner, L. R. and Juang, B. H. (1986). *An Introduction to Hidden Markov Models*. IEEE ASSP Magazine, 3(1), 4–16.

---

**MarketRegimeDetector — Quantitative Finance**

*Academic Project — December 2026*