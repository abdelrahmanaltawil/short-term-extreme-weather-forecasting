# Theoretical background: the 3Sigma-STR framework and its extensions

## 1. Introduction

The framework was published as A. Altawil, S. Hassini and E. Hassini, "A Framework for
Short-Term Forecasting of Extreme Weather Events", IEEE RTSI 2025, pp. 238-243,
doi: [10.1109/RTSI64020.2025.11212227](https://doi.org/10.1109/RTSI64020.2025.11212227). It
has three steps:
1. Classify each hour of a station's rainfall record by "3-sigma" limits.
2. Read the classes as a sequence.
3. Train an LSTM to predict the next hour's class.

The diagram is [paper/figures/framework.png](../paper/figures/framework.png).

This page states the formulas the code implements and maps them to the modules. Where the
code keeps a choice of the original notebooks that deserves a warning, the warning is here
too (Section 10), together with the caveats of the multivariate LSTM. The paper is the
authority on the published framework. It is not stored in this repository, but
`scripts/verify_paper.py` checks its data-dependent numbers against a run and
`scripts/paper_figures.py` redraws its figures from one.

The repository also includes extensions that are not in the paper. Two come from the
companion multivariate project:
- two more classifiers, a 1-D CNN and a random forest, trained on the same sequences;
- a Spearman dependence analysis of the station's weather variables during wet hours.

The third is this repository's own: a multivariate LSTM (stage 09, Section 7), the published
LSTM reading three weather variables beside the classes.

Only the multivariate LSTM (stage 09, not in the paper) reads weather variables; the other
classifiers read the classes alone.

Implemented in: `src/workflow.py` (stage order), `src/helpers/stages.py` (one function per
stage).

## 2. The hourly record

The station is HAMILTON RBG CS (ECCC Climate ID 6153301). Every hour carries a label $H$ in
local standard time (LST, UTC − 5 h for this station, no daylight saving):
- **Precipitation** $p_t$ [mm] is the total of the hour ending at $H$.
- **The other variables** are readings at $H$. Wind is the mean over the 1, 2 or 10 minutes
  ending then.

The period is the published study's observed span, [2013-12-10 16:00, 2025-03-07 00:00):
98,504 hours, 87,617 of them with observed precipitation.

Let $\mathcal O$ be the observed hours and $\mathcal W = \{t \in \mathcal O : p_t > 0\}$ the
wet hours (7,132). Hours without precipitation are dropped, not filled. Outliers are the wet
hours above

$$B = Q_3 + m\,(Q_3 - Q_1),$$

where $Q_1$ and $Q_3$ are the quartiles of $\{p_t : t \in \mathcal W\}$ with linear
interpolation (pandas' default) and $m$ is `outlier_iqr_multiplier` (29). With $Q_1 = 0.2$ mm
and $Q_3 = 1.3$ mm, $B = 33.2$ mm. Two hours exceed it: 2020-07-10 20:00 (37.1 mm) and
2024-07-15 12:00 (48.8 mm). The analysed record is $\mathcal C = \{t \in \mathcal O : p_t \le B\}$:
87,615 hours, 7,130 of them wet.

Implemented in: `src/preprocessing.py` (`load_record`, `clean_record`),
`value_domain.RawRecord` and `CleanRecord`.

## 3. The 3-sigma transformation

Let $\mathcal W_{\mathcal C}$ be the wet hours of the analysed record and $n_w$ their number.
The limits come from the mean and the sample standard deviation of those hours:

$$\bar p = \frac{1}{n_w}\sum_{t \in \mathcal W_{\mathcal C}} p_t, \qquad
s = \sqrt{\frac{1}{n_w - 1}\sum_{t \in \mathcal W_{\mathcal C}} (p_t - \bar p)^2}, \qquad
L_k = \bar p + k\,s, \quad k = 1, 2, 3.$$

Published values: $\bar p = 1.19554$ mm, $s = 1.94401$ mm, $L_1 = 3.13955$, $L_2 = 5.08356$,
$L_3 = 7.02757$ mm. Every analysed hour gets one class:

$$c_t = \begin{cases}
\text{No-Rainfall} & p_t = 0,\\
\text{1 sigma} & 0 < p_t \le L_1,\\
\text{2 sigma} & L_1 < p_t \le L_2,\\
\text{3 sigma} & p_t > L_2.
\end{cases}$$

The paper's figure calls the three wet classes low ($\sigma$), moderate ($2\sigma$) and
extreme ($3\sigma$). The counts are 80,485 / 6,548 / 318 / 264 hours, and the proportions
0.918621 / 0.074736 / 0.003630 / 0.003013.

$L_3$ is computed and saved, but it bounds no class. The original code started every hour at
"3 sigma" and relabelled downwards through $L_3$, $L_2$ and $L_1$, so hours above $L_3$ kept
the initial label. The code keeps that rule.

Implemented in: `sigma_classification.sigma_limits`, `value_domain.SigmaLimits.classify`
(the rule, in one place), `stages.classify_hours`.

## 4. Stationarity

The augmented Dickey-Fuller test (statsmodels `adfuller` with its defaults) fits

$$\Delta y_t = \alpha + \gamma\, y_{t-1} + \sum_{j=1}^{q} \delta_j\, \Delta y_{t-j} + \varepsilon_t$$

and tests $H_0\!: \gamma = 0$ (a unit root) with the statistic $\hat\gamma / \mathrm{se}(\hat\gamma)$
and MacKinnon's approximate p-value. The lag order $q$ is chosen by AIC up to Schwert's
maximum, $12\,(n/100)^{1/4}$ rounded up, and $n_{\text{obs}} = n - q - 1$. It is applied to
two series, each in row order:

| Series | Rows | Statistic | p-value | Lags | Observations |
|---|---:|---:|---:|---:|---:|
| Analysed hours (`cleaned`) | 87,615 | −37.4317 | 0.0 | 56 | 87,558 |
| Their wet hours (`cleaned_wet_hours`) | 7,130 | −8.80392 | 2.0763e-14 | 35 | 7,094 |

A p-value of exactly 0.0 means the statistic lies below the smallest value MacKinnon's
approximation covers. The rows are consecutive analysed hours, or consecutive wet hours, and
not equally spaced times (Section 10).

Implemented in: `record_statistics.stationarity` and `describe`, `stages.describe_record`.

## 5. The sequence classification problem

Classes are turned into the integer codes the original LabelEncoder produced, which follow
alphabetical order:

$$\kappa(\text{1 sigma}) = 0,\quad \kappa(\text{2 sigma}) = 1,\quad
\kappa(\text{3 sigma}) = 2,\quad \kappa(\text{No-Rainfall}) = 3.$$

Let $t_1 < \dots < t_N$ be the analysed hours ($N = 87{,}615$), $k_j = \kappa(c_{t_j})$ their
codes, and $L$ the `sequence_length` (32). Window $i$ holds $L$ consecutive codes, and its
target is the code of the next analysed hour:

$$X_i = (k_i, \dots, k_{i+L-1}), \qquad y_i = k_{i+L}, \qquad i = 1, \dots, n,
\quad n = N - L = 87{,}583.$$

The windows are split in time order, never shuffled across splits, with scikit-learn's
`train_test_split(shuffle=False)` arithmetic. Here $f$ is `held_out_fraction` (0.2):

$$n_{\text{held}} = \lceil f\,n \rceil,\quad n_{\text{test}} = \lceil n_{\text{held}}/2 \rceil,\quad
n_{\text{val}} = n_{\text{held}} - n_{\text{test}},\quad n_{\text{train}} = n - n_{\text{held}}.$$

The first $n_{\text{train}}$ windows train, the next $n_{\text{val}}$ validate and the last
$n_{\text{test}}$ test: 70,066 / 8,758 / 8,759 windows. The test targets run from
2024-03-06 15:00 to 2025-03-06 23:00.

Implemented in: `value_domain.CLASS_CODES`, `sequence_dataset.build_sequence_dataset`.

## 6. Class weighting

No-Rainfall is 92 % of the hours, so every classifier weights the classes by scikit-learn's
"balanced" rule, computed on the training targets. With $K = 4$ classes and $n_c$ training
targets in class $c$:

$$w_c = \frac{n_{\text{train}}}{K\, n_c}.$$

| Class | Code | Training targets | Weight |
|---|---:|---:|---:|
| No-Rainfall | 3 | 64,377 | 0.272093 |
| 1 sigma | 0 | 5,230 | 3.349235 |
| 2 sigma | 1 | 263 | 66.602662 |
| 3 sigma | 2 | 196 | 89.369898 |

The weights are keyed by code. A class with no training target has no defined weight, and the
code raises, where the original silently shifted the weights onto the wrong codes.

**Networks.** Each training window's cross-entropy is multiplied by its target's weight, and
the loss of a batch $\mathcal B$ is the mean over the batch:

$$\mathcal L_{\mathcal B} = \frac{1}{|\mathcal B|}\sum_{i \in \mathcal B} w_{y_i}\,\bigl(-\log \hat\pi_{i, y_i}\bigr),$$

where $\hat\pi_i$ is the network's softmax output for window $i$. The targets enter as
one-hot vectors.

**Forest.** The forest applies the same weights through `class_weight="balanced"`.

Implemented in: `sequence_dataset.balanced_class_weights`, `neural_networks.train_network`
and `train_multivariate_network` (both through `_fit`), `random_forest.train_random_forest`.

## 7. The classifiers

**LSTM (the published model).** Each code is embedded as one learned number,
$x_\tau = e(k_\tau) \in \mathbb R$. The sequence then passes through two LSTM layers of 50
units, each followed by dropout 0.2. The first returns its whole hidden sequence and the
second its last hidden state $h_L$. Each LSTM layer applies the standard cell (Keras defaults:
sigmoid gates, tanh activations):

$$\begin{aligned}
i_\tau &= \sigma(W_i x_\tau + U_i h_{\tau-1} + b_i), &
f_\tau &= \sigma(W_f x_\tau + U_f h_{\tau-1} + b_f), &
o_\tau &= \sigma(W_o x_\tau + U_o h_{\tau-1} + b_o),\\
g_\tau &= \tanh(W_g x_\tau + U_g h_{\tau-1} + b_g), &
C_\tau &= f_\tau \odot C_{\tau-1} + i_\tau \odot g_\tau, &
h_\tau &= o_\tau \odot \tanh(C_\tau),
\end{aligned}$$

and the output is $\hat\pi = \operatorname{softmax}(W h_L + b)$ over the four classes. That
gives 30,808 parameters: embedding 4, LSTM 10,400 and 20,200, dense 204.

**CNN (multivariate project).** The codes enter as numbers, $x_\tau = k_\tau$, in one channel.
The layers are:
1. A convolution with 64 filters of width 3:
   $a_{\tau f} = \operatorname{ReLU}\bigl(b_f + \sum_{j=0}^{2} w_{jf}\, x_{\tau+j}\bigr)$,
   giving 30 positions.
2. Dropout 0.3.
3. A second convolution with 64 filters of width 3 over the 64 channels, giving 28
   positions.
4. A global maximum over positions.
5. A dense layer of 64 ReLU units.
6. Dropout 0.3.
7. A softmax over the four classes.

That gives 17,028 parameters. The original added the channel axis to the data; the code adds
it with a `Reshape` layer, so both networks read the same windows. The results are
bit-identical.

**Multivariate LSTM (this repository, not in the paper).** It is the published LSTM, except
that at each hour of the window it also reads three weather covariates beside the embedded
code: temperature [°C], relative humidity [%] and station pressure [kPa]
(`weather_covariates.COVARIATES`; Section 9 gives the choice). Let $x_{t,v}$ be covariate $v$
at analysed hour $t$, read at the end of the hour labelled $t$ (Section 2). Each covariate is
standardised with the mean and the population standard deviation (ddof 0, as scikit-learn's
`StandardScaler`) of its observed values in the hours the training windows read,
$t_1, \dots, t_{n_{\text{train}}+L-1}$:

$$\mathcal T_v = \{t_j : j \le n_{\text{train}} + L - 1,\ x_{t_j,v}\ \text{observed}\},\qquad
\mu_v = \frac{1}{|\mathcal T_v|}\sum_{t \in \mathcal T_v} x_{t,v},\qquad
\sigma_v = \sqrt{\frac{1}{|\mathcal T_v|}\sum_{t \in \mathcal T_v} (x_{t,v} - \mu_v)^2}.$$

Every analysed hour then gets a standardised value and a missing-value flag per covariate:

$$\tilde z_{t,v} = \begin{cases}
(x_{t,v} - \mu_v)/\sigma_v & x_{t,v}\ \text{observed},\\
0 & x_{t,v}\ \text{missing},
\end{cases}\qquad
m_{t,v} = \begin{cases}
0 & x_{t,v}\ \text{observed},\\
1 & x_{t,v}\ \text{missing}.
\end{cases}$$

A missing value is thus the training mean, and its flag marks it. The standardisation is
computed in float64 and the six channels enter the network as float32. In place of
$x_\tau = e(k_\tau)$, hour $\tau$ of the window is

$$u_\tau = \bigl(e(k_\tau),\ \tilde z_{\tau,T},\ \tilde z_{\tau,RH},\ \tilde z_{\tau,P},
\ m_{\tau,T},\ m_{\tau,RH},\ m_{\tau,P}\bigr) \in \mathbb R^7, \qquad \tau = i, \dots, i+L-1,$$

where $\tilde z_{\tau,v}$ stands for $\tilde z_{t_\tau,v}$. Every later layer is the published
one, with the cell equations above applied to $u_\tau$, so the first layer's $W_i$, $W_f$,
$W_o$ and $W_g$ have 7 columns instead of 1. That gives 32,008 parameters: embedding 4, LSTM
$4 \cdot 50 \cdot (7 + 50 + 1) = 11{,}600$ and 20,200, dense 204. The published LSTM is the
special case in which the six covariate columns of those four matrices are zero.

- **No later value enters a window.** Window $i$ reads the covariates of hours
  $t_i, \dots, t_{i+L-1}$, the hours whose codes it reads, and never those of its target hour
  $t_{i+L}$. The latest reading, at $t_{i+L-1}$, is no later than $t_{i+L} - 1$ h, the start
  of the hour whose precipitation is the target.
- **No validation or test target, and no hour only validation or test windows read, shapes
  the scaling.** The last training window reads
  $t_{n_{\text{train}}+L-1}$. The next hour, $t_{n_{\text{train}}+L}$ (2023-03-07 01:00 on
  the shipped record), is the last training target and is also read by validation windows;
  every later hour is read or forecast only by validation and test windows. All of them are
  left out.
- **Shipped record.** The scaling hours are the first 70,097 analysed hours, 2013-12-10 16:00
  to 2023-03-07 00:00 LST:

| Covariate | $\mu_v$ | $\sigma_v$ | $\lvert\mathcal T_v\rvert$ |
|---|---:|---:|---:|
| temperature [°C] | 9.104637 | 10.837995 | 70,007 |
| relative humidity [%] | 73.198197 | 17.445174 | 67,105 |
| station pressure [kPa] | 100.382280 | 0.757588 | 70,076 |

A covariate never observed, or constant, in the scaling hours cannot be standardised, and the
code raises before training. It counts distinct observed values rather than testing
$\sigma_v > 0$, because a constant whose floating-point mean is inexact gives
$\sigma_v \approx 10^{-14}$. It also raises when the hours run out of time order, or when
the hours after the first $L$ are not the windows' targets. Each run saves the table above
as `09_multivariate_lstm/05_covariate_scaling.csv`. The multivariate LSTM is scored like the other networks (Section 8), on the same 8,759 test
windows.

**Training (all three networks).** The optimizer is Adam with Keras defaults, and the loss is
the weighted categorical cross-entropy of Section 6. Training runs for `epochs` epochs (200)
with `batch_size` windows per batch (LSTM 25, CNN 100). The multivariate LSTM has no training
settings of its own: it takes the LSTM's `epochs` and `batch_size`, so both LSTMs train on
the same schedule. Its validation windows carry their covariates too. For every network:
- Keras shuffles the training windows between epochs.
- The validation windows are scored after every epoch and used for nothing else. There is no
  early stopping, and the final epoch's weights are kept.
- The tracked `precision` and `recall` are Keras threshold metrics: a class counts as
  predicted when its probability exceeds 0.5, pooled over the four outputs. At most one class
  per window can exceed 0.5, so recall is the share of windows whose true class receives more
  than half the probability.

These metrics are not the per-class scores of Section 8.

**Seeding.** Right before building each network, the code enables TensorFlow's op
determinism and seeds Python, NumPy and TensorFlow with `random_state` (42). The initial
weights, the shuffling and the dropout masks then repeat bit for bit with the pinned package
versions. The original networks were unseeded. The two LSTMs share the seed, but the
multivariate LSTM's first-layer input weights have another shape, so its initial weights are
not the published LSTM's.

**Random forest (multivariate project).** A scikit-learn `RandomForestClassifier`:
- `n_estimators` trees (100), with `class_weight="balanced"` and `random_state` 42;
- scikit-learn's other defaults: bootstrap samples, Gini splits, $\lfloor\sqrt{L}\rfloor$
  candidate positions per split (5 for $L = 32$), unlimited depth.

Each window's 32 codes are the features, read as numbers. The forest is fitted on the
training windows only, and the validation windows are unused, as in the original. It predicts
the class with the highest mean tree probability.

Implemented in: `neural_networks.py` (`make_deterministic`, `build_lstm`, `build_cnn`,
`build_multivariate_lstm`, `train_network`, `train_multivariate_network`,
`predict_probabilities`, `predict_multivariate_probabilities`), `random_forest.py`,
`weather_covariates.py` (`COVARIATES`, `CovariateScale`, `build_multivariate_dataset`,
`training_window_hours`, `covariate_channels`, `MultivariateDataset.windows`),
`stages.train_lstm`, `train_cnn`, `fit_random_forest`, `prepare_multivariate_dataset`,
`train_multivariate_lstm`.

## 8. Evaluation

A network's prediction is $\hat y_i = \arg\max_c \hat\pi_{ic}$; the forest predicts a class
directly. On the $n_{\text{test}}$ test windows, the confusion matrix $M_{ab}$ counts windows
of actual class $a$ predicted as $b$. From it:

$$P_c = \frac{M_{cc}}{\sum_a M_{ac}},\qquad R_c = \frac{M_{cc}}{\sum_b M_{cb}},\qquad
F_c = \frac{2 P_c R_c}{P_c + R_c},\qquad \text{accuracy} = \frac{\sum_c M_{cc}}{n_{\text{test}}}.$$

A score with a zero denominator is 0, as scikit-learn's default reports it. The report adds:
- the macro average: the plain mean over the four classes;
- the weighted average: weighted by each class's support $\sum_b M_{cb}$.

The averages are summed in code order, as the published report did, so they match it to the
last bit. The random forest reproduces the multivariate notebook's report exactly:
- accuracy 0.8962, which the report printed as 0.90;
- recall 0.94 (No-Rainfall), 0.38 (1 sigma), 0.26 (2 sigma), 0.06 (3 sigma);
- support 8,056 / 641 / 27 / 35.

Implemented in: `evaluation.evaluate`.

## 9. Dependence of the weather variables on wet hours

The multivariate project's R script (`Untitled.R`) asked which weather variables move
together when it rains. The code ports it exactly.
- **Rows.** The rows $\mathcal R$ are the wet hours of the record as loaded, before outlier
  removal: 7,132 hours.
- **Variables.** Temperature, dew point, relative humidity, precipitation, wind direction,
  wind speed, visibility, station pressure, humidex and wind chill. A variable missing or
  constant in every row is dropped: visibility is never reported at this automatic station.
  Rows missing every remaining variable are dropped too.
- **Correlation.** Each pair $(a, b)$ is correlated on the hours where both are observed,
  $\mathcal H_{ab} = \{t \in \mathcal R : a_t, b_t \text{ observed}\}$, with
  $n_{ab} = |\mathcal H_{ab}|$. Ranks are taken within $\mathcal H_{ab}$, with ties given
  their average rank, and Spearman's $\rho$ is the Pearson correlation of those ranks. This is
  R's `cor(..., method = "spearman", use = "pairwise.complete.obs")`:

$$\rho_{ab} = \frac{\sum_{t \in \mathcal H_{ab}} (r^a_t - \bar r^a)(r^b_t - \bar r^b)}
{\sqrt{\sum_{t \in \mathcal H_{ab}} (r^a_t - \bar r^a)^2\,\sum_{t \in \mathcal H_{ab}} (r^b_t - \bar r^b)^2}}.$$

- **Undefined pairs.** $\rho_{ab}$ is undefined when the pair has fewer than two common hours
  or either variable is constant on them. Humidex and wind chill never overlap: ECCC reports
  humidex only at 20 °C or above and wind chill only at 0 °C or below. That pair is saved as
  an empty cell.
- **Strong pairs.** A pair is strong when $|\rho_{ab}| > 0.4$ (`strong_correlation`). Each
  unordered pair is listed once, without the diagonal.
- **Scale.** Wind direction is now in degrees, where the original files had tens of degrees.
  Ranks do not change under that scaling, and a calm wind has no direction.

The same six strong pairs appear in R and in the store-based record:

| Pair | $\rho$, R on the original files | $\rho$, store | Overlapping hours (R → store) |
|---|---:|---:|---|
| temperature × dew point | 0.985235 | 0.985235 | 6,786 |
| temperature × wind chill | 0.933705 | 0.934006 | 1,158 → 1,160 |
| temperature × humidex | 0.916184 | 0.916184 | 573 |
| dew point × humidex | 0.899800 | 0.899800 | 573 |
| dew point × wind chill | 0.864451 | 0.865170 | 1,122 → 1,124 |
| wind speed × wind chill | −0.461668 | −0.464458 | 1,158 → 1,160 |

- **Cells without a wind variable** equal R's to 3.3e-16.
- **Cells with a wind variable** differ, by at most 0.005444 (relative humidity × wind
  direction). The reason is that ECCC's climate-hourly service reports different wind values
  from the bulk files in 44 wet hours; [migration.md](migration.md) lists them.

Stage 03 is descriptive and does not choose stage 09's covariates: its correlations include
the test period.

Implemented in: `weather_dependence.spearman_dependence`, `stages.assess_weather_dependence`,
`dependence_tables`; the heatmap and pairs panel in `notebooks/analysis.ipynb`.

### Which variables the multivariate LSTM reads

The multivariate LSTM (Section 7) reads temperature, relative humidity and station pressure.
The facts behind the choice are counted over the 87,615 analysed hours of the shipped record.
The training windows read the first 70,097 of them. The validation and test windows read
17,548, from the 70,067th to the last but one; the training windows also read the first 31
of these.

| Variable | Missing hours | In hours training windows read | In hours validation or test windows read | Read |
|---|---:|---:|---:|---|
| temperature | 90 | 90 | 0 | yes |
| relative humidity | 2,992 | 2,992 | 0 | yes |
| station pressure | 21 | 21 | 0 | yes |
| dew point | 2,992 | 2,992 | 0 | no |
| wind speed | 118 | 21 | 97 | no |
| wind direction | 18,785 | 14,491 | 4,302 | no |
| humidex | 73,862 | 59,055 | 14,837 | no |
| wind chill | 72,875 | 57,759 | 15,142 | no |
| visibility | 87,615 | 70,097 | 17,548 | no |
| precipitation (mm) | 0 | 0 | 0 | no |

- **Dew point** is fixed by temperature and relative humidity, and is missing in exactly the
  same 2,992 hours as relative humidity. The Magnus formula,
  $RH = 100\,\exp\!\bigl(\tfrac{a T_d}{b + T_d}\bigr) / \exp\!\bigl(\tfrac{a T}{b + T}\bigr)$ with
  $a = 17.625$ and $b = 243.04$ °C, reproduces the reported relative humidity within 1.16
  percentage points (0.29 on average) in the 84,593 analysed hours where all three are
  observed.
- **Humidex and wind chill** are ECCC indices computed from temperature and dew point, and
  from temperature and wind speed. ECCC reports them only when they apply: in the analysed
  hours, humidex only at 20 °C or above and when it reaches 25, and wind chill only at 0 °C
  or below and when the wind blows. A missing value therefore mostly marks the weather, not
  a gap. Of the 2,956 hours at 20 °C or above without a humidex, 2,582 have a computed
  humidex below 25 and 374 have no dew point; all 3,334 hours at 0 °C or below without a
  wind chill are calm. Rounding ECCC's humidex formula reproduces all 13,753 reported
  values.
- **Visibility** is never reported at this automatic station.
- **Wind.** Speed is missing in 97 hours the test windows read, all in October 2024 and all
  with a direction; 151 of the 8,759 test windows read one. It is missing in only 21 hours the
  training windows read, too few to teach a missing-value flag what to do with 97 test hours.
  Direction is an angle, missing in all 18,633 calm hours (speed 0) and in 131 hours at
  1 km/h from July to November 2018. A design-time screen inside the training windows
  (multinomial logistic regression on the class history plus covariates, four expanding
  blocked folds; its scripts were not archived) found no gain from wind beyond the three
  covariates read.
- **Precipitation** in millimetres is left out: the classes already encode it, and leaving
  the amounts out keeps the weather the only difference from the published LSTM.

So no validation or test window reads a filled value. The 3,103 filled hour-values all lie in
the hours the training windows read.

**Specified extension, not implemented: wind as a vector.** With speed $s$ and the direction
$\theta$ the wind blows from (degrees true), the eastward and northward components are
$u = -s \sin\theta$ and $v = -s \cos\theta$, with $(u, v) = (0, 0)$ when calm ($s = 0$), and
missing when $s$ is missing or when $\theta$ is missing at $s > 0$. On the shipped record the
vector would be missing in 152 hours the training windows read and in the 97 test hours above.
Adding it means deriving $u$ and $v$ from the analysed hours' speed and direction in
`build_multivariate_dataset`, naming them with a covariate type beside `WeatherVariable`
(which `COVARIATES` and `CovariateScale` hold now), and adding them to `COVARIATES`. The
channels, the scaling and tables 05–07 follow `COVARIATES`.

Implemented in: `weather_covariates.COVARIATES`, whose comment lists each variable left out
and why.

## 10. Caveats

The first list holds choices that are part of the published results, so the code keeps
them. The second holds the multivariate LSTM's. They are stated here so that nobody reads
more into the results than the method supports.

**Kept from the published framework.**

- **Windows span gaps.** Missing hours are dropped, not filled, so a window's 32 codes are
  32 consecutive *analysed* hours, and its target is the next analysed hour.
  - 2,924 of the 87,583 windows (3.3 %) cross missing hours: 2,668 in training, 128 in
    validation and 128 in test.
  - The longest window reaches across 8,795 hours, about a year, inside the training part.
  - Coverage varies by year: 83 % of 2017's hours are kept, 36 % of 2019's and 63 % of
    2020's; the other full years keep 96 % to 99.9 %. (The period holds only the last 512
    hours of 2013 and the first 1,560 of 2025, and keeps 511 and 1,560 of them.)

  The two removed outliers leave one-hour gaps of the same kind.
- **$L_3$ bounds no class.** "3 sigma" means above $L_2 = \bar p + 2s$, not above
  $\bar p + 3s$. Section 3 gives the reason.
- **Alphabetical codes are read as numbers.** The codes follow the LabelEncoder's
  alphabetical order, not intensity: No-Rainfall is 3, one step above 3 sigma (2). The LSTM's
  embedding looks each code up, so the order does not constrain it. The CNN convolves the
  codes as numbers, and the forest splits on thresholds of them, so for these two models the
  order shapes what can be learned. The order is part of the published models; changing it
  would change their results.
- **ADF on rows, not on time.** The tests run on the row sequence. For the wet-hour series,
  consecutive rows can be days apart.
- **Limits from the whole record.** The outlier bound and the sigma limits use every analysed
  hour, the test period included, as in the published framework.
- **Different rows in different stages.** The dependence analysis keeps the two outliers,
  as R did. The classification drops them.
- **The original LSTM runs were not seeded.** The paper's LSTM figures cannot be reproduced
  exactly (see [../paper/REPRODUCE.md](../paper/REPRODUCE.md)).

**The multivariate LSTM (stage 09).**

- **Filled values reach only training windows.** On the shipped record, 5,753 of the 70,066
  training windows read at least one filled value (922 a temperature, 4,984 a relative
  humidity, 83 a station pressure), and no validation or test window does. The longest gap is
  relative humidity's: 1,926 consecutive analysed hours, from 2018-01-21 22:00 to 2018-04-12
  09:00 LST, too long to fill forwards or to interpolate. A later revision of the store could
  put missing values in validation or test hours; each run counts the windows that read one in
  `09_multivariate_lstm/06_imputed_covariates.csv`.
- **Windows span gaps.** The covariates of a window that crosses missing hours jump exactly as
  its codes do. Of the 2,924 windows above, 2,837 read hours on both sides of a gap; the
  other 87 cross one only between their last hour and their target.
- **One seed.** The two LSTMs share `random_state`, but their initial weights differ (Section
  7), and each is trained once. The test split has 27 2-sigma and 35 3-sigma windows, so one
  window moves the recall of those classes by 3.7 and 2.9 points. One run of each cannot show
  whether the covariates help.
- **Limits from the whole record.** The class channel's outlier bound and sigma limits use the
  test period, as for the published LSTM; the covariates' scaling does not. Both LSTMs are
  affected alike.
- **One station.** The covariates were chosen on this station's record. A station whose record
  never observes one of them in the training hours is refused rather than read.

## 11. References

- The paper: Altawil, Hassini and Hassini (2025), IEEE RTSI, doi 10.1109/RTSI64020.2025.11212227.
- LSTM: Hochreiter and Schmidhuber (1997), *Neural Computation* 9(8).
- Random forests: Breiman (2001), *Machine Learning* 45.
- Unit-root test: Dickey and Fuller (1979); p-values after MacKinnon (1994, 2010), as
  implemented in statsmodels.
- Rank correlation: Spearman (1904).

Implemented in: `scripts/verify_paper.py`, which checks the paper's numbers against a
completed run.
