# 3. Classification and Regression

To fulfill the DM1 guidelines within our remaining page budget (~5–6 pages), this section evaluates **three supervised classification families** (`KNN`, `Naive Bayes`, and `Decision Trees`) on the mandatory target `seller_rating_class` (`low`: 18.6%, `medium`: 54.7%, `high`: 26.6%) plus a secondary balanced target `franchise_status`, followed by **Simple, Multiple, Non-Linear, and Multivariate Regression** on `price_median` under both raw USD and `log1p` scales.

## 3.1. Experimental Setup & Leakage-Free Preprocessing

Using the cleaned seller dataset ($N = 13,843$, $29$ attributes, zero missing values) augmented with the three orthogonal domain ratios engineered in Section 2 (`listings_per_day`, `annual_mileage`, `adverse_history_index`), we select a non-collinear predictor pool of **12 numerical attributes** (`listings_per_day`, `price_median`, `savings_amount_median`, `daysonmarket_median`, `annual_mileage`, `owner_count_median`, `horsepower_median`, `city_fuel_economy_median`, `width_median`, `pct_is_new`, `adverse_history_index`, `listing_span_days`) alongside **6 categorical attributes** (`dominant_body_type`, `dominant_fuel_type`, `dominant_transmission`, `dominant_listing_color`, `franchise_status`, `new_used_profile`).

We apply a **70/30 Stratified Holdout split** (`Train = 9,690`, `Test = 4,153`, `random_state = 42`). All scaling (`StandardScaler`, `MinMaxScaler`), logarithmic transforms (`log1p`), one-hot/ordinal encoding, quartile discretization (`KBinsDiscretizer`), and 5-fold cross-validation searches (`StratifiedKFold(5)` / `KFold(5)`) are encapsulated inside `Pipeline` objects fitted strictly on the training set. On `seller_rating_class`, a Majority-Class `DummyClassifier` predicting `medium` yields `Accuracy = 0.5473`, `Macro-F1 = 0.2358`, and `Macro-AUC = 0.5000`, illustrating why **Macro-F1** and **Macro One-vs-Rest ROC-AUC** are essential alongside Accuracy.

---

## 3.2. K-Nearest Neighbors (`KNeighborsClassifier`)

Comparing four representations via 5-fold stratified CV at $k = 25$, `All 22 Num + StandardScaler` achieves `CV Acc = 0.5480` (`Macro-F1 = 0.3266`), while among the non-collinear mixed sets, `Selected 12 Num (log1p) + OHE Cat + StandardScaler` (`CV Acc = 0.5441`, `Macro-F1 = 0.3154`) outperforms raw scaling (`0.5387`, `0.3073`) and `MinMaxScaler` (`0.5414`, `0.3064`). We therefore select `log1p + StandardScaler` on the mixed non-collinear set and tune `n_neighbors ∈ {15, 25, 35, 51, 71, 99}` (spanning up to $\sqrt{N_{\text{train}}} \approx 99$), `metric ∈ {euclidean, manhattan}`, and `weights ∈ {uniform, distance}`.

As shown in **Figure 3.1a**, increasing $k$ toward $\sqrt{N_{\text{train}}} \approx 99$ improves raw accuracy up to `~0.551` simply by predicting the majority `medium` class, whereas **Macro-F1 drops monotonically** from `~0.386` at small $k$ down to `0.269` at $k = 99$. Optimizing CV Macro-F1 selects `n_neighbors = 15`, `metric = euclidean`, `weights = distance`, attaining on Test: `Accuracy = 0.5302`, `Macro-F1 = 0.3490`, `Weighted-F1 = 0.4602`, and `Macro-AUC = 0.5957`.

![Figure 3.1: KNN Hyperparameter Sweep and Decision Tree Cost-Complexity Post-Pruning](figures/fig3_1_classification_tuning.png)

## 3.3. Naive Bayes (`GaussianNB` & `CategoricalNB`)

1. **`GaussianNB`:** Because continuous inventory features are heavily skewed, applying `log1p + StandardScaler` lifts 5-fold CV `Macro-F1` from `0.3747` (raw) to `0.4082` (`var_smoothing = 1e-05` tuned over $10^{-9}\dots 10^0$). On Test, `GaussianNB` records `Accuracy = 0.4640`, `Macro-F1 = 0.3949`, and `Macro-AUC = 0.5915`.
2. **`CategoricalNB`:** To incorporate categorical dealership attributes without Gaussian assumptions, we discretize the 12 numeric features using `KBinsDiscretizer` (`n_bins ∈ {3, 4, 5, 6}`, `strategy ∈ {quantile, kmeans}`) combined with ordinal-encoded categorical columns and Laplace smoothing (`alpha ∈ {0.1, 0.5, 1.0, 2.0, 5.0}`). Cross-validation selects `n_bins = 6`, `strategy = quantile`, `alpha = 0.1`, achieving the **highest Test `Macro-F1 = 0.3961`** (`Accuracy = 0.4474`, `Macro-AUC = 0.5886`) by balancing recall across `low` (`0.199`), `medium` (`0.487`), and `high` (`0.541`) ratings.

## 3.4. Decision Trees: Overfitting, Pruning & Rule Interpretation

An unconstrained default `DecisionTreeClassifier` memorizes the training split (`depth = 28`, `2,777` leaves, `Train Acc = 1.0000`) while degrading severely on unseen dealers (`Test Acc = 0.4450`), demonstrating textbook overfitting. We therefore compare **Pre-Pruning** (`GridSearchCV` over `criterion ∈ {gini, entropy}`, `max_depth ∈ {3,4,5,6,8,10,12}`, `min_samples_split ∈ {20,50,100}`, `min_samples_leaf ∈ {10,20,40,60}`) and **Cost-Complexity Post-Pruning (`ccp_alpha`)** (**Figure 3.1b**):

* **Pre-Pruned Unbalanced (`gini`, `max_depth = 3`, `min_samples_split = 20`, `min_samples_leaf = 10`):** Compresses the tree to just `8` leaves, raising `Test Acc = 0.5427` (`Macro-AUC = 0.5948`), but ignores minority `low` ratings (`F1_low = 0.0000`).
* **Pre-Pruned Balanced (`class_weight = "balanced"`, `gini`, `max_depth = 8`, `min_samples_leaf = 40`, `min_samples_split = 20`):** Outperforms post-pruning (`ccp_alpha = 0.00029`, `depth = 16`, `120` leaves, `Macro-F1 = 0.3859`), achieving **`Macro-F1 = 0.3884`**, the **highest `Macro-Recall = 0.4173`**, the **best `Macro-AUC = 0.5973`**, and the **strongest `F1_low = 0.2989`**.

![Figure 3.3: Pruned Decision Tree Structure and Feature Importances](figures/fig3_3_decision_tree_insights.png)

**Tree & Rule Insights (Figure 3.3):** The top three feature importances are **`listings_per_day` (`0.420`)**, **`price_median` (`0.142`)**, and **`listing_span_days` (`0.090`)**, followed by `daysonmarket_median` (`0.066`) and `annual_mileage` (`0.066`). Extracting the top 3 levels yields clear business rules:
* `IF listings_per_day <= 1.16 AND listings_per_day <= 1.01 THEN high` (`0.56` balanced class weight): small-volume boutique dealers with slower, personalized sales disproportionately earn high customer ratings.
* `IF listings_per_day > 2.07 AND price_median <= $27,784 AND listing_span_days > 383.5 THEN low` (`0.59` balanced class weight): high-turnover budget lots carrying long-lingering inventory show the highest risk of poor customer ratings.

---

## 3.5. Classification Synthesis & Discussion (`seller_rating_class`)

**Table 3.1: Performance Comparison on `seller_rating_class` (Test Set, $N = 4,153$)**

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | Macro-AUC | F1 (`low`) | F1 (`medium`) | F1 (`high`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Dummy (`medium`) | **0.5473** | 0.1824 | 0.3333 | 0.2358 | 0.3872 | 0.5000 | 0.0000 | **0.7074** | 0.0000 |
| KNN (Tuned, `k=15`, L2, dist) | 0.5302 | **0.4164** | 0.3703 | 0.3490 | **0.4602** | 0.5957 | 0.1207 | 0.6798 | 0.2466 |
| GaussianNB (`log1p`, `1e-5`) | 0.4640 | 0.4080 | 0.4030 | 0.3949 | 0.4592 | 0.5915 | 0.2097 | 0.5711 | 0.4037 |
| **CategoricalNB** (`6 bins`, `q`) | 0.4474 | 0.4095 | 0.4087 | **0.3961** | 0.4482 | 0.5886 | 0.2377 | 0.5364 | **0.4144** |
| DT (Pre-Pruned Unbal., `d=3`) | 0.5427 | 0.3269 | 0.3613 | 0.3142 | 0.4450 | 0.5948 | 0.0000 | 0.6902 | 0.2524 |
| **DT (Balanced + Pruned, `d=8`)** | 0.4026 | 0.4035 | **0.4173** | 0.3884 | 0.4137 | **0.5973** | **0.2989** | 0.4527 | 0.4136 |

![Figure 3.2: Confusion Matrices and Multi-Class One-vs-Rest ROC Curves](figures/fig3_2_classification_cm_roc.png)

As anticipated by the course guidelines, predicting `seller_rating_class` purely from vehicle inventory attributes is inherently noisy (`Macro-AUC ≈ 0.59–0.60`, `Accuracy` capped near `~54%`), because customer ratings depend heavily on unobserved human factors (staff service, financing transparency, post-sale support). Across **Figure 3.2**:
* **Unbalanced DT & KNN** achieve the highest raw Accuracy (`0.5427` and `0.5302`) because they heavily favor the dominant `medium` class (`85.6%` recall for KNN, `F1_low = 0.000` for Unbalanced DT).
* **`CategoricalNB`** delivers the best overall **`Macro-F1` (`0.3961`)**, while **Balanced Pruned Decision Tree** achieves the highest **`Macro-AUC` (`0.5973`)**, **`Macro-Recall` (`0.4173`)**, and minority **`low`-rating F1 (`0.2989`)**, making Balanced DT the preferred operational model when identifying poorly rated dealers matters alongside transparent decision rules.

---

## 3.6. Secondary Classification Target (`franchise_status`)

To confirm that our features possess strong discriminative signal outside noisy consumer ratings, we classify binary `franchise_status` (`50.6% franchise`, `49.4% independent`), excluding `franchise_status`, `new_used_profile`, and `seller_rating_class` from predictors (**Table 3.2**, **Figure 3.4**).

**Table 3.2: Classification Performance on Secondary Target `franchise_status` (Test $N = 4,153$)**

| Model | Tuned Parameters | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `gini`, `max_depth=10`, `min_leaf=20` | **0.9514** | 0.9554 | **0.9481** | **0.9517** | 0.9887 |
| **KNN** | `k=15`, `manhattan`, `distance` | **0.9514** | 0.9788 | 0.9238 | 0.9505 | **0.9896** |
| GaussianNB | `log1p` + `StandardScaler` | 0.9465 | **0.9870** | 0.9062 | 0.9449 | 0.9850 |
| CategoricalNB | `5 quantile bins`, `alpha=1.0` | 0.9254 | 0.9633 | 0.8862 | 0.9231 | 0.9842 |

![Figure 3.4: Binary ROC and Cumulative Gains Curves for franchise_status](figures/fig3_4_franchise_binary_roc_gain.png)

All four models exceed **`0.984` ROC-AUC** and hug the ideal Oracle Cumulative Gains curve (**Figure 3.4b**). The Decision Tree (`F1 = 0.9517`) isolates `pct_is_new` (`0.908` importance) as the decisive boundary separating franchise dealerships from independent lots—proving that the ceiling on `seller_rating_class` is data-intrinsic rather than methodological.

---

## 3.7. Regression Analysis (`price_median`): Raw USD vs. `log1p(price_median)`

We predict **`price_median`** (same 70/30 split, $N_{\text{train}} = 9,690$, $N_{\text{test}} = 4,153$) first with **Simple Linear Regression** using `mileage_median` ($r_s = -0.823, r_p = -0.683$), and then with **Multiple Regression** across 11 numerical + 6 one-hot categorical predictors ($45$ columns) using linear (`OLS`, `Ridge`, `Lasso`) and two non-linear course models (`DecisionTreeRegressor`, `KNeighborsRegressor`). Models trained on `log1p(price_median)` are evaluated on both log-scale and **back-transformed real USD (`expm1`)** for an exact apples-to-apples comparison (**Table 3.3**, **Figure 3.5**).

**Table 3.3: Simple & Multiple Regression Comparison on `price_median` (Test $N = 4,153$)**

| Regime & Model | Best Tuned Config | Log $R^2$ | Log MSE | $R^2_{\text{USD}}$ | MSE ($\times 10^6\text{ USD}^2$) | RMSE (`USD`) | MAE (`USD`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Simple OLS (Raw USD)* | `mileage_median` | — | — | 0.4856 | 100.54 | \$10,026.7 | \$5,924.4 |
| *Simple OLS (`log1p`)* | `mileage_median` | **0.7409** | 0.0987 | **0.4918** | **99.32** | **\$9,965.8** | **\$5,432.1** |
| Multiple OLS (Raw USD) | OLS | — | — | 0.7288 | 53.01 | \$7,280.7 | \$4,834.5 |
| Ridge $L_2$ (Raw USD) | `alpha=5.34` | — | — | 0.7285 | 53.06 | \$7,284.2 | \$4,834.3 |
| Lasso $L_1$ (Raw USD) | `alpha=5`, `30/45` non-zero | — | — | 0.7285 | 53.07 | \$7,285.1 | \$4,828.3 |
| Decision Tree (Raw USD) | `depth=10`, `min_leaf=5` | — | — | 0.8098 | 37.18 | \$6,097.7 | \$3,564.4 |
| **KNN Regressor (Raw USD)** | `k=5`, `manhattan`, `dist` | — | — | **0.8534** | **28.66** | **\$5,353.4** | **\$3,424.3** |
| Multiple OLS (`log1p`) | OLS (`log1p` X & y) | 0.8267 | 0.0660 | **0.7495** | 48.95 | \$6,996.6 | \$4,263.5 |
| Ridge $L_2$ (`log1p`) | `alpha=1.87` | 0.8264 | 0.0661 | 0.7487 | 49.12 | \$7,008.7 | \$4,263.6 |
| Lasso $L_1$ (`log1p`) | `alpha=0.0005`, `28/45` nz | 0.8231 | 0.0674 | 0.7431 | 50.20 | \$7,085.3 | \$4,284.9 |
| **Decision Tree (`log1p`)** | `depth=10`, `min_leaf=10` | 0.8517 | 0.0565 | **0.8238** | 34.43 | \$5,867.9 | \$3,496.6 |
| KNN Regressor (`log1p`) | `k=10`, `manhattan`, `dist` | **0.8604** | **0.0532** | 0.8331 | 32.63 | \$5,712.2 | \$3,457.8 |

*(Note: Simple Ridge and Simple Lasso closely matched Simple OLS within `±0.0007` $R^2_{\text{USD}}$.)*

![Figure 3.5: Simple Linear vs. Exponential Fit, Best Model Predictions, and Raw vs. log1p Benchmark](figures/fig3_5_regression_analysis.png)

**Key Findings & Target-Scale Recommendation:**
1. **Non-Linear Models Dominate Linear Baselines:** Vehicle depreciation against mileage follows an exponential decay (**Figure 3.5a**), limiting Raw Simple OLS to `R²_USD = 0.4856` and Multiple OLS to `0.7288`. Adding non-linear estimators boosts $R^2_{\text{USD}}$ by `+0.08–0.12` (`Decision Tree = 0.8238`, **`KNN Regressor = 0.8534`**, `RMSE = $5,353`, **Figure 3.5b**). Because `num_selected` already removed collinear features, `Ridge` matches `OLS` while `Lasso` prunes `15–17` noisy one-hot dummies (`28–30/45` active) with minimal loss.
2. **Recommendation — `log1p(price_median)` vs. Raw USD:** Training on **`log1p(price_median)` is superior for 5 of 6 model families** (`Simple OLS`, `Multiple OLS`, `Ridge`, `Lasso`, and `Decision Tree`), raising real-dollar $R^2_{\text{USD}}$ (`0.7288 → 0.7495` for OLS, `0.8098 → 0.8238` for Decision Tree) and cutting `MAE` by up to `$571` because log transformation linearizes exponential depreciation and stabilizes right-skewed luxury prices. Conversely, if **minimizing raw dollar RMSE on high-price dealers** is the sole objective via **KNN**, **Raw USD (`R²_USD = 0.8534`)** outperforms `log1p` KNN (`0.8331`), because distance-weighted averaging directly in dollars avoids Jensen's inequality back-transformation bias on upper-tail vehicles.

---

## 3.8. Concise Multivariate Regression (`(price_median, horsepower_median)`)

Predicting **`price_median`** and **`horsepower_median`** jointly (targets scaled to $[0, 1]$ on Train; both excluded from predictors) confirms the same non-linear advantage (**Table 3.4**): `KNN` leads overall (`R² = 0.7682`) due to strong local pricing accuracy (`R²_price = 0.7988`), while `Decision Tree` achieves the lowest `Scaled MAE` (`0.0268`) and strongest horsepower fit (`R²_hp = 0.7695`).

**Table 3.4: Multivariate Regression Jointly Predicting `(price_median, horsepower_median)`**

| Model | Overall $R^2$ | Scaled MSE | Scaled MAE | $R^2$ (`price_median`) | $R^2$ (`horsepower_median`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OLS Linear | 0.6850 | 0.0023 | 0.0329 | 0.6635 | 0.7065 |
| Ridge (`alpha = 10`) | 0.6767 | 0.0024 | 0.0334 | 0.6622 | 0.6912 |
| Lasso (`alpha = 0.001`) | 0.6336 | 0.0027 | 0.0344 | 0.6187 | 0.6485 |
| Decision Tree (`d=10, leaf=15`) | 0.7314 | **0.0019** | **0.0268** | 0.6932 | **0.7695** |
| **KNN Regressor (`k=15`, L1, dist)** | **0.7682** | **0.0019** | 0.0278 | **0.7988** | 0.7376 |
