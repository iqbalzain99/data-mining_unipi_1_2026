# 3. Classification and Regression

To fulfill the DM1 guidelines within our remaining page budget (~5–6 pages), this section evaluates **three supervised classification families** (`KNN`, `Naive Bayes`, and `Decision Trees`) on the mandatory target `seller_rating_class` (`low`: 18.6%, `medium`: 54.7%, `high`: 26.6%) plus a secondary balanced target `franchise_status`, followed by **Simple, Multiple, Non-Linear, and Multivariate Regression** on `price_median` under both raw USD and `log1p` scales.

## 3.1. Experimental Setup & Leakage-Free Preprocessing

Using the cleaned seller dataset ($N = 13,843$, $29$ attributes, zero missing values) augmented with the three orthogonal domain ratios engineered in Section 2 (`listings_per_day`, `annual_mileage`, `adverse_history_index`), we define a unified classification predictor pool of **14 numerical attributes** (`n_listings`, `n_listing_days`, `listings_per_day`, `price_median`, `savings_amount_median`, `daysonmarket_median`, `annual_mileage`, `owner_count_median`, `horsepower_median`, `city_fuel_economy_median`, `width_median`, `pct_is_new`, `adverse_history_index`, `listing_span_days`) alongside **6 categorical attributes** (`dominant_body_type`, `dominant_fuel_type`, `dominant_transmission`, `dominant_listing_color`, `franchise_status`, `new_used_profile`). Retaining `n_listings` and `n_listing_days` alongside `listings_per_day` preserves absolute dealership volume rather than discarding scale information.

We apply a **70/30 Stratified Holdout split** (`Train = 9,690`, `Test = 4,153`, `random_state = 42`). All scaling (`StandardScaler`, `MinMaxScaler`), logarithmic transforms (`log1p`), one-hot/ordinal encoding (fitted strictly on `Train`), quartile discretization (`KBinsDiscretizer`), and 5-fold cross-validation searches (`StratifiedKFold(5)` / `KFold(5)`) are encapsulated inside `Pipeline` objects fitted strictly on the training set. On `seller_rating_class`, a Majority-Class `DummyClassifier` predicting `medium` yields `Accuracy = 0.5473`, `Macro-F1 = 0.2358`, and `Macro-AUC = 0.5000`, illustrating why **Macro-F1** and **Macro One-vs-Rest ROC-AUC** are essential alongside Accuracy.

---

## 3.2. K-Nearest Neighbors (`KNeighborsClassifier`)

Comparing four representations via 5-fold stratified CV at $k = 25$, `All 22 Num + StandardScaler` achieves `CV Acc = 0.5480` (`Macro-F1 = 0.3266`), whereas on the unified 14-numeric + 6-categorical set, `Sel 14 Num + OHE Cat (log1p + Std)` achieves **`CV Acc = 0.5527`** (**`Macro-F1 = 0.3464`**), outperforming raw scaling (`0.5474`, `0.3297`) and `log1p + MinMax` (`0.5453`, `0.3342`). We therefore select `log1p + StandardScaler` and tune `n_neighbors ∈ {15, 25, 35, 51, 71, 99}` (spanning up to $\sqrt{N_{\text{train}}} \approx 99$), `metric ∈ {euclidean, manhattan}`, and `weights ∈ {uniform, distance}`.

As shown in **Figure 3.1a**, increasing $k$ toward $\sqrt{N_{\text{train}}} \approx 99$ improves raw accuracy slightly up to `~0.559` simply by predicting the majority `medium` class, whereas **Macro-F1 drops monotonically** from `~0.39` at small $k$ down to `0.303` at $k = 121$. Optimizing CV Macro-F1 selects `n_neighbors = 15`, `metric = euclidean`, `weights = distance`, attaining on Test: `Accuracy = 0.5442`, `Macro-F1 = 0.3869`, **`Weighted-F1 = 0.4895`**, and `Macro-AUC = 0.6153`.

![Figure 3.1: KNN Hyperparameter Sweep and Decision Tree Cost-Complexity Post-Pruning](figures/fig3_1_classification_tuning.png)

## 3.3. Naive Bayes (`GaussianNB` & `CategoricalNB`)

1. **`GaussianNB`:** Fitted strictly on the **14 continuous numeric features** (excluding binary OHE dummies that violate Gaussian likelihoods), applying `log1p + StandardScaler` lifts 5-fold CV `Macro-F1` from `0.4051` (raw) to **`0.4253`** (`var_smoothing = 1.00e-09`). On Test, `GaussianNB` records `Accuracy = 0.4722`, **`Macro-F1 = 0.4117`**, `Weighted-F1 = 0.4696`, and `Macro-AUC = 0.6061`.
2. **`CategoricalNB`:** To incorporate all 6 categorical dealership attributes alongside continuous metrics without Gaussian assumptions, we discretize the 14 numeric features via `KBinsDiscretizer` (`n_bins ∈ {3, 4, 5, 6}`, `strategy ∈ {quantile, kmeans}`) paired with Train-only `OrdinalEncoder` categories and Laplace smoothing (`alpha ∈ {0.1, 0.5, 1.0, 2.0, 5.0}`). Cross-validation selects `n_bins = 3`, `strategy = quantile`, `alpha = 1.0`, achieving `Accuracy = 0.4515`, `Macro-F1 = 0.4033`, `Macro-AUC = 0.5988` (`recall`: `0.209` `low`, `0.479` `medium`, `0.565` `high`).

## 3.4. Decision Trees: Overfitting, Pruning & Rule Interpretation

An unconstrained default `DecisionTreeClassifier` memorizes the training split (`depth = 35`, `2,696` leaves, `Train Acc = 1.0000`) while degrading on unseen dealers (`Test Acc = 0.4269`, `Macro-F1 = 0.3637`), demonstrating textbook overfitting. We therefore compare **Pre-Pruning** (`GridSearchCV` over `criterion ∈ {gini, entropy}`, `max_depth ∈ {3,4,5,6,8,10,12}`, `min_samples_split ∈ {20,50,100}`, `min_samples_leaf ∈ {10,20,40,60}`) and **Cost-Complexity Post-Pruning (`ccp_alpha`)** (**Figure 3.1b**):

* **Pre-Pruned Unbalanced (`gini`, `max_depth = 4`, `min_samples_split = 20`, `min_samples_leaf = 10`):** Compresses the tree to `16` leaves and reaches the **highest raw `Test Acc = 0.5529`** (surpassing the `0.5473` majority baseline, `Macro-AUC = 0.6258`), but heavily neglects minority `low` ratings (`F1_low = 0.0319`).
* **Balanced Pruning (`class_weight = "balanced"`):** Pre-pruning (`gini`, `max_depth = 6`, `min_samples_leaf = 20`, `56` leaves) reaches `Macro-F1 = 0.4172` and `Macro-AUC = 0.6301`; **CCP Post-Pruning (`ccp_alpha = 0.00066`, `depth = 7`, `29` leaves)** yields a more compact tree with the **highest overall Test `Macro-F1 = 0.4199`**, **highest `Macro-Recall = 0.4670`**, `Macro-AUC = 0.6295`, and **strongest `F1_low = 0.3385`**.

![Figure 3.3: Pruned Decision Tree Structure and Feature Importances](figures/fig3_3_decision_tree_insights.png)

**Tree & Rule Insights (Figure 3.3):** Including `n_listings` reveals dealership inventory size as the single dominant split criterion: **`n_listings` (`0.604`)**, **`price_median` (`0.177`)**, **`savings_amount_median` (`0.045`)**, `pct_is_new` (`0.036`), and `adverse_history_index` (`0.036`). Extracting the top 3 levels yields crisp operational rules:
* `IF n_listings <= 103.5 AND n_listings <= 15.5 AND price_median > $8,989 THEN high` (`0.64` balanced weight): boutique lots with fewer than 16 listings above the budget floor disproportionately earn high ratings.
* `IF n_listings > 103.5 AND price_median <= $26,591.5 AND pct_is_new > 0.40 THEN low` (`0.60` balanced weight): high-volume dealerships focused on budget new/late-model stock exhibit the highest risk of poor customer ratings.

---

## 3.5. Classification Synthesis & Discussion (`seller_rating_class`)

**Table 3.1: Performance Comparison on `seller_rating_class` (Test Set, $N = 4,153$, Unified 14 Num + 6 Cat Pool)**

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | Macro-AUC | F1 (`low`) | F1 (`medium`) | F1 (`high`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Dummy (`medium`) | 0.5473 | 0.1824 | 0.3333 | 0.2358 | 0.3872 | 0.5000 | 0.0000 | **0.7074** | 0.0000 |
| KNN (Tuned, `k=15`, L2, dist) | 0.5442 | **0.4558** | 0.3981 | 0.3869 | **0.4895** | 0.6153 | 0.1371 | 0.6810 | 0.3425 |
| GaussianNB (`log1p`, `1e-9`) | 0.4722 | 0.4219 | 0.4247 | 0.4117 | 0.4696 | 0.6061 | 0.2262 | 0.5649 | 0.4440 |
| CategoricalNB (`3 bins`, `q`) | 0.4515 | 0.4176 | 0.4177 | 0.4033 | 0.4520 | 0.5988 | 0.2492 | 0.5327 | 0.4279 |
| **DT (Pre-Pruned Unbal., `d=4`)** | **0.5529** | 0.4482 | 0.3814 | 0.3472 | 0.4702 | 0.6258 | 0.0319 | 0.6954 | 0.3142 |
| **DT (Balanced + CCP, `d=7`)** | 0.4276 | 0.4424 | **0.4670** | **0.4199** | 0.4310 | **0.6295** | **0.3385** | 0.4361 | **0.4851** |

![Figure 3.2: Confusion Matrices and Multi-Class One-vs-Rest ROC Curves](figures/fig3_2_classification_cm_roc.png)

As anticipated by the course guidelines, predicting `seller_rating_class` purely from vehicle inventory attributes remains inherently noisy (`Macro-AUC ≈ 0.60–0.63`, `Accuracy` capped near `~55%`), because customer ratings depend heavily on unobserved human factors (staff service, financing transparency, post-sale support). Across **Figure 3.2**:
* **Unbalanced DT (`0.5529`) & KNN (`0.5442`, `Weighted-F1 = 0.4895`)** achieve the top overall Accuracy because they predict the dominant `medium` class reliably (`82.9%` recall for KNN), though at the cost of low recall on `low` ratings.
* **`GaussianNB`** (`Macro-F1 = 0.4117`) outperforms `CategoricalNB` (`0.4033`) by preserving continuous `log1p` resolution on dealership scale without color/category dilution.
* **Balanced CCP-Pruned Decision Tree** wins on **`Macro-F1` (`0.4199`)**, **`Macro-Recall` (`0.4670`)**, **`Macro-AUC` (`0.6295`)**, and minority **`low` (`0.3385`) / `high` (`0.4851`)** F1 scores, while extracting transparent `29`-leaf decision rules—making it the best overall classifier on this dataset.

---

## 3.6. Secondary Classification Target (`franchise_status`)

To confirm that our unified 14-numeric + categorical features possess strong discriminative signal outside noisy consumer ratings, we classify binary `franchise_status` (`50.6% franchise`, `49.4% independent`), excluding `franchise_status`, `new_used_profile`, and `seller_rating_class` from predictors (**Table 3.2**, **Figure 3.4**).

**Table 3.2: Classification Performance on Secondary Target `franchise_status` (Test $N = 4,153$)**

| Model | Tuned Parameters | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `gini`, `max_depth=10`, `min_leaf=20` | **0.9526** | 0.9626 | **0.9429** | **0.9526** | 0.9896 |
| **KNN** | `k=25`, `manhattan`, `distance` | 0.9506 | 0.9773 | 0.9238 | 0.9498 | **0.9904** |
| GaussianNB | `log1p` + `StandardScaler` | 0.9437 | **0.9819** | 0.9052 | 0.9420 | 0.9843 |
| CategoricalNB | `5 quantile bins`, `alpha=1.0` | 0.9203 | 0.9451 | 0.8943 | 0.9190 | 0.9815 |

![Figure 3.4: Binary ROC and Cumulative Gains Curves for franchise_status](figures/fig3_4_franchise_binary_roc_gain.png)

All four models surpass **`0.981` ROC-AUC** (`0.9904` for KNN, `0.9896` for DT) and hug the ideal Oracle Cumulative Gains curve (**Figure 3.4b**). The Decision Tree (`F1 = 0.9526`) isolates `pct_is_new` (`0.908` importance) as the decisive boundary separating franchise dealerships from independent lots—confirming that the performance ceiling on `seller_rating_class` is data-intrinsic rather than methodological.

---

## 3.7. Regression Analysis (`price_median`): Raw USD vs. `log1p(price_median)`

We predict **`price_median`** (same `70/30` split, $N_{\text{train}} = 9,690$, $N_{\text{test}} = 4,153$) with task-appropriate, leakage-free feature selection:
1. **Univariate / Simple Regression (`mileage_median -> price_median`):** All $21$ raw numerical features are screened on **Train only** without any inter-predictor collinearity filter (since single-variable models have no collinearity). **`mileage_median`** ranks #1 by both correlation and 10-fold CV ($r_p = -0.6780$, $r_s = -0.8241$, $\text{CV } R^2 = 0.4644$), ahead of `vehicle_age_median` ($\text{CV } R^2 = 0.3176$), `horsepower_median` ($0.3084$), `pct_is_new` ($0.3057$), `owner_count_median` ($0.2658$), and `width_median` ($0.2260$). Fitting unclipped raw OLS yields $\widehat{\text{price}} = 32{,}911.20 - 0.1899 \times \text{mileage\_median}$, producing **48 negative predictions** (down to `-$8,761.32`) for `mileage_median > 173,297` miles—motivating our parallel `log1p(price_median)` model.
2. **Multiple & Non-Linear Regression (`14` clean attributes $\to$ `21` encoded columns):** Combining **12 non-redundant numeric predictors** (retaining `mileage_median` directly instead of Clustering's `annual_mileage`, while removing Section 1 $|r| > 0.80$ redundancies such as `n_listings`, `vehicle_age_median`, and `fuel_tank_volume_median`) with **2 core categorical attributes** (`franchise_status`, `dominant_body_type` — excluding near-constant fuel/transmission, redundant `new_used_profile`, and 15-color noise), we evaluate linear (`OLS`, `Ridge`, `Lasso`) and two non-linear course models (`DecisionTreeRegressor`, `KNeighborsRegressor`). Models trained on `log1p(price_median)` are evaluated on both log-scale and **back-transformed real USD (`expm1`)** (**Table 3.3**, **Figure 3.5**).

**Table 3.3: Simple & Multiple Regression Comparison on `price_median` (Test $N = 4,153$, Unclipped USD)**

| Regime & Model | Best Tuned Config | Log $R^2$ | Log MSE | $R^2_{\text{USD}}$ | MSE ($\times 10^6\text{ USD}^2$) | RMSE (`USD`) | MAE (`USD`) | Neg. Preds |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Simple OLS (Raw USD)* | `mileage_median` | — | — | 0.4827 | 101.10 | \$10,054.8 | \$5,951.9 | 48 |
| *Simple OLS (`log1p`)* | `mileage_median` | **0.7409** | **0.0987** | **0.4918** | **99.32** | **\$9,965.8** | **\$5,432.1** | **0** |
| Multiple OLS (Raw USD) | OLS (`d=21`) | — | — | **0.7562** | 47.65 | \$6,903.2 | \$4,445.4 | 65 |
| Ridge $L_2$ (Raw USD) | `alpha=0.658` | — | — | 0.7564 | 47.62 | \$6,900.4 | \$4,445.4 | 64 |
| Lasso $L_1$ (Raw USD) | `alpha=1`, `21/21` nz | — | — | **0.7565** | **47.60** | **\$6,899.0** | \$4,445.5 | 64 |
| Decision Tree (Raw USD) | `depth=8`, `min_leaf=5` | — | — | 0.8595 | 27.45 | \$5,239.7 | \$2,971.2 | **0** |
| **KNN Regressor (Raw USD)** | `k=5`, `manhattan`, `dist` | — | — | **0.8822** | **23.02** | **\$4,797.6** | **\$2,797.6** | **0** |
| Multiple OLS (`log1p`) | OLS (`log1p` X & y, `d=21`) | 0.8249 | 0.0667 | 0.7467 | 49.51 | \$7,036.3 | **\$4,242.8** | **0** |
| Ridge $L_2$ (`log1p`) | `alpha=0.0811` | 0.8249 | 0.0667 | 0.7466 | 49.52 | \$7,036.9 | \$4,242.9 | **0** |
| Lasso $L_1$ (`log1p`) | `alpha=0.0005`, `18/21` nz | 0.8220 | 0.0678 | 0.7433 | 50.17 | \$7,083.4 | \$4,251.2 | **0** |
| **Decision Tree (`log1p`)** | `depth=10`, `min_leaf=20` | **0.9117** | **0.0336** | **0.8765** | **24.14** | **\$4,912.9** | **\$2,807.1** | **0** |
| KNN Regressor (`log1p`) | `k=12`, `manhattan`, `dist` | 0.8806 | 0.0455 | 0.8455 | 30.20 | \$5,495.4 | \$3,015.4 | **0** |

*(Note: Simple Ridge and Simple Lasso matched Simple OLS to within `0.0001` $R^2_{\text{USD}}$ on Raw USD and `0.0007` on `log1p`.)*

![Figure 3.5: Simple Linear vs. Exponential Fit, Best Model Predictions, and Raw vs. log1p Benchmark](figures/fig3_5_regression_analysis.png)

**Key Findings & Target-Scale Recommendation:**
1. **Clean Regression Feature Selection Pays Off:** Retaining `mileage_median` directly while removing high-dimensional one-hot noise (`dominant_listing_color`) lifts Multiple OLS Raw $R^2_{\text{USD}}$ from `0.7288 -> 0.7562` and pushes **KNN Regressor [Raw USD]** to **`R²_USD = 0.8822`** (`RMSE = $4,797.6`, `MAE = $2,797.6`, **Figure 3.5b**)—improving over the 45-column mixed feature set (`0.8534`) by `+0.0288`. Because Section 1 pruning already controlled collinearity, Raw `Ridge`/`Lasso` track `OLS` (`0.7562–0.7565`), while in `log1p` space `Lasso` prunes `3/21` weaker terms (`18/21` non-zero).
2. **Role of `log1p(price_median)` vs. Raw USD:** Training on **`log1p(price_median)` completely eliminates unphysical negative predictions** (`48 -> 0` for Simple OLS, `65 -> 0` for Multiple OLS, **Figure 3.5a**), improves `Simple OLS` (`R²_USD: 0.4827 -> 0.4918`, `MAE: $5,952 -> $5,432`), reduces `MAE_USD` across all multiple linear models (`$4,445 -> $4,243`), and dramatically improves **`DecisionTreeRegressor`** (`R²_USD: 0.8595 -> 0.8765`, `MAE: $2,971 -> $2,807`, `R²_log = 0.9117`). Conversely, for distance-weighted **`KNN Regressor`**, **Raw USD (`R²_USD = 0.8822`)** edges out `log1p` KNN (`0.8455`) in real dollars by avoiding Jensen's inequality back-transformation bias on high-price outliers.

---

## 3.8. Concise Multivariate Regression (`(price_median, horsepower_median)`)

Predicting **`price_median`** and **`horsepower_median`** jointly using the exact same clean regression predictor pool (`11` numeric + `2` categorical attributes, targets scaled to $[0, 1]$ on Train, **Table 3.4**) confirms the non-linear advantage: **`Decision Tree`** (`Overall R² = 0.7961`, `Scaled MAE = 0.0242`, `R²_hp = 0.7902`) and **`KNN`** (`Overall R² = 0.7958`, `Scaled MSE = 0.0016`, `R²_price = 0.8172`) perform virtually tied at the top, comfortably outperforming `OLS`, `Ridge`, and `Lasso` (`0.6555–0.6804`).

**Table 3.4: Multivariate Regression Jointly Predicting `(price_median, horsepower_median)`**

| Model | Overall $R^2$ | Scaled MSE | Scaled MAE | $R^2$ (`price_median`) | $R^2$ (`horsepower_median`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OLS Linear | 0.6804 | 0.0024 | 0.0328 | 0.6889 | 0.6719 |
| Ridge (`alpha = 10`) | 0.6802 | 0.0025 | 0.0329 | 0.6897 | 0.6706 |
| Lasso (`alpha = 0.001`) | 0.6555 | 0.0026 | 0.0330 | 0.6564 | 0.6547 |
| **Decision Tree (`d=10, leaf=15`)** | **0.7961** | **0.0016** | **0.0242** | 0.8020 | **0.7902** |
| KNN Regressor (`k=15`, L1, dist) | 0.7958 | **0.0016** | 0.0243 | **0.8172** | 0.7744 |
