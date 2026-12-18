# 4. Regression

To satisfy Guideline Slide 9 and connect directly with the right-skewness findings from Section 1, we predict the continuous dealership price target **`price_median`** (same `70/30` holdout split, $N_{\text{train}} = 9,690$, $N_{\text{test}} = 4,153$, `random_state = 42`) using leakage-free pipelines under both **Raw USD** and **`log1p(price_median)`** scales.

## 4.1. Univariate (Simple) Regression (`mileage_median -> price_median`)

To select the single independent variable without data leakage or artificial inter-predictor cutoffs (since a univariate model contains only one predictor and thus has zero multicollinearity), we screen all $21$ raw numerical features strictly on the **training split** via Pearson $r_p$, Spearman $r_s$, and 10-fold CV $R^2$ using Simple OLS (**Table 4.1**).

**Table 4.1: Train-Only Univariate Candidate Screening for `price_median` (Top 6 of 21 Raw Numeric Attributes)**

| Rank & Predictor | Train Pearson $r_p$ | Train Spearman $r_s$ | 10-fold CV $R^2$ (Mean $\pm$ Std) | Test $R^2$ (Unclipped) |
| :--- | :---: | :---: | :---: | :---: |
| **1. `mileage_median` *(Selected)*** | **`-0.6780`** | **`-0.8241`** | **`0.4644 ± 0.0472`** | **`0.4827`** |
| 2. `vehicle_age_median` | `-0.5627` | `-0.8177` | `0.3176 ± 0.0455` | `0.2576` |
| 3. `horsepower_median` | `+0.5596` | `+0.4930` | `0.3084 ± 0.0300` | `0.2955` |
| 4. `pct_is_new` | `+0.5494` | `+0.7180` | `0.3057 ± 0.0459` | `0.3201` |
| 5. `owner_count_median` | `-0.5148` | `-0.7162` | `0.2658 ± 0.0290` | `0.2741` |
| 6. `width_median` | `+0.4744` | `+0.5675` | `0.2260 ± 0.0256` | `0.2303` |

`mileage_median` ranks first on every linear and rank criterion and is selected as the univariate predictor. Fitting unclipped Simple OLS on Raw USD gives:

$$\widehat{\text{price}} = 32{,}911.20 - 0.1899 \times \text{mileage\_median}$$

where each additional `10,000` miles corresponds to an average median price reduction of `\$1,899`. On Test ($N = 4,153$), Raw Simple OLS achieves **`R² = 0.4827`**, **`MSE = 101.10 × 10⁶ USD²`**, `RMSE = $10,054.8`, and `MAE = $5,951.9` (Simple Ridge and Simple Lasso match to within `0.0001` $R^2$). However, the linear equation crosses zero at `173,297` miles, generating **48 unphysical negative price predictions** (down to `-$8,761.32`) at the high-mileage tail. Training the exact same Simple OLS model on **`log1p(price_median)`** (**Figure 4.1a**) captures the convex L-shaped depreciation curve directly, eliminating all negative predictions (`0 / 4,153`, minimum `\$3,409.23`), reaching **`Log R² = 0.7409`** (`Log MSE = 0.0987`), and lowering back-transformed real-dollar error to **`R²_USD = 0.4918`**, `MSE = 99.32 × 10⁶ USD²`, `RMSE = $9,965.8`, and **`MAE = $5,432.1`** (`-\$519.8`/dealer).

---

## 4.2. Multiple and Non-Linear Regression (`price_median`)

For multiple regression ($\ge 2$ predictors), we construct a clean **14-attribute predictor pool** (**`21` encoded columns** after one-hot encoding) grounded in Section 1 correlation pruning: **12 non-redundant numeric attributes** (retaining `mileage_median` directly instead of Clustering's `annual_mileage`, while removing $|r| > 0.80$ redundancies such as `n_listings`, `vehicle_age_median`, and `fuel_tank_volume_median`) paired with **2 core categorical attributes** (`franchise_status`, `dominant_body_type` — excluding near-constant fuel/transmission, redundant `new_used_profile`, and 15-color noise).

We compare three linear models (**Multiple OLS**, **Ridge $L_2$**, **Lasso $L_1$**) and two non-linear course models (**`DecisionTreeRegressor`**, **`KNeighborsRegressor`**), tuning hyperparameters via 5-fold cross-validation (`KFold(5)`) with `StandardScaler` inside `Pipeline`s for regularized and distance-based estimators. Models trained on `log1p(price_median)` are evaluated on both log-scale and **back-transformed real USD (`expm1`)** (**Table 4.2**, **Figure 4.1**).

**Table 4.2: Simple & Multiple Regression Comparison on `price_median` (Test $N = 4,153$, Unclipped USD)**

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

![Figure 4.1: Simple Linear vs. Exponential Fit, Best Model Predictions, and Raw vs. log1p Benchmark](figures/fig3_5_regression_analysis.png)

**Key Findings & Target-Scale Recommendation:**
1. **Non-Linear Methods Substantially Outperform Linear Baselines:** Expanding from 1 predictor (`mileage_median`, `R² = 0.4827`) to 14 attributes lifts Multiple OLS to `R² = 0.7562` (`RMSE = $6,903.2`), while non-linear models push real-dollar performance much further: **`DecisionTreeRegressor` (`log1p`)** reaches **`R²_USD = 0.8765`** (`Log R² = 0.9117`, `MAE = $2,807.1`) and **`KNN Regressor` (Raw USD, `k=5`, Manhattan, distance)** achieves the best overall score at **`R²_USD = 0.8822`** (`MSE = 23.02 × 10⁶`, `RMSE = $4,797.6`, `MAE = $2,797.6`, **Figure 4.1b**). Because Section 1 pruning already controlled severe collinearity, Raw `Ridge`/`Lasso` track `OLS` closely (`0.7562–0.7565`), whereas in `log1p` space `Lasso` prunes `3/21` weaker terms (`18/21` active).
2. **Role of `log1p(price_median)` vs. Raw USD:** Training on **`log1p(price_median)` eliminates all unphysical negative predictions** (`48 -> 0` for Simple OLS, `65 -> 0` for Multiple OLS, **Figure 4.1a**), improves `Simple OLS` (`R²_USD: 0.4827 -> 0.4918`, `MAE: $5,952 -> $5,432`), reduces `MAE_USD` across all multiple linear models (`$4,445 -> $4,243`), and boosts `DecisionTreeRegressor` (`R²_USD: 0.8595 -> 0.8765`). Conversely, for **`KNN Regressor`**, **Raw USD (`0.8822`)** edges out `log1p` KNN (`0.8455`) in dollars by avoiding Jensen's inequality back-transformation bias on high-price outliers (**Figure 4.1c**). While `KNN` wins on accuracy, `Multiple OLS` / `Decision Tree` remain preferable when explicit feature effects or rule paths are prioritized.

---

## 4.3. Concise Multivariate Regression *(Optional: `(price_median, horsepower_median)`)*

For completeness with Lecture 13 (Slide 4), we also evaluate multi-output **Multivariate Regression** predicting **`price_median`** and **`horsepower_median`** jointly using the same clean regression pool (`11` numeric + `2` categorical attributes, targets scaled to $[0, 1]$ on Train, **Table 4.3**). Consistent with Section 4.2, **`Decision Tree`** (`Overall R² = 0.7961`, `Scaled MAE = 0.0242`, `R²_hp = 0.7902`) and **`KNN`** (`Overall R² = 0.7958`, `Scaled MSE = 0.0016`, `R²_price = 0.8172`) lead comfortably over `OLS`, `Ridge`, and `Lasso` (`0.6555–0.6804`).

**Table 4.3: Multivariate Regression Jointly Predicting `(price_median, horsepower_median)`**

| Model | Overall $R^2$ | Scaled MSE | Scaled MAE | $R^2$ (`price_median`) | $R^2$ (`horsepower_median`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OLS Linear | 0.6804 | 0.0024 | 0.0328 | 0.6889 | 0.6719 |
| Ridge (`alpha = 10`) | 0.6802 | 0.0025 | 0.0329 | 0.6897 | 0.6706 |
| Lasso (`alpha = 0.001`) | 0.6555 | 0.0026 | 0.0330 | 0.6564 | 0.6547 |
| **Decision Tree (`d=10, leaf=15`)** | **0.7961** | **0.0016** | **0.0242** | 0.8020 | **0.7902** |
| KNN Regressor (`k=15`, L1, dist) | 0.7958 | **0.0016** | 0.0243 | **0.8172** | 0.7744 |
