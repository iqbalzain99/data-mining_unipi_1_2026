## Multiple regression

We ran Multiple Regression using 14 selected predictors simultaneously for `price_median` (12 non-redundant numerical features plus `franchise_status` and `dominant_body_type`, producing 21 encoded columns on the same 70/30 split). For regularized (`Ridge`, `Lasso`) and non-linear (`Decision Tree`, `kNN`) methods, hyperparameter tuning was performed via 5-fold `GridSearchCV` inside training-only `StandardScaler` pipelines.

**Table 4.2: Multiple Regression (test set, $N = 4,153$)**

| Target | Predictors | Model | $R^2$ | MSE ($\times 10^6$) | MAE (`USD`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `price_median` | 12 numerical (`mileage_median`, `horsepower_median`, `pct_is_new`, `width_median`, `n_listing_days`, `back_legroom_median`, `listing_span_days`, `savings_amount_median`, `daysonmarket_median`, `city_fuel_economy_median`, `adverse_history_index`, `owner_count_median`) + 2 categorical (`franchise_status`, `dominant_body_type`) | Linear | 0.7562 | 47.65 | 4,445 |
| | | Ridge | 0.7564 | 47.62 | 4,445 |
| | | Lasso | 0.7565 | 47.60 | 4,446 |
| | | Decision Tree | 0.8595 | 27.45 | 2,971 |
| | | **kNN** | **0.8822** | **23.02** | **2,798** |

*Notes:* Tested grids: `Ridge alpha` $\in 10^{-2}\dots 10^3$; `Lasso alpha` $\in \{1, 5, 20, 50, 150\}$; `Decision Tree max_depth` $\in \{6, 8, 10, 12, 14\}$, `min_samples_leaf` $\in \{5, 10, 20, 40\}$, `min_samples_split` $\in \{10, 20\}$; `kNN n_neighbors` $\in \{5, 8, 10, 12, 15, 25\}$, `metric` $\in \{\text{euclidean}, \text{manhattan}\}$, `weights` $\in \{\text{uniform}, \text{distance}\}$. Best parameters: Ridge `{'alpha': 0.658}`, Lasso `{'alpha': 1.0}`, Decision Tree `{'max_depth': 8, 'min_samples_leaf': 5, 'min_samples_split': 10}`, kNN `{'metric': 'manhattan', 'n_neighbors': 5, 'weights': 'distance'}`.

* **Linear Models (Linear, Ridge, Lasso):** Combining the 14 attributes improves $R^2$ substantially over simple regression (`0.483` to `0.756`, `MSE ≈ 47.6 × 10⁶`, `MAE ≈ $4,445`). Ridge and Lasso produce virtually identical results to OLS (`+0.0002` to `+0.0003` in $R^2$) because severe collinearity (`|r| > 0.80`) was already removed during feature selection.
* **Decision Tree:** With tuned parameters (`max_depth = 8`, `min_samples_leaf = 5`), the model reaches `R² = 0.8595`, `MSE = 27.45 × 10⁶`, and `MAE = $2,971`, cutting the squared error by over 42% compared to linear baselines.
* **kNN:** Achieved the best overall performance (`R² = 0.8822`, `MSE = 23.02 × 10⁶`, `MAE = $2,798`) using Manhattan distance and distance weighting (`k = 5`), showing that similar dealer inventories follow tight local pricing patterns.

Both multiple and non-linear analyses confirm that non-linear models (`R² = 0.86–0.88`) capture vehicle pricing far better than linear models (`R² = 0.76`). We also tested training on `log1p(price_median)`: although it eliminates negative tail predictions and improves Decision Tree ($R^2 = 0.8765$), it lowers kNN accuracy ($0.8455$ vs. $0.8822$), so we keep the original USD scale as our primary representation. Overall, **kNN** is the strongest predictor, while **Linear Regression** and **Decision Tree** remain useful if model interpretability is preferred.
