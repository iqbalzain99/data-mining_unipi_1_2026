# 3. Classification

This section evaluates three classification families (KNN, Naïve Bayes, and Decision Trees) on the main target `seller_rating_class` (low: 18.6%, medium: 54.7%, high: 26.6%), followed by a secondary binary task on `franchise_status`.

## 3.1. Experimental setup

Starting from the cleaned dataset ($N = 13,843$, 29 attributes, zero missing values) and the three features added in Section 2 (`listings_per_day`, `annual_mileage`, `adverse_history_index`), we select 14 numerical attributes (`n_listings`, `n_listing_days`, `listings_per_day`, `price_median`, `savings_amount_median`, `daysonmarket_median`, `annual_mileage`, `owner_count_median`, `horsepower_median`, `city_fuel_economy_median`, `width_median`, `pct_is_new`, `adverse_history_index`, `listing_span_days`) and 6 categorical attributes (`dominant_body_type`, `dominant_fuel_type`, `dominant_transmission`, `dominant_listing_color`, `franchise_status`, `new_used_profile`). Keeping `n_listings` and `n_listing_days` alongside `listings_per_day` preserves dealer inventory size, which helps separate small and large dealerships.

We split the dataset using a 70/30 stratified holdout partition (9,690 training rows and 4,153 test rows, `random_state = 42`). All scaling (`StandardScaler`, `MinMaxScaler`), log transformations (`log1p`), one-hot or ordinal encoding, quartile binning (`KBinsDiscretizer`), and 5-fold stratified cross-validation (`StratifiedKFold(5)`) are placed inside scikit-learn pipelines and fitted only on the training set to avoid data leakage. Because the `medium` class accounts for 54.7% of sellers, a simple majority-class baseline achieves 0.5473 accuracy but only 0.2358 Macro-F1 and 0.5000 Macro-AUC. Therefore, we evaluate models using Macro-F1 and Macro One-vs-Rest ROC-AUC alongside accuracy.

---

## 3.2. K-Nearest Neighbors (KNN)

Since KNN relies on distances between records, feature scaling and attribute selection directly affect performance. First, we compared four feature and scaling combinations at $k = 25$ using 5-fold CV on the training set: using all 22 numerical features with `StandardScaler` reached 0.5480 accuracy and 0.3266 Macro-F1. On our 14 numerical + 6 categorical feature set, `log1p + StandardScaler` performed best (0.5527 accuracy, 0.3464 Macro-F1), ahead of unlogged `StandardScaler` (0.5474 accuracy, 0.3297 Macro-F1) and `log1p + MinMaxScaler` (0.5453 accuracy, 0.3342 Macro-F1).

Using `log1p + StandardScaler`, we tuned `n_neighbors` in $\{15, 25, 35, 51, 71, 99\}$ (up to $\sqrt{N_{\text{train}}} \approx 99$), `metric` in $\{\text{euclidean}, \text{manhattan}\}$, and `weights` in $\{\text{uniform}, \text{distance}\}$. As shown in Figure 3.1a, larger values of $k$ slowly increase CV accuracy up to about 0.559 by assigning more test sellers to the majority `medium` class, while CV Macro-F1 drops steadily from roughly 0.39 at small $k$ to 0.303 at $k = 121$. Selecting parameters by CV Macro-F1 chooses $k = 15$, Euclidean distance, and distance weighting, which yields 0.5442 accuracy, 0.3869 Macro-F1, 0.4895 Weighted-F1, and 0.6153 Macro-AUC on the test set.

![Figure 3.1: KNN Hyperparameter Sweep and Decision Tree Cost-Complexity Post-Pruning](figures/fig3_1_classification_tuning.png)

## 3.3. Naïve Bayes (`GaussianNB` and `CategoricalNB`)

1. **`GaussianNB`:** Because `GaussianNB` assumes continuous, approximately normal inputs, we fit it strictly on the 14 numerical attributes without binary one-hot dummies. Applying `log1p + StandardScaler` to reduce right-skewness raises 5-fold CV Macro-F1 from 0.4051 (raw scaled) to 0.4253 (`var_smoothing = 1e-9`, tested across $10^{-9}\dots 10^0$). On the test set, `GaussianNB` reaches 0.4722 accuracy, 0.4117 Macro-F1, 0.4696 Weighted-F1, and 0.6061 Macro-AUC.
2. **`CategoricalNB`:** To include the 6 categorical attributes directly, we binned the 14 numerical features using `KBinsDiscretizer` (`n_bins` $\in \{3, 4, 5, 6\}$, `strategy` $\in \{\text{quantile}, \text{kmeans}\}$), combined them with ordinal-encoded categorical columns (categories learned on Train only), and tuned Laplace smoothing `alpha` $\in \{0.1, 0.5, 1.0, 2.0, 5.0\}$. Cross-validation selects 3 quantile bins and `alpha = 1.0`, resulting in 0.4515 accuracy, 0.4033 Macro-F1, and 0.5988 Macro-AUC on the test set (per-class recall: 0.209 for `low`, 0.479 for `medium`, 0.565 for `high`).

## 3.4. Decision Trees

An unpruned `DecisionTreeClassifier` grows to depth 35 with 2,696 leaves and achieves 1.0000 accuracy on the training data, but drops to 0.4269 accuracy (0.3637 Macro-F1) on the test set due to overfitting. To control tree complexity, we tested pre-pruning via grid search (`criterion` $\in \{\text{gini}, \text{entropy}\}$, `max_depth` $\in \{3,4,5,6,8,10,12\}$, `min_samples_split` $\in \{20,50,100\}$, `min_samples_leaf` $\in \{10,20,40,60\}$) and cost-complexity post-pruning (`ccp_alpha`, Figure 3.1b):

* **Pre-pruned unbalanced tree** (`gini`, `max_depth = 4`, `min_samples_split = 20`, `min_samples_leaf = 10`): reduces the tree to 16 leaves and achieves the highest test accuracy (0.5529, slightly above the 0.5473 majority baseline, Macro-AUC = 0.6258). However, it rarely predicts the minority `low` class (`F1_low = 0.0319`).
* **Balanced pruning (`class_weight = "balanced"`):** Pre-pruning (`gini`, `max_depth = 6`, `min_samples_leaf = 20`, 56 leaves) improves Macro-F1 to 0.4172 (Macro-AUC = 0.6301). Applying cost-complexity post-pruning (`ccp_alpha = 0.00066`) yields a simpler tree with depth 7 and 29 leaves, achieving the best overall test Macro-F1 (0.4199), Macro-Recall (0.4670), `F1_low` (0.3385), and 0.6295 Macro-AUC.

![Figure 3.3: Pruned Decision Tree Structure and Feature Importances](figures/fig3_3_decision_tree_insights.png)

**Tree rules and feature importance (Figure 3.3):** The balanced tree relies mainly on `n_listings` (importance 0.604) and `price_median` (0.177), followed by `savings_amount_median` (0.045), `pct_is_new` (0.036), and `adverse_history_index` (0.036). Looking at the top three levels provides straightforward rules:
* Sellers with small inventories (`n_listings <= 15.5`) and median prices above `$8,989` are classified as `high` (0.64 balanced class share), matching small independent dealers that rely on personalized service.
* High-volume dealers (`n_listings > 103.5`) with lower median prices (`price_median <= $26,591.5`) and a notable new-car share (`pct_is_new > 0.40`) tend to fall into the `low` rating class (0.60 balanced class share).

---

## 3.5. Final discussion (`seller_rating_class`)

**Table 3.1: Classification results on `seller_rating_class` (test set, $N = 4,153$, 14 numerical + 6 categorical features).**

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | Macro-AUC | F1 (`low`) | F1 (`medium`) | F1 (`high`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Dummy (`medium`) | 0.5473 | 0.1824 | 0.3333 | 0.2358 | 0.3872 | 0.5000 | 0.0000 | **0.7074** | 0.0000 |
| KNN (Tuned, `k=15`, L2, dist) | 0.5442 | **0.4558** | 0.3981 | 0.3869 | **0.4895** | 0.6153 | 0.1371 | 0.6810 | 0.3425 |
| GaussianNB (`log1p`, `1e-9`) | 0.4722 | 0.4219 | 0.4247 | 0.4117 | 0.4696 | 0.6061 | 0.2262 | 0.5649 | 0.4440 |
| CategoricalNB (`3 bins`, `q`) | 0.4515 | 0.4176 | 0.4177 | 0.4033 | 0.4520 | 0.5988 | 0.2492 | 0.5327 | 0.4279 |
| **DT (Pre-Pruned Unbal., `d=4`)** | **0.5529** | 0.4482 | 0.3814 | 0.3472 | 0.4702 | 0.6258 | 0.0319 | 0.6954 | 0.3142 |
| **DT (Balanced + CCP, `d=7`)** | 0.4276 | 0.4424 | **0.4670** | **0.4199** | 0.4310 | **0.6295** | **0.3385** | 0.4361 | **0.4851** |

![Figure 3.2: Confusion Matrices and Multi-Class One-vs-Rest ROC Curves](figures/fig3_2_classification_cm_roc.png)

Overall, all models show moderate predictive power on `seller_rating_class` (accuracy up to 0.5529, Macro-AUC between 0.599 and 0.630). This limitation comes from the data itself: seller ratings reflect customer service, financing experience, and post-sale support, which are not recorded in vehicle listing tables.

Comparing the models in Table 3.1 and Figure 3.2:
* Unbalanced Decision Tree (0.5529) and KNN (0.5442, highest Weighted-F1 = 0.4895) achieve the best raw accuracy because they predict the frequent `medium` class accurately (82.9% recall for KNN), though they miss most `low`-rated sellers.
* `GaussianNB` (Macro-F1 = 0.4117) performs slightly better than `CategoricalNB` (0.4033) because keeping the continuous log-transformed values preserves scale differences without losing detail to binning or noisy color labels.
* **Balanced CCP-pruned Decision Tree** is the most useful overall model for this task: it reaches the highest Macro-F1 (0.4199), Macro-Recall (0.4670), Macro-AUC (0.6295), `F1_low` (0.3385), and `F1_high` (0.4851), while remaining easy to interpret through a compact 29-leaf tree.

---

## 3.6. Secondary target (`franchise_status`)

To check whether the poor classification ceiling on `seller_rating_class` is caused by the target itself rather than weak features, we also tested predicting the binary attribute `franchise_status` (50.6% franchise vs. 49.4% independent), removing `franchise_status`, `new_used_profile`, and `seller_rating_class` from the inputs (Table 3.2, Figure 3.4).

**Table 3.2: Classification results on secondary target `franchise_status` (test set, $N = 4,153$).**

| Model | Tuned Parameters | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `gini`, `max_depth=10`, `min_leaf=20` | **0.9526** | 0.9626 | **0.9429** | **0.9526** | 0.9896 |
| **KNN** | `k=25`, `manhattan`, `distance` | 0.9506 | 0.9773 | 0.9238 | 0.9498 | **0.9904** |
| GaussianNB | `log1p` + `StandardScaler` | 0.9437 | **0.9819** | 0.9052 | 0.9420 | 0.9843 |
| CategoricalNB | `5 quantile bins`, `alpha=1.0` | 0.9203 | 0.9451 | 0.8943 | 0.9190 | 0.9815 |

![Figure 3.4: Binary ROC and Cumulative Gains Curves for franchise_status](figures/fig3_4_franchise_binary_roc_gain.png)

All four models achieve over 92% accuracy and above 0.981 ROC-AUC, with the cumulative gains curves (Figure 3.4b) tracking closely behind the ideal oracle line. The Decision Tree (F1 = 0.9526) identifies `pct_is_new` (importance 0.908) as the primary feature distinguishing franchise dealers from independent sellers. This confirms that our feature set and preprocessing pipeline capture real structural differences cleanly when the target depends directly on inventory composition.
