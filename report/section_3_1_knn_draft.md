# 3. Classification

This section evaluates classification algorithms on the target `seller_rating_class` (`low`: 18.6%, `medium`: 54.7%, `high`: 26.6%). Starting from the cleaned dataset ($N = 13,843$, 29 attributes, zero missing values) and the three features added in Section 2 (`listings_per_day`, `annual_mileage`, `adverse_history_index`), we use 14 numerical features (`n_listings`, `n_listing_days`, `listings_per_day`, `price_median`, `savings_amount_median`, `daysonmarket_median`, `annual_mileage`, `owner_count_median`, `horsepower_median`, `city_fuel_economy_median`, `width_median`, `pct_is_new`, `adverse_history_index`, `listing_span_days`) and 6 categorical features (`dominant_body_type`, `dominant_fuel_type`, `dominant_transmission`, `dominant_listing_color`, `franchise_status`, `new_used_profile`). Keeping `n_listings` and `n_listing_days` alongside `listings_per_day` preserves dealer inventory size. We split the data into 70% training (9,690 sellers) and 30% test (4,153 sellers) using stratified sampling (`random_state = 42`). All preprocessing steps and 5-fold cross-validation (`StratifiedKFold(5)`) are fitted strictly on the training set.

## 3.1. K-Nearest Neighbors (KNN)

Because KNN classifies each test seller based on distances to its nearest training neighbors, attribute scaling and skewness compression strongly influence distance calculations. On the training set at a fixed baseline of $k = 25$, we first compared four preprocessing setups using 5-fold CV: using all 22 numerical features with `StandardScaler` reached 0.5480 accuracy and 0.3266 Macro-F1. On the selected 14 numerical and 6 categorical features (one-hot encoded), applying `log1p + StandardScaler` achieved the highest CV score (0.5527 accuracy, 0.3464 Macro-F1), outperforming raw `StandardScaler` (0.5474 accuracy, 0.3297 Macro-F1) and `log1p + MinMaxScaler` (0.5453 accuracy, 0.3342 Macro-F1).

Using `log1p + StandardScaler`, we tuned the hyperparameters with grid search over `n_neighbors` $\in \{15, 25, 35, 51, 71, 99\}$ (up to $\sqrt{N_{\text{train}}} \approx 99$), `metric` $\in \{\text{euclidean}, \text{manhattan}\}$, and `weights` $\in \{\text{uniform}, \text{distance}\}$. Larger values of $k$ slowly raise overall accuracy up to about 0.559 by assigning more borderline sellers to the dominant `medium` class, whereas Macro-F1 drops steadily as $k$ increases. Selecting the model by CV Macro-F1 chooses $k = 15$, Euclidean distance, and distance-based weighting (`weights = "distance"`).

**Table 3.1: KNN test performance on `seller_rating_class` ($N = 4,153$).**

| Class / Metric | Precision | Recall | F1-Score | ROC-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `low` | 0.3492 | 0.0853 | 0.1371 | 0.5967 | 774 |
| `medium` | 0.5779 | 0.8289 | 0.6810 | 0.5899 | 2,273 |
| `high` | 0.4403 | 0.2803 | 0.3425 | 0.6591 | 1,106 |
| **Accuracy** | | | **0.5442** | | 4,153 |
| **Macro avg** | **0.4558** | **0.3981** | **0.3869** | **0.6153** | 4,153 |
| **Weighted avg** | **0.4987** | **0.5442** | **0.4895** | **0.6096** | 4,153 |

![Figure 3.1: KNN Confusion Matrix and One-vs-Rest ROC Curves](figures/fig3_1_knn_evaluation.png)

On the unseen test set (Table 3.1 and Figure 3.1), KNN reaches 0.5442 accuracy, 0.3869 Macro-F1, 0.4895 Weighted-F1, and 0.6153 Macro-AUC. Looking at the confusion matrix (Figure 3.1a) and ROC curves (Figure 3.1b) shows a clear imbalance across classes:
* **`medium` class:** KNN identifies 1,884 of 2,273 `medium` sellers correctly (82.9% recall, F1 = 0.6810), because `medium` sellers make up over half of the training data and dominate local neighborhoods.
* **`low` class:** Only 66 of 774 `low` sellers are predicted correctly (8.5% recall, F1 = 0.1371), while 611 (78.9%) are pulled into the `medium` class and 97 into `high`.
* **`high` class:** KNN correctly captures 310 of 1,106 `high` sellers (28.0% recall, F1 = 0.3425), with the remaining majority (765 sellers, 69.2%) misclassified as `medium`. However, the ROC curve shows that `high` is the easiest class to rank apart from the rest (AUC = 0.6591 vs. 0.5967 for `low` and 0.5899 for `medium`).

Overall, KNN captures local inventory similarities reasonably well for high-rated and average dealers, but distance-based neighborhood voting struggles to isolate poorly rated dealers when the classes overlap heavily in feature space.
