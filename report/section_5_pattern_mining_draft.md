# 5. Pattern Mining

This section applies frequent itemset mining and association rule mining to find recurring patterns across seller inventories ($N = 13,843$) and exploit the extracted rules to predict `seller_rating_class` and impute missing values in `engine_displacement_median`.

## 5.1. Discretization and transactional data

To build clean transaction baskets without generating trivial rules, we select 13 attributes (9 numerical and 4 categorical, including `seller_rating_class`) from the prepared dataset and `adverse_history_index`:
1. **Near-constant columns:** `dominant_fuel_type` (98.67% `gasoline`) and `dominant_transmission` (93.78% `a`) are removed because they create near-100% confidence rules with Lift close to 1.0.
2. **Redundant columns:** `new_used_profile` (`used_only` = 53.34%) duplicates `pct_is_new == 0` (53.34%), and highly correlated size or day-count columns (`height`, `length`, `width`, legroom, `fuel_tank_volume`, `n_listing_days`, `listing_span_days`, `savings_amount_median`, `owner_count_median`) are omitted from general mining.
3. **Rare category grouping:** In `dominant_body_type`, we keep the three main types (96.7% total) and group the remaining six rare types into `other`. In `dominant_listing_color`, `silver` and `gray` are merged into `silver_gray`, and six rare colors (<4% each) are grouped into `other`.

Because `pct_is_new` (53.3% zeros) and `vehicle_age_median` (30.2% zeros) have large spikes at zero, pure quantile binning collapses multiple quantiles into zero. Therefore, we combine domain intervals with quartiles or tertiles (Table 5.1), producing 44 distinct items with a fixed basket size of 13 items per seller.

**Table 5.1: Discretization scheme ($N = 13,843$ sellers, 44 items).**

| Attribute | Strategy | Items and Support (%) |
| :--- | :--- | :--- |
| `price_median` | Quartiles (Q25/Q50/Q75) | `budget` (25.0%), `mid_low` (25.0%), `mid_high` (25.0%), `premium` (25.0%) |
| `mileage_median` | Domain intervals | `new(<1k)` (29.1%), `low(1k-35k)` (22.2%), `mid(35k-85k)` (18.6%), `high(>85k)` (30.2%) |
| `vehicle_age_median` | Domain intervals | `0_new` (30.5%), `1_3_offlease` (29.0%), `4_7_mid` (17.8%), `gt7_old` (22.6%) |
| `horsepower_median` | Domain thresholds | `low(<200)` (32.9%), `mid(200-275)` (37.5%), `high(>275)` (29.6%) |
| `city_fuel_economy_median` | Domain thresholds | `low(<18)` (27.0%), `mid(18-22)` (48.7%), `high(>22)` (24.3%) |
| `n_listings` / `daysonmarket` | Tertiles (Q33/Q67) | `scale`: `small` (33.4%), `medium` (33.3%), `large` (33.3%); `dom`: `fast` (34.0%), `normal` (33.1%), `slow` (32.9%) |
| `pct_is_new` / `adverse_idx` | Zero-mass + domain | `new_share`: `0%` (53.3%), `1_50%` (14.3%), `gt50%` (32.4%); `adverse`: `low(<0.05)` (23.9%), `mid` (54.7%), `high(>0.25)` (21.4%) |
| Categoricals (merged) | Rare grouping | `body`: `suv_crossover` (64.4%), `sedan` (22.0%), `pickup_truck` (10.3%), `other` (3.3%); `color` (5 bins); `franchise` (`yes` 50.6% / `no` 49.4%); `rating` (`medium` 54.7%, `high` 26.6%, `low` 18.6%) |

---

## 5.2. Frequent patterns

We extracted frequent itemsets across `min_sup` $\in \{5\%, 8\%, 10\%, 15\%, 20\%, 25\%, 30\%, 40\%, 50\%\}$ using both Apriori and FP-Growth, verifying 100% identical itemsets between the two algorithms.

![Figure 5.1: Frequent, Closed, and Maximal Itemsets across Support Thresholds and Minimum Length k](figures/fig5_1_frequent_patterns.png)
*Figure 5.1: (a) Frequent, closed, and maximal itemset counts across `min_sup`; (b) Frequent itemsets by minimum pattern length $k$ across `min_sup`.*

* **Quantitative effect of `min_sup` and length $k$ (Figure 5.1a–b):** Lowering `min_sup` increases pattern counts exponentially while enabling longer multi-attribute combinations. At `min_sup = 50%`, only 5 single-item patterns appear and 0 have length $k \ge 2$. At `min_sup = 30%`, 35 frequent itemsets exist, with only 1 of length $k \ge 3$ and 0 of $k \ge 4$. At `min_sup = 20%`, 150 frequent itemsets appear (including 49 of $k \ge 3$ and 11 of $k \ge 4$). Dropping to `min_sup = 10%` yields 1,094 frequent itemsets (1,052 with $k \ge 2$, 745 with $k \ge 3$, and 328 with $k \ge 4$), and `min_sup = 5%` expands the count to 6,075 frequent itemsets (3,679 with $k \ge 4$). Closed itemsets closely track frequent itemsets (identical at `min_sup >= 20%`, 1,038 vs. 1,094 at 10%, and 5,357 vs. 6,075 at 5%), showing that most itemsets have distinct support counts. Maximal itemsets compress the representation by 4.3x at 10% (252 maximal) and 5.9x at 5% (1,035 maximal), retaining only the longest non-redundant patterns.
* **Qualitative shift across `min_sup`:** We select `min_sup = 10%` as our working threshold because it provides strong statistical support (at least 1,385 sellers) alongside rich multi-attribute patterns ($k \ge 4$). At high support ($\ge 30\%$), patterns reflect only generic market traits such as `{franchise=no, new_share=0%, scale=small}` (30.84%). At `min_sup = 10%`, the longer patterns cleanly recover the two main dealership profiles found in Section 2 clustering:
  * **New-car franchise dealers:** `{age=0_new, franchise=yes, mileage=new(<1k), new_share=gt50%}` (26.24%, 3,633 sellers), also extending to `body=suv_crossover` (22.73%) and `scale=large` (21.50%).
  * **Independent used-car dealers:** `{franchise=no, mileage=high(>85k), new_share=0%, price=budget}` (23.02%, 3,186 sellers).

---

## 5.3. Association rules

From the extracted frequent itemsets, we generated single-consequent rules across `min_conf` $\in \{50\%, 60\%, 70\%, 80\%, 90\%, 95\%\}$ for `min_sup` $\in \{5\%, 10\%, 15\%\}$ (Figure 5.2).

![Figure 5.2: Association Rule Counts, Confidence, and Lift Distributions](figures/fig5_2_association_rules.png)
*Figure 5.2: (a) Number of rules vs. `min_conf`; (b) Confidence histogram (`min_sup = 10%`, $n = 2,434$); (c) Lift histogram (`min_sup = 10%, min_conf = 50%`) showing the $\text{Lift} = 1.0$ cutoff.*

* **Quantitative effect of `min_conf` and distribution of Confidence and Lift (Figure 5.2a–c):** At `min_sup = 10%`, increasing `min_conf` from 50% to 60%, 70%, 80%, 90%, and 95% steadily reduces the rule count from 2,434 to 1,921, 1,534, 1,174, 850, and 650. Meanwhile, average Lift increases from 2.00 (`min_conf = 50%`) to 2.19 (`60%`), 2.32 (`70%`), and peaks at 2.41 (`80%`), before easing to 2.35 (`90%`) and 2.21 (`95%`) because ultra-high confidence often favors very frequent consequents. Across support levels at `min_conf = 70%`, `min_sup = 5%` produces 10,895 rules (too dense for manual inspection), whereas `min_sup = 15%` drops to 420 rules and lowers maximum Lift from 5.47 to 3.58. The Confidence histogram (Figure 5.2b) shows a concentration near 100% driven by deterministic used/new dealer links, while the Lift histogram (Figure 5.2c) shows modes around Lift 2.0 and 3.0.
* **Drawback of Confidence and selection of thresholds:** Confidence alone does not account for how common the consequent is. At `min_sup = 10%, min_conf = 50%`, 151 out of 2,434 rules (6.2%) have `Lift <= 1.0`. For example, `{adverse=mid(0.05-0.25), dom=slow} -> body=suv_crossover` reaches 62.7% confidence (11.2% support) only because SUVs make up 64.4% of all sellers, yielding `Lift = 0.973` (slight negative dependence). Setting `min_sup = 10%` and `min_conf = 70%` keeps 1,534 rules that all satisfy `Lift > 1.0` (average Lift 2.32, maximum 5.47).

**Table 5.2: Selected qualitative association rules (`min_sup = 10%, min_conf = 70%` for structural rules; `min_sup = 5%` for rating rules).**

| Category | Rule (Antecedent $\to$ Consequent) | Support | Confidence | Lift |
| :--- | :--- | :---: | :---: | :---: |
| Structural | `{age=1_3_offlease, franchise=yes, mileage=low(1k-35k)}` $\to$ `new_share=1_50%` | 0.105 | 0.779 | 5.47 |
| Structural | `{age=1_3_offlease, new_share=1_50%}` $\to$ `mileage=low(1k-35k)` | 0.108 | 0.860 | 3.88 |
| Structural | `{hp=low(<200), mileage=high(>85k), new_share=0%}` $\to$ `price=budget` | 0.101 | 0.941 | 3.76 |
| Structural | `{body=sedan, mileage=high(>85k)}` $\to$ `price=budget` | 0.101 | 0.907 | 3.62 |
| Target (`rating`) | `{dom=slow, scale=small}` $\to$ `rating=high` | 0.051 | 0.435 | 1.63 |
| Target (`rating`) | `{franchise=yes, price=mid_low, scale=large}` $\to$ `rating=low` *(min_sup=1%)* | 0.013 | 0.425 | 2.28 |

Table 5.2 highlights interpretable patterns in the market: 1 to 3 year off-lease franchise dealers typically hold mixed new and used inventories (`Lift = 5.47`), and high-mileage, low-horsepower used sellers strongly cluster in the budget price tier (`conf = 0.941, Lift = 3.76`). Consistent with Section 3 Decision Trees, high ratings associate with small, slower-moving dealers (`Lift = 1.63`), whereas low ratings appear more often among large, lower-priced franchise lots (`Lift = 2.28`).

---

## 5.4. Exploiting the extracted rules

To verify practical usefulness without data leakage, we fit discretization thresholds and mine rules strictly on training splits for two downstream tasks: predicting `seller_rating_class` and replacing missing values in `engine_displacement_median` (Figure 5.3, Table 5.3).

![Figure 5.3: Rule Exploitation for Classification and Missing-Value Imputation](figures/fig5_3_rule_exploitation.png)
*Figure 5.3: (a) Rule-based classification vs. Section 3 classifiers on `seller_rating_class`; (b) Confusion matrix for `engine_displacement_median` imputation ($N = 2,090$); (c) Holdout imputation Tier Accuracy and Macro-F1 comparison.*

* **Predicting the target variable (`seller_rating_class`, exact Section 3 70/30 split, $N_{\text{train}} = 9,690$, $N_{\text{test}} = 4,153$):** Because `medium` accounts for 54.74% of sellers, a standard Global Ordered Class Association Rule (CAR) list (`min_sup = 2%, min_conf = 55%, Lift > 1.05`, 1,046 rules, 97.9% coverage) predicts only `medium` (0.5473 accuracy, 0.2358 Macro-F1). To handle class imbalance, we mine rules separately per class (`local_sup >= 4%, global_sup >= 1%, Lift >= 1.02`, 3,524 rules) and vote using prior-normalized confidence ($\text{conf} / p(c)^{\gamma}$, tuning $\gamma = 0.65$ on a 25% inner validation split of training data). This Prior-Normalized CAR Voting reaches **0.4329 Macro-F1** (0.4907 accuracy, 0.4892 Weighted-F1, 100% coverage; per-class F1: `low = 0.2614`, `medium = 0.5843`, `high = 0.4531`), outperforming every Section 3 model in Macro-F1 (`DT Pre-Pruned Balanced` 0.4172, `GaussianNB` 0.4117, `KNN` 0.3869).
* **Replacing missing values (`engine_displacement_median`, 24.51% missing in raw data):** On a stratified 80/20 split of the 10,450 observed rows ($N_{\text{train}} = 8,360$, $N_{\text{holdout}} = 2,090$) across four displacement tiers (`<=2.2L`, `2.2-2.8L`, `2.8-3.8L`, `>3.8L`), we mine 539 rules (`local_sup >= 5%, conf >= 55%, Lift >= 1.25`) from body type, horsepower, fuel economy, fuel tank volume, price, and franchise status. High-confidence rules such as `{body=suv_crossover, hp=Q5, mpg=Q2, tank=Q4} -> 2.8-3.8L` (98.4% conf, Lift 2.42) and `{body=pickup_truck, franchise=no, hp=Q5, price=high} -> >3.8L` (81.6% conf, Lift 13.35) yield 100% rule coverage on the holdout set, raising tier accuracy from 63.64% (Section 1's 2D `(body, hp)` group median) to **70.67%** (Macro-F1 from 0.4230 to **0.5085**) and lowering MAE from 359.9 cc to **333.9 cc** (RMSE from 593.5 cc to **571.2 cc**). Remaining errors occur mainly between neighboring 4-cylinder tiers (`<=2.2L` and `2.2-2.8L`, Figure 5.3b).

**Table 5.3: Downstream rule exploitation results on held-out test sets.**

| Task / Target | Method | Accuracy / Tier Acc | Macro-F1 | Additional Metric |
| :--- | :--- | :---: | :---: | :--- |
| Rating ($N = 4,153$) | Global Ordered CAR (97.9% cov.) | 0.5473 | 0.2358 | Weighted-F1 = 0.3872 |
| Rating ($N = 4,153$) | Sec 3 Best (`DT Pre-Pruned Balanced`) | 0.4279 | 0.4172 | Weighted-F1 = 0.4303 |
| Rating ($N = 4,153$) | **Sec 5 Prior-Norm CAR Voting ($\gamma = 0.65$)** | 0.4907 | **0.4329** | Weighted-F1 = **0.4892** |
| Engine Imp. ($N = 2,090$) | Global Majority / Median (`2.8-3.8L`) | 0.4062 | 0.1444 | RMSE = 921.5 cc, MAE = 629.6 cc |
| Engine Imp. ($N = 2,090$) | Sec 1 2D `(body, hp)` Group-Median | 0.6364 | 0.4230 | RMSE = 593.5 cc, MAE = 359.9 cc |
| Engine Imp. ($N = 2,090$) | **Sec 5 Assoc-Rule Imputation (100% cov.)** | **0.7067** | **0.5085** | **RMSE = 571.2 cc**, **MAE = 333.9 cc** |

---

## 5.5. Summary

Filtering redundant attributes and setting `min_sup = 10%` and `min_conf = 70%` (`Lift > 1.0`) extracts 1,534 positive-lift rules that match the dealership segments from Section 2 clustering. Exploiting per-class rules on unseen test data achieves the highest Macro-F1 on `seller_rating_class` (0.4329) among our evaluated models. Applying association rules to `engine_displacement_median` also outperforms Section 1's 2D group-median imputation (70.67% tier accuracy, 333.9 cc MAE).
