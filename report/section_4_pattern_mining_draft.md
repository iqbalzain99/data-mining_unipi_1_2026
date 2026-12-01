# 4. Pattern Mining

Pattern mining uncovers recurring co-occurrence structures across dealership inventories and tests whether extracted rules improve both downstream prediction (Section 3) and missing-value imputation (Section 1). All experiments operate on the prepared dataset ($N = 13,843$ sellers) alongside the observed records of the raw dataset (`seller_info_dm1_2627.csv`) for holdout imputation benchmarking.

## 4.1 Transactional Representation and Discretization

Selecting an informative, non-redundant basket representation is critical before mining frequent itemsets. From the 29 cleaned attributes and `adverse_history_index`, we retain **13 core attributes** (9 numerical, 4 categorical including `seller_rating_class`) and omit three sources of degenerate rules:
1. **Near-constant features:** `dominant_fuel_type` ($98.67\%$ `gasoline`) and `dominant_transmission` ($93.78\%$ `a`) are excluded from primary mining because they generate trivial high-confidence rules ($\text{Conf} \approx 0.99\text{--}1.00$) with near-independence ($\text{Lift} \approx 1.01$).
2. **Deterministic & collinear twins:** `new_used_profile` (`used_only` $= 53.34\%$) is deterministically equivalent to `pct_is_new == 0` ($53.34\%$) and would produce tautological $100\%$-confidence loops; highly collinear dimension/day-count twins (`height`, `length`, `width`, legroom, `fuel_tank_volume`, `n_listing_days`, `listing_span_days`, `savings_amount_median`, `owner_count_median`) are withheld from general mining.
3. **Low-support category merging:** Following standard practice for skewed nominals, `dominant_body_type` retains its top three categories ($96.7\%$ combined) and merges six rare body styles into `other`, while `dominant_listing_color` merges `silver` and `gray` into `silver_gray` and groups six rare colors ($<4\%$ each) into `other`.

Because `pct_is_new` ($53.3\%$ zeros) and `vehicle_age_median` ($30.2\%$ zeros) are strongly zero-inflated/bimodal, pure quantile binning collapses multiple quantiles onto zero. We therefore adopt a **hybrid domain + quantile discretization** scheme yielding **$44$ distinct items** with fixed basket length $13$ (Table 4.1).

**Table 4.1:** Hybrid discretization mapping ($N = 13,843$ sellers, $44$ distinct items).

| Attribute | Strategy | Discretized Items & Support (%) |
| :--- | :--- | :--- |
| `price_median` | Quartiles (Q25/Q50/Q75) | `budget` ($25.0\%$), `mid_low` ($25.0\%$), `mid_high` ($25.0\%$), `premium` ($25.0\%$) |
| `mileage_median` | Automotive domain | `new(<1k)` ($29.1\%$), `low(1k-35k)` ($22.2\%$), `mid(35k-85k)` ($18.6\%$), `high(>85k)` ($30.2\%$) |
| `vehicle_age_median` | Lifecycle domain | `0_new` ($30.5\%$), `1_3_offlease` ($29.0\%$), `4_7_mid` ($17.8\%$), `gt7_old` ($22.6\%$) |
| `horsepower_median` | Domain thresholds | `low(<200)` ($32.9\%$), `mid(200-275)` ($37.5\%$), `high(>275)` ($29.6\%$) |
| `city_fuel_economy_median` | Domain thresholds | `low(<18)` ($27.0\%$), `mid(18-22)` ($48.7\%$), `high(>22)` ($24.3\%$) |
| `n_listings` / `daysonmarket` | Tertiles (Q33/Q67) | `scale`: `small` ($33.4\%$), `medium` ($33.3\%$), `large` ($33.3\%$); `dom`: `fast` ($34.0\%$), `normal` ($33.1\%$), `slow` ($32.9\%$) |
| `pct_is_new` / `adverse_idx` | Zero-mass domain | `new_share`: `0%` ($53.3\%$), `1_50%` ($14.3\%$), `gt50%` ($32.4\%$); `adverse`: `low(<0.05)` ($23.9\%$), `mid` ($54.7\%$), `high(>0.25)` ($21.4\%$) |
| Categoricals (merged) | Rare aggregation | `body`: `suv_crossover` ($64.4\%$), `sedan` ($22.0\%$), `pickup_truck` ($10.3\%$), `other` ($3.3\%$); `color` (5 bins); `franchise` (`yes` $50.6\%$ / `no` $49.4\%$); `rating` (`medium` $54.7\%$, `high` $26.6\%$, `low` $18.6\%$) |

---

## 4.2 Frequent Pattern Extraction and Discussion

We implement both level-wise **Apriori** ($F_{k-1} \times F_{k-1}$ candidate generation with anti-monotone subset pruning over vectorized bitmasks) and tree-based **FP-Growth** (header-linked FP-tree with single-path shortcut and conditional pattern bases), verifying **$100\%$ exact agreement** in extracted itemsets at $\text{min\_sup} \in \{25\%, 20\%, 15\%\}$.

![Frequent, Closed, and Maximal Itemsets](figures/fig4_1_frequent_itemsets.png)
*Figure 4.1: (a) Frequent, Closed, and Maximal itemset counts across $\text{min\_sup}$; (b) Maximal patterns partitioned by `seller_rating_class`; (c) Runtime comparison between vectorized bitmask Apriori and object-based Python FP-Growth.*

* **Quantitative compression (Figure 4.1a):** Across the tested grid $\text{min\_sup} \in \{5\%, 8\%, 10\%, 15\%, 20\%, 25\%, 30\%, 40\%, 50\%\}$, lowering $\text{min\_sup}$ from $50\%$ to $5\%$ triggers exponential pattern growth from $5$ to $6,075$ frequent itemsets ($5,446$ of length $\ge 3$, $3,679$ of length $\ge 4$). Closed itemsets track frequent itemsets closely ($5,357$ vs. $6,075$ at $5\%$, identical at $\ge 20\%$), whereas **Maximal** itemsets shrink the output by roughly $4\text{--}6\times$ ($252$ vs. $1,094$ at $10\%$; $1,035$ vs. $6,075$ at $5\%$), capturing the Pareto frontier of co-occurrence profiles without subset redundancy.
* **Per-class maximal asymmetry (Figure 4.1b):** Patterns containing `rating=medium` ($54.7\%$ prior) dominate across all supports ($248$ maximal patterns at $5\%$ vs. $44$ for `high` and $23$ for `low`), dropping to $0$ maximal patterns for `rating=low` by $\text{min\_sup} = 20\%$. This anticipates why global support thresholds under-represent minority rating classes unless per-class mining is applied.
* **Algorithmic runtime trade-off (Figure 4.1c):** Across $d = 44$ binary columns ($N = 13,843$, $\sim 609\text{ KB}$ boolean matrix), vectorized NumPy bitmask Apriori runs in $0.122\text{ s}$ at $\text{min\_sup} = 5\%$ compared to $0.329\text{ s}$ for pure-Python object-based FP-trees; nonetheless, FP-Growth eliminates candidate generation entirely and avoids memory bottlenecks on wider, sparser item universes.
* **Qualitative shift across thresholds:** Selecting **$\text{min\_sup} = 10\%$** ($1,094$ frequent itemsets; $328$ with length $\ge 4$) balances support against specificity. At high support ($\ge 30\%$), patterns reflect broad market priors such as `{franchise=no, new_share=0%, scale=small}` ($30.84\%$), whereas $\text{min\_sup} = 10\%$ recovers the two core dealership archetypes discovered in Section 2's clustering:
  * **New-car franchise archetype:** `{age=0_new, franchise=yes, mileage=new(<1k), new_share=gt50%}` ($26.24\%$, $3,633$ sellers), extending to `scale=large` ($21.50\%$) and `body=suv_crossover` ($22.73\%$).
  * **Independent used-car archetype:** `{franchise=no, mileage=high(>85k), new_share=0%, price=budget}` ($23.02\%$, $3,186$ sellers) and `{age=gt7_old, franchise=no, mileage=high(>85k), new_share=0%}` ($20\%+$).

---

## 4.3 Association Rules Extraction and Evaluation

We sweep $\text{min\_conf} \in \{50\%, 60\%, 70\%, 80\%, 90\%, 95\%\}$ across $\text{min\_sup} \in \{5\%, 10\%, 15\%\}$. At $\text{min\_sup} = 10\%, \text{min\_conf} = 50\%$, $2,434$ rules emerge; raising $\text{min\_conf}$ to $70\%$ and $90\%$ prunes the rule base to $1,534$ and $850$ rules, respectively, while raising average Lift from $2.00$ to $2.35$.

![Association Rule Evaluation](figures/fig4_2_association_rules_eval.png)
*Figure 4.2: (a) Rule count vs. $\text{min\_conf}$; (b) Confidence histogram ($\text{min\_sup} = 10\%$); (c) Lift histogram showing independence cutoff $\text{Lift} = 1.0$; (d) Support vs. Confidence colored by Lift.*

* **Drawback of Confidence & Lift Filtering:** In Figure 4.2c, $151$ of the $2,434$ rules ($6.2\%$) at $\text{min\_conf} = 50\%$ have $\text{Lift} \le 1.0$. For instance, `{adverse=mid(0.05-0.25), dom=slow} -> body=suv_crossover` exhibits $62.7\%$ confidence ($11.2\%$ support), yet $\text{Lift} = 0.973 < 1.0$ because SUVs represent $64.4\%$ of all sellers overall—meaning those antecedents slightly *reduce* SUV probability. Likewise, re-injecting `dominant_fuel_type=gasoline` yields `Conf = 1.000` rules with trivial $\text{Lift} = 1.013$. Selecting **$\text{min\_sup} = 10\%, \text{min\_conf} = 70\%$** automatically retains **$1,534$ rules**, all satisfying $\text{Lift} > 1.0$ ($\text{avg Lift} = 2.32$, $\text{max Lift} = 5.47$).

**Table 4.2:** Representative high-lift structural rules ($\text{min\_sup}=10\%, \text{min\_conf}=70\%$) and class-targeted rules ($\text{min\_sup}=5\%$).

| Category | Antecedent $\longrightarrow$ Consequent | Sup. | Conf. | Lift |
| :--- | :--- | :---: | :---: | :---: |
| Structural | `{age=1_3_offlease, franchise=yes, mileage=low(1k-35k)}` $\to$ `new_share=1_50%` | $0.105$ | $0.779$ | $5.47$ |
| Structural | `{age=1_3_offlease, new_share=1_50%}` $\to$ `mileage=low(1k-35k)` | $0.108$ | $0.860$ | $3.88$ |
| Structural | `{hp=low(<200), mileage=high(>85k), new_share=0%}` $\to$ `price=budget` | $0.101$ | $0.941$ | $3.76$ |
| Structural | `{body=sedan, mileage=high(>85k)}` $\to$ `price=budget` | $0.101$ | $0.907$ | $3.62$ |
| Target (`franchise`) | `{new_share=gt50%, price=premium}` $\to$ `franchise=yes` | $0.169$ | $1.000$ | $1.98$ |
| Target (`franchise`) | `{body=sedan, new_share=0%, price=budget}` $\to$ `franchise=no` | $0.113$ | $1.000$ | $2.02$ |
| Target (`rating`) | `{dom=slow, scale=small}` $\to$ `rating=high` | $0.051$ | $0.435$ | $1.63$ |
| Target (`rating`) | `{franchise=yes, price=mid_low, scale=large}` $\to$ `rating=low` *(min_sup=1%)* | $0.013$ | $0.425$ | $2.28$ |

Qualitatively, Table 4.2 confirms strong economic coupling: off-lease $1\text{--}3\text{-year}$ franchise dealers operate Certified Pre-Owned mixed inventories (`Lift = 5.47`), budget used-sedan lots form $100\%$-confident independent segments (`Lift = 2.02`), and surprisingly, high-rating sellers associate with smaller scale and slower turnover (`Lift = 1.63`), whereas low ratings concentrate among large-volume mid-low-priced franchise outlets (`Lift = 2.28`).

---

## 4.4 Exploiting Extracted Rules

Under strict train/test isolation (zero leakage), we apply extracted Class Association Rules (CARs) to classification and missing-value imputation (Figure 4.3, Table 4.3).

![Rule Exploitation Results](figures/fig4_3_rule_exploitation.png)
*Figure 4.3: (a) Associative Rule Classification vs. Section 3 classifiers on `seller_rating_class`; (b) Normalized confusion matrix of rule-based `engine_displacement_median` imputation ($N=2,090$); (c) Imputation Tier Accuracy and Macro-F1 comparison.*

### A. Rule-Based Classification (`seller_rating_class` & `franchise_status`)
Using the exact Section 3 stratified 70/30 splits ($N_{\text{train}} = 9,690$, $N_{\text{test}} = 4,153$) with `discretize_sellers()` fitted solely on training records:
* **Majority-class confidence trap on `seller_rating_class`:** A standard Ordered CAR Decision List ($\text{min\_sup}=2\%, \text{min\_conf}=55\%, \text{Lift} > 1.05$, $1,046$ rules, $97.9\%$ coverage) reaches $54.73\%$ Accuracy but collapses to **`Macro-F1 = 0.2358`** (identical to Majority Dummy), because `rating=medium` ($54.74\%$) absorbs virtually every rule passing a uniform confidence threshold.
* **Prior-Normalized Unordered Rule Voting:** Mining per-class CARs ($\text{local\_sup} \ge 4\%$, $\text{global\_sup} \ge 1\%$, $\text{Lift} \ge 1.02$; $3,524$ rules) and scoring each class via the top-5 mean of $\text{conf} / p(c)^{\gamma}$ across the tested exponent grid $\gamma \in \{0.00, 0.25, 0.50, 0.65, 0.75, 0.85, 1.00\}$ on a $25\%$ inner training validation split (selecting $\gamma = 0.65$, validation `Macro-F1 = 0.4346`) achieves **`Macro-F1 = 0.4329`**, **`Weighted-F1 = 0.4892`**, and `Acc = 0.4907` ($100\%$ coverage; per-class F1: `low = 0.2614`, `medium = 0.5843`, `high = 0.4531`)—outperforming every Section 3 model (`CategoricalNB` $0.3961$, `GaussianNB` $0.3949$, `DT Balanced` $0.3884$, `KNN` $0.3490$) on Macro-F1.
* **Secondary target `franchise_status`:** When predicting a structurally crisp target, a standard Ordered CAR Decision List ($\text{min\_sup}=3\%, \text{min\_conf}=75\%, \text{Lift} \ge 1.20$, $3,654$ rules, $100\%$ coverage) achieves **`Acc = 0.9487, Macro-F1 = 0.9487`**, matching Section 3's Decision Tree ($0.9514$) and KNN ($0.9514$) while surpassing `CategoricalNB` ($0.9254$) with human-readable rules.

### B. Missing-Value Imputation (`engine_displacement_median`)
In `seller_info_dm1_2627.csv`, `engine_displacement_median` is missing in **$3,393$ of $13,843$ rows ($24.51\%$)**. Evaluating on a stratified 80/20 holdout of the $10,450$ observed records ($N_{\text{train}}=8,360$, $N_{\text{holdout}}=2,090$) across four automotive displacement tiers (`<=2.2L`, `2.2-2.8L`, `2.8-3.8L`, `>3.8L`), we mine $539$ imputation rules ($\text{local\_sup}\ge 5\%, \text{conf}\ge 55\%, \text{Lift}\ge 1.25$) over six discretized vehicle/dealer predictors (`body`, `hp`, `mpg`, `fuel_tank_volume`, `price`, `franchise`).

**Table 4.3:** Downstream exploitation performance on held-out test sets.

| Task / Target | Method | Acc / Tier Acc | Macro-F1 | Additional Metric |
| :--- | :--- | :---: | :---: | :--- |
| Rating Cls ($N=4,153$) | Majority Dummy / Global CAR ($97.9\%$ cov.) | $0.5473$ | $0.2358$ | `Weighted-F1 = 0.3872` |
| Rating Cls ($N=4,153$) | Sec 3 Best Macro-F1 (`CategoricalNB`) | $0.4474$ | $0.3961$ | `Weighted-F1 = 0.4482` |
| Rating Cls ($N=4,153$) | **Sec 4 Prior-Norm CAR Voting ($\gamma=0.65$)** | $0.4907$ | **$0.4329$** | `Weighted-F1 = 0.4892` |
| Franchise ($N=4,153$) | **Sec 4 Ordered CAR List** / Sec 3 DT | **$0.9487$** / $0.9514$ | **$0.9487$** | `100.0%` coverage |
| Engine Imp. ($N=2,090$) | Global Majority / Median (`2.8-3.8L`) | $0.4062$ | $0.1444$ | `RMSE = 921.5 cc`, `MAE = 629.6 cc` |
| Engine Imp. ($N=2,090$) | Sec 1 2D `(body, hp)` Group-Median | $0.6364$ | $0.4230$ | `RMSE = 593.5 cc`, `MAE = 359.9 cc` |
| Engine Imp. ($N=2,090$) | **Sec 4 Assoc-Rule Imputation ($100\%$ cov.)** | **$0.7067$** | **$0.5085$** | **`RMSE = 571.2 cc`**, **`MAE = 333.9 cc`** |

Association-Rule Imputation achieves **$100\%$ holdout coverage**, improves Tier Accuracy from **$63.64\%$** (Section 1's 2D `(body, hp)` group-median) to **$70.67\%$**, raises Macro-F1 from $0.4230$ to **$0.5085$**, and lowers RMSE from $593.5\text{ cc}$ to **$571.2\text{ cc}$**. Strongest rules automatically confirm and refine Section 1's physics-driven design—for example, `{body=other, hp=Q5, mpg=Q1, tank=Q4} -> >3.8L` ($\text{Conf}=0.843, \text{Lift}=13.79$), `{body=suv_crossover, hp=Q5, mpg=Q2, tank=Q4} -> 2.8-3.8L` ($\text{Conf}=0.984, \text{Lift}=2.42$), `{body=sedan, franchise=no, hp=Q1, tank=Q2} -> 2.2-2.8L` ($\text{Conf}=0.946, \text{Lift}=2.56$), and `{franchise=yes, hp=Q3, tank=Q1} -> <=2.2L` ($\text{Conf}=0.704, \text{Lift}=4.30$)—while Figure 4.3b reveals that remaining errors primarily stem from adjacent 4-cylinder overlap (`<=2.2L` predicted as `2.2-2.8L`) and confidence-priority masking of minority tiers.

## 4.5 Section Summary

Pattern mining links the entire Data Mining 1 workflow: after filtering near-constant and redundant columns via hybrid discretization, FP-Growth and Apriori extract identical frequent itemsets whose Maximal frontier mirrors the dealer segments identified in Clustering (Section 2). Enforcing $\text{Lift} > 1.0$ eliminates misleading high-confidence rules, while exploiting extracted rules under strict holdout validation delivers interpretable associative classifiers—surpassing Section 3 models in Macro-F1 on noisy `seller_rating_class` ($0.4329$) and matching trees on `franchise_status` ($94.87\%$)—and reduces `engine_displacement_median` imputation error below Section 1's 2D group-median baseline ($70.67\%$ tier accuracy, $333.9\text{ cc}$ MAE).
