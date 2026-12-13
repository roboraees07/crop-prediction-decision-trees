# Can a Small Decision Tree Choose the Right Crop?

**Hierarchical one-vs-rest decision trees vs. random forests for predicting the crop grown on US farm fields from climate, soil and crop-rotation data**

DS 581 Data Mining course project · Özyeğin University · methods follow Tan, Steinbach, Karpatne & Kumar, *Introduction to Data Mining* (2nd ed.)

---

## Contents

1. [Summary](#1-summary)
2. [The dataset](#2-the-dataset)
3. [Data cleaning and preprocessing (Chapter 2)](#3-data-cleaning-and-preprocessing-chapter-2)
4. [Feature selection: ALL, BEST and TOP25](#4-feature-selection-all-best-and-top25)
5. [Exploring the data: clustering and maps (Chapter 5)](#5-exploring-the-data-clustering-and-maps-chapter-5)
6. [From 18 crops to 6 crop groups](#6-from-18-crops-to-6-crop-groups)
7. [The six experiments](#7-the-six-experiments)
8. [Evaluation method (Chapter 3)](#8-evaluation-method-chapter-3)
9. [Results of the six experiments](#9-results-of-the-six-experiments)
10. [Pruning: pre-pruning, pessimistic error, MDL and subtree replacement](#10-pruning-pre-pruning-pessimistic-error-mdl-and-subtree-replacement)
11. [ROC curves and AUC](#11-roc-curves-and-auc)
12. [Tree figures](#12-tree-figures)
13. [Discussion](#13-discussion)
14. [Limitations and future work](#14-limitations-and-future-work)
15. [Repository layout and how to reproduce](#15-repository-layout-and-how-to-reproduce)

---

## 1. Summary

We predict which of **18 crops** a US field grew in a given year (2021–2023). The inputs are the field's climate, its soil, and the crop groups it grew in the two previous years. After cleaning, the dataset has **22,597 fields**.

We compare **six model designs**. Four are *hierarchical*: they first predict one of **6 crop groups** found by clustering, then the crop inside that group. Two are *flat*: they predict the crop directly. The models are built either from **one binary decision tree per class** (one-vs-rest) or from **random forests**. We evaluate them with stratified 5-fold cross-validation and a temporal test that trains on 2021–22 and tests on 2023. We then study pruning with the methods from Chapter 3: pre-pruning, pessimistic error, MDL and subtree replacement. Finally we draw ROC curves and compute AUC.

**Main results (BEST features, 5-fold cross-validation)**

| | Design | Group acc. | Crop acc. | Top-2 acc. | Macro-F1 | Crop AUC | Model size (nodes) |
|---|---|---|---|---|---|---|---|
| Exp01 | Group: trees → Crop: trees | 90.0% | 78.2% | 89.2% | 0.776 | 0.963 | **2,421** |
| Exp02 | Group: trees → Crop: forests | 90.0% | 80.9% | 91.5% | 0.803 | 0.974 | 711,900 |
| Exp03 | Group: forest → Crop: trees | 92.1% | 80.3% | 91.3% | 0.799 | 0.979 | 569,804 |
| Exp04 | Group: forest → Crop: forests | 92.1% | 82.7% | 93.3% | 0.823 | **0.987** | 1,279,283 |
| Exp05 | Flat: one tree per crop | 89.5% | 79.0% | 88.8% | 0.785 | 0.947 | 3,991 |
| Exp06 | Flat: random forest | **92.2%** | **82.8%** | **93.3%** | **0.824** | **0.987** | 1,062,885 |

**Key findings**

- **The small tree model is almost as accurate as the forests.** Exp01 uses about 2,400 tree nodes and reaches 78.2% crop accuracy and 90% group accuracy. The best random forest (Exp06) is about 440 times larger and reaches 82.8%.
- **The hierarchy makes the trees smaller and more stable.** Compared with flat trees (Exp05), Exp01 needs **40% fewer nodes**, has **half the overfitting gap** (4.4% vs 8.5%) and a **higher AUC** (0.963 vs 0.947). Its top-1 accuracy is 0.8 points lower.
- **Errors almost only happen inside a group.** Corn is confused with soybeans, oats with other grains, and barley with potatoes. Some crops are nearly perfect: almonds, grapes and rice score F1 0.94–1.00.
- **Crop rotation is the most informative signal.** The previous crops raise random-forest accuracy from about 67% (climate and soil only) to about 81%.
- **Pruning matters.** Unpruned trees overfit: 100% training accuracy, 70–72% test accuracy and only 52% on the 2023 data. Post-pruning with MDL or pessimistic error removes 50–66% of the nodes and adds up to 7 accuracy points. Pre-pruning with limits chosen on held-out data was still the best in every tree experiment.
- **Every model ranks crops well.** Macro AUC is 0.95–0.99, where 1.0 is perfect and 0.5 is random guessing.

---

## 2. The dataset

**File:** [`gee_crops_v2_2021_2023.csv`](gee_crops_v2_2021_2023.csv) (27,000 rows × 56 columns, 10 MB)

Each row is one farm field in one year. The crop label comes from the USDA Cropland Data Layer (CDL). Climate, terrain and soil values were extracted with Google Earth Engine.

| Property | Value |
|---|---|
| Rows | 27,000 fields (9,000 per year for 2021, 2022 and 2023) |
| Classes | 18 crops, **1,500 fields each** (500 per year). The raw data is perfectly balanced. |
| Geography | 45 US states, latitude 27.9° to 49.0°, longitude −123.5° to −67.8° |
| Missing values | none |
| Duplicate rows | none |

**The 18 crops:** alfalfa, almonds, barley, canola, corn, cotton, dry_beans, grapes, oats, peanuts, potatoes, rice, sorghum, soybeans, spring_wheat, sugarbeets, sunflower, winter_wheat.

### 2.1 All 56 columns and what we did with them

| # | Column(s) | Content | Range / values | Used? |
|---|---|---|---|---|
| 1 | `label` | crop name (**target**) | 18 classes | target |
| 2 | `crop_code` | CDL code of the crop | 18 codes | **dropped**: it is the label written as a number (target leakage) |
| 3 | `year` | 2021, 2022, 2023 | 3 values | not a feature; used for the temporal test |
| 4 | `state` | US state | 45 values | **dropped**: an identifier; climate and soil already describe the location |
| 5–6 | `lat`, `lon` | field coordinates | see above | **dropped** as model inputs (a tree would memorise locations); used for the maps |
| 7 | `cdl_confidence` | CDL classification confidence | 80–100 | **used for cleaning only**: we keep fields with confidence ≥ 90 |
| 8 | `irrigated` | 1 = irrigated, 0 = not, −1 = unknown | 65% unknown | **dropped**: too much missing data, and the known values come from only 11 western states |
| 9–21 | `annual_rainfall_mm`, `gs_rainfall_mm`, `gs_temperature_c`, `gs_humidity_pct`, `warmest_month_temperature_c`, `coldest_month_temperature_c`, `gdd10_apr_oct`, `frost_days`, `frost_free_days`, `first_autumn_frost_doy`, `last_spring_frost_doy`, `hot_days_over35` | climate of the year (gs = growing season) | e.g. rainfall 36–2,058 mm | used (BEST keeps the non-redundant ones) |
| 22–34 | `tc_annual_aet_mm`, `tc_annual_pet_mm`, `tc_annual_precip_mm`, `tc_annual_water_deficit_mm`, `tc_gs_precip_mm`, `tc_gs_soil_moisture_mm`, `tc_gs_tmax_c`, `tc_gs_tmin_c`, `tc_gs_vpd_kpa`, `tc_gdd10_normal`, `tc_coldest_month_tmin_c`, `tc_warmest_month_tmax_c` | TerraClimate long-term climate normals (water balance, temperature) | e.g. GDD 508–5,110 | used (BEST keeps the non-redundant ones) |
| 35–36 | `elevation_m`, `slope_deg` | terrain | −66 to 2,408 m; 0–33.7° | used |
| 37–42 | `soil_ph`, `soil_clay_pct`, `soil_sand_pct`, `soil_bulk_density_kgm3`, `soil_field_capacity_pct`, `soil_organic_carbon_gkg` | soil (OpenLandMap, coarse classes) | e.g. pH 4.3–8.4 | used |
| 43–51 | `pol_ph`, `pol_clay_pct`, `pol_sand_pct`, `pol_silt_pct`, `pol_organic_matter_pct`, `pol_bulk_density_gcm3`, `pol_available_water_m3m3`, `pol_saturated_water_m3m3`, `pol_log10_ksat_cmhr` | soil (POLARIS, fine resolution) | e.g. pH 2.9–10.1 | used, after the corrections in Section 3 |
| 52 | `soil_texture` | texture class name | 10 classes | **dropped**: derived from clay, sand and silt, which we already use |
| 53–54 | `prev1_crop_code`, `prev1_crop_name` | crop one year before | 81 crops | **dropped**: replaced by the grouped version |
| 55–56 | `prev2_crop_code`, `prev2_crop_name` | crop two years before | 79 crops | **dropped**: replaced by the grouped version |
| — | `prev1_crop_group`, `prev2_crop_group` | previous crops grouped into 23 categories | 23 values | **used**, one-hot encoded (2 × 23 = 46 binary features) |

> The previous-crop columns describe the crop rotation: what the farmer grew in the two previous years. They come from earlier CDL years, so they are known **before** the season starts. That makes them legitimate inputs for forecasting, not target leakage.

---

## 3. Data cleaning and preprocessing (Chapter 2)

All cleaning is in `clean()` in [`experiments/run_experiments.py`](experiments/run_experiments.py). Each step addresses a data-quality problem from Chapter 2.

| Problem found (Ch. 2 concept) | Evidence | What we did |
|---|---|---|
| **Noisy labels** (noise) | `cdl_confidence` ranges from 80 to 100, so some labels are uncertain | Kept fields with confidence ≥ 90. Rows went from 27,000 to **22,597**. Each crop keeps 922 (oats) to 1,414 (corn) fields, so the classes stay roughly balanced. |
| **Inconsistent values** (data inconsistency) | POLARIS clay + sand + silt should add up to 100% but range from 47% to 130% | Rescaled the three values so they sum to 100. |
| **Outliers and skew** (outliers, attribute transformation) | `pol_organic_matter_pct` goes up to 83% (skew 18). `soil_organic_carbon_gkg` has skew 4.4. | Clipped both at the 99th percentile, then applied `log1p`. |
| **Outliers** | extreme `slope_deg` values | Clipped at the 99.5th percentile. |
| **Sentinel codes** (hidden missing values) | `first_autumn_frost_doy = 366` (3,833 rows), `last_spring_frost_doy = 0` (1,068 rows) and `frost_free_days = 366` (842 rows) mean "no frost", not real dates | Added three binary flags: `no_autumn_frost`, `no_spring_frost` and `frost_free_all_year` (binarisation). |
| **Missing data** | `irrigated = −1` (unknown) for 65% of rows | Dropped the column. |
| **Redundant attributes** (feature subset selection) | 29 feature pairs have \|r\| > 0.9. One pair, `pol_bulk_density` and `pol_saturated_water`, has r = 1.0. | Removed 7 redundant columns. This gives the BEST set (Section 4). |
| **Categorical attributes** | previous-crop groups are nominal | One-hot encoding: 46 binary features. |
| **Duplicates and missing values** | none found | nothing to do |

We did **no scaling or normalisation** of the numeric features. Decision trees split on thresholds, so monotone scaling does not change them.

**After cleaning:**

| Year | Fields |
|---|---|
| 2021 | 7,671 |
| 2022 | 7,551 |
| 2023 | 7,375 |
| **Total** | **22,597** |

Fields per crop after cleaning: corn 1,414 · rice 1,409 · soybeans 1,394 · sugarbeets 1,391 · almonds 1,364 · peanuts 1,358 · potatoes 1,317 · grapes 1,300 · canola 1,298 · winter_wheat 1,289 · spring_wheat 1,202 · sunflower 1,200 · cotton 1,199 · alfalfa 1,163 · sorghum 1,146 · barley 1,129 · dry_beans 1,102 · oats 922.

---

## 4. Feature selection: ALL, BEST and TOP25

We compared three feature sets (Chapter 2, *feature subset selection*):

| Set | How it is built | Numeric | Previous-crop dummies | Total model features |
|---|---|---|---|---|
| **ALL** | every valid input | 44 | 46 | 90 |
| **BEST** | ALL minus 7 redundant columns (\|r\| ≥ 0.95 with another column): `coldest_month_temperature_c`, `gdd10_apr_oct`, `first_autumn_frost_doy`, `last_spring_frost_doy`, `tc_annual_precip_mm`, `tc_warmest_month_tmax_c`, `pol_saturated_water_m3m3` | 37 (34 + 3 frost flags) | 46 | **83** |
| **TOP25** | the 25 features with the highest random-forest importance, chosen **on each training split only** (no leakage) | — | — | 25 |

The TOP25 lists for every split are in [`experiments/top25_features.json`](experiments/top25_features.json).

**Which kinds of information matter (preliminary random-forest tests, 18 crops)**

| Inputs | Accuracy |
|---|---|
| 14 basic climate and soil features | 64.9% |
| all climate, soil and terrain features | 67.1% |
| previous crops only | 65.6% |
| **climate, soil and terrain + previous crops** | **80.8%** |
| + `irrigated` | 80.9% (no gain, so we dropped it) |

The environment alone and the rotation alone each give about 65–67%. **Together they give about 81%**, because they carry different information. Rotation is especially strong for perennial crops. The previous crop is the same crop for 99.7% of grape fields, 99% of almond fields and 91% of alfalfa fields.

---

## 5. Exploring the data: clustering and maps (Chapter 5)

Scripts: [`analysis/clustering_plots.py`](analysis/clustering_plots.py) and [`analysis/map_plots.py`](analysis/map_plots.py). The clustering inputs are the 34 numeric features (standardised) plus the 46 previous-crop indicators.

### 5.1 PCA

![PCA](analysis/clusters_pca.png)

**Figure 1: PCA of all 27,000 fields.** Each dot is a field, coloured by crop group. The large dots mark each crop's median position.
- The first two principal components explain **56%** of the variance: 33.4% and 23.0%.
- **Most groups occupy their own region.** Northern Plains (blue) is on the left. Irrigated Northwest (orange) is lower left. Corn Belt & Delta (teal) is upper middle. Southern Plains grains (yellow) is in the centre. The Southern cotton belt (green) is upper right, and California perennials (pink) is lower right.
- **Crops inside a group overlap strongly.** For example, the corn and soybean medians almost coincide. This already shows where the classifiers will make mistakes.
- **Oats sits between groups.** That is why oats will be the hardest crop to classify.

### 5.2 t-SNE

![t-SNE](analysis/clusters_tsne.png)

**Figure 2: t-SNE map** of a stratified sample of 7,200 fields (400 per crop). t-SNE keeps neighbouring points together, but the distances between islands are not to scale.
- The groups form **clearer islands** than in PCA. California perennials (pink, right) and the Southern cotton belt (green, right) are almost completely separate.
- Northern Plains and Irrigated Northwest touch each other. This fits with Northern Plains being the hardest group to separate.

### 5.3 Hierarchical clustering of the 18 crops

![Dendrogram](analysis/crop_dendrogram.png)

**Figure 3: Ward-linkage dendrogram of the 18 crops.** Each crop is represented by its average climate, soil and previous-crop profile. Cutting the tree at the dashed line gives the 6 groups used in all experiments (coloured branches).
- Almonds and grapes join very early, as do corn and soybeans, and sorghum and winter wheat.
- The top split separates the southern and Californian crops from everything else.

![Two dendrograms](analysis/crop_dendrograms.png)

**Figure 4: Two ways of clustering crops.**
- **Left:** by feature profile. This is the same as Figure 3, without group colours.
- **Right:** by how often an early random-forest model confused the crops (average linkage on 1 − confusion).
- The two trees agree on the main pairs: cotton–peanuts, barley–potatoes, sorghum–winter wheat, canola–spring wheat and almonds–grapes. So **crops that look alike in the data are also the crops the model confuses**, which is a good reason to group them.

### 5.4 Maps from latitude and longitude

![Groups map](analysis/map_groups.png)

**Figure 5: Location of all 27,000 fields, coloured by group.** Grey letters mark each state's typical location. The data-driven groups match real US agricultural regions:
- **Northern Plains:** ND, MN and the Red River Valley.
- **Irrigated Northwest:** ID, WA, OR and MT.
- **Corn Belt & Delta:** IA, IL, IN, OH and the Mississippi Delta (AR, MS, LA) for rice.
- **Southern Plains grains:** KS, OK and TX.
- **California perennials:** the Central Valley.
- **Southern cotton belt:** GA, AL, the Carolinas and west Texas.

![Crops map](analysis/map_crops.png)

**Figure 6: The same map, one small panel per crop**, with the crop's fields coloured against all fields in grey. Each panel lists the crop's top 3 states.
- **Concentrated crops:**
  - almonds and grapes: 100% California
  - canola: 86% North Dakota
  - sorghum: 85% Kansas
  - potatoes: 71% Idaho
  - rice: 69% Arkansas and 21% California
  - peanuts: 60% Georgia
- **Spread-out crops:** alfalfa (top state only 15%), corn and soybeans (Iowa about 17–18%), oats (Texas 24%, South Dakota 17%) and winter wheat.
- The concentrated crops are the easiest to predict. Oats is spread across several groups' regions, which explains why it is the hardest crop.

---

## 6. From 18 crops to 6 crop groups

We built a **concept hierarchy** (Chapter 7) by cutting the dendrogram of Figure 3.

| Group | Crops | Fields after cleaning |
|---|---|---|
| Northern Plains | canola, dry_beans, spring_wheat, sugarbeets, sunflower | 6,193 |
| Irrigated Northwest | alfalfa, barley, potatoes | 3,609 |
| Corn Belt & Delta | corn, soybeans, rice | 4,217 |
| Southern Plains grains | oats, sorghum, winter_wheat | 3,357 |
| California perennials | almonds, grapes | 2,664 |
| Southern cotton belt | cotton, peanuts | 2,557 |

### How many groups? (choosing k)

![Choosing k](analysis/choosing_k.png)

**Figure 7: Choosing the number of groups.**
- **Left:** silhouette score of the crop clustering, which measures how well separated the groups are.
- **Right:** how often a random forest picks the correct group.

| k | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.405 | 0.273 | 0.342 | 0.332 | **0.349** | 0.330 | 0.360 | 0.309 | 0.284 |
| Group accuracy (%) | 99.1 | 95.3 | 95.2 | 93.5 | **91.2** | 90.1 | 89.7 | 88.3 | 87.7 |

There is a trade-off:
- Fewer groups are easier to predict, but they do little of the work.
- More groups are harder to predict.

We chose **k = 6** for three reasons:
1. It is a local maximum of the silhouette score.
2. Group accuracy stays above 90%.
3. Every group is an agronomically meaningful region (Figure 5).

k = 2 has the highest silhouette, but it only separates "south and California" from "the rest", which is not useful.

Data: [`analysis/choosing_k.csv`](analysis/choosing_k.csv).

---

## 7. The six experiments

The **"one tree per class"** building block is a **binary decision tree** for each class (that class vs. all others, one-vs-rest). Each tree uses:
- the Gini split criterion
- `class_weight="balanced"`
- `max_depth` ∈ {8, 12, 16} and `min_samples_leaf` ∈ {10, 30, 60}, tuned separately for every tree with 3-fold cross-validation

Each tree outputs a probability for its class. The probabilities are normalised to sum to 1, and the class with the highest value wins.

The **random forest** has 200 trees, uses Gini, and is fully grown (scikit-learn defaults).

The **hierarchical** experiments combine the two steps with **soft probabilities**:

```
P(crop) = P(group of the crop) × P(crop | group)
```

This means a field is not forced into the wrong group when the group model is unsure. In early tests, "hard" routing (choose the group first, then the crop inside it) was less accurate.

| Exp | Group step | Crop step | Number of models |
|---|---|---|---|
| **Exp01** | 6 binary trees (one per group) | 18 binary trees (one per crop, trained only on fields of its group) | 24 trees |
| **Exp02** | 6 binary trees (one per group) | 6 random forests (one per group) | 6 trees + 6 forests |
| **Exp03** | 1 random forest (6 groups) | 18 binary trees (one per crop, inside its group) | 1 forest + 18 trees |
| **Exp04** | 1 random forest (6 groups) | 6 random forests (one per group) | 7 forests |
| **Exp05** | — (flat) | 18 binary trees (one per crop, all 18 crops) | 18 trees |
| **Exp06** | — (flat) | 1 random forest (18 crops) | 1 forest |

For flat models, the group prediction is the sum of the crop probabilities in each group.

**Why tune on the Brier score?** The Brier score (mean squared error of the predicted probability) is not in the Chapter 3 slides. We chose it because the trees' probabilities are multiplied and compared across classes, so they need to be well calibrated, not only correct at a threshold. In a direct test, Brier tuning gave 78.8% accuracy, ROC-AUC tuning gave 77.6% and log-loss tuning gave 77.7%. The split criterion itself is always **Gini**. Entropy was not used.

---

## 8. Evaluation method (Chapter 3)

| Concept | How we used it |
|---|---|
| **Holdout / cross-validation** (slides 27–29) | **Stratified 5-fold cross-validation**, seed 42. Each fold trains on about 18,078 fields and tests on about 4,519. Every number is the **mean ± std over the 5 folds**. |
| **Temporal test** | Train on 2021–2022 (15,222 fields) and test on 2023 (7,375 fields). This checks whether the model works for a year it has never seen. |
| **Validation set for model selection** (slides 17–18) | Tree hyper-parameters are tuned with 3-fold cross-validation **inside each training fold**, so the test fold is never used. |
| **Confusion matrix and accuracy** (slides 32–35) | Crop accuracy, group accuracy and a row-normalised confusion matrix |
| **Alternative measures** (slides 36–43) | precision, recall and F1 per crop, plus macro-F1 |
| **Top-2 accuracy** | The true crop is among the two most probable crops. This is useful when the model is shown to a person as a shortlist. |
| **Overfitting** (slides 17–19) | overfitting gap = training accuracy − test accuracy |
| **Model complexity / Occam's razor** (slide 19) | model size = total number of tree nodes |
| **Pruning** (slides 20–26) | Section 10 |
| **ROC and AUC** (slides 44–52) | Section 11 |

---

## 9. Results of the six experiments

Script: [`experiments/run_experiments.py`](experiments/run_experiments.py). Full outputs:
- [`results_summary.csv`](experiments/results_summary.csv): means and standard deviations
- [`results_all_splits.csv`](experiments/results_all_splits.csv): every fold
- [`classification_reports_BEST.txt`](experiments/classification_reports_BEST.txt): per-crop precision, recall and F1

### 9.1 BEST features (main result)

| Exp | Group acc. | Crop acc. (± std) | Top-2 | Macro-F1 | Train acc. | Overfit gap | Nodes | **2023 test:** group | **2023 test:** crop | **2023 test:** top-2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Exp01 | 90.0% | 78.2% ± 0.2 | 89.2% | 0.776 | 82.6% | **4.4%** | **2,421** | 87.7% | 70.6% | 85.9% |
| Exp02 | 90.0% | 80.9% ± 0.4 | 91.5% | 0.803 | 93.8% | 12.9% | 711,900 | 87.7% | 73.7% | 87.3% |
| Exp03 | 92.1% | 80.3% ± 0.3 | 91.3% | 0.799 | 89.7% | 9.4% | 569,804 | 90.1% | 75.7% | 88.4% |
| Exp04 | 92.1% | 82.7% ± 0.2 | 93.3% | 0.823 | 100% | 17.3% | 1,279,283 | 90.1% | 76.6% | 90.5% |
| Exp05 | 89.5% | 79.0% ± 0.6 | 88.8% | 0.785 | 87.5% | 8.5% | 3,991 | 83.6% | 69.7% | 79.8% |
| Exp06 | **92.2%** | **82.8% ± 0.5** | **93.3%** | **0.824** | 100% | 17.2% | 1,062,885 | **90.2%** | **77.2%** | **91.1%** |

How to read this table:
- **The forests win on accuracy by 2–4.6 points.** Exp06 and Exp04 are best, at about 82.8%.
- **The random-forest group step is better than the tree group step** (92.1% vs 90.0%). Every group error becomes a crop error, so this difference carries through. It explains why Exp03 beats Exp01 by 2.1 points with the same crop trees.
- **The pure-tree models (Exp01, Exp05) are 150 to 500 times smaller** than the experiments that contain forests, and they overfit much less. Exp01 has the smallest gap of all (4.4%). Forests reach 100% training accuracy.
- **The standard deviation over folds is small** (0.2–0.6 points), so differences above about 1 point are reliable.
- **Everything drops on the unseen year 2023.** Trees drop about 8–9 points and forests about 6 points. Crop distribution and weather change from year to year, so the temporal test is the more realistic estimate.

### 9.2 ALL and TOP25 feature sets

| Exp | ALL: crop acc. | ALL: 2023 crop | TOP25: crop acc. | TOP25: 2023 crop |
|---|---|---|---|---|
| Exp01 | 78.2% | 65.7% | 68.6% | 57.6% |
| Exp02 | 81.1% | 69.3% | 70.9% | 62.1% |
| Exp03 | 80.1% | 69.5% | 71.4% | 60.2% |
| Exp04 | 82.8% | 72.5% | 72.9% | 63.6% |
| Exp05 | 79.2% | 67.5% | 70.1% | 57.0% |
| Exp06 | 82.5% | 75.9% | 72.7% | 65.7% |

- **ALL vs BEST:** the cross-validation accuracy is the same, but **BEST is clearly better on 2023**. Exp01 gets 70.6% with BEST vs 65.7% with ALL. Removing redundant columns made the models generalise better to a new year. This supports Occam's razor and feature subset selection.
- **TOP25 is about 10 points worse.** Random-forest importance (mean decrease in impurity) favours continuous features. Each previous-crop dummy is a single 0/1 column, and the rotation information is split across 46 of them, so each one gets a low importance. Only about 5 of the 46 dummies made the top 25, so most of the rotation information was lost. **Ranking features one at a time can throw away a group of features that is only useful together.**

### 9.3 Confusion matrices

![Confusion matrices](experiments/confusion_matrices_BEST.png)

**Figure 8: Row-normalised confusion matrices** (5-fold cross-validation, BEST features) for all six experiments. The diagonal shows recall per crop. The grid lines separate the 6 groups.
- **Almost all errors fall inside the group boxes** along the diagonal. This confirms that the groups capture the real confusion structure.
- The main confusions:
  - corn ↔ soybeans (the same fields rotate between them)
  - barley ↔ potatoes (Idaho)
  - cotton ↔ peanuts (Georgia and Alabama)
  - spring wheat ↔ canola ↔ sunflower (North Dakota)
  - oats spread across many crops
- Oats has the lowest recall: 0.55 in Exp01 and 0.67 in Exp04.
- **Almonds (0.99) and grapes (1.00) are almost perfect.** **Rice (0.95–0.98)** is very good because of its low elevation and its fields in the Mississippi Delta and the Central Valley.

### 9.4 F1 score per crop (BEST, 5-fold cross-validation)

| Crop | Exp01 | Exp02 | Exp03 | Exp04 | Exp05 | Exp06 |
|---|---|---|---|---|---|---|
| canola | 0.781 | 0.822 | 0.787 | 0.830 | 0.782 | 0.829 |
| dry_beans | 0.677 | 0.734 | 0.706 | 0.758 | 0.682 | 0.765 |
| spring_wheat | 0.655 | 0.692 | 0.686 | 0.715 | 0.650 | 0.714 |
| sugarbeets | 0.715 | 0.764 | 0.745 | 0.784 | 0.737 | 0.780 |
| sunflower | 0.764 | 0.805 | 0.795 | 0.833 | 0.789 | 0.842 |
| alfalfa | 0.900 | 0.906 | 0.899 | 0.909 | 0.861 | 0.907 |
| barley | 0.665 | 0.724 | 0.696 | 0.743 | 0.692 | 0.745 |
| potatoes | 0.713 | 0.765 | 0.728 | 0.781 | 0.735 | 0.785 |
| corn | 0.676 | 0.696 | 0.701 | 0.718 | 0.675 | 0.714 |
| soybeans | 0.707 | 0.719 | 0.733 | 0.736 | 0.697 | 0.735 |
| rice | 0.940 | 0.952 | 0.942 | 0.953 | 0.945 | 0.952 |
| oats | **0.612** | 0.661 | 0.710 | 0.745 | 0.666 | 0.743 |
| sorghum | 0.840 | 0.850 | 0.843 | 0.852 | 0.834 | 0.853 |
| winter_wheat | 0.696 | 0.713 | 0.733 | 0.740 | 0.710 | 0.741 |
| almonds | 0.974 | 0.982 | 0.988 | 0.993 | 0.996 | 0.996 |
| grapes | **0.998** | 0.996 | 0.998 | 0.997 | 0.998 | 0.998 |
| cotton | 0.773 | 0.782 | 0.803 | 0.820 | 0.792 | 0.830 |
| peanuts | 0.880 | 0.902 | 0.883 | 0.903 | 0.890 | 0.902 |

The order of crops is almost the same in every experiment, so difficulty is mainly a property of the crop, not of the model. Oats benefits most from a random-forest group step: it rises from 0.612 in Exp01 to 0.710 in Exp03. Oats is spread over several regions, so the tree group step often sends it to the wrong group.

### 9.5 Model size

Sizes of the components trained on all 22,597 fields: [`tree_figures/model_sizes.csv`](tree_figures/model_sizes.csv).

| Component | Nodes | Notes |
|---|---|---|
| 6 group trees | 1,262 | depth 8–16. The largest is Southern Plains grains (451 nodes) and the smallest is California perennials (45). |
| 18 crop trees inside groups | 1,688 | Mostly depth 8. Almonds and grapes have only 11 nodes each (depth 3). |
| 18 flat crop trees | 4,300 | Larger because each tree must separate its crop from all 17 others |
| group random forest | 690,668 | 200 trees, average depth 31.9 |
| flat random forest (18 crops) | 1,293,344 | 200 trees, average depth 32.0 |

Exp01 (group trees + crop trees) is about **3,000 nodes**. That is small enough to print and read as IF-THEN rules (Section 12).

---

## 10. Pruning: pre-pruning, pessimistic error, MDL and subtree replacement

Script: [`experiments/run_pruning_roc.py`](experiments/run_pruning_roc.py). Results:
- [`results_summary.csv`](experiments/pruning_roc/results_summary.csv)
- [`results_all_splits.csv`](experiments/pruning_roc/results_all_splits.csv)

We built every decision tree of Exp01, Exp02, Exp03 and Exp05 in **five versions**. Random forests are not pruned, so Exp04 and Exp06 are unchanged.

| Version | Method | Course slide |
|---|---|---|
| **FULL** | grown until the leaves are pure (no pruning) | reference for overfitting |
| **PRE** | **pre-pruning**: `max_depth` and `min_samples_leaf` chosen by cross-validation on held-out data (the setting used in Section 9) | 24 |
| **PESS_0.5** | **post-pruning by subtree replacement** with the **pessimistic error estimate**, Ω = 0.5 | 20, 25, 26 |
| **PESS_1** | the same with Ω = 1 | 21 |
| **MDL** | **post-pruning by subtree replacement** with **Minimum Description Length** | 23, 25 |

### 10.1 How the post-pruning works

**Subtree replacement (slide 25).** We grow the full tree and visit its nodes **bottom-up**. At each internal node we compare two costs:
- the cost of keeping its subtree
- the cost of replacing the subtree with a single leaf labelled with the majority class

If the leaf is not worse, the subtree is removed.

**Pessimistic error estimate (slides 20–21, 26):**

```
e_gen(T) = ( err(T) + Ω · k ) / N_train          k = number of leaves
```

Example from the slides: a node with 20 Yes / 10 No has a training error of 10/30. As a leaf, its pessimistic error is (10 + 0.5)/30 = 10.5/30. Split into 4 leaves with 9 training errors, it gets (9 + 4·0.5)/30 = 11/30, so we **prune**. Each extra leaf has to save more than Ω errors to be kept.

**Minimum Description Length (slide 23):**

```
Cost(Model, Data) = Cost(Data | Model) + α · Cost(Model)     (bits, α = 1)
Cost(Data | Model) = errors · log2(N_train)                  (identify each misclassified record)
Cost(Model)        = for every node: 1 bit (leaf or internal?)
                     + internal node: log2(#attributes) + log2(#distinct values of the split attribute)
                     + leaf: log2(#classes) = 1 bit
```

A subtree is kept only if the bits it saves by encoding fewer errors are more than the bits needed to describe it.

Errors are counted with the same balanced class weights that the trees are trained with. The code is in `subtree_replacement()` in `run_pruning_roc.py`.

### 10.2 Results

**Exp01 (group trees → crop trees), 5-fold cross-validation:**

| Version | Nodes | Train acc. | Test acc. | Overfit gap | Group acc. | Crop AUC | 2023 crop acc. |
|---|---|---|---|---|---|---|---|
| FULL | 13,730 | 100% | 71.5% | **28.5%** | 87.1% | 0.952 | 52.0% |
| PESS_0.5 | 10,516 | 99.8% | 71.9% | 27.9% | 86.6% | 0.949 | 53.4% |
| PESS_1 | 6,653 | 95.0% | 76.0% | 19.1% | 88.6% | 0.941 | 61.5% |
| MDL | 4,978 | 91.8% | 77.7% | 14.1% | 89.1% | 0.936 | 64.9% |
| **PRE** | **2,421** | 82.6% | **78.2%** | **4.4%** | **90.0%** | **0.963** | **70.6%** |

**All tree experiments (crop accuracy, 5-fold cross-validation, and size):**

| Exp | FULL | PESS_0.5 | PESS_1 | MDL | PRE |
|---|---|---|---|---|---|
| Exp01 | 71.5% (13,730) | 71.9% (10,516) | 76.0% (6,653) | 77.7% (4,978) | **78.2% (2,421)** |
| Exp02 | 78.7% | 79.4% | 80.1% | 80.4% | **80.9%** |
| Exp03 | 77.0% | 77.0% | 78.9% | 80.0% | **80.3%** |
| Exp05 | 69.9% (14,590) | 70.3% (10,890) | 75.6% (6,492) | 77.0% (5,143) | **79.0% (3,991)** |

For Exp02 and Exp03 the node counts are dominated by the unpruned forests (570,000–717,000 nodes). The overfitting gaps for Exp05 are: FULL 30.1%, PESS_0.5 29.2%, PESS_1 17.2%, MDL 12.3% and PRE 8.5%.

![Size vs accuracy](experiments/pruning_roc/size_vs_accuracy.png)

**Figure 9: Model complexity vs. accuracy (Occam's razor).** Each point is one experiment in one pruning version. The x-axis is the total number of nodes on a log scale.
- For the tree-only experiments (Exp01 in blue, Exp05 in pink), **smaller trees are more accurate**. The lines go up and to the left: FULL → PESS_0.5 → PESS_1 → MDL → PRE. This is Occam's razor in practice.
- The forest experiments (top right) are 150–500 times larger and only 2–5 points more accurate.
- (Exp03's FULL and PESS_0.5 points almost coincide, so their labels overlap.)

### 10.3 What the pruning results show

1. **A fully grown tree overfits badly.** It has 100% training accuracy, 71.5% test accuracy and 52% on 2023. The leaves memorise single fields.
2. **Pessimistic error with Ω = 0.5 hardly prunes.** It removes only 23% of the nodes and gains 0.4 points. With about 18,000 training records, a penalty of half an error per leaf is tiny, so almost every split "pays for itself". **Ω = 1** removes about half the nodes and gains 4.5 points.
3. **MDL prunes hardest** of the post-pruning methods: 64% fewer nodes, 6.2 points more accuracy and half the overfitting gap. Its log2(N) cost per error and its bits for every split make it stricter than the pessimistic error.
4. **Pre-pruning with a validation set is still the best.** PESS and MDL estimate the generalisation error **from the training data alone**. PRE chooses depth and leaf size by measuring the error on **held-out data** (slide 18), which estimates the error on new data more honestly. This holds in every tree experiment and on the 2023 temporal test.
5. **Pruning does not always increase AUC.** The pruned trees have larger leaves, and therefore fewer distinct probability values to rank fields by. That is why, in Exp01, MDL has a lower macro AUC (0.936) than FULL (0.952) even though its accuracy is 6 points higher. PRE is best on both measures in Exp01, Exp02 and Exp03. In Exp05, MDL and PRE have the same AUC (0.948 vs 0.947).

---

## 11. ROC curves and AUC

ROC curves need a continuous score. Every model here outputs class probabilities, so we draw one-vs-rest ROC curves: TPR (recall) against FPR, over all thresholds.
- **Macro AUC** = the mean of the per-class AUCs. 1.0 is perfect and 0.5 is random guessing (slide 52).
- Tables report the **mean over the 5 folds**.
- The figures use the **pooled out-of-fold predictions**: each field is scored by the model that did not train on it. So the figure AUCs can differ in the third decimal.

### 11.1 AUC of each experiment (best version)

| Exp | Crop AUC (18 crops) | Group AUC (6 groups) | 2023 crop AUC |
|---|---|---|---|
| Exp01 (PRE) | 0.963 | 0.975 | 0.954 |
| Exp02 (PRE) | 0.974 | 0.975 | 0.967 |
| Exp03 (PRE) | 0.979 | 0.991 | 0.966 |
| Exp04 | **0.987** | 0.991 | **0.981** |
| Exp05 (PRE) | 0.947 | 0.971 | 0.909 |
| Exp06 | **0.987** | **0.992** | **0.981** |

![Macro ROC](experiments/pruning_roc/roc_macro_experiments.png)

**Figure 10: Macro-average ROC curves.** Left: 18 crops. Right: 6 groups. The inset zooms into FPR 0–0.15.
- **All curves rise steeply near the top-left corner.** At an FPR of 5%, the average TPR is already about 89% for the tree models and about 94% for the forests.
- The forests (Exp04, Exp06) are on top. The hierarchical tree model (Exp01) is clearly above the flat trees (Exp05) across most of the curve.
- In the group panel, the experiments that share a group model have identical curves: Exp01 and Exp02 share the group trees, and Exp03 and Exp04 share the group forest.

![ROC pruning](experiments/pruning_roc/roc_pruning_variants.png)

**Figure 11: Effect of pruning on the macro ROC curve**, for each tree experiment.
- PRE (orange) is the highest curve for Exp01, Exp02 and Exp03.
- For Exp05, MDL (0.948) and PRE (0.947) are effectively tied.
- In Exp05, the FULL tree (blue) has a visible straight-line section. Its pure leaves output only 0 or 1, so it has very few distinct thresholds.

![ROC per crop](experiments/pruning_roc/roc_per_crop.png)

**Figure 12: ROC curve for each of the 18 crops** (six experiments per panel, AUC in the legend).

![ROC per group](experiments/pruning_roc/roc_per_group.png)

**Figure 13: ROC curve for each of the 6 groups.**
- **California perennials** (AUC 0.999–1.000) and the **Southern cotton belt** (0.993–0.999) are almost perfect.
- **Southern Plains grains** is the hardest group: 0.942 with the group trees and 0.981 with the forests. Oats spreads it across the map (Figure 6).
- **Corn Belt & Delta** is next hardest: 0.956–0.987.
- The forest group step (Exp03, Exp04, Exp06) beats the tree group step (Exp01, Exp02) in every group. The biggest difference is in Southern Plains grains, about 4 AUC points.

### 11.2 AUC per crop

Pooled 5-fold cross-validation predictions; file: [`auc_per_crop.csv`](experiments/pruning_roc/auc_per_crop.csv).

| Crop | Exp01 | Exp02 | Exp03 | Exp04 | Exp05 | Exp06 |
|---|---|---|---|---|---|---|
| canola | 0.980 | 0.987 | 0.984 | 0.992 | 0.958 | 0.991 |
| dry_beans | 0.947 | 0.978 | 0.967 | 0.986 | 0.934 | 0.986 |
| spring_wheat | 0.947 | 0.963 | 0.957 | 0.976 | 0.908 | 0.977 |
| sugarbeets | 0.963 | 0.980 | 0.974 | 0.988 | 0.941 | 0.989 |
| sunflower | 0.962 | 0.983 | 0.979 | 0.991 | 0.943 | 0.990 |
| alfalfa | 0.978 | 0.985 | 0.991 | 0.994 | 0.960 | 0.994 |
| barley | 0.934 | 0.967 | 0.969 | 0.985 | 0.932 | 0.986 |
| potatoes | 0.962 | 0.981 | 0.979 | 0.989 | 0.956 | 0.988 |
| corn | 0.932 | 0.942 | 0.960 | 0.967 | 0.892 | 0.967 |
| soybeans | 0.951 | 0.954 | 0.970 | 0.976 | 0.907 | 0.976 |
| rice | 0.998 | 0.998 | 0.999 | 0.999 | 0.998 | 0.999 |
| oats | **0.883** | 0.899 | 0.955 | 0.970 | **0.867** | 0.969 |
| sorghum | 0.989 | 0.993 | 0.990 | 0.994 | 0.974 | 0.994 |
| winter_wheat | 0.930 | 0.940 | 0.964 | 0.974 | 0.914 | 0.974 |
| almonds | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 |
| grapes | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| cotton | 0.970 | 0.981 | 0.988 | 0.993 | 0.968 | 0.993 |
| peanuts | 0.995 | 0.996 | 0.996 | 0.997 | 0.992 | 0.997 |

AUC confirms the F1 ranking:
- **almonds, grapes, rice and peanuts** are near 1.0
- **oats, corn and winter wheat** are the hardest

Even the hardest crop, oats in Exp05, has an AUC of 0.867, far above random (0.5). The **hierarchy helps the trees for every crop**: Exp01 is higher than Exp05 on all 18 crops.

---

## 12. Tree figures

All trees below are trained on all 22,597 cleaned fields with the BEST features. How to read a tree box:
- the split rule
- `samples`: the share of training fields that reach the node
- `value`: the class proportions [other, class], after class balancing
- the colour shows the majority class: orange = "other", blue = the tree's class

### 12.1 Pre-pruned trees and forests (the Section 9 models)

Script: [`tree_figures/make_tree_figures.py`](tree_figures/make_tree_figures.py)

| What | Where |
|---|---|
| One PDF per experiment, one page per tree (vector graphics, zoom in to read deep levels) | [`Exp01_trees.pdf`](tree_figures/Exp01_trees.pdf) · [`Exp02`](tree_figures/Exp02_trees.pdf) · [`Exp03`](tree_figures/Exp03_trees.pdf) · [`Exp04`](tree_figures/Exp04_trees.pdf) · [`Exp05`](tree_figures/Exp05_trees.pdf) · [`Exp06`](tree_figures/Exp06_trees.pdf) |
| Complete tree PNGs, one folder per experiment | [`png/Exp01`](tree_figures/png/Exp01) (24) · [`Exp02`](tree_figures/png/Exp02) (12) · [`Exp03`](tree_figures/png/Exp03) (19) · [`Exp04`](tree_figures/png/Exp04) (7) · [`Exp05`](tree_figures/png/Exp05) (18) · [`Exp06`](tree_figures/png/Exp06) (1) |
| Top 3 levels of every tree (readable, for slides) | [`png/top3`](tree_figures/png/top3) (42) |
| Every tree as IF-THEN rules | [`rules/`](tree_figures/rules) (42) |
| Size of every component | [`model_sizes.csv`](tree_figures/model_sizes.csv) |

A whole random forest cannot be drawn readably. For each forest, the page shows **tree #1 (top 3 levels)** and the **top-20 feature importances** instead.

Example: the top of the group tree "Northern Plains vs. other groups" (Exp01):

![Northern Plains group tree](tree_figures/png/top3/group__northern_plains.png)

The root split is on growing-season minimum temperature (`tc_gs_tmin_c ≤ 10.75 °C`), which separates the cool north. The next splits use elevation, the coldest-month temperature and the previous crop. **A cold growing season at low elevation means Northern Plains**, which agrees with Figure 5.

Example: the rice tree inside "Corn Belt & Delta":

![Rice tree](tree_figures/png/top3/crop_in_group__rice.png)

The first split is `elevation_m ≤ 93.5`. Rice grows on the low, flat land of the Mississippi Delta and the Sacramento Valley, while corn and soybeans grow on higher ground. One split already separates most rice fields, which is why rice has F1 0.94.

### 12.2 MDL post-pruned trees

Script: [`tree_figures/make_mdl_tree_figures.py`](tree_figures/make_mdl_tree_figures.py). Every tree is grown to full size, then pruned bottom-up by subtree replacement with the MDL cost (Section 10.1).

| What | Where |
|---|---|
| One PDF per experiment that contains trees | [`Exp01_mdl_trees.pdf`](tree_figures/mdl_pruned/Exp01_mdl_trees.pdf) · [`Exp02`](tree_figures/mdl_pruned/Exp02_mdl_trees.pdf) · [`Exp03`](tree_figures/mdl_pruned/Exp03_mdl_trees.pdf) · [`Exp05`](tree_figures/mdl_pruned/Exp05_mdl_trees.pdf) |
| Complete tree PNGs | [`group_trees`](tree_figures/mdl_pruned/png/group_trees) (6) · [`crop_trees_in_group`](tree_figures/mdl_pruned/png/crop_trees_in_group) (18) · [`crop_trees_flat`](tree_figures/mdl_pruned/png/crop_trees_flat) (18) |
| Top 3 levels of every tree | [`png/top3`](tree_figures/mdl_pruned/png/top3) (42) |
| IF-THEN rules | [`rules/`](tree_figures/mdl_pruned/rules) (42) |
| Full vs. MDL vs. PRE size of every tree | [`mdl_tree_sizes.csv`](tree_figures/mdl_pruned/mdl_tree_sizes.csv) |

**What MDL pruning did to the 42 trees:**

| Component | Full tree nodes | MDL-pruned | Removed | PRE (pre-pruned) |
|---|---|---|---|---|
| 6 group trees | 7,688 | 2,898 | 62% | 1,262 |
| 18 crop trees inside groups | 9,074 | 3,130 | 66% | 1,688 |
| 18 flat crop trees | 17,858 | 6,086 | 66% | 4,300 |

- **Most trees lose 60–70% of their nodes.** Most full trees are 19 to 67 levels deep. The MDL-pruned trees are 11–36 levels deep, apart from the tiny almonds and grapes trees.
- **Easy problems become tiny trees.** Inside California perennials, the almonds and grapes trees shrink from 19 nodes to **3 nodes**. That is a single rule: *if the previous crop was grapes → grapes, otherwise → almonds* ([rules](tree_figures/mdl_pruned/rules/crop_in_group__almonds.txt)).
- **Hard problems keep large trees.** The Southern Plains grains group tree keeps 911 nodes, and the flat corn and oats trees keep 649 and 629. Their crops overlap in feature space (Figures 1 and 8).
- The MDL trees are still **larger than the PRE trees**. This matches Section 10.3: a criterion based on training data cannot tell when a split stops helping on new data.

Example: complete MDL-pruned cotton tree inside the Southern cotton belt (133 nodes, depth 12):

![MDL cotton tree](tree_figures/mdl_pruned/png/crop_trees_in_group/southern_cotton_belt__cotton.png)

---

## 13. Discussion

**Can a small decision tree choose the right crop?** Mostly, yes.
- The hierarchical tree model (Exp01) uses 24 small binary trees, about 2,400 nodes that can be read as rules.
- It finds the right **crop group 90% of the time**, the right **crop 78%** of the time, and has the right crop **in its top 2 for 89%** of fields.
- Its AUC is 0.963.
- The best random forest gains only 4.6 accuracy points, while being about 440 times larger and impossible to read.

**Where the gap to the forests comes from.**
- About 2 points come from the **group step**: the group trees are at 90.0% and the group forest at 92.1%. Group mistakes cannot be fixed in the crop step.
- The rest comes from the **crop step**, mainly for crops that overlap inside a group: corn/soybeans, oats, barley/potatoes and spring wheat/canola.
- Forests reduce *variance* by averaging 200 trees. A single tree has to stay small (high *bias*) to avoid overfitting. This is the bias–variance trade-off.

**Why the hierarchy helps the single trees.**
- The crop trees inside a group only have to separate 2–5 similar crops, so they can be small. For example, the almonds-vs-grapes tree has 3–11 nodes.
- Compared with flat trees (Exp05), the hierarchy gives **40% fewer nodes, half the overfitting gap, higher AUC for every crop, and 1 point better on 2023**. The group step also gives a useful extra output on its own: the farming region, with 90% accuracy.

**What the course methods taught us.**
1. **Data cleaning** (confidence filter, texture fix, sentinel flags) and **feature selection** (BEST) made the models generalise better to a new year, even though cross-validation accuracy hardly changed.
2. **Clustering** produced groups that are statistically justified (silhouette) and agronomically meaningful (maps).
3. **Pruning** is essential for single trees. Post-pruning with MDL or pessimistic error clearly beats no pruning. Pre-pruning with a validation set beat both on this data.
4. **ROC/AUC** shows that the models rank crops well even when top-1 accuracy is limited by crops that genuinely overlap.

---

## 14. Limitations and future work

**Limitations**
- **Year-to-year drift.** Accuracy drops by 6–9 points on 2023. More years of data, or features describing the weather of that specific year, could help.
- **Overlapping crops.** Corn and soybeans are often grown on the same fields in alternate years, with almost identical climate and soil. Without satellite imagery from the growing season, some of this confusion cannot be removed.
- **Fixed groups.** Groups are fixed before training. Oats, which is spread over several regions, suffers from the hard group boundaries.
- **The cleaning filter removes uncertain fields.** Keeping confidence ≥ 90 removes 16% of the fields, so the results apply to fields with confident labels.

**Possible improvements (not tested)**
- a wider hyper-parameter grid for the group trees (3 of the 6 chose the edge of the grid: depth 16 or leaf size 10)
- a more compact encoding of previous crops: one categorical feature instead of 46 dummies
- cost-complexity pruning (`ccp_alpha`) chosen on a validation set
- confidence thresholds: show the top-2 list when the model is unsure

---

## 15. Repository layout and how to reproduce

```
.
├── README.md                          this report
├── requirements.txt
├── gee_crops_v2_2021_2023.csv         dataset (27,000 × 56)
├── analysis/
│   ├── clustering_plots.py            PCA, t-SNE, dendrogram, choosing k     (Figures 1-4, 7)
│   ├── map_plots.py                   latitude/longitude maps               (Figures 5-6)
│   └── *.png, choosing_k.csv
├── experiments/
│   ├── run_experiments.py             cleaning + Exp01-Exp06, ALL/BEST/TOP25, 5-fold CV + temporal
│   ├── results_summary.csv            mean ± std of every metric
│   ├── results_all_splits.csv         every fold and the temporal split
│   ├── classification_reports_BEST.txt
│   ├── confusion_matrices_BEST.png    (Figure 8)
│   ├── top25_features.json
│   ├── run_pruning_roc.py             FULL / PRE / PESS_0.5 / PESS_1 / MDL + ROC/AUC
│   └── pruning_roc/                   results + Figures 9-13, auc_per_crop.csv
└── tree_figures/
    ├── make_tree_figures.py           pre-pruned trees + forests
    ├── make_mdl_tree_figures.py       MDL post-pruned trees
    ├── Exp0X_trees.pdf, png/, rules/, model_sizes.csv
    └── mdl_pruned/                    Exp0X_mdl_trees.pdf, png/, rules/, mdl_tree_sizes.csv
```

**Environment:** Python 3.13, scikit-learn 1.9.1, pandas 2.2.3, numpy 2.2.6, matplotlib 3.10.5, scipy 1.16.1.

```bash
pip install -r requirements.txt
python analysis/clustering_plots.py              # ~3 min
python analysis/map_plots.py                     # <1 min
python experiments/run_experiments.py            # ~66 min (3 feature sets × 6 splits)
python experiments/run_pruning_roc.py            # ~34 min
python tree_figures/make_tree_figures.py         # ~25 min
python tree_figures/make_mdl_tree_figures.py     # ~20 min
```

All randomness uses seed 42. The run times are approximate and come from the original runs.
