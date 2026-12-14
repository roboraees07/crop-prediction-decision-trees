# Can a Small Decision Tree Choose the Right Crop?

**Hierarchical one-vs-rest decision trees vs. random forests for predicting the crop grown on US farm fields from climate, soil and crop-rotation data**

DS 581 Data Mining · Course project report · Özyeğin University
Methods follow Tan, Steinbach, Karpatne & Kumar, *Introduction to Data Mining* (2nd ed.), Chapters 2, 3, 5 and 7.

> **Everything in this report can be reproduced with one file: [`crop_prediction_complete.ipynb`](crop_prediction_complete.ipynb).** It runs the whole project, from loading the CSV to the final tables, and is saved with all its outputs. The separate Python scripts in `analysis/`, `experiments/` and `tree_figures/` are the original modular versions of the same code.

---

## Contents

- [Abstract](#abstract)
1. [Introduction](#1-introduction)
2. [The dataset](#2-the-dataset)
3. [Exploratory data analysis](#3-exploratory-data-analysis)
4. [Data cleaning and preprocessing](#4-data-cleaning-and-preprocessing)
5. [Feature selection](#5-feature-selection)
6. [Clustering and the crop-group hierarchy](#6-clustering-and-the-crop-group-hierarchy)
7. [Methodology: models and the mathematics behind them](#7-methodology-models-and-the-mathematics-behind-them)
8. [Evaluation method and metric formulas](#8-evaluation-method-and-metric-formulas)
9. [Results of the six experiments](#9-results-of-the-six-experiments)
10. [Pruning: pessimistic error, MDL and subtree replacement](#10-pruning-pessimistic-error-mdl-and-subtree-replacement)
11. [ROC curves and AUC](#11-roc-curves-and-auc)
12. [Tree figures](#12-tree-figures)
13. [Discussion](#13-discussion)
14. [Conclusion](#14-conclusion)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [Reproducibility and repository layout](#16-reproducibility-and-repository-layout)
- [References](#references)

---

## Abstract

We predict which of **18 crops** a US farm field grew in a given year from its climate, terrain, soil and crop rotation. The data are 27,000 field-years (2021–2023) extracted from the USDA Cropland Data Layer with Google Earth Engine. After a cleaning step based on Chapter 2, **22,597 fields** remain.

Clustering the crops' feature profiles gives a concept hierarchy of **6 crop groups** that match real US farming regions. We compare six classifiers:
- four **hierarchical** designs that predict the group first, then the crop inside it
- two **flat** designs that predict the crop directly

Each design is built either from **one binary decision tree per class** (one-vs-rest) or from **random forests**. We evaluate with stratified 5-fold cross-validation and a temporal test that trains on 2021–22 and tests on 2023. We then study pre-pruning, post-pruning by subtree replacement with the **pessimistic error estimate** and **Minimum Description Length**, and **ROC/AUC**.

**Main results:**
- The **hierarchical tree model (Exp01)** reaches **90.0% group accuracy**, **78.2% crop accuracy**, **89.2% top-2 accuracy** and **AUC 0.963**, with only **about 2,400 tree nodes**.
- The best random forest (Exp06) reaches 82.8% accuracy and AUC 0.987, but is about **440 times larger**.
- Compared with flat trees, the hierarchy **halves the overfitting gap** and **improves the AUC of every crop**.
- Pruning is essential. A fully grown tree reaches 100% training accuracy but only 71.5% test accuracy. MDL post-pruning removes 64% of its nodes and adds 6 points of accuracy. Pre-pruning with a validation set is best of all.

---

## 1. Introduction

### 1.1 Problem

Knowing which crop will be grown on a field helps with crop-area forecasts, water planning, insurance and supply chains, before satellite images of the season exist. The crop mostly depends on things that are known in advance:
- **climate:** temperature, growing degree days, rainfall, water deficit
- **terrain and soil:** elevation, slope, pH, texture, organic matter
- **rotation:** what the farmer grew in the previous years

The task is **multi-class classification**: given these attributes of a field, predict one of 18 crops.

### 1.2 Research questions

1. **RQ1:** Can a *small, readable* decision-tree model choose the right crop, and how far is it from a random forest?
2. **RQ2:** Does a **group → crop hierarchy**, discovered by clustering, help the trees?
3. **RQ3:** Which data-cleaning and feature-selection steps from Chapter 2 matter?
4. **RQ4:** How do the pruning methods from Chapter 3 (pre-pruning, pessimistic error, MDL, subtree replacement) change tree size, accuracy and overfitting?
5. **RQ5:** How well do the models *rank* the crops, measured by ROC and AUC?

### 1.3 Contributions

- A complete Chapter 2 cleaning pipeline: noise filter, inconsistency fix, sentinel flags, skew transformation and redundancy removal.
- A **data-driven concept hierarchy** of 6 crop groups. We justify it with the silhouette score, group accuracy and maps.
- A **one-vs-rest tree architecture combined with soft hierarchical probabilities**, compared with random forests in a 2 × 2 + 2 design.
- An implementation of **post-pruning by subtree replacement** with the **pessimistic error** and **MDL** criteria, exactly as in the course slides, plus ROC/AUC analysis.
- Hand calculations of every formula on the real data (Sections 7, 8, 10 and 11).

---

## 2. The dataset

**File:** [`gee_crops_v2_2021_2023.csv`](gee_crops_v2_2021_2023.csv) (27,000 rows × 56 columns, 10 MB). Each row is one farm field in one year. The crop label comes from the USDA Cropland Data Layer (CDL). Climate, terrain and soil values were extracted with Google Earth Engine.

| Property | Value |
|---|---|
| Rows | 27,000 (9,000 per year for 2021, 2022 and 2023) |
| Classes | 18 crops, **1,500 fields each** (500 per year). The raw data is perfectly balanced. |
| Geography | 45 US states, latitude 27.9° to 49.0°, longitude −123.5° to −67.8° |
| Missing values / duplicate rows | none / none |

**The 18 crops:** alfalfa, almonds, barley, canola, corn, cotton, dry_beans, grapes, oats, peanuts, potatoes, rice, sorghum, soybeans, spring_wheat, sugarbeets, sunflower, winter_wheat.

### 2.1 All 56 columns

| # | Column(s) | Content | Range / values | Used? |
|---|---|---|---|---|
| 1 | `label` | crop name (**target**) | 18 classes | target |
| 2 | `crop_code` | CDL code of the crop | 18 codes | **dropped**: it is the label written as a number (target leakage) |
| 3 | `year` | 2021, 2022, 2023 | 3 values | not a feature; used for the temporal test |
| 4 | `state` | US state | 45 values | **dropped**: an identifier; climate and soil already describe the location |
| 5–6 | `lat`, `lon` | field coordinates | see above | **dropped** as model inputs (a tree would memorise locations); used for the maps |
| 7 | `cdl_confidence` | CDL classification confidence | 80–100 | **used for cleaning only** (keep ≥ 90) |
| 8 | `irrigated` | 1 = irrigated, 0 = not, −1 = unknown | 65% unknown | **dropped**: too much missing data |
| 9–20 | `annual_rainfall_mm`, `gs_rainfall_mm`, `gs_temperature_c`, `gs_humidity_pct`, `warmest_month_temperature_c`, `coldest_month_temperature_c`, `gdd10_apr_oct`, `frost_days`, `frost_free_days`, `first_autumn_frost_doy`, `last_spring_frost_doy`, `hot_days_over35` | climate of the year (gs = growing season) | e.g. rainfall 36–2,058 mm | used (BEST drops the redundant ones) |
| 21–32 | `tc_annual_aet_mm`, `tc_annual_pet_mm`, `tc_annual_precip_mm`, `tc_annual_water_deficit_mm`, `tc_gs_precip_mm`, `tc_gs_soil_moisture_mm`, `tc_gs_tmax_c`, `tc_gs_tmin_c`, `tc_gs_vpd_kpa`, `tc_gdd10_normal`, `tc_coldest_month_tmin_c`, `tc_warmest_month_tmax_c` | TerraClimate long-term normals (water balance, temperature) | e.g. GDD 508–5,110 | used (BEST drops the redundant ones) |
| 33–34 | `elevation_m`, `slope_deg` | terrain | −66 to 2,408 m; 0–33.7° | used |
| 35–40 | `soil_ph`, `soil_clay_pct`, `soil_sand_pct`, `soil_bulk_density_kgm3`, `soil_field_capacity_pct`, `soil_organic_carbon_gkg` | soil (OpenLandMap, coarse classes) | e.g. pH 4.3–8.4 | used |
| 41–49 | `pol_ph`, `pol_clay_pct`, `pol_sand_pct`, `pol_silt_pct`, `pol_organic_matter_pct`, `pol_bulk_density_gcm3`, `pol_available_water_m3m3`, `pol_saturated_water_m3m3`, `pol_log10_ksat_cmhr` | soil (POLARIS, fine resolution) | e.g. pH 2.9–10.1 | used after the corrections in Section 4 |
| 50 | `soil_texture` | texture class name | 10 classes | **dropped**: derived from clay, sand and silt |
| 51–52 | `prev1_crop_code`, `prev1_crop_name` | crop one year before | 81 crops | **dropped**: replaced by the grouped version |
| 53–54 | `prev2_crop_code`, `prev2_crop_name` | crop two years before | 79 crops | **dropped**: replaced by the grouped version |
| 55–56 | `prev1_crop_group`, `prev2_crop_group` | previous crops grouped into 23 categories | 23 values | **used**, one-hot encoded (2 × 23 = 46 binary features) |

> The previous-crop columns describe the rotation: what was grown on the field in the two previous years. They come from earlier CDL years, so they are known **before** the season. That makes them legitimate inputs for forecasting, not target leakage.

---

## 3. Exploratory data analysis

The EDA (notebook Part 3) looks for two things:
- the **data-quality problems** listed in Chapter 2: noise, inconsistent values, hidden missing values, skew, outliers and redundancy
- the **signal** that will make classification possible: how the crops differ

### 3.1 Class balance and geography

![EDA 1](analysis/eda/eda_01_class_balance_states.png)

**Figure E1.**
- **Left:** fields per crop after cleaning, coloured by crop group. The dashed line marks the raw count of 1,500 per crop.
  - The raw data is perfectly balanced.
  - After the confidence filter (Section 4), the classes range from 922 (oats) to 1,414 (corn). This mild imbalance is handled with balanced class weights (Section 7.2).
- **Right:** the 20 states with the most fields.
  - The top five are California (3,730), North Dakota (3,149), Idaho (2,912), Kansas (2,190) and Minnesota (2,126).
  - The data covers all main US farming regions, but unevenly.

### 3.2 Label noise

![EDA 2](analysis/eda/eda_02_label_confidence.png)

**Figure E2.**
- **Left:** distribution of `cdl_confidence`, the CDL classifier's own confidence in the label. Grey bars (< 90%) are removed: **4,403 fields (16.3%)**.
- **Right:** the share removed per crop. The crops that are hard to tell apart from space lose the most fields:

| Crop | Removed |
|---|---|
| oats | 38.5% |
| dry beans | 26.5% |
| barley | 24.7% |
| sorghum | 23.6% |
| alfalfa | 22.5% |

  Crops with distinctive signatures lose only 5.7–9.1%: corn, rice, soybeans, sugarbeets and almonds. The noisiest labels belong to the crops that will later be hardest to classify, oats above all.

### 3.3 Inconsistent values, sentinel codes and missing data

![EDA 3](analysis/eda/eda_03_quality_problems.png)

**Figure E3.**
- **Left (inconsistent values):** the POLARIS clay + sand + silt percentages should add up to 100%. They range from 47% to 130%, and 14% of fields are off by more than 5 points. **Fix:** rescale to 100.
- **Middle (sentinel codes):** some numeric columns use special values that mean "no frost", not real days:
  - `first_autumn_frost_doy = 366`: 3,833 fields
  - `last_spring_frost_doy = 0`: 1,068 fields
  - `frost_free_days = 366`: 842 fields

  A tree would treat 366 as "a very late frost date". **Fix:** binary flags.
- **Right (missing data):** `irrigated` is unknown (−1) for 17,592 fields (65%), irrigated for 6,817 (25%) and not irrigated for 2,591 (10%). The known values come from only 11 western states. **Fix:** drop the column.

### 3.4 Skewness and outliers

Skewness: $g_1 = \dfrac{\frac1n\sum_i (x_i-\bar x)^3}{\left(\frac1n\sum_i (x_i-\bar x)^2\right)^{3/2}}$. When $|g_1| > 2$, the distribution has a long tail.

![EDA 4](analysis/eda/eda_04_skewness.png)

**Figure E4: Skewness of all 41 numeric features.** Most features are roughly symmetric. The two soil-carbon features stand out:
- `pol_organic_matter_pct`: skew 18, maximum 83% (peat soils)
- `soil_organic_carbon_gkg`: skew 4.4

![EDA 5](analysis/eda/eda_05_skew_fix.png)

**Figure E5: The fix**, $x' = \ln\big(1 + \min(x, q_{0.99})\big)$.
- Clipping at the 99th percentile removes the extreme values. For organic matter, 83.13% is clipped to 5.34%.
- The log transform then compresses the long tail.
- **Left:** before. **Right:** after. The distributions become close to symmetric.

### 3.5 How the groups and crops differ

![EDA 6](analysis/eda/eda_06_features_by_group.png)

**Figure E6: Box plots of nine key features by crop group.** The box shows the middle 50%, the line the median, and the whiskers 1.5 × IQR.
- The groups separate clearly on **temperature** (growing-season minimum temperature, frost days, growing degree days), **water** (precipitation, water deficit, humidity) and **elevation**:
  - Northern Plains is the coldest group, with the most frost days.
  - California perennials has the largest water deficit and the lowest humidity.
  - The Southern cotton belt is the warmest and wettest.
  - Irrigated Northwest is the highest and driest of the northern groups.
- **Soil pH and sand** separate the groups less. This is why climate features dominate the tree splits.

![EDA 7](analysis/eda/eda_07_crop_profiles.png)

**Figure E7: Crop profiles.** For each crop, the median of 18 features, standardised across the 18 crops: $z = (\text{median}_{crop} - \overline{\text{median}})/s_{\text{median}}$. Blue means low and orange means high.
- **Crops inside a group have similar rows.** This is why they are hard to separate.
- **Almonds and grapes:** many hot days (z = 3.1 and 1.8), low humidity (−2.1 and −1.4), high vapour-pressure deficit and a high water deficit.
- **Peanuts:** acidic (pH z = −2.6), sandy (+2.7) soils with low water-holding capacity (−3.0), and high rainfall (+2.3).
- **Rice:** warm nights, high rainfall (+2.0), low elevation and the lowest slope.
- **Northern Plains crops:** cold (growing-season minimum temperature z ≈ −1) with organic-rich soils. Sugarbeets have z = 2.0 for organic matter and canola 1.7.
- **Barley and potatoes:** the highest elevation (z = 2.1).

### 3.6 Redundant attributes

Pearson correlation: $r_{xy} = \dfrac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\,\sqrt{\sum_i (y_i-\bar y)^2}}$.

![EDA 8](analysis/eda/eda_08_correlation.png)

**Figure E8: Correlation matrix of the 41 numeric features**, ordered by hierarchical clustering so that correlated features sit together. Orange labels are the 7 columns we remove.
- There are **29 pairs with |r| > 0.9**.
- The extreme case is `pol_bulk_density_gcm3` and `pol_saturated_water_m3m3`, with **r = −0.9996**. The two columns are the same information.
- The large dark blocks along the diagonal are groups of temperature, water-balance and soil-texture variables that measure almost the same thing. Keeping all of them would make random-forest importance less reliable and would not help a tree (Section 5).

### 3.7 Crop rotation

![EDA 9](analysis/eda/eda_09_rotation_heatmap.png)

**Figure E9: Which crop group was grown on the field the year before** (rows sum to 100%). Rotation patterns are strong and specific:
- **Perennials follow themselves:** grapes 100%, almonds 99%, alfalfa 91%.
- **Corn and soybeans alternate:** 65% of corn follows soybeans, and 74% of soybeans follow corn.
- **Northern Plains rotation:** canola follows spring wheat 63% of the time; sunflower follows corn 44% and spring wheat 31%.
- **Sorghum** follows winter wheat 61% of the time, and **winter wheat** follows fallow 41% of the time.
- **Cotton** follows cotton (67%), and **peanuts** follow cotton (58%).

![EDA 10](analysis/eda/eda_10_same_crop_previous_year.png)

**Figure E10: Share of fields where last year's crop was the same crop.** It is close to 100% for the perennials, high for cotton and barley, and low for crops grown in rotation, such as soybeans after corn.

**EDA conclusion:** climate and terrain separate the **regions** (groups), and rotation separates many **crops inside** a region. The two kinds of information complement each other. This motivates both the hierarchy and the use of previous-crop features.

---

## 4. Data cleaning and preprocessing

All steps are in `clean()` (notebook Part 4; `experiments/run_experiments.py`).

| Problem (Ch. 2 concept) | Evidence (Section 3) | Fix | Formula |
|---|---|---|---|
| **Noisy labels** | 16.3% of labels below 90% confidence | keep `cdl_confidence ≥ 90` | 27,000 → **22,597** rows |
| **Inconsistent values** | texture sums 47–130% | rescale | $x'_j = 100 \cdot \dfrac{x_j}{x_{clay}+x_{sand}+x_{silt}}$ |
| **Outliers and skew** | skew 18 and 4.4 | clip, then log | $x' = \ln\big(1+\min(x, q_{0.99})\big)$ |
| **Outliers** | extreme slopes | clip | $x' = \min(x, q_{0.995})$ |
| **Hidden missing values** (sentinels) | 366 / 0 codes | binarisation | $\text{flag} = \mathbb{1}[x = \text{sentinel}]$ |
| **Missing data** | `irrigated` 65% unknown | drop column | – |
| **Redundant attributes** | 29 pairs with \|r\| > 0.9 | drop 7 columns | BEST set (Section 5) |
| **Nominal attribute** | previous-crop group | one-hot encoding | 23 categories → 23 binary columns, × 2 |

**Worked example: texture rescaling (first field of the file).**
- Clay 48.76 + sand 9.30 + silt 41.35 = 99.41.
- Rescaled: clay = 100 · 48.76 / 99.41 = **49.05**, sand = **9.36**, silt = **41.60**. They now sum to 100.

**Worked example: log transform.**
- The largest organic-matter value is 83.13%. The 99th percentile is $q_{0.99} = 5.34$.
- So $x' = \ln(1 + \min(83.13, 5.34)) = \ln(6.34) = $ **1.847**.

**No scaling for the trees.** Decision trees split on thresholds $x \le \tau$, and a monotone rescaling of $x$ only moves $\tau$. Standardisation $z = (x-\mu)/\sigma$ is used only for clustering (Section 6). Example: the first field's elevation is 66 m, so $z = (66 - 545.1)/498.8 = -0.960$.

**Result of cleaning:**

| Year | Fields |
|---|---|
| 2021 | 7,671 |
| 2022 | 7,551 |
| 2023 | 7,375 |
| **Total** | **22,597** |

Fields per crop range from 922 (oats) to 1,414 (corn).

---

## 5. Feature selection

| Set | How it is built | Numeric | Previous-crop dummies | Total features |
|---|---|---|---|---|
| **ALL** | every valid input | 44 | 46 | 90 |
| **BEST** | ALL minus 7 redundant columns (\|r\| ≥ 0.95 with a kept column): `coldest_month_temperature_c`, `gdd10_apr_oct`, `first_autumn_frost_doy`, `last_spring_frost_doy`, `tc_annual_precip_mm`, `tc_warmest_month_tmax_c`, `pol_saturated_water_m3m3` | 37 (34 + 3 frost flags) | 46 | **83** |
| **TOP25** | the 25 features with the highest random-forest importance, chosen **on each training split only** (no leakage) | – | – | 25 |

Random-forest importance is the **mean decrease in impurity**. For each feature, the Gini decreases at every node that splits on it are summed, weighted by $N_t/N$, and averaged over the trees (Section 7.1).

**What kind of information matters** (preliminary random-forest tests, 18 crops):

| Inputs | Accuracy |
|---|---|
| 14 basic climate and soil features | 64.9% |
| all climate, soil and terrain features | 67.1% |
| previous crops only | 65.6% |
| **climate, soil and terrain + previous crops** | **80.8%** |
| + `irrigated` | 80.9% |

The environment alone and the rotation alone each reach about 65–67%. **Together they reach about 81%**, which confirms the conclusion of the EDA.

---

## 6. Clustering and the crop-group hierarchy

We build a **concept hierarchy** (Chapter 7) by clustering the 18 crops (Chapter 5).

**Input:** the 34 numeric features, standardised ($z = (x-\mu)/\sigma$), plus the 46 previous-crop indicators, for all 27,000 fields. The **profile of a crop** is the mean vector of its fields.

### 6.1 PCA

Principal component analysis finds orthogonal directions of maximum variance. These are the eigenvectors of the covariance matrix $\Sigma = \frac1n Z^\top Z$. Component $j$ explains $\lambda_j / \sum_k \lambda_k$ of the variance.

![PCA](analysis/clusters_pca.png)

**Figure 1: PCA of all 27,000 fields.**
- PC1 explains 33.4% of the variance and PC2 23.0%, together **56%**.
- **Most groups occupy their own region.** Northern Plains is on the left, Irrigated Northwest lower left, Corn Belt & Delta upper middle, Southern Plains grains in the centre, the Southern cotton belt upper right and California perennials lower right.
- **Crops inside a group overlap.** The corn and soybean medians almost coincide.
- **Oats sits between groups.** That is why oats will be the hardest crop.

### 6.2 t-SNE

![t-SNE](analysis/clusters_tsne.png)

**Figure 2: t-SNE map** of 7,200 fields (400 per crop). t-SNE keeps neighbouring points together, but the distances between islands are not to scale.
- The groups form clearer islands than in PCA. California perennials and the Southern cotton belt are almost completely separate.
- Northern Plains and Irrigated Northwest touch each other.

### 6.3 Hierarchical clustering (Ward)

Ward's method merges the two clusters $A, B$ that cause the smallest increase in within-cluster variance:

$$\Delta(A,B) = \frac{|A|\,|B|}{|A|+|B|}\,\lVert \bar x_A - \bar x_B \rVert^2 .$$

![Dendrogram](analysis/crop_dendrogram.png)

**Figure 3: Ward dendrogram of the 18 crop profiles.** Cutting it at the dashed line gives the 6 groups (coloured branches).
- Almonds and grapes join first, then sorghum and winter wheat, then corn and soybeans.
- The top split separates the southern and Californian crops from the rest.

![Two dendrograms](analysis/crop_dendrograms.png)

**Figure 4: Crops clustered two ways.**
- **Left:** by feature profile (as in Figure 3).
- **Right:** by how often a cross-validated random forest *confuses* them. The distance is $d_{ij} = 1 - \frac{S_{ij}}{\max S}$, where $S_{ij} = \frac12(C_{ij}+C_{ji})$ is the symmetric, row-normalised confusion.
- Five pairs appear in both trees: almonds–grapes, cotton–peanuts, barley–potatoes, sorghum–winter wheat and corn–soybeans. Corn and soybeans are the most confused pair of all (distance close to 0).
- The trees differ in two places. Among the Northern Plains crops the model mostly confuses canola with spring wheat and dry beans with sugarbeets. Rice and alfalfa are rarely confused with anything, so they join the confusion tree only near the top.
- **Crops that look alike in the data are mostly the same crops the model confuses**, which is a good reason to group them.

### 6.4 How many groups? (choosing k)

**Silhouette** of object $i$: $s(i) = \dfrac{b(i)-a(i)}{\max\{a(i),\,b(i)\}}$, where
- $a(i)$ = the mean distance to the other members of its own cluster
- $b(i)$ = the mean distance to the nearest other cluster

$s \in [-1, 1]$, and higher means better separated. **Group accuracy** = how often a 5-fold cross-validated random forest predicts the correct group, by summing its crop probabilities within each group.

![Choosing k](analysis/choosing_k.png)

**Figure 5: Silhouette (left) and group accuracy (right) for 2 to 10 groups.**

| k | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.405 | 0.273 | 0.342 | 0.332 | **0.349** | 0.330 | 0.360 | 0.309 | 0.284 |
| Group accuracy (%) | 99.1 | 95.3 | 95.2 | 93.5 | **91.2** | 90.1 | 89.7 | 88.3 | 87.7 |

We choose **k = 6** for three reasons:
1. It is a local maximum of the silhouette score.
2. Group accuracy stays above 90%.
3. Every group is an agronomically meaningful region (Figure 6).

k = 2 has the highest silhouette, but it only separates "south and California" from "the rest", which does not help.

| Group | Crops | Fields (cleaned) |
|---|---|---|
| Northern Plains | canola, dry_beans, spring_wheat, sugarbeets, sunflower | 6,193 |
| Irrigated Northwest | alfalfa, barley, potatoes | 3,609 |
| Corn Belt & Delta | corn, soybeans, rice | 4,217 |
| Southern Plains grains | oats, sorghum, winter_wheat | 3,357 |
| California perennials | almonds, grapes | 2,664 |
| Southern cotton belt | cotton, peanuts | 2,557 |

### 6.5 Maps

![Groups map](analysis/map_groups.png)

**Figure 6: All 27,000 fields at their latitude and longitude, coloured by group.** The data-driven groups match real agricultural regions:
- **Northern Plains:** ND, MN and the Red River Valley.
- **Irrigated Northwest:** ID, WA, OR and MT.
- **Corn Belt & Delta:** IA, IL, IN, OH, plus the Mississippi Delta for rice.
- **Southern Plains grains:** KS, OK and TX.
- **California perennials:** the Central Valley.
- **Southern cotton belt:** GA, AL, the Carolinas and west Texas.

![Crops map](analysis/map_crops.png)

**Figure 7: One map per crop**, with that crop's fields coloured over all fields in grey, and its top 3 states.
- **Concentrated crops:**
  - almonds and grapes: 100% California
  - canola: 86% North Dakota
  - sorghum: 85% Kansas
  - potatoes: 71% Idaho
  - rice: 69% Arkansas
  - peanuts: 60% Georgia
- **Spread-out crops:** alfalfa (top state only 15%), corn, soybeans, oats and winter wheat.
- Concentrated crops are easy to predict. Oats is spread across several groups' regions.

---

## 7. Methodology: models and the mathematics behind them

### 7.1 Decision-tree induction (Hunt's algorithm with the Gini index)

A tree is grown top-down. At every node, it chooses the attribute test $x_j \le \tau$ that most reduces the **impurity** of the node.

**Impurity measures** for node $t$ with class proportions $p(c\mid t)$:

$$\text{Gini}(t) = 1 - \sum_{c} p(c\mid t)^2, \qquad \text{Entropy}(t) = -\sum_{c} p(c\mid t)\,\log_2 p(c\mid t).$$

**Gain of a split** of parent $P$ into children $v$, with $N_v$ records each:

$$\Delta = I(P) - \sum_{v} \frac{N_v}{N}\, I(v), \qquad \text{GainRatio} = \frac{\Delta_{\text{info}}}{\text{SplitInfo}}, \quad \text{SplitInfo} = -\sum_v \frac{N_v}{N}\log_2\frac{N_v}{N}.$$

All our trees use **Gini**, which is the scikit-learn default. Entropy and gain ratio are computed below only for comparison.

#### Worked example: the root split of the rice tree

This is the tree "rice vs. other" inside the *Corn Belt & Delta* group, on all cleaned fields of the group: $N = 4{,}217$, of which 1,409 are rice and 2,808 are other.

**Step 1: balanced class weights** (Section 7.2):
- $w_{\text{rice}} = \frac{4217}{2 \cdot 1409} = 1.4965$
- $w_{\text{other}} = \frac{4217}{2 \cdot 2808} = 0.7509$

Each class then weighs $N/2 = 2108.5$, so the root has $p = (0.5, 0.5)$.

**Step 2: the best split** found by the tree is **`elevation_m ≤ 93.5`**:
- left (low land): 211 other + 1,405 rice
- right: 2,597 other + 4 rice

**Step 3: impurity and gain.** Weighted counts are what the model uses. Raw counts are shown for comparison.

| Quantity | Weighted counts | Raw counts |
|---|---|---|
| p(rice): parent / left / right | 0.500 / 0.930 / 0.003 | 0.334 / 0.869 / 0.002 |
| **Gini** parent | $1 - (0.5^2+0.5^2) = 0.500$ | 0.445 |
| Gini left / right | 0.130 / 0.006 | 0.227 / 0.003 |
| **Gini gain** | **0.427** | 0.356 |
| Entropy parent | 1.000 | 0.919 |
| Entropy left / right | 0.366 / 0.030 | 0.559 / 0.017 |
| **Information gain** | **0.790** | 0.695 |
| Split info | 0.996 | 0.960 |
| **Gain ratio** | **0.793** | 0.723 |

Gini left $= 1 - (0.930^2 + 0.070^2) = 0.130$. The weighted Gini of the children is $\frac{N_L}{N}0.130 + \frac{N_R}{N}0.006$, so the gain is $0.500 - 0.073 = 0.427$.

**One test on elevation removes 85% of the impurity.** Rice is grown on the flat, low land of the Mississippi Delta and the Sacramento Valley.

### 7.2 Class weights

`class_weight="balanced"` gives every record of class $c$ the weight $w_c = \dfrac{N}{K\,N_c}$, where $K$ is the number of classes ($K = 2$ in a one-vs-rest tree). All counts in the impurity, the leaf probabilities and the pruning errors are then weighted counts. Without this, a tree for "rice vs. the other 17 crops" would see only about 6% positives and would hardly ever predict rice.

### 7.3 Pre-pruning with a validation set: the Brier score

Each tree's `max_depth` ∈ {8, 12, 16} and `min_samples_leaf` ∈ {10, 30, 60} are chosen by **3-fold cross-validation inside the training data** (slides 17–18 and 24). The score is the **Brier score**:

$$BS = \frac1N\sum_{i=1}^{N}(p_i - y_i)^2, \qquad p_i = \hat P(y_i = 1 \mid x_i),\ y_i \in\{0,1\}.$$

It is the mean squared error of the predicted probability, so lower is better. We use it because our trees' probabilities are multiplied and compared across classes, so they must be **well calibrated**, not just right on one side of 0.5. In a direct test, Brier tuning gave 78.8% accuracy, ROC-AUC tuning 77.6% and log-loss tuning 77.7%. The Brier score is not in the Chapter 3 slides. It is our addition.

**Worked example: the grid for the rice tree** (mean Brier of 3 folds):

| max_depth | min_samples_leaf | Brier | std |
|---|---|---|---|
| **12** | **10** | **0.0313** | 0.0078 |
| 16 | 10 | 0.0315 | 0.0075 |
| 8 | 10 | 0.0324 | 0.0086 |
| 12 | 30 | 0.0326 | 0.0047 |
| 16 | 30 | 0.0326 | 0.0047 |
| 8 | 30 | 0.0327 | 0.0047 |
| 8, 12, 16 | 60 | 0.0347 | 0.0074 |

The chosen tree (depth 12, leaf size 10) has 81 nodes. Its predictions for the first three rice fields and the first three other fields in the data are:

| Field | $y$ | $p$ | $(p-y)^2$ |
|---|---|---|---|
| rice 1 | 1 | 1.000 | 0.0000 |
| rice 2 | 1 | 0.941 | 0.0035 |
| rice 3 | 1 | 1.000 | 0.0000 |
| other 1 | 0 | 0.000 | 0.0000 |
| other 2 | 0 | 0.000 | 0.0000 |
| other 3 | 0 | 0.363 | 0.1316 |

A confident, correct prediction costs almost nothing. The uncertain prediction for "other 3" costs 0.1316, so it alone outweighs the other five fields combined. Averaged over all training fields, the chosen tree has a Brier score of 0.0155. This is lower than its cross-validated 0.0313 because the tree has already seen these fields.

### 7.4 One tree per class (one-vs-rest) and score normalisation

For $K$ classes we train $K$ binary trees. Tree $c$ outputs $s_c(x) = \hat P(c \mid x)$, the class-$c$ share in the leaf that $x$ reaches. The scores do not sum to 1, so we normalise them:

$$\hat P(c \mid x) = \frac{s_c(x)}{\sum_{c'} s_{c'}(x)}, \qquad \hat y = \arg\max_c \hat P(c\mid x).$$

### 7.5 The soft hierarchy

$$P(\text{crop } c \mid x) = \hat P\big(g(c) \mid x\big) \times \hat P\big(c \mid g(c), x\big).$$

Here $g(c)$ is the group of crop $c$. The second factor comes from trees (or a forest) trained only on the fields of that group. Because the probabilities are multiplied rather than routed, an uncertain group decision is not final: a crop in the second-best group can still win. In early tests, *hard* routing (pick a group, then a crop inside it) was less accurate.

#### Worked example: one test field through Exp01

Exp01 was trained on fold 1 (18,077 fields; fold-1 accuracy 78.50%). We follow one soybean field from the test fold.

**Group step.** The six group trees give raw scores that sum to 1.6751. Normalised:

| Group | Raw score $s_g$ | $\hat P(g)$ |
|---|---|---|
| Corn Belt & Delta | 0.9775 | **0.5835** |
| Southern Plains grains | 0.5018 | 0.2996 |
| Irrigated Northwest | 0.1916 | 0.1144 |
| Northern Plains | 0.0042 | 0.0025 |
| California perennials, Southern cotton belt | 0.0000 | 0.0000 |

For example, $0.9775 / 1.6751 = 0.5835$.

**Crop step and combination** (top 6 crops):

| Crop | Group | Raw tree score $s_c$ | $\hat P(c\mid g)$ | $\hat P(g)$ | $P(c) = \hat P(g)\,\hat P(c\mid g)$ |
|---|---|---|---|---|---|
| **soybeans** | Corn Belt & Delta | 0.7590 | 0.5692 | 0.5835 | **0.3322** |
| corn | Corn Belt & Delta | 0.5743 | 0.4308 | 0.5835 | 0.2514 |
| oats | Southern Plains grains | 1.0000 | 0.6011 | 0.2996 | 0.1801 |
| winter_wheat | Southern Plains grains | 0.6637 | 0.3989 | 0.2996 | 0.1195 |
| alfalfa | Irrigated Northwest | 0.4684 | 0.7109 | 0.1144 | 0.0813 |
| barley | Irrigated Northwest | 0.1905 | 0.2891 | 0.1144 | 0.0331 |

For example, $\hat P(\text{soybeans}\mid g) = 0.7590/(0.7590+0.5743+s_{\text{rice}}) = 0.5692$, and $P = 0.5835 \times 0.5692 = 0.3322$.

**Prediction: soybeans** (correct). The top-2 list is soybeans and corn. On its own, the oats tree was the *most* confident (raw score 1.0). The hierarchy correctly down-weights it, because the field is unlikely to be in the Southern Plains.

### 7.6 Random forest

A random forest averages $B = 200$ trees: $\hat P(c\mid x) = \frac1B \sum_b \hat P_b(c\mid x)$. Each tree is:
- trained on a **bootstrap sample**: $N$ records drawn with replacement. A record is included with probability $1-(1-\frac1N)^N \to 1 - e^{-1} = 0.632$.
- grown fully (no pruning), trying only $\lfloor\sqrt{m}\rfloor = \lfloor\sqrt{83}\rfloor = 9$ random features at each split

Averaging many decorrelated, low-bias trees reduces **variance**.

### 7.7 The six experiments

| Exp | Group step | Crop step | Models |
|---|---|---|---|
| **Exp01** | 6 binary trees | 18 binary trees, each trained inside its group | 24 trees |
| **Exp02** | 6 binary trees | 6 random forests (one per group) | 6 trees + 6 forests |
| **Exp03** | 1 random forest (6 groups) | 18 binary trees inside the groups | 1 forest + 18 trees |
| **Exp04** | 1 random forest (6 groups) | 6 random forests (one per group) | 7 forests |
| **Exp05** | – (flat) | 18 binary trees, one per crop vs. the other 17 | 18 trees |
| **Exp06** | – (flat) | 1 random forest (18 crops) | 1 forest |

For flat models, $P(g\mid x) = \sum_{c \in g} P(c\mid x)$.

---

## 8. Evaluation method and metric formulas

| Concept | How we used it |
|---|---|
| **Cross-validation** (slides 27–29) | **Stratified 5-fold**, seed 42. Each fold trains on about 18,078 fields and tests on about 4,519. We report the mean ± std of the 5 folds. |
| **Temporal test** | Train on 2021–2022 (15,222 fields) and test on 2023 (7,375 fields): a year the model has never seen. |
| **Validation set** (slides 17–18) | Hyper-parameters are tuned with 3-fold cross-validation **inside** each training fold. |
| **Overfitting** (slides 17–19) | gap = training accuracy − test accuracy |
| **Occam's razor** (slide 19) | model size = total number of tree nodes |

### 8.1 Metric formulas

From the confusion matrix $C$, where $C_{ij}$ is the number of true class $i$ records predicted as $j$:

$$\text{Accuracy} = \frac{\sum_i C_{ii}}{N}, \quad \text{Precision}_c = \frac{TP_c}{TP_c+FP_c}, \quad \text{Recall}_c = \frac{TP_c}{TP_c+FN_c}, \quad F1_c = \frac{2\,P_c R_c}{P_c+R_c}$$

$$\text{macro-}F1 = \frac1K\sum_c F1_c, \qquad \text{top-2 acc.} = \frac1N\sum_i \mathbb 1\big[y_i \in \text{the 2 most probable classes of } x_i\big]$$

$$\text{CV mean } \bar a = \frac15\sum_{f=1}^5 a_f, \qquad s = \sqrt{\frac{1}{4}\sum_{f=1}^5 (a_f-\bar a)^2}.$$

### 8.2 Worked example: fold 1 of Exp01

| Crop | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| canola | 206 | 63 | 53 | 0.766 | 0.795 | 0.780 |
| dry_beans | 153 | 79 | 67 | 0.659 | 0.695 | 0.677 |
| spring_wheat | 137 | 61 | 104 | 0.692 | 0.568 | 0.624 |
| sugarbeets | 202 | 82 | 76 | 0.711 | 0.727 | 0.719 |
| sunflower | 182 | 57 | 58 | 0.762 | 0.758 | 0.760 |
| alfalfa | 207 | 21 | 26 | 0.908 | 0.888 | 0.898 |
| barley | 152 | 88 | 74 | 0.633 | 0.673 | 0.652 |
| potatoes | 203 | 92 | 61 | 0.688 | 0.769 | 0.726 |
| corn | 195 | 83 | 88 | 0.701 | 0.689 | 0.695 |
| soybeans | 200 | 67 | 78 | 0.749 | 0.719 | 0.734 |
| rice | 269 | 18 | 12 | 0.937 | 0.957 | 0.947 |
| **oats** | **92** | **33** | **93** | **0.736** | **0.497** | **0.594** |
| sorghum | 203 | 40 | 27 | 0.835 | 0.883 | 0.858 |
| winter_wheat | 165 | 66 | 93 | 0.714 | 0.640 | 0.675 |
| almonds | 271 | 8 | 2 | 0.971 | 0.993 | 0.982 |
| grapes | 260 | 2 | 0 | 0.992 | 1.000 | 0.996 |
| cotton | 200 | 71 | 40 | 0.738 | 0.833 | 0.783 |
| peanuts | 251 | 41 | 20 | 0.860 | 0.926 | 0.892 |

- **Oats:**
  - Precision = 92 / (92 + 33) = **0.736**
  - Recall = 92 / (92 + 93) = **0.497**
  - F1 = 2 · 0.736 · 0.497 / (0.736 + 0.497) = **0.594**

  When the model says "oats" it is usually right, but it finds only half of the oat fields.
- **Accuracy** = trace(C) / N = 3,548 / 4,520 = **0.7850**.
- **Macro-F1** = mean of the 18 F1 values = **0.7774**.
- **Top-2 accuracy** = **0.8905**.

**Cross-validation mean and std (Exp01, BEST).** Fold accuracies: 0.78496, 0.78142, 0.78115, 0.78358 and 0.77938.
- $\bar a = 3.91049 / 5 = $ **0.7821**
- $s = \sqrt{1.914\times10^{-5}/4} = $ **0.0022**
- Training accuracy averages 0.8264, so the **overfitting gap** = 0.8264 − 0.7821 = **0.044**.

---

## 9. Results of the six experiments

Full outputs:
- [`results_summary.csv`](experiments/results_summary.csv)
- [`results_all_splits.csv`](experiments/results_all_splits.csv)
- [`classification_reports_BEST.txt`](experiments/classification_reports_BEST.txt)

### 9.1 BEST features (main result)

| Exp | Group acc. | Crop acc. (± std) | Top-2 | Macro-F1 | Train acc. | Overfit gap | Nodes | **2023:** group | **2023:** crop | **2023:** top-2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Exp01 | 90.0% | 78.2% ± 0.2 | 89.2% | 0.776 | 82.6% | **4.4%** | **2,421** | 87.7% | 70.6% | 85.9% |
| Exp02 | 90.0% | 80.9% ± 0.4 | 91.5% | 0.803 | 93.8% | 12.9% | 711,900 | 87.7% | 73.7% | 87.3% |
| Exp03 | 92.1% | 80.3% ± 0.3 | 91.3% | 0.799 | 89.7% | 9.4% | 569,804 | 90.1% | 75.7% | 88.4% |
| Exp04 | 92.1% | 82.7% ± 0.2 | 93.3% | 0.823 | 100% | 17.3% | 1,279,283 | 90.1% | 76.6% | 90.5% |
| Exp05 | 89.5% | 79.0% ± 0.6 | 88.8% | 0.785 | 87.5% | 8.5% | 3,991 | 83.6% | 69.7% | 79.8% |
| Exp06 | **92.2%** | **82.8% ± 0.5** | **93.3%** | **0.824** | 100% | 17.2% | 1,062,885 | **90.2%** | **77.2%** | **91.1%** |

![Accuracy comparison](experiments/accuracy_comparison.png)

**Figure 8: Group accuracy, crop accuracy (5-fold cross-validation, error bars = std) and 2023 crop accuracy.** Blue = models made only of trees; orange = models that contain random forests.

- **The forests win on accuracy by 2–4.6 points.**
- **The random-forest group step is better than the tree group step** (92.1% vs 90.0%). Every group error becomes a crop error, which is why Exp03 beats Exp01 by 2.1 points with the same crop trees.
- **The pure-tree models (Exp01, Exp05) are 150–500 times smaller** than the experiments with forests. They also overfit far less: forests reach 100% training accuracy.
- **The std over folds is 0.2–0.6 points**, so differences above about 1 point are reliable.
- **On the unseen year 2023**, trees lose about 8–9 points and forests about 6. The temporal test is the more realistic estimate.

### 9.2 ALL and TOP25 feature sets

| Exp | ALL: crop | ALL: 2023 | TOP25: crop | TOP25: 2023 |
|---|---|---|---|---|
| Exp01 | 78.2% | 65.7% | 68.6% | 57.6% |
| Exp02 | 81.1% | 69.3% | 70.9% | 62.1% |
| Exp03 | 80.1% | 69.5% | 71.4% | 60.2% |
| Exp04 | 82.8% | 72.5% | 72.9% | 63.6% |
| Exp05 | 79.2% | 67.5% | 70.1% | 57.0% |
| Exp06 | 82.5% | 75.9% | 72.7% | 65.7% |

- **ALL vs BEST:** the cross-validation accuracy is the same, but **BEST generalises better to 2023**. Exp01 gets 70.6% with BEST vs 65.7% with ALL. Removing redundant columns reduces overfitting to the training years (Occam's razor).
- **TOP25 is about 10 points worse.** Mean decrease in impurity favours continuous features. The rotation information is split across 46 binary dummies, each with low importance, so only about 5 of them made the top 25. Ranking features one at a time can throw away a group of features that is only useful together.

### 9.3 Confusion matrices

![Confusion matrices](experiments/confusion_matrices_BEST.png)

**Figure 9: Row-normalised confusion matrices** (5-fold cross-validation, BEST). The diagonal shows recall. The grid lines separate the 6 groups.
- **Almost all errors stay inside the group boxes.**
- The main confusions:
  - corn ↔ soybeans (they are grown on the same fields in alternate years)
  - barley ↔ potatoes (Idaho)
  - cotton ↔ peanuts (Georgia)
  - spring wheat ↔ canola ↔ sunflower (North Dakota)
  - oats spread across many crops
- **Recall per crop:**
  - lowest: oats, 0.55 in Exp01 and 0.67 in Exp04
  - highest: almonds 0.99, grapes 1.00, rice 0.95–0.98

### 9.4 F1 per crop (BEST, 5-fold cross-validation)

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
| grapes | 0.998 | 0.996 | 0.998 | 0.997 | 0.998 | 0.998 |
| cotton | 0.773 | 0.782 | 0.803 | 0.820 | 0.792 | 0.830 |
| peanuts | 0.880 | 0.902 | 0.883 | 0.903 | 0.890 | 0.902 |

The ranking of crops is almost the same for every model, so difficulty is mainly a property of the crop. Oats benefits most from a forest group step: it rises from 0.612 in Exp01 to 0.710 in Exp03, because it is spread over several regions (Figure 7).

### 9.5 Model size

| Component (trained on all 22,597 fields) | Nodes | Notes |
|---|---|---|
| 6 group trees | 1,262 | depth 8–16. The largest is Southern Plains grains (451 nodes) and the smallest is California perennials (45). |
| 18 crop trees inside groups | 1,688 | mostly depth 8. Almonds and grapes have only 11 nodes each. |
| 18 flat crop trees | 4,300 | each must separate its crop from 17 others |
| group random forest | 690,668 | 200 trees, average depth 31.9 |
| flat random forest (18 crops) | 1,293,344 | 200 trees, average depth 32.0 |

Exp01 has about **3,000 nodes**. That is small enough to print and read as IF-THEN rules (Section 12). The sizes of all components are in [`tree_figures/model_sizes.csv`](tree_figures/model_sizes.csv).

---

## 10. Pruning: pessimistic error, MDL and subtree replacement

Every decision tree of Exp01, Exp02, Exp03 and Exp05 is built in five versions. Random forests are not pruned, so Exp04 and Exp06 are unchanged.

| Version | Method | Course slide |
|---|---|---|
| **FULL** | grown until the leaves are pure | reference |
| **PRE** | pre-pruning: depth and leaf size chosen on held-out data (Section 7.3) | 24 |
| **PESS_0.5** | post-pruning by subtree replacement, pessimistic error, Ω = 0.5 | 20, 25, 26 |
| **PESS_1** | the same, Ω = 1 | 21 |
| **MDL** | post-pruning by subtree replacement, Minimum Description Length | 23, 25 |

### 10.1 Formulas

**Subtree replacement (slide 25).** Grow the full tree. Visit the nodes **bottom-up**. Replace the subtree below a node with a single leaf (labelled with the majority class) whenever the leaf's estimated generalisation error is **not worse** than the subtree's.

**Pessimistic error estimate (slides 20–21):**

$$e_{gen}(T) = \frac{err(T) + \Omega \cdot k(T)}{N_{train}}, \qquad k(T) = \text{number of leaves}.$$

$$\text{Prune if } \; err(\text{leaf}) + \Omega \;\le\; err(\text{subtree}) + \Omega\, k(\text{subtree}).$$

**Minimum Description Length (slide 23):**

$$\text{Cost}(M, D) = \text{Cost}(D\mid M) + \alpha\,\text{Cost}(M) \quad [\text{bits}], \quad \alpha = 1$$

$$\text{Cost}(D\mid M) = \#\text{errors}\cdot\log_2 N, \qquad
\text{Cost}(M) = \sum_{\text{nodes}} 1 \;+ \sum_{\text{internal}}\big(\log_2 m + \log_2 v_{a}\big) \;+ \sum_{\text{leaves}} \log_2 K .$$

- $\log_2 N$ bits identify each misclassified record.
- 1 bit per node says whether it is a leaf or internal.
- An internal node needs $\log_2 m$ bits to name the attribute ($m$ = 83 attributes) and $\log_2 v_a$ bits for the split value ($v_a$ = distinct values of the attribute).
- A leaf needs $\log_2 K = 1$ bit for its class.

The prune rule is the same: keep the subtree only if it costs fewer bits.

All error counts use the balanced class weights of Section 7.2.

### 10.2 Worked examples

**Slide 26 example (Ω = 0.5).** A parent node has 20 Yes and 10 No, so its training error is 10/30.
- As a leaf: $(10 + 0.5\cdot1)/30 = 10.5/30 = 0.350$.
- After a split into 4 leaves with 9 errors in total: $(9 + 0.5\cdot4)/30 = 11/30 = 0.367$.
- The subtree is worse, so we **prune**.

**Slide 21 example (Ω = 1, N = 24).**
- $e(T_L) = (4 + 7\cdot1)/24 = 0.458$
- $e(T_R) = (6 + 4\cdot1)/24 = 0.417$
- So we choose the smaller tree $T_R$.

**A real node of the fully grown rice tree** (node 16; $N = 4{,}217$; weighted records 30.7 = 3.8 other + 26.9 rice). It splits on `tc_annual_water_deficit_mm ≤ 225.83` into a subtree with **k = 6 pure leaves** (0 errors). As a single leaf it would make 3.75 weighted errors.

| Criterion | Cost as a leaf | Cost as the subtree | Decision |
|---|---|---|---|
| Pessimistic, Ω = 0.5 | 3.75 + 0.5·1 = **4.25** | 0 + 0.5·6 = **3.00** | KEEP (the subtree is cheaper) |
| Pessimistic, Ω = 1 | 3.75 + 1·1 = **4.75** | 0 + 1·6 = **6.00** | **PRUNE** |
| MDL | 3.75 · log₂4217 + 1 + 1 = 3.75 · 12.042 + 2 = **47.2 bits** | 0 errors + 6 leaves · 2 bits + 5 internal nodes · (1 + split bits) = **91.5 bits** | **PRUNE** |

The split bits for this attribute are $\log_2 83 + \log_2 3530 = 6.38 + 11.79 = 18.16$ bits. Dividing a cost by $N = 4{,}217$ gives the pessimistic error *rate*, but the decision does not change.

This shows the difference between the criteria:
- With Ω = 0.5, a leaf only has to "earn" half an error, so the 6-leaf subtree survives.
- With Ω = 1 or MDL, the subtree is too expensive for the 3.75 errors it saves.

**The whole rice tree under each criterion:**

| Version | Nodes | Leaves | Depth |
|---|---|---|---|
| FULL | 219 | 110 | 23 |
| PESS_0.5 | 159 | 80 | 23 |
| PESS_1 | 79 | 40 | 14 |
| **MDL** | **51** | **26** | **11** |
| PRE | 81 | 41 | 12 |

### 10.3 Results

**Exp01 (group trees → crop trees), 5-fold cross-validation:**

| Version | Nodes | Train acc. | Test acc. | Overfit gap | Group acc. | Crop AUC | 2023 crop acc. |
|---|---|---|---|---|---|---|---|
| FULL | 13,730 | 100% | 71.5% | **28.5%** | 87.1% | 0.952 | 52.0% |
| PESS_0.5 | 10,516 | 99.8% | 71.9% | 27.9% | 86.6% | 0.949 | 53.4% |
| PESS_1 | 6,653 | 95.0% | 76.0% | 19.1% | 88.6% | 0.941 | 61.5% |
| MDL | 4,978 | 91.8% | 77.7% | 14.1% | 89.1% | 0.936 | 64.9% |
| **PRE** | **2,421** | 82.6% | **78.2%** | **4.4%** | **90.0%** | **0.963** | **70.6%** |

**All tree experiments: crop accuracy (5-fold cross-validation), with nodes in brackets:**

| Exp | FULL | PESS_0.5 | PESS_1 | MDL | PRE |
|---|---|---|---|---|---|
| Exp01 | 71.5% (13,730) | 71.9% (10,516) | 76.0% (6,653) | 77.7% (4,978) | **78.2% (2,421)** |
| Exp02 | 78.7% | 79.4% | 80.1% | 80.4% | **80.9%** |
| Exp03 | 77.0% | 77.0% | 78.9% | 80.0% | **80.3%** |
| Exp05 | 69.9% (14,590) | 70.3% (10,890) | 75.6% (6,492) | 77.0% (5,143) | **79.0% (3,991)** |

For Exp05, the overfitting gaps are: FULL 30.1%, PESS_0.5 29.2%, PESS_1 17.2%, MDL 12.3% and PRE 8.5%.

![Size vs accuracy](experiments/pruning_roc/size_vs_accuracy.png)

**Figure 10: Model complexity vs. accuracy (Occam's razor).**
- For the tree-only experiments (Exp01 blue, Exp05 pink), **smaller trees are more accurate**: FULL → PESS_0.5 → PESS_1 → MDL → PRE.
- The forest experiments are 150–500 times larger and only 2–5 points more accurate.
- Exp03's FULL and PESS_0.5 points almost coincide, so their labels overlap.

**Interpretation**
1. **A fully grown tree overfits badly.** It has 100% training accuracy, 71.5% test accuracy and 52% on 2023.
2. **Ω = 0.5 hardly prunes.** It removes 23% of the nodes and gains 0.4 points. With about 18,000 records, a penalty of half an error per leaf is tiny. **Ω = 1** halves the tree and gains 4.5 points.
3. **MDL prunes hardest** of the post-pruning methods: 64% fewer nodes, 6.2 points more accuracy and half the overfitting gap.
4. **Pre-pruning with a validation set is best.** PESS and MDL estimate the generalisation error from the **training data alone**. PRE measures it on **held-out data** (slide 18).
5. **Pruning does not always raise AUC.** Pruned trees have larger leaves and therefore fewer distinct probability values to rank by. In Exp01, MDL's AUC (0.936) is below FULL's (0.952) even though MDL is 6 points more accurate. PRE is best on both measures in Exp01–03. In Exp05, MDL and PRE tie (0.948 vs 0.947).

---

## 11. ROC curves and AUC

### 11.1 Formulas

For a score $p(x)$ and a threshold $\tau$, predict positive when $p(x) \ge \tau$:

$$TPR(\tau) = \frac{TP}{TP+FN}, \qquad FPR(\tau) = \frac{FP}{FP+TN}.$$

The ROC curve plots TPR against FPR for every $\tau$ (slides 44–51). The **AUC** is the area under it. It equals the probability that a random positive gets a higher score than a random negative (the Mann–Whitney statistic):

$$AUC = \frac{R_+ - \frac{n_+(n_++1)}{2}}{n_+\, n_-},$$

where $R_+$ is the sum of the ranks of the positives among all scores. AUC = 1 is perfect and 0.5 is random (slide 52). For 18 crops we use one-vs-rest curves and the **macro AUC** $= \frac1K\sum_c AUC_c$.

### 11.2 Worked example: the rice score of Exp01, fold 1

$n_+ = 281$ rice fields and $n_- = 4{,}239$ others.

| Threshold τ | TP | FP | FN | TN | TPR | FPR |
|---|---|---|---|---|---|---|
| 0.90 | 137 | 3 | 144 | 4,236 | 0.488 | 0.0007 |
| 0.70 | 217 | 4 | 64 | 4,235 | 0.772 | 0.0009 |
| 0.50 | 260 | 10 | 21 | 4,229 | 0.925 | 0.0024 |
| 0.30 | 273 | 24 | 8 | 4,215 | 0.972 | 0.0057 |
| 0.10 | 278 | 63 | 3 | 4,176 | 0.989 | 0.0149 |
| 0.02 | 279 | 114 | 2 | 4,125 | 0.993 | 0.0269 |

For example, at τ = 0.5: TPR = 260 / (260 + 21) = 0.925 and FPR = 10 / (10 + 4,229) = 0.0024.

$$AUC = \frac{1{,}228{,}554 - 281\cdot282/2}{281 \cdot 4{,}239} = \frac{1{,}188{,}933}{1{,}191{,}159} = \mathbf{0.9981}.$$

The trapezoid rule and scikit-learn give the same value. The **macro AUC over all 18 crops** in this fold is **0.9632**.

![ROC thresholds](experiments/worked/roc_rice_thresholds.png)

**Figure 11: The rice ROC curve with the six thresholds of the table** (FPR axis zoomed to 0–0.4). Lowering τ moves the point up and to the right: more rice fields are found at the cost of more false alarms.

### 11.3 AUC of each experiment

The table reports the mean of the 5 folds. The figures use the pooled out-of-fold predictions, so the AUCs in the figures can differ in the third decimal.

| Exp (best version) | Crop AUC | Group AUC | 2023 crop AUC |
|---|---|---|---|
| Exp01 (PRE) | 0.963 | 0.975 | 0.954 |
| Exp02 (PRE) | 0.974 | 0.975 | 0.967 |
| Exp03 (PRE) | 0.979 | 0.991 | 0.966 |
| Exp04 | **0.987** | 0.991 | **0.981** |
| Exp05 (PRE) | 0.947 | 0.971 | 0.909 |
| Exp06 | **0.987** | **0.992** | **0.981** |

![Macro ROC](experiments/pruning_roc/roc_macro_experiments.png)

**Figure 12: Macro-average ROC curves.** Left: 18 crops. Right: 6 groups. The inset zooms into FPR 0–0.15.
- All curves rise steeply. At FPR = 5%, the average TPR is about 89% for the tree models and 94% for the forests.
- The hierarchical tree model (Exp01) is clearly above the flat trees (Exp05).
- Experiments that share a group model have identical group curves: Exp01 and Exp02 share the group trees, and Exp03 and Exp04 share the group forest.

![ROC pruning](experiments/pruning_roc/roc_pruning_variants.png)

**Figure 13: Effect of pruning on the macro ROC curve.**
- PRE is the highest curve for Exp01–03. In Exp05, MDL and PRE tie.
- The FULL tree in Exp05 has a straight-line section. Its pure leaves output only 0 or 1, so it has very few distinct thresholds.

![ROC per crop](experiments/pruning_roc/roc_per_crop.png)

**Figure 14: ROC curve for each of the 18 crops** (six experiments per panel, AUC in the legend).

![ROC per group](experiments/pruning_roc/roc_per_group.png)

**Figure 15: ROC curve for each of the 6 groups.**
- California perennials (AUC 0.999–1.000) and the Southern cotton belt (0.993–0.999) are almost perfect.
- **Southern Plains grains** is the hardest group: 0.942 with trees and 0.981 with forests.
- Corn Belt & Delta is next: 0.956–0.987.
- The forest group step beats the tree group step in every group.

**AUC per crop** (pooled 5-fold cross-validation predictions; [`auc_per_crop.csv`](experiments/pruning_roc/auc_per_crop.csv)):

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

- The **hierarchy helps the trees for every crop**: Exp01 is higher than Exp05 on all 18 crops.
- Even the hardest case, oats in Exp05 (0.867), is far above random.

---

## 12. Tree figures

All trees are trained on all 22,597 cleaned fields with the BEST features. How to read a tree box:
- the split rule
- `samples`: the share of training fields that reach the node
- `value`: the class proportions [other, class], after weighting
- the colour shows the majority class: orange = "other", blue = the tree's class

### 12.1 Pre-pruned trees and forests

Script: [`tree_figures/make_tree_figures.py`](tree_figures/make_tree_figures.py) (also notebook Part 10).

| What | Where |
|---|---|
| One PDF per experiment, one page per tree (vector graphics, zoom in to read deep levels) | [`Exp01`](tree_figures/Exp01_trees.pdf) · [`Exp02`](tree_figures/Exp02_trees.pdf) · [`Exp03`](tree_figures/Exp03_trees.pdf) · [`Exp04`](tree_figures/Exp04_trees.pdf) · [`Exp05`](tree_figures/Exp05_trees.pdf) · [`Exp06`](tree_figures/Exp06_trees.pdf) |
| Complete tree PNGs, one folder per experiment | [`png/Exp01`](tree_figures/png/Exp01) (24) · [`Exp02`](tree_figures/png/Exp02) (12) · [`Exp03`](tree_figures/png/Exp03) (19) · [`Exp04`](tree_figures/png/Exp04) (7) · [`Exp05`](tree_figures/png/Exp05) (18) · [`Exp06`](tree_figures/png/Exp06) (1) |
| Top 3 levels of every tree (for slides) | [`png/top3`](tree_figures/png/top3) (42) |
| Every tree as IF-THEN rules | [`rules/`](tree_figures/rules) (42) |

A whole random forest cannot be drawn readably. For each forest we show tree #1 (top 3 levels) and the top-20 feature importances.

![Northern Plains group tree](tree_figures/png/top3/group__northern_plains.png)

**Figure 16: Top of the group tree "Northern Plains vs. other groups".** The root split is on growing-season minimum temperature (`tc_gs_tmin_c ≤ 10.75 °C`), followed by elevation, the coldest-month temperature and the previous crop. **A cold growing season at low elevation means Northern Plains**, which matches Figures E6 and 6.

![Rice tree](tree_figures/png/top3/crop_in_group__rice.png)

**Figure 17: Top of the rice tree inside Corn Belt & Delta.** The root split is `elevation_m ≤ 93.5`, the split worked out in Section 7.1.

### 12.2 MDL post-pruned trees

Script: [`tree_figures/make_mdl_tree_figures.py`](tree_figures/make_mdl_tree_figures.py) (also notebook Part 10).

| What | Where |
|---|---|
| PDFs | [`Exp01`](tree_figures/mdl_pruned/Exp01_mdl_trees.pdf) · [`Exp02`](tree_figures/mdl_pruned/Exp02_mdl_trees.pdf) · [`Exp03`](tree_figures/mdl_pruned/Exp03_mdl_trees.pdf) · [`Exp05`](tree_figures/mdl_pruned/Exp05_mdl_trees.pdf) |
| Complete tree PNGs | [`group_trees`](tree_figures/mdl_pruned/png/group_trees) (6) · [`crop_trees_in_group`](tree_figures/mdl_pruned/png/crop_trees_in_group) (18) · [`crop_trees_flat`](tree_figures/mdl_pruned/png/crop_trees_flat) (18) |
| Top 3 levels and IF-THEN rules | [`png/top3`](tree_figures/mdl_pruned/png/top3) · [`rules/`](tree_figures/mdl_pruned/rules) |
| Size of every tree: full vs. MDL vs. PRE | [`mdl_tree_sizes.csv`](tree_figures/mdl_pruned/mdl_tree_sizes.csv) |

| Component | Full tree nodes | MDL-pruned | Removed | PRE |
|---|---|---|---|---|
| 6 group trees | 7,688 | 2,898 | 62% | 1,262 |
| 18 crop trees inside groups | 9,074 | 3,130 | 66% | 1,688 |
| 18 flat crop trees | 17,858 | 6,086 | 66% | 4,300 |

- **Most trees lose 60–70% of their nodes.** Most full trees are 19–67 levels deep; the MDL trees are 11–36 levels deep.
- **Easy problems become tiny trees.** The almonds and grapes trees shrink from 19 nodes to **3 nodes**: *if the previous crop was grapes → grapes, otherwise → almonds* ([rules](tree_figures/mdl_pruned/rules/crop_in_group__almonds.txt)).
- **Hard problems keep large trees.** The Southern Plains grains group tree keeps 911 nodes, and the corn and oats flat trees keep 649 and 629.

![MDL cotton tree](tree_figures/mdl_pruned/png/crop_trees_in_group/southern_cotton_belt__cotton.png)

**Figure 18: Complete MDL-pruned cotton tree inside the Southern cotton belt** (133 nodes, depth 12).

---

## 13. Discussion

**RQ1: Can a small tree choose the right crop?** Mostly, yes.
- Exp01 uses 24 small binary trees, about 2,400 nodes that can be read as rules.
- It finds the right **group 90%** of the time and the right **crop 78%** of the time, and has the right crop **in its top 2 for 89%** of fields. Its AUC is 0.963.
- The best forest gains only 4.6 points, while being about 440 times larger and impossible to read.

**Where the gap to the forests comes from.**
- About **2 points come from the group step** (90.0% vs 92.1%). A group error cannot be fixed in the crop step.
- The rest comes from crops that overlap inside a group: corn/soybeans, oats, barley/potatoes and spring wheat/canola.
- Forests reduce *variance* by averaging 200 bootstrap trees. A single tree must stay small (higher *bias*) to avoid overfitting. This is the bias–variance trade-off.

**RQ2: Does the hierarchy help?** Yes, for trees. Compared with flat trees (Exp05):
- **40% fewer nodes**
- **half the overfitting gap** (4.4% vs 8.5%)
- **higher AUC for every crop**
- **better on 2023** (70.6% vs 69.7%)

Its top-1 accuracy is 0.8 points lower. Each crop tree only has to separate 2–5 similar crops, and the group step also gives a useful output on its own (the region, 90% accurate).

**RQ3: Which preprocessing mattered?**
- The **confidence filter** removed the noisiest labels.
- **Redundancy removal (BEST)** improved the 2023 test by up to 5 points without changing the cross-validation accuracy.
- **Previous-crop features** add about 14 points.
- **Feature ranking by importance (TOP25)** hurt, because it threw away the one-hot rotation information.

**RQ4: Pruning.**
- Post-pruning with **MDL** or **pessimistic error (Ω = 1)** clearly beats no pruning.
- Ω = 0.5 is too weak for large data.
- **Pre-pruning with a validation set** was best on every measure, because it estimates the generalisation error on unseen data.

**RQ5: Ranking quality.** All models have a macro AUC of 0.95–0.99. They rank crops well even where top-1 accuracy is limited by crops that genuinely overlap. A top-2 list is right 89–93% of the time.

---

## 14. Conclusion

A hierarchical model of **24 small one-vs-rest decision trees** can predict the crop on a US field with:
- **78% accuracy** (89% top-2)
- **90% group accuracy**
- **AUC 0.96**

This comes within 5 points of random forests that are hundreds of times larger, while staying fully interpretable.

The course methods were essential at every step:
- **Chapter 2** cleaning and feature selection made the models generalise to a new year.
- **Chapter 5** clustering produced a crop hierarchy that is statistically justified and agronomically meaningful.
- **Chapter 3** model selection made the trees small and stable:
  - Pruning, with pessimistic error, MDL and especially a validation set.
  - Occam's razor.
- **Chapter 3** evaluation (cross-validation, confusion matrices, ROC/AUC) showed honestly where the models succeed (perennials, rice, peanuts) and where they cannot (crops that share fields and climate, like corn and soybeans).

---

## 15. Limitations and future work

**Limitations**
- **Year-to-year drift:** accuracy drops 6–9 points on 2023.
- **Overlapping crops:** corn and soybeans are grown on the same fields in alternate years, with identical climate and soil. Without satellite images of the season, part of this confusion cannot be removed.
- **Fixed groups:** groups are fixed before training. Oats, which is spread over several regions, suffers from hard group boundaries.
- **Confident labels only:** the confidence filter removes 16% of the fields, so the results apply to fields with confident labels.

**Possible improvements (not tested)**
- a wider hyper-parameter grid for the group trees (3 of the 6 chose the edge of the grid)
- one categorical previous-crop feature instead of 46 dummies
- cost-complexity pruning (`ccp_alpha`) chosen on a validation set
- showing the top-2 list when the model is unsure

---

## 16. Reproducibility and repository layout

### One-notebook version

[`crop_prediction_complete.ipynb`](crop_prediction_complete.ipynb) runs everything: EDA, cleaning, clustering, maps, the six experiments, pruning, ROC/AUC, tree figures and the worked calculations. It is saved **with all outputs** from a full run.

Settings in the first code cell:

```python
RUN_EXPERIMENTS  = True    # Part 8  (~65 min)
RUN_PRUNING      = True    # Part 9  (~35 min)
RUN_TREE_FIGURES = True    # Part 10 (~35 min)
QUICK            = False   # True = 120 fields per crop in Parts 8-10, for a fast test run
```

When a heavy part is switched off, the notebook loads the saved results from `experiments/` instead. Outputs go to `notebook_outputs/` (not committed). The EDA figures and the worked-example figure in this report were produced by the notebook and copied to `analysis/eda/` and `experiments/worked/`.

### Script version

```
.
├── README.md                          this report
├── crop_prediction_complete.ipynb     the whole project in one notebook (with outputs)
├── requirements.txt
├── gee_crops_v2_2021_2023.csv         dataset (27,000 x 56)
├── analysis/
│   ├── eda/                           EDA figures E1-E10 (from the notebook)
│   ├── clustering_plots.py            PCA, t-SNE, dendrogram, choosing k   (Figures 1-3, 5)
│   ├── map_plots.py                   latitude/longitude maps             (Figures 6-7)
│   └── *.png, choosing_k.csv
├── experiments/
│   ├── run_experiments.py             cleaning + Exp01-Exp06, ALL/BEST/TOP25, 5-fold CV + temporal
│   ├── results_summary.csv, results_all_splits.csv, classification_reports_BEST.txt, top25_features.json
│   ├── confusion_matrices_BEST.png, accuracy_comparison.png
│   ├── run_pruning_roc.py             FULL / PRE / PESS_0.5 / PESS_1 / MDL + ROC/AUC
│   ├── pruning_roc/                   results + Figures 10, 12-15, auc_per_crop.csv
│   └── worked/                        worked-example figure + worked_examples.json
└── tree_figures/
    ├── make_tree_figures.py           pre-pruned trees + forests
    ├── make_mdl_tree_figures.py       MDL post-pruned trees
    ├── Exp0X_trees.pdf, png/, rules/, model_sizes.csv
    └── mdl_pruned/
```

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute crop_prediction_complete.ipynb    # everything (~2.5-3 h)
# or the scripts:
python analysis/clustering_plots.py && python analysis/map_plots.py
python experiments/run_experiments.py && python experiments/run_pruning_roc.py
python tree_figures/make_tree_figures.py && python tree_figures/make_mdl_tree_figures.py
```

**Environment:** Python 3.13, scikit-learn 1.9.1, pandas 2.2.3, numpy 2.2.6, matplotlib 3.10.5, scipy 1.16.1. All randomness uses seed 42 (seed 0 for the clustering figures).

---

## References

1. P.-N. Tan, M. Steinbach, A. Karpatne, V. Kumar. *Introduction to Data Mining*, 2nd ed., Pearson, 2019.
   - Ch. 2: data quality, preprocessing and feature subset selection
   - Ch. 3: decision trees, overfitting, model selection, pruning, evaluation and ROC
   - Ch. 5: cluster analysis
   - Ch. 7: concept hierarchies
2. USDA NASS Cropland Data Layer: crop labels and confidence.
3. Google Earth Engine; TerraClimate (climate normals); POLARIS and OpenLandMap (soil).
4. L. Breiman. Random Forests. *Machine Learning* 45, 5–32, 2001.
5. G. W. Brier. Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78, 1–3, 1950.
6. J. R. Quinlan. *C4.5: Programs for Machine Learning*, Morgan Kaufmann, 1993 (pessimistic error, gain ratio).
7. J. R. Quinlan, R. L. Rivest. Inferring decision trees using the Minimum Description Length principle. *Information and Computation* 80, 227–248, 1989.
8. F. Pedregosa et al. Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830, 2011.
