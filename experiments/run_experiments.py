"""
Six crop-prediction experiments on gee_crops_v2_2021_2023.csv
=============================================================
Hierarchical (group -> crop), combined with SOFT probabilities:
    P(crop) = P(group of crop) x P(crop | group)
  Exp01  group: one decision tree per group   | crop: one decision tree per crop inside its group
  Exp02  group: one decision tree per group   | crop: random forest inside each group
  Exp03  group: random forest                 | crop: one decision tree per crop inside its group
  Exp04  group: random forest                 | crop: random forest inside each group
Flat (no group step):
  Exp05  one decision tree per crop (18 binary trees, one-vs-rest)
  Exp06  random forest on the 18 crops

"One tree per class" = a binary tree (this class vs the rest), class_weight='balanced', depth and leaf size
tuned per tree on the Brier score; class scores are normalised to sum to 1 and the highest wins.

Feature sets (course ch.2, feature subset selection):
  ALL     every valid input (43 columns -> 90 model features)
  BEST    redundant columns (|r| >= 0.95) removed (36 columns -> 83 model features)
  TOP25   25 most important features by random-forest importance, chosen on the TRAINING split only

Evaluation (course ch.3): stratified 5-fold cross-validation + a temporal test (train 2021-22, test 2023);
group accuracy, crop accuracy, top-2 accuracy, macro-F1, train accuracy (overfitting gap), model size (nodes).

Run:  python run_experiments.py            (writes results to this folder)
"""
import os, time, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "gee_crops_v2_2021_2023.csv")
T0 = time.time()

# ---------------------------------------------------------------------------- groups (data-driven, 6)
GROUPS = {
    "Northern Plains":        ["canola", "dry_beans", "spring_wheat", "sugarbeets", "sunflower"],
    "Irrigated Northwest":    ["alfalfa", "barley", "potatoes"],
    "Corn Belt & Delta":      ["corn", "soybeans", "rice"],
    "Southern Plains grains": ["oats", "sorghum", "winter_wheat"],
    "California perennials":  ["almonds", "grapes"],
    "Southern cotton belt":   ["cotton", "peanuts"],
}
GNAMES = list(GROUPS)
CROPS = [c for g in GNAMES for c in GROUPS[g]]                  # crop columns ordered by group
C2G = {c: g for g in GNAMES for c in GROUPS[g]}
COL_GROUP = np.array([GNAMES.index(C2G[c]) for c in CROPS])     # group index of each crop column

# ---------------------------------------------------------------------------- features
BEST_NUM = ['annual_rainfall_mm', 'gs_rainfall_mm', 'gs_temperature_c', 'gs_humidity_pct',
            'warmest_month_temperature_c', 'frost_days', 'frost_free_days', 'hot_days_over35',
            'tc_annual_aet_mm', 'tc_annual_pet_mm', 'tc_annual_water_deficit_mm', 'tc_gs_precip_mm',
            'tc_gs_soil_moisture_mm', 'tc_gs_tmax_c', 'tc_gs_tmin_c', 'tc_gs_vpd_kpa', 'tc_gdd10_normal',
            'tc_coldest_month_tmin_c', 'elevation_m', 'slope_deg',
            'soil_ph', 'soil_clay_pct', 'soil_sand_pct', 'soil_bulk_density_kgm3', 'soil_field_capacity_pct',
            'soil_organic_carbon_gkg', 'pol_ph', 'pol_clay_pct', 'pol_sand_pct', 'pol_silt_pct',
            'pol_organic_matter_pct', 'pol_bulk_density_gcm3', 'pol_available_water_m3m3', 'pol_log10_ksat_cmhr',
            'no_autumn_frost', 'no_spring_frost', 'frost_free_all_year']
REDUNDANT = ['coldest_month_temperature_c', 'gdd10_apr_oct', 'first_autumn_frost_doy', 'last_spring_frost_doy',
             'tc_annual_precip_mm', 'tc_warmest_month_tmax_c', 'pol_saturated_water_m3m3']
PREV = ['prev1_crop_group', 'prev2_crop_group']
GRID = {"max_depth": [8, 12, 16], "min_samples_leaf": [10, 30, 60]}
N_TREES = 200


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------- 1. cleaning
def clean(path):
    df = pd.read_csv(path)
    n0 = len(df)
    df = df[df.cdl_confidence >= 90].copy()                                         # label noise
    tex = ["pol_clay_pct", "pol_sand_pct", "pol_silt_pct"]                          # inconsistency: sum to 100
    df[tex] = df[tex].div(df[tex].sum(1), axis=0) * 100
    for c in ["pol_organic_matter_pct", "soil_organic_carbon_gkg"]:                 # skewed outliers
        df[c] = np.log1p(df[c].clip(upper=df[c].quantile(0.99)))
    df["slope_deg"] = df.slope_deg.clip(upper=df.slope_deg.quantile(0.995))
    df["no_autumn_frost"] = (df.first_autumn_frost_doy == 366).astype(int)          # binarise sentinels
    df["no_spring_frost"] = (df.last_spring_frost_doy == 0).astype(int)
    df["frost_free_all_year"] = (df.frost_free_days == 366).astype(int)
    df["group"] = df.label.map(C2G)
    log(f"cleaned: {n0} -> {len(df)} rows (cdl_confidence >= 90); crops per class "
        f"{df.label.value_counts().min()}-{df.label.value_counts().max()}")
    return df.reset_index(drop=True)


def design(df, num_cols):
    X = pd.concat([df[num_cols], pd.get_dummies(df[PREV], dtype=float)], axis=1)
    return X


# ---------------------------------------------------------------------------- model components
def ovr_trees(Xa, ya, Xbs, classes):
    """One binary decision tree per class. Returns normalised class-score matrices for each X in Xbs."""
    S = [np.zeros((len(X), len(classes))) for X in Xbs]
    nodes = 0
    for i, c in enumerate(classes):
        yb = (ya == c).astype(int)
        g = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), GRID, cv=3,
                         scoring="neg_brier_score", n_jobs=-1).fit(Xa, yb)
        t = g.best_estimator_
        nodes += t.tree_.node_count
        for s, X in zip(S, Xbs):
            s[:, i] = t.predict_proba(X)[:, 1]
    return [(s + 1e-9) / (s + 1e-9).sum(1, keepdims=True) for s in S], nodes


def forest(Xa, ya, Xbs, classes):
    m = RandomForestClassifier(N_TREES, n_jobs=-1, random_state=SEED).fit(Xa, ya)
    order = [list(m.classes_).index(c) for c in classes]
    return [m.predict_proba(X)[:, order] for X in Xbs], sum(e.tree_.node_count for e in m.estimators_)


def within_group(kind, Xa, ya_crop, Xbs):
    """Crop model inside each group. Returns P(crop | group) placed in the 18 crop columns."""
    out = [np.zeros((len(X), len(CROPS))) for X in Xbs]
    nodes = 0
    for gi, g in enumerate(GNAMES):
        m = (ya_crop.map(C2G) == g).values
        crops = GROUPS[g]
        fn = ovr_trees if kind == "tree" else forest
        Ps, n = fn(Xa[m], ya_crop[m], Xbs, crops)
        nodes += n
        cols = [CROPS.index(c) for c in crops]
        for o, P in zip(out, Ps):
            o[:, cols] = P
    return out, nodes


# ---------------------------------------------------------------------------- metrics
def metrics(P_crop, y_crop, P_group=None):
    pred = np.array(CROPS)[P_crop.argmax(1)]
    if P_group is None:                                     # flat model: group = sum of its crops' probabilities
        P_group = np.column_stack([P_crop[:, COL_GROUP == gi].sum(1) for gi in range(len(GNAMES))])
    g_true = y_crop.map(C2G).values
    g_pred = np.array(GNAMES)[P_group.argmax(1)]
    top2 = np.array(CROPS)[np.argsort(-P_crop, 1)[:, :2]]
    yv = y_crop.values
    return {"group_acc": np.mean(g_pred == g_true), "crop_acc": np.mean(pred == yv),
            "crop_top2": np.mean([yv[i] in top2[i] for i in range(len(yv))]),
            "crop_macro_f1": f1_score(yv, pred, average="macro")}, pred


EXPS = {
    "Exp01": ("tree", "tree", "Group: tree per group  ->  Crop: tree per crop"),
    "Exp02": ("tree", "rf",   "Group: tree per group  ->  Crop: random forest"),
    "Exp03": ("rf",   "tree", "Group: random forest   ->  Crop: tree per crop"),
    "Exp04": ("rf",   "rf",   "Group: random forest   ->  Crop: random forest"),
    "Exp05": (None,   "tree", "Flat: tree per crop (18 binary trees)"),
    "Exp06": (None,   "rf",   "Flat: random forest (18 crops)"),
}


def run_split(Xa, ya, Xb, yb):
    """Train every component once on (Xa, ya) and score all six experiments on train and test."""
    Xbs = [Xa, Xb]
    ga = ya.map(C2G)
    comp = {}
    comp["G_tree"] = ovr_trees(Xa, ga, Xbs, GNAMES)
    comp["G_rf"] = forest(Xa, ga, Xbs, GNAMES)
    comp["C_tree"] = within_group("tree", Xa, ya, Xbs)
    comp["C_rf"] = within_group("rf", Xa, ya, Xbs)
    comp["F_tree"] = ovr_trees(Xa, ya, Xbs, CROPS)
    comp["F_rf"] = forest(Xa, ya, Xbs, CROPS)
    res, preds = {}, {}
    for e, (gk, ck, _) in EXPS.items():
        if gk is None:
            (Ptr, Pte), nodes = comp["F_" + ck]
            Gtr = Gte = None
        else:
            (Gtr, Gte), ng = comp["G_" + gk]
            (Qtr, Qte), nc = comp["C_" + ck]
            Ptr, Pte, nodes = Gtr[:, COL_GROUP] * Qtr, Gte[:, COL_GROUP] * Qte, ng + nc
        mte, pred = metrics(Pte, yb, Gte)
        mtr, _ = metrics(Ptr, ya, Gtr)
        mte.update({"train_crop_acc": mtr["crop_acc"], "train_group_acc": mtr["group_acc"], "nodes": nodes})
        res[e], preds[e] = mte, pred
    return res, preds


def top_k_features(Xa, ya, k=25):
    m = RandomForestClassifier(150, n_jobs=-1, random_state=SEED).fit(Xa, ya)
    return list(pd.Series(m.feature_importances_, index=Xa.columns).nlargest(k).index)


# ---------------------------------------------------------------------------- main
def main():
    df = clean(DATA)
    y = df.label
    X_all = design(df, BEST_NUM + REDUNDANT)
    X_best = design(df, BEST_NUM)
    log(f"feature sets: ALL = {X_all.shape[1]} features, BEST = {X_best.shape[1]} features, TOP25 = 25 features")

    splits = [(f"cv{i + 1}", a, b) for i, (a, b) in
              enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))]
    tmask = (df.year < 2023).values
    splits.append(("temporal", np.where(tmask)[0], np.where(~tmask)[0]))

    rows, cm_store, topk_store = [], {}, {}
    for fs in ["BEST", "ALL", "TOP25"]:
        for sname, a, b in splits:
            if fs == "TOP25":
                cols = top_k_features(X_all.iloc[a], y.iloc[a])
                topk_store[sname] = cols
                Xa, Xb = X_all.iloc[a][cols], X_all.iloc[b][cols]
            else:
                X = X_best if fs == "BEST" else X_all
                Xa, Xb = X.iloc[a], X.iloc[b]
            res, preds = run_split(Xa, y.iloc[a], Xb, y.iloc[b])
            for e, m in res.items():
                rows.append({"features": fs, "split": sname, "experiment": e, **m})
                if sname.startswith("cv"):
                    cm_store.setdefault((fs, e), [[], []])
                    cm_store[(fs, e)][0].extend(y.iloc[b].values)
                    cm_store[(fs, e)][1].extend(preds[e])
            log(f"{fs:5s} {sname:8s} done | " + "  ".join(f"{e}:{res[e]['crop_acc']:.3f}" for e in res))
            pd.DataFrame(rows).to_csv(os.path.join(HERE, "results_all_splits.csv"), index=False)

    R = pd.DataFrame(rows)
    cv = R[R.split.str.startswith("cv")]
    metr = ["group_acc", "crop_acc", "crop_top2", "crop_macro_f1", "train_crop_acc", "nodes"]
    summ = cv.groupby(["features", "experiment"])[metr].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    temp = R[R.split == "temporal"].set_index(["features", "experiment"])[["group_acc", "crop_acc", "crop_top2"]]
    temp.columns = ["temporal_" + c for c in temp.columns]
    summ = summ.join(temp).reset_index()
    summ["overfit_gap"] = summ.train_crop_acc_mean - summ.crop_acc_mean
    summ["description"] = summ.experiment.map(lambda e: EXPS[e][2])
    summ.to_csv(os.path.join(HERE, "results_summary.csv"), index=False)
    with open(os.path.join(HERE, "top25_features.json"), "w") as f:
        json.dump(topk_store, f, indent=1)

    # per-class reports and confusion matrices (cross-validated, BEST features)
    with open(os.path.join(HERE, "classification_reports_BEST.txt"), "w") as f:
        for e in EXPS:
            t, p = cm_store[("BEST", e)]
            f.write(f"===== {e}: {EXPS[e][2]} (BEST features, 5-fold CV) =====\n")
            f.write(classification_report(t, p, labels=CROPS, digits=3) + "\n")
    fig, axs = plt.subplots(2, 3, figsize=(24, 16))
    for ax, e in zip(axs.flat, EXPS):
        t, p = cm_store[("BEST", e)]
        cm = confusion_matrix(t, p, labels=CROPS, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CROPS))); ax.set_xticklabels(CROPS, rotation=90, fontsize=8)
        ax.set_yticks(range(len(CROPS))); ax.set_yticklabels(CROPS, fontsize=8)
        for i in range(len(CROPS)):
            ax.text(i, i, f"{cm[i, i]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cm[i, i] > 0.5 else "#191919")
        acc = summ[(summ.features == "BEST") & (summ.experiment == e)].crop_acc_mean.iloc[0]
        ax.set_title(f"{e}: {EXPS[e][2]}\ncrop accuracy {acc:.1%}", fontsize=11, loc="left")
        ax.set_xlabel("Predicted crop", fontsize=9); ax.set_ylabel("True crop", fontsize=9)
        b = np.cumsum([len(GROUPS[g]) for g in GNAMES])[:-1] - 0.5
        for v in b:
            ax.axhline(v, color="#666666", lw=0.6); ax.axvline(v, color="#666666", lw=0.6)
    fig.suptitle("Confusion matrices (row-normalised, 5-fold CV, BEST features). Lines separate the 6 groups.",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(HERE, "confusion_matrices_BEST.png"), dpi=130)
    log("finished; results in results_summary.csv")
    pd.set_option("display.width", 250)
    print(summ[["features", "experiment", "group_acc_mean", "crop_acc_mean", "crop_acc_std", "crop_top2_mean",
                "crop_macro_f1_mean", "train_crop_acc_mean", "overfit_gap", "nodes_mean",
                "temporal_group_acc", "temporal_crop_acc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
