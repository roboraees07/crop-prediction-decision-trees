"""
Course-based model selection and assessment for the six experiments (BEST features)
=====================================================================================
Pruning variants for every decision tree (course ch.3, slides 20-26):
  FULL      fully grown tree (no pruning)                         -> reference for overfitting
  PRE       pre-pruning: max_depth / min_samples_leaf tuned by 3-fold CV (as in run_experiments.py)
  PESS_0.5  post-pruning by subtree replacement, pessimistic error, Omega = 0.5 (slide 26)
  PESS_1    post-pruning by subtree replacement, pessimistic error, Omega = 1   (slide 21)
  MDL       post-pruning by subtree replacement, Minimum Description Length (slide 23), alpha = 1

  Pessimistic error (slide 20):  e_gen(T) = ( err(T) + Omega * k ) / N_train,   k = number of leaves
  MDL (slide 23):  Cost(Model,Data) = Cost(Data|Model) + alpha * Cost(Model), in bits
      Cost(Data|Model) = errors * log2(N_train)                     (encodes each misclassified record)
      Cost(Model)      = per node 1 bit (leaf / internal)
                         + internal node: log2(#attributes) + log2(#distinct values of the split attribute)
                         + leaf: log2(#classes)
  Subtree replacement (slide 25): grow the full tree, visit nodes bottom-up, replace a subtree by a leaf
  (majority class) when the estimated generalisation error does not get worse.
  Errors are counted with the same balanced class weights the trees are trained with.

Model assessment (slides 44-52): one-vs-rest ROC curves (TPR vs FPR) for every crop and every group,
macro-average ROC and AUC, computed from the models' continuous outputs (class probabilities).

Run:  python run_pruning_roc.py      -> results in ./pruning_roc/
"""
import os, sys, copy, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiments as rx

OUT = os.path.join(HERE, "pruning_roc")
os.makedirs(OUT, exist_ok=True)
SEED = rx.SEED
VARIANTS = ["FULL", "PRE", "PESS_0.5", "PESS_1", "MDL"]
VLABEL = {"FULL": "Full tree (no pruning)", "PRE": "Pre-pruning (depth/leaf limits)",
          "PESS_0.5": "Post-pruning, pessimistic error (Ω=0.5)", "PESS_1": "Post-pruning, pessimistic error (Ω=1)",
          "MDL": "Post-pruning, MDL"}
# validated categorical palette (slots 1-6, fixed order)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


# ------------------------------------------------------------------------------- pruning (course methods)
def node_class_weights(tree, X, yb, w):
    """Weighted class counts of the training records reaching every node."""
    P = tree.decision_path(X)
    C = np.zeros((tree.tree_.node_count, 2))
    for k in (0, 1):
        m = yb == k
        C[:, k] = P[m].T.dot(w[m])
    return C


def n_nodes(t):
    L, R = t.tree_.children_left, t.tree_.children_right
    st, c = [0], 0
    while st:
        n = st.pop(); c += 1
        if L[n] != -1:
            st += [L[n], R[n]]
    return c


def subtree_replacement(tree, C, rule, omega=None, feat_bits=None, n_train=None):
    """Bottom-up subtree replacement using the pessimistic error or MDL cost."""
    t = copy.deepcopy(tree)
    T = t.tree_
    L, R, F = T.children_left, T.children_right, T.feature        # views on the tree arrays (writable)
    err = C.sum(1) - C.max(1)                                      # errors if the node were a leaf
    log_n = np.log2(n_train) if n_train else None

    def leaf_cost(n):
        if rule == "pess":
            return err[n] + omega                                  # (errors + Omega * 1 leaf); /N cancels
        return err[n] * log_n + 1 + 1.0                            # MDL: error bits + node bit + log2(2 classes)

    def visit(n):
        if L[n] == -1:
            return leaf_cost(n)
        cost = visit(L[n]) + visit(R[n])
        if rule == "mdl":
            cost += 1 + feat_bits[F[n]]                            # node bit + split-condition bits
        as_leaf = leaf_cost(n)
        if as_leaf <= cost:                                        # not worse -> replace subtree by a leaf
            L[n] = -1; R[n] = -1
            F[n] = -2; T.threshold[n] = -2.0                       # mark as leaf (TREE_UNDEFINED) for exporters
            return as_leaf
        return cost

    visit(0)
    return t


def ovr_tree_variants(Xa, ya, Xbs, classes):
    """One binary tree per class, in every pruning variant. Returns {variant: ([P per X], nodes)}."""
    feat_bits = np.log2(Xa.shape[1]) + np.log2(np.maximum(2, Xa.nunique().values))
    S = {v: [np.zeros((len(X), len(classes))) for X in Xbs] for v in VARIANTS}
    nodes = dict.fromkeys(VARIANTS, 0)
    for i, c in enumerate(classes):
        yb = (ya == c).astype(int).values
        w = compute_sample_weight("balanced", yb)
        full = DecisionTreeClassifier(class_weight="balanced", random_state=SEED).fit(Xa, yb)
        C = node_class_weights(full, Xa, yb, w)
        models = {
            "FULL": full,
            "PRE": GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), rx.GRID,
                                cv=3, scoring="neg_brier_score", n_jobs=-1).fit(Xa, yb).best_estimator_,
            "PESS_0.5": subtree_replacement(full, C, "pess", omega=0.5),
            "PESS_1": subtree_replacement(full, C, "pess", omega=1.0),
            "MDL": subtree_replacement(full, C, "mdl", feat_bits=feat_bits, n_train=len(Xa)),
        }
        for v, t in models.items():
            nodes[v] += n_nodes(t)
            for s, X in zip(S[v], Xbs):
                s[:, i] = t.predict_proba(X)[:, 1]
    return {v: ([(s + 1e-9) / (s + 1e-9).sum(1, keepdims=True) for s in S[v]], nodes[v]) for v in VARIANTS}


def within_group_tree_variants(Xa, ya, Xbs):
    out = {v: [np.zeros((len(X), len(rx.CROPS))) for X in Xbs] for v in VARIANTS}
    nodes = dict.fromkeys(VARIANTS, 0)
    for g in rx.GNAMES:
        m = (ya.map(rx.C2G) == g).values
        res = ovr_tree_variants(Xa[m], ya[m], Xbs, rx.GROUPS[g])
        cols = [rx.CROPS.index(c) for c in rx.GROUPS[g]]
        for v, (Ps, n) in res.items():
            nodes[v] += n
            for o, P in zip(out[v], Ps):
                o[:, cols] = P
    return {v: (out[v], nodes[v]) for v in VARIANTS}


# ------------------------------------------------------------------------------- configurations
CONFIGS = []                                     # (experiment, variant, group component, crop component)
for v in VARIANTS:
    CONFIGS += [("Exp01", v, "G_tree", "C_tree"), ("Exp02", v, "G_tree", "C_rf"),
                ("Exp03", v, "G_rf", "C_tree"), ("Exp05", v, None, "F_tree")]
CONFIGS += [("Exp04", "RF", "G_rf", "C_rf"), ("Exp06", "RF", None, "F_rf")]


def group_from_crops(P):
    return np.column_stack([P[:, rx.COL_GROUP == gi].sum(1) for gi in range(len(rx.GNAMES))])


def macro_auc(y_labels, P, classes):
    Y = np.column_stack([(y_labels == c).astype(int) for c in classes])
    return roc_auc_score(Y, P, average="macro")


def run_split(Xa, ya, Xb, yb):
    Xbs = [Xa, Xb]
    ga = ya.map(rx.C2G)
    comp = {"G_tree": ovr_tree_variants(Xa, ga, Xbs, rx.GNAMES)}
    log("    group trees (5 variants) done")
    comp["C_tree"] = within_group_tree_variants(Xa, ya, Xbs)
    log("    within-group crop trees (5 variants) done")
    comp["F_tree"] = ovr_tree_variants(Xa, ya, Xbs, rx.CROPS)
    log("    flat crop trees (5 variants) done")
    comp["G_rf"] = rx.forest(Xa, ga, Xbs, rx.GNAMES)
    comp["C_rf"] = rx.within_group("rf", Xa, ya, Xbs)
    comp["F_rf"] = rx.forest(Xa, ya, Xbs, rx.CROPS)
    log("    forests done")

    def get(name, v):
        c = comp[name]
        return c[v] if isinstance(c, dict) else c

    res, probs = {}, {}
    for e, v, gk, ck in CONFIGS:
        if gk is None:
            (Ptr, Pte), nodes = get(ck, v)
            Gtr, Gte = group_from_crops(Ptr), group_from_crops(Pte)
        else:
            (Gtr, Gte), ng = get(gk, v)
            (Qtr, Qte), nc = get(ck, v)
            Ptr, Pte, nodes = Gtr[:, rx.COL_GROUP] * Qtr, Gte[:, rx.COL_GROUP] * Qte, ng + nc
        mte, _ = rx.metrics(Pte, yb, Gte)
        mtr, _ = rx.metrics(Ptr, ya, Gtr)
        mte.update({"train_crop_acc": mtr["crop_acc"], "nodes": nodes,
                    "crop_auc": macro_auc(yb.values, Pte, rx.CROPS),
                    "group_auc": macro_auc(yb.map(rx.C2G).values, Gte, rx.GNAMES)})
        res[(e, v)] = mte
        probs[(e, v)] = (Pte, Gte)
    return res, probs


# ------------------------------------------------------------------------------- ROC plotting
FPR_GRID = np.linspace(0, 1, 501)


def roc_points(y_bin, score):
    fpr, tpr, _ = roc_curve(y_bin, score)
    return fpr, tpr


def macro_roc(y_labels, P, classes):
    tprs = []
    for i, c in enumerate(classes):
        f, t = roc_points((y_labels == c).astype(int), P[:, i])
        tprs.append(np.interp(FPR_GRID, f, t))
    return np.mean(tprs, 0)


def style(ax, small=False):
    ax.plot([0, 1], [0, 1], linestyle=(0, (4, 3)), color="#c2c2c2", linewidth=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if not small:
        ax.set_xlabel("False positive rate (FPR)", color=INK2); ax.set_ylabel("True positive rate (TPR)", color=INK2)


def plot_all(y, oof, summ, best):
    yv = y.values
    gv = y.map(rx.C2G).values
    exps = ["Exp01", "Exp02", "Exp03", "Exp04", "Exp05", "Exp06"]
    keys = [(e, best[e]) for e in exps]

    def lab(e, v, auc):
        tag = "" if v == "RF" else f", {v}"
        return f"{e}{tag}  (AUC {auc:.3f})"

    # 1. macro-average ROC (crops) + (groups)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, level in zip(axs, ["crop", "group"]):
        for i, k in enumerate(keys):
            P, G = oof[k]
            if level == "crop":
                tpr = macro_roc(yv, P, rx.CROPS); auc = macro_auc(yv, P, rx.CROPS)
            else:
                tpr = macro_roc(gv, G, rx.GNAMES); auc = macro_auc(gv, G, rx.GNAMES)
            ax.plot(FPR_GRID, tpr, color=COLORS[i], linewidth=2, label=lab(*k, auc))
        style(ax)
        ax.set_title(f"Macro-average ROC: {'18 crops' if level == 'crop' else '6 groups'}", loc="left",
                     fontsize=12.5, fontweight="bold", color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
        ins = ax.inset_axes([0.42, 0.42, 0.33, 0.33])             # zoom on the top-left corner
        for i, k in enumerate(keys):
            P, G = oof[k]
            tpr = macro_roc(yv, P, rx.CROPS) if level == "crop" else macro_roc(gv, G, rx.GNAMES)
            ins.plot(FPR_GRID, tpr, color=COLORS[i], linewidth=1.6)
        ins.set_xlim(0, 0.15); ins.set_ylim(0.7, 1.0); ins.grid(True, color=GRID, linewidth=0.5)
        ins.tick_params(labelsize=7.5, colors=INK2); ins.set_title("zoom: FPR 0-0.15", fontsize=8, color=INK2)
    fig.suptitle("ROC curves of the six experiments (pooled 5-fold CV predictions; each experiment with its best "
                 "pruning variant)", x=0.01, ha="left", fontsize=13.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, "roc_macro_experiments.png"), dpi=150)
    plt.close(fig)

    # 2. pruning effect on ROC for the tree experiments
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.8))
    for ax, e in zip(axs, ["Exp01", "Exp02", "Exp03", "Exp05"]):
        for i, v in enumerate(VARIANTS):
            P, _ = oof[(e, v)]
            ax.plot(FPR_GRID, macro_roc(yv, P, rx.CROPS), color=COLORS[i], linewidth=2,
                    label=f"{v}  (AUC {macro_auc(yv, P, rx.CROPS):.3f})")
        style(ax)
        ax.set_title(f"{e}: {rx.EXPS[e][2]}", loc="left", fontsize=10.5, fontweight="bold", color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=8.8, labelcolor=INK)
    fig.suptitle("Effect of pruning on the macro-average crop ROC curve (Exp04 and Exp06 use only random forests)",
                 x=0.01, ha="left", fontsize=13.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "roc_pruning_variants.png"), dpi=150)
    plt.close(fig)

    # 3. per-crop ROC, small multiples
    fig, axs = plt.subplots(6, 3, figsize=(15, 27))
    for ax, c in zip(axs.flat, rx.CROPS):
        ci = rx.CROPS.index(c)
        for i, k in enumerate(keys):
            P, _ = oof[k]
            f, t = roc_points((yv == c).astype(int), P[:, ci])
            a = roc_auc_score((yv == c).astype(int), P[:, ci])
            ax.plot(f, t, color=COLORS[i], linewidth=1.8, label=f"{k[0]}  {a:.3f}")
        style(ax, small=True)
        ax.set_title(f"{c}  ({rx.C2G[c]})", loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK, title="AUC", title_fontsize=8)
    fig.suptitle("One-vs-rest ROC curve of every crop (x = FPR, y = TPR), six experiments", x=0.01, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(os.path.join(OUT, "roc_per_crop.png"), dpi=120)
    plt.close(fig)

    # 4. per-group ROC
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    for ax, g in zip(axs.flat, rx.GNAMES):
        gi = rx.GNAMES.index(g)
        for i, k in enumerate(keys):
            _, G = oof[k]
            f, t = roc_points((gv == g).astype(int), G[:, gi])
            a = roc_auc_score((gv == g).astype(int), G[:, gi])
            ax.plot(f, t, color=COLORS[i], linewidth=1.8, label=f"{k[0]}  {a:.3f}")
        style(ax, small=True)
        ax.set_title(g, loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK, title="AUC", title_fontsize=8.5)
    fig.suptitle("One-vs-rest ROC curve of every group (x = FPR, y = TPR), six experiments", x=0.01, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, "roc_per_group.png"), dpi=130)
    plt.close(fig)

    # 5. Occam's razor: model size vs accuracy for every variant
    cv = summ
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for i, e in enumerate(["Exp01", "Exp02", "Exp03", "Exp04", "Exp05", "Exp06"]):
        d = cv[cv.experiment == e].sort_values("nodes_mean")
        ax.plot(d.nodes_mean, d.crop_acc_mean * 100, color=COLORS[i], linewidth=1.5, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=e)
        for _, r in d.iterrows():
            ax.annotate(r.variant, (r.nodes_mean, r.crop_acc_mean * 100), xytext=(5, 4),
                        textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("Model size: total tree nodes (log scale)", color=INK2)
    ax.set_ylabel("Crop accuracy, 5-fold CV (%)", color=INK2)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK, loc="lower right")
    ax.set_title("Model complexity vs accuracy (Occam's razor): every experiment and pruning variant",
                 loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "size_vs_accuracy.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------- main
def main():
    with open(os.devnull, "w") as f:
        old, sys.stdout = sys.stdout, f
        df = rx.clean(rx.DATA)
        sys.stdout = old
    if os.environ.get("QUICK"):                                   # smoke test on a small sample
        global OUT
        df = df.groupby("label").sample(120, random_state=SEED).reset_index(drop=True)
        OUT = os.path.join(HERE, "pruning_roc_quicktest"); os.makedirs(OUT, exist_ok=True)
    X = rx.design(df, rx.BEST_NUM)
    y = df.label
    log(f"{len(df)} fields, {X.shape[1]} features (BEST); {len(CONFIGS)} configurations per split")
    splits = [(f"cv{i + 1}", a, b) for i, (a, b) in
              enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))]
    tm = (df.year < 2023).values
    splits.append(("temporal", np.where(tm)[0], np.where(~tm)[0]))

    rows = []
    oof = {k[:2]: [np.zeros((len(df), len(rx.CROPS))), np.zeros((len(df), len(rx.GNAMES)))] for k in CONFIGS}
    for sname, a, b in splits:
        log(f"split {sname}")
        res, probs = run_split(X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b])
        for (e, v), m in res.items():
            rows.append({"split": sname, "experiment": e, "variant": v, **m})
            if sname.startswith("cv"):
                oof[(e, v)][0][b] = probs[(e, v)][0]
                oof[(e, v)][1][b] = probs[(e, v)][1]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_all_splits.csv"), index=False)
        best_line = "  ".join(f"{e}/{v}:{res[(e, v)]['crop_acc']:.3f}" for e, v, *_ in CONFIGS if v in ("PESS_0.5", "RF"))
        log(f"split {sname} done | {best_line}")

    R = pd.DataFrame(rows)
    cv = R[R.split.str.startswith("cv")]
    metr = ["group_acc", "crop_acc", "crop_top2", "crop_macro_f1", "crop_auc", "group_auc", "train_crop_acc", "nodes"]
    summ = cv.groupby(["experiment", "variant"])[metr].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    tmp = R[R.split == "temporal"].set_index(["experiment", "variant"])[["group_acc", "crop_acc", "crop_auc"]]
    tmp.columns = ["temporal_" + c for c in tmp.columns]
    summ = summ.join(tmp).reset_index()
    summ["overfit_gap"] = summ.train_crop_acc_mean - summ.crop_acc_mean
    summ.to_csv(os.path.join(OUT, "results_summary.csv"), index=False)

    best = summ.loc[summ.groupby("experiment").crop_acc_mean.idxmax()].set_index("experiment").variant.to_dict()
    plot_all(y, {k: tuple(v) for k, v in oof.items()}, summ, best)

    # per-crop AUC table (pooled CV predictions, best variant per experiment)
    tab = {}
    for e, v in best.items():
        P = oof[(e, v)][0]
        tab[f"{e} ({v})"] = [roc_auc_score((y.values == c).astype(int), P[:, i]) for i, c in enumerate(rx.CROPS)]
    pd.DataFrame(tab, index=rx.CROPS).round(4).to_csv(os.path.join(OUT, "auc_per_crop.csv"))
    log("finished")
    pd.set_option("display.width", 250)
    print(summ[["experiment", "variant", "group_acc_mean", "crop_acc_mean", "crop_acc_std", "crop_auc_mean",
                "group_auc_mean", "train_crop_acc_mean", "overfit_gap", "nodes_mean", "temporal_crop_acc",
                "temporal_crop_auc"]].round(3).to_string(index=False))
    print("\nbest variant per experiment:", best)


if __name__ == "__main__":
    main()
