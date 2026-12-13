"""
Tree figures for the six experiments (BEST features, models trained on all 22,597 cleaned fields).

Output (this folder):
  ExpXX_trees.pdf      one page per tree, COMPLETE tree (vector PDF: zoom in to read deep levels)
                       forests: summary page with a sample tree (top levels) + top-20 feature importances
  png/ExpXX/           PNG of every page of that experiment: COMPLETE trees and forest summaries
  png/top3/            top 3 levels of every single tree, for slides
  rules/               every single tree written out as IF-THEN rules (sklearn export_text)
  model_sizes.csv      nodes / depth / leaves of every component

Single trees use the same settings as run_experiments.py: one binary tree per class (class vs rest),
class_weight='balanced', depth and min leaf size tuned on the Brier score with 3-fold CV.
Run:  python make_tree_figures.py
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import run_experiments as rx                     # same cleaning, features, groups, grid and seed

OUT_PNG, OUT_RULES = os.path.join(HERE, "png", "top3"), os.path.join(HERE, "rules")
os.makedirs(OUT_PNG, exist_ok=True); os.makedirs(OUT_RULES, exist_ok=True)
INK, INK2, BLUE = "#191919", "#666666", "#257de0"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)


def safe(s):
    return s.lower().replace(" & ", "_").replace(" ", "_")


# ------------------------------------------------------------------------------------------ fitting
def fit_binary_tree(X, y, cls):
    yb = (y == cls).astype(int)
    g = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=rx.SEED), rx.GRID, cv=3,
                     scoring="neg_brier_score", n_jobs=-1).fit(X, yb)
    return g.best_estimator_


def fit_forest(X, y):
    return RandomForestClassifier(rx.N_TREES, n_jobs=-1, random_state=rx.SEED).fit(X, y)


# ------------------------------------------------------------------------------------------ drawing
def save_png(fig, png):
    if png:
        os.makedirs(os.path.dirname(png), exist_ok=True)
        w, h = fig.get_size_inches()
        fig.savefig(png, dpi=min(110, 18000 / max(w, h)), facecolor="white")


def full_tree_page(pdf, tree, feats, positive, title, subtitle, png=None):
    """Draw the COMPLETE tree on one page, sized to its number of leaves and depth (vector output)."""
    leaves, depth = tree.get_n_leaves(), tree.get_depth()
    w = min(max(14, leaves * 1.05), 195)               # PDF page limit is 200 inches
    h = min(max(8, (depth + 1) * 1.55), 60)
    fs = 7 if leaves * 1.05 <= 195 else max(3, int(7 * 195 / (leaves * 1.05)))
    fig, ax = plt.subplots(figsize=(w, h))
    plot_tree(tree, feature_names=feats, class_names=["other", positive], filled=True, rounded=True,
              impurity=False, proportion=True, precision=2, fontsize=fs, ax=ax)
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=16, color=INK, pad=14)
    pdf.savefig(fig); save_png(fig, png); plt.close(fig)


def top_png(tree, feats, positive, title, path):
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, feature_names=feats, class_names=["other", positive], filled=True, rounded=True,
              impurity=False, proportion=True, precision=2, fontsize=9, max_depth=3, ax=ax)
    ax.set_title(title + "  (top 3 levels; full tree in the PDF)", loc="left", fontsize=14, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def forest_page(pdf, rf, feats, title, subtitle, png=None):
    fig = plt.figure(figsize=(24, 13))
    ax1 = fig.add_axes([0.02, 0.05, 0.64, 0.80])
    ax2 = fig.add_axes([0.78, 0.07, 0.20, 0.78])
    plot_tree(rf.estimators_[0], feature_names=feats, class_names=[str(c) for c in rf.classes_], filled=True,
              rounded=True, impurity=False, proportion=True, precision=2, fontsize=8, max_depth=3, ax=ax1)
    ax1.set_title("Sample: tree #1 of the forest (top 3 levels)", loc="left", fontsize=12, color=INK2)
    imp = pd.Series(rf.feature_importances_, index=feats).nlargest(20)[::-1]
    ax2.barh(range(len(imp)), imp.values, color=BLUE, height=0.7)
    ax2.set_yticks(range(len(imp))); ax2.set_yticklabels(imp.index, fontsize=9, color=INK)
    ax2.set_xlabel("Mean decrease in impurity", color=INK2)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)
    ax2.set_title("Top-20 feature importances", loc="left", fontsize=12, color=INK2)
    nodes = sum(e.tree_.node_count for e in rf.estimators_)
    depth = np.mean([e.get_depth() for e in rf.estimators_])
    fig.suptitle(f"{title}\n{subtitle}   |   {len(rf.estimators_)} trees, {nodes:,} nodes in total, "
                 f"average depth {depth:.1f}   (a whole forest cannot be drawn readably)",
                 x=0.02, ha="left", fontsize=15, color=INK)
    pdf.savefig(fig); save_png(fig, png); plt.close(fig)


def cover(pdf, exp, desc, lines):
    fig = plt.figure(figsize=(14, 8.5))
    fig.text(0.06, 0.86, exp, fontsize=30, fontweight="bold", color=INK)
    fig.text(0.06, 0.79, desc, fontsize=17, color=INK2)
    for i, l in enumerate(lines):
        fig.text(0.06, 0.68 - i * 0.045, l, fontsize=12.5, color=INK)
    pdf.savefig(fig); plt.close(fig)


# ------------------------------------------------------------------------------------------ main
def main():
    with open(os.devnull, "w") as f:                  # silence rx.clean's log line
        old, sys.stdout = sys.stdout, f
        df = rx.clean(rx.DATA)
        sys.stdout = old
    X = rx.design(df, rx.BEST_NUM)
    feats = list(X.columns)
    y = df.label
    g = y.map(rx.C2G)
    log(f"data: {len(df)} fields, {len(feats)} features (BEST)")

    # components (trained once, shared between experiments exactly as in run_experiments.py)
    G_tree = {grp: fit_binary_tree(X, g, grp) for grp in rx.GNAMES}
    log("group trees fitted")
    C_tree = {}
    for grp in rx.GNAMES:
        m = (g == grp).values
        for c in rx.GROUPS[grp]:
            C_tree[c] = fit_binary_tree(X[m], y[m], c)
    log("within-group crop trees fitted")
    F_tree = {c: fit_binary_tree(X, y, c) for c in rx.CROPS}
    log("flat crop trees fitted")
    G_rf = fit_forest(X, g)
    C_rf = {grp: fit_forest(X[(g == grp).values], y[(g == grp).values]) for grp in rx.GNAMES}
    F_rf = fit_forest(X, y)
    log("forests fitted")

    # sizes table
    rows = []
    for name, d, kind in [("group tree", G_tree, "Tree per group"), ("crop tree (within group)", C_tree, "Tree per crop"),
                          ("crop tree (flat)", F_tree, "Tree per crop")]:
        for k, t in d.items():
            rows.append({"component": name, "class": k, "nodes": t.tree_.node_count, "leaves": t.get_n_leaves(),
                         "depth": t.get_depth(), "min_samples_leaf": t.min_samples_leaf})
    for k, rf in [("group forest", G_rf), ("flat crop forest", F_rf)] + [(f"crop forest: {gk}", v) for gk, v in C_rf.items()]:
        rows.append({"component": k, "class": "-", "nodes": sum(e.tree_.node_count for e in rf.estimators_),
                     "leaves": sum(e.get_n_leaves() for e in rf.estimators_),
                     "depth": round(np.mean([e.get_depth() for e in rf.estimators_]), 1), "min_samples_leaf": 1})
    sizes = pd.DataFrame(rows)
    sizes.to_csv(os.path.join(HERE, "model_sizes.csv"), index=False)

    # rules + slide PNGs for every single tree
    for prefix, d, label in [("group", G_tree, "Group tree"), ("crop_in_group", C_tree, "Crop tree (within group)"),
                             ("crop_flat", F_tree, "Crop tree (flat)")]:
        for k, t in d.items():
            with open(os.path.join(OUT_RULES, f"{prefix}__{safe(k)}.txt"), "w") as f:
                f.write(f"{label}: '{k}' vs rest  |  {t.tree_.node_count} nodes, depth {t.get_depth()}\n"
                        f"class 1 = {k}, class 0 = other\n\n")
                f.write(export_text(t, feature_names=feats, show_weights=False, decimals=2))
            top_png(t, feats, k, f"{label}: {k} vs rest ({t.tree_.node_count} nodes, depth {t.get_depth()})",
                    os.path.join(OUT_PNG, f"{prefix}__{safe(k)}.png"))
    log("rules and PNGs written")

    P = lambda exp, n: os.path.join(HERE, "png", exp, n + ".png")

    def group_pages(pdf, exp):
        for i, (grp, t) in enumerate(G_tree.items(), 1):
            full_tree_page(pdf, t, feats, grp, f"Group tree: '{grp}' vs other groups",
                           f"{t.tree_.node_count} nodes, depth {t.get_depth()}, {t.get_n_leaves()} leaves",
                           P(exp, f"1_group_tree_{i}_{safe(grp)}"))

    def crop_group_pages(pdf, exp):
        for grp in rx.GNAMES:
            for c in rx.GROUPS[grp]:
                t = C_tree[c]
                full_tree_page(pdf, t, feats, c, f"Crop tree inside '{grp}': '{c}' vs the other "
                               f"{len(rx.GROUPS[grp]) - 1} crops of the group",
                               f"{t.tree_.node_count} nodes, depth {t.get_depth()}, {t.get_n_leaves()} leaves",
                               P(exp, f"2_crop_tree_{safe(grp)}__{c}"))

    def crop_forest_pages(pdf, exp):
        for i, grp in enumerate(rx.GNAMES, 1):
            forest_page(pdf, C_rf[grp], feats, f"Crop forest inside '{grp}'", ", ".join(rx.GROUPS[grp]),
                        P(exp, f"2_crop_forest_{i}_{safe(grp)}"))

    plans = {
        "Exp01": (["Group step: 6 binary trees (one per group)", "Crop step: 18 binary trees (one per crop, inside its group)"],
                  [group_pages, crop_group_pages]),
        "Exp02": (["Group step: 6 binary trees (one per group)", "Crop step: 6 random forests (one per group)"],
                  [group_pages, crop_forest_pages]),
        "Exp03": (["Group step: 1 random forest (6 groups)", "Crop step: 18 binary trees (one per crop, inside its group)"],
                  [lambda p, e: forest_page(p, G_rf, feats, "Group forest", "predicts the 6 groups", P(e, "1_group_forest")), crop_group_pages]),
        "Exp04": (["Group step: 1 random forest (6 groups)", "Crop step: 6 random forests (one per group)"],
                  [lambda p, e: forest_page(p, G_rf, feats, "Group forest", "predicts the 6 groups", P(e, "1_group_forest")), crop_forest_pages]),
        "Exp05": (["No group step", "Crop step: 18 binary trees (one per crop, all 18 crops)"],
                  [lambda p, e: [full_tree_page(p, F_tree[c], feats, c, f"Flat crop tree: '{c}' vs the other 17 crops",
                                                f"{F_tree[c].tree_.node_count} nodes, depth {F_tree[c].get_depth()}, "
                                                f"{F_tree[c].get_n_leaves()} leaves", P(e, f"crop_tree_{i:02d}_{c}"))
                                 for i, c in enumerate(rx.CROPS, 1)]]),
        "Exp06": (["No group step", "Crop step: 1 random forest (18 crops)"],
                  [lambda p, e: forest_page(p, F_rf, feats, "Flat crop forest", "predicts the 18 crops", P(e, "crop_forest"))]),
    }
    for exp, (lines, makers) in plans.items():
        with PdfPages(os.path.join(HERE, f"{exp}_trees.pdf")) as pdf:
            cover(pdf, exp, rx.EXPS[exp][2], lines + ["", "Trained on all 22,597 cleaned fields, BEST features (83).",
                  "Tree boxes: split rule, share of samples, class proportions [other, class]; colour = majority class.",
                  "Zoom in to read deep levels: pages are vector graphics."])
            for mk in makers:
                mk(pdf, exp)
        log(f"{exp}_trees.pdf written")
    print(sizes.to_string(index=False))


if __name__ == "__main__":
    main()
