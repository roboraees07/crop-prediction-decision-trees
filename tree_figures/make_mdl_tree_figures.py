"""
Tree figures for the MDL post-pruned trees (course ch.3 slides 23 and 25), trained on all 22,597 cleaned fields.

Every single binary tree of the experiments is grown to full size and then post-pruned by subtree
replacement with the MDL cost (same code as experiments/run_pruning_roc.py):
  6 group trees (Exp01, Exp02), 18 within-group crop trees (Exp01, Exp03), 18 flat crop trees (Exp05).
Random forests are not pruned, so their figures are unchanged (see the original tree_figures).

Output (folder mdl_pruned/):
  ExpXX_mdl_trees.pdf          complete MDL-pruned trees of that experiment (vector, zoom in)
  png/group_trees/             complete tree PNGs
  png/crop_trees_in_group/
  png/crop_trees_flat/
  png/top3/                    top 3 levels of every tree, for slides
  rules/                       every pruned tree as IF-THEN rules
  mdl_tree_sizes.csv           nodes / leaves / depth: full tree vs MDL-pruned vs pre-pruned (PRE)
Run:  python make_mdl_tree_figures.py
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import run_experiments as rx
import run_pruning_roc as pr                      # node_class_weights, subtree_replacement (MDL)
import make_tree_figures as mf                    # fit_binary_tree (PRE), safe, cover

OUT = os.path.join(HERE, "mdl_pruned")
INK = "#191919"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)


# ------------------------------------------------------------------ size of a pruned tree (reachable part only)
def shape(t):
    L, R = t.tree_.children_left, t.tree_.children_right
    st, nodes, leaves, depth = [(0, 0)], 0, 0, 0
    while st:
        n, d = st.pop(); nodes += 1; depth = max(depth, d)
        if L[n] == -1:
            leaves += 1
        else:
            st += [(L[n], d + 1), (R[n], d + 1)]
    return nodes, leaves, depth


def mdl_tree(X, y, cls, feat_bits):
    yb = (y == cls).astype(int).values
    w = compute_sample_weight("balanced", yb)
    full = DecisionTreeClassifier(class_weight="balanced", random_state=rx.SEED).fit(X, yb)
    C = pr.node_class_weights(full, X, yb, w)
    return full, pr.subtree_replacement(full, C, "mdl", feat_bits=feat_bits, n_train=len(X))


# ------------------------------------------------------------------ drawing
def save_png(fig, png):
    os.makedirs(os.path.dirname(png), exist_ok=True)
    w, h = fig.get_size_inches()
    fig.savefig(png, dpi=min(110, 18000 / max(w, h)), facecolor="white")


def full_tree_page(pdf, tree, feats, positive, title, png):
    nodes, leaves, depth = shape(tree)
    w = min(max(14, leaves * 1.05), 195)
    h = min(max(8, (depth + 1) * 1.55), 60)
    fs = 7 if leaves * 1.05 <= 195 else max(3, int(7 * 195 / (leaves * 1.05)))
    fig, ax = plt.subplots(figsize=(w, h))
    plot_tree(tree, feature_names=feats, class_names=["other", positive], filled=True, rounded=True,
              impurity=False, proportion=True, precision=2, fontsize=fs, ax=ax)
    ax.set_title(f"{title}\nMDL post-pruned (subtree replacement): {nodes} nodes, depth {depth}, {leaves} leaves",
                 loc="left", fontsize=16, color=INK, pad=14)
    pdf.savefig(fig); save_png(fig, png); plt.close(fig)


def top_png(tree, feats, positive, title, path):
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, feature_names=feats, class_names=["other", positive], filled=True, rounded=True,
              impurity=False, proportion=True, precision=2, fontsize=9, max_depth=3, ax=ax)
    ax.set_title(title + "  (top 3 levels; full tree in the PDF)", loc="left", fontsize=14, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    with open(os.devnull, "w") as f:
        old, sys.stdout = sys.stdout, f
        df = rx.clean(rx.DATA)
        sys.stdout = old
    X = rx.design(df, rx.BEST_NUM)
    feats = list(X.columns)
    y, g = df.label, df.label.map(rx.C2G)
    log(f"data: {len(df)} fields, {len(feats)} features")

    def bits(Xs):
        return np.log2(Xs.shape[1]) + np.log2(np.maximum(2, Xs.nunique().values))

    comps = {"group": {}, "crop_in_group": {}, "crop_flat": {}}      # name -> (full, mdl, pre)
    fb = bits(X)
    for grp in rx.GNAMES:
        comps["group"][grp] = (*mdl_tree(X, g, grp, fb), mf.fit_binary_tree(X, g, grp))
    log("group trees done")
    for grp in rx.GNAMES:
        m = (g == grp).values
        Xg, yg = X[m], y[m]
        fbg = bits(Xg)
        for c in rx.GROUPS[grp]:
            comps["crop_in_group"][c] = (*mdl_tree(Xg, yg, c, fbg), mf.fit_binary_tree(Xg, yg, c))
    log("within-group crop trees done")
    for c in rx.CROPS:
        comps["crop_flat"][c] = (*mdl_tree(X, y, c, fb), mf.fit_binary_tree(X, y, c))
    log("flat crop trees done")

    # sizes table
    rows = []
    for comp, d in comps.items():
        for k, (full, mdl, pre) in d.items():
            fn, fl, fd = shape(full); mn, ml, md = shape(mdl); pn, pl, pd_ = shape(pre)
            rows.append({"component": comp, "class": k, "full_nodes": fn, "full_depth": fd,
                         "mdl_nodes": mn, "mdl_leaves": ml, "mdl_depth": md,
                         "mdl_nodes_removed_pct": round(100 * (1 - mn / fn), 1),
                         "pre_nodes": pn, "pre_depth": pd_})
    sizes = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    sizes.to_csv(os.path.join(OUT, "mdl_tree_sizes.csv"), index=False)

    # rules + top-3 PNGs
    labels = {"group": "Group tree", "crop_in_group": "Crop tree (within group)", "crop_flat": "Crop tree (flat)"}
    os.makedirs(os.path.join(OUT, "rules"), exist_ok=True); os.makedirs(os.path.join(OUT, "png", "top3"), exist_ok=True)
    for comp, d in comps.items():
        for k, (_, t, _) in d.items():
            n, l, dp = shape(t)
            with open(os.path.join(OUT, "rules", f"{comp}__{mf.safe(k)}.txt"), "w") as f:
                f.write(f"{labels[comp]}: '{k}' vs rest | MDL post-pruned: {n} nodes, {l} leaves, depth {dp}\n"
                        f"class 1 = {k}, class 0 = other\n\n")
                f.write(export_text(t, feature_names=feats, decimals=2, max_depth=200))
            top_png(t, feats, k, f"{labels[comp]}, MDL-pruned: {k} vs rest ({n} nodes, depth {dp})",
                    os.path.join(OUT, "png", "top3", f"{comp}__{mf.safe(k)}.png"))
    log("rules and top-3 PNGs written")
    if os.environ.get("RULES_ONLY"):
        return

    # complete trees: PNG per tree (one folder per component) + one PDF per experiment
    PNG = {"group": "group_trees", "crop_in_group": "crop_trees_in_group", "crop_flat": "crop_trees_flat"}

    def pages(pdf, comp):
        for i, (k, (_, t, _)) in enumerate(comps[comp].items(), 1):
            if comp == "group":
                title, name = f"Group tree: '{k}' vs other groups", f"{i}_{mf.safe(k)}"
            elif comp == "crop_in_group":
                grp = rx.C2G[k]
                title = f"Crop tree inside '{grp}': '{k}' vs the other {len(rx.GROUPS[grp]) - 1} crops of the group"
                name = f"{mf.safe(grp)}__{k}"
            else:
                title, name = f"Flat crop tree: '{k}' vs the other 17 crops", f"{i:02d}_{k}"
            full_tree_page(pdf, t, feats, k, title, os.path.join(OUT, "png", PNG[comp], name + ".png"))

    plans = {"Exp01": ["group", "crop_in_group"], "Exp02": ["group"], "Exp03": ["crop_in_group"], "Exp05": ["crop_flat"]}
    notes = {"Exp02": "Crop step is a random forest per group (not pruned; see the original Exp02_trees.pdf).",
             "Exp03": "Group step is a random forest (not pruned; see the original Exp03_trees.pdf)."}
    done = {}
    for exp, cs in plans.items():
        with PdfPages(os.path.join(OUT, f"{exp}_mdl_trees.pdf")) as pdf:
            mf.cover(pdf, exp + " (MDL post-pruned trees)", rx.EXPS[exp][2],
                     [f"{len(comps[c])} {labels[c].lower()}s" for c in cs] + [notes.get(exp, ""), "",
                      "Each tree: grown to full size, then pruned bottom-up by subtree replacement:",
                      "a subtree becomes a leaf when Cost(Data|Model) + Cost(Model) in bits does not increase.",
                      "Trained on all 22,597 cleaned fields, BEST features (83).",
                      "Tree boxes: split rule, share of samples, class proportions [other, class]; colour = majority class."])
            for c in cs:
                if c in done:                       # reuse: draw PDF pages only, PNG already written
                    for k, (_, t, _) in comps[c].items():
                        nodes, leaves, depth = shape(t)
                        w = min(max(14, leaves * 1.05), 195); h = min(max(8, (depth + 1) * 1.55), 60)
                        fs = 7 if leaves * 1.05 <= 195 else max(3, int(7 * 195 / (leaves * 1.05)))
                        fig, ax = plt.subplots(figsize=(w, h))
                        plot_tree(t, feature_names=feats, class_names=["other", k], filled=True, rounded=True,
                                  impurity=False, proportion=True, precision=2, fontsize=fs, ax=ax)
                        ax.set_title(f"{labels[c]}: '{k}' vs rest\nMDL post-pruned: {nodes} nodes, depth {depth}, "
                                     f"{leaves} leaves", loc="left", fontsize=16, color=INK, pad=14)
                        pdf.savefig(fig); plt.close(fig)
                else:
                    pages(pdf, c); done[c] = True
        log(f"{exp}_mdl_trees.pdf written")

    pd.set_option("display.width", 200)
    print(sizes.to_string(index=False))
    print("\ntotals:", sizes.groupby("component")[["full_nodes", "mdl_nodes", "pre_nodes"]].sum().to_string())


if __name__ == "__main__":
    main()
