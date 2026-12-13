"""Clustering graphs for gee_crops_v2_2021_2023.csv

Produces (in this folder):
  1. clusters_pca.png         - every field projected onto 2 principal components, coloured by crop group
  2. clusters_tsne.png        - t-SNE map of a stratified sample of fields, coloured by crop group
  3. crop_dendrogram.png      - hierarchical clustering of the 18 crops (Ward), branches coloured by group
  4. choosing_k.png           - silhouette and group accuracy for 2..10 groups (two panels, one axis each)
Run:  python clustering_plots.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, set_link_color_palette
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "gee_crops_v2_2021_2023.csv")
SEED = 0

NUM = ['annual_rainfall_mm', 'gs_rainfall_mm', 'gs_temperature_c', 'gs_humidity_pct', 'warmest_month_temperature_c',
       'frost_days', 'frost_free_days', 'hot_days_over35',
       'tc_annual_aet_mm', 'tc_annual_pet_mm', 'tc_annual_water_deficit_mm', 'tc_gs_precip_mm', 'tc_gs_soil_moisture_mm',
       'tc_gs_tmax_c', 'tc_gs_tmin_c', 'tc_gs_vpd_kpa', 'tc_gdd10_normal', 'tc_coldest_month_tmin_c',
       'elevation_m', 'slope_deg', 'soil_ph', 'soil_clay_pct', 'soil_sand_pct', 'soil_bulk_density_kgm3',
       'soil_field_capacity_pct', 'soil_organic_carbon_gkg',
       'pol_ph', 'pol_clay_pct', 'pol_sand_pct', 'pol_silt_pct', 'pol_organic_matter_pct', 'pol_bulk_density_gcm3',
       'pol_available_water_m3m3', 'pol_log10_ksat_cmhr']

# The 6 data-driven groups (Ward clustering of crop feature profiles), in fixed order
GROUPS = {
    "Northern Plains":        ["canola", "dry_beans", "spring_wheat", "sugarbeets", "sunflower"],
    "Irrigated Northwest":    ["alfalfa", "barley", "potatoes"],
    "Corn Belt & Delta":      ["corn", "soybeans", "rice"],
    "Southern Plains grains": ["oats", "sorghum", "winter_wheat"],
    "California perennials":  ["almonds", "grapes"],
    "Southern cotton belt":   ["cotton", "peanuts"],
}
# Validated categorical palette, slots 1-6 in fixed order (validate_palette.js: all checks pass on #ffffff;
# 4 slots are < 3:1 contrast -> every crop is direct-labelled and a legend is always present)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GCOL = dict(zip(GROUPS, COLORS))
C2G = {c: g for g, cs in GROUPS.items() for c in cs}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, path):
    """Write to a temp file, then swap in (works even if an image viewer holds the old file)."""
    tmp = path[:-4] + "_tmp.png"
    fig.savefig(tmp, dpi=160, bbox_inches="tight"); plt.close(fig)
    try:
        os.replace(tmp, path)
    except OSError:
        print("  (could not overwrite", os.path.basename(path), "- close it in the viewer; new version kept as", os.path.basename(tmp) + ")")
        return
    print("saved", os.path.basename(path))


def legend_handles():
    return [Line2D([0], [0], marker="o", linestyle="", markersize=9, markerfacecolor=GCOL[g],
                   markeredgecolor="white", label=f"{g}  ({', '.join(GROUPS[g])})") for g in GROUPS]


def label_centroids(ax, emb, labels):
    """Direct-label each crop at the centre of its points (text in ink, coloured marker carries identity)."""
    cen = pd.DataFrame(emb, columns=["x", "y"]).groupby(labels).median()
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    # candidate offsets (points): right, left, above, below, then further out
    cands = [(7, 4), (-7, 4), (7, -12), (-7, -12), (7, 14), (-7, 14), (7, -22), (-7, -22), (7, 24), (-7, 24)]
    for crop, (x, y) in cen.sort_values("y", ascending=False).iterrows():
        ax.scatter(x, y, s=90, color=GCOL[C2G[crop]], edgecolor="white", linewidth=2, zorder=4)
        for dx, dy in cands:
            t = ax.annotate(crop, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK,
                            ha="left" if dx > 0 else "right", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                if (dx, dy) not in cands[:2]:      # leader line when pushed away from its point
                    t.arrow_patch = None
                    ax.annotate("", (x, y), xytext=(dx, dy), textcoords="offset points",
                                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6), zorder=4)
                break
            t.remove()


def scatter_map(emb, labels, title, subtitle, xlabel, ylabel, path):
    fig, ax = plt.subplots(figsize=(12, 8.5))
    for g in GROUPS:                                   # fixed draw order
        m = labels.map(C2G).values == g
        ax.scatter(emb[m, 0], emb[m, 1], s=7, color=GCOL[g], alpha=0.35, linewidth=0, rasterized=True)
    ax.set_title(title, pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2,
              frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    label_centroids(ax, emb, labels.values)     # after layout, so collision checks use final positions
    save(fig, path)


def main():
    df = pd.read_csv(DATA)
    y = df["label"]
    prev = pd.get_dummies(df[["prev1_crop_group", "prev2_crop_group"]], dtype=float)
    Z = StandardScaler().fit_transform(df[NUM])
    X = np.hstack([Z, prev.values])                    # 34 standardised numeric + 46 previous-crop indicators

    # 1. PCA of all 27,000 fields
    pca = PCA(2, random_state=SEED)
    emb = pca.fit_transform(X)
    ev = pca.explained_variance_ratio_ * 100
    scatter_map(emb, y, "Fields cluster by region: PCA of all 27,000 fields",
                "Each dot is one field; colour = crop group; labels sit at each crop's median position. "
                f"The 2 components explain {ev.sum():.0f}% of the variance.",
                f"Principal component 1 ({ev[0]:.1f}% of variance)", f"Principal component 2 ({ev[1]:.1f}% of variance)",
                os.path.join(HERE, "clusters_pca.png"))

    # 2. t-SNE on a stratified sample (400 fields per crop = 7,200 fields)
    samp = df.groupby("label", group_keys=False).sample(400, random_state=SEED).index
    emb_t = TSNE(2, perplexity=40, init="pca", random_state=SEED).fit_transform(X[samp])
    scatter_map(emb_t, y.loc[samp].reset_index(drop=True), "Crop groups form separate islands: t-SNE map",
                "Stratified sample of 7,200 fields (400 per crop). t-SNE keeps neighbours together; "
                "distances between islands are not to scale.",
                "t-SNE dimension 1", "t-SNE dimension 2", os.path.join(HERE, "clusters_tsne.png"))

    # 3. Dendrogram of the 18 crops
    cls = np.sort(y.unique())
    prof = pd.DataFrame(X).groupby(y.values).mean().loc[cls]
    L = linkage(prof.values, "ward")
    fig, ax = plt.subplots(figsize=(12, 6))
    set_link_color_palette(None)
    d = dendrogram(L, labels=list(cls), ax=ax, leaf_rotation=60, color_threshold=L[-6, 2] - 1e-9,
                   above_threshold_color=AXIS, no_plot=True)
    # colour each branch by the group of its leaves
    leaf_group = {i: C2G[c] for i, c in enumerate(cls)}
    n = len(cls); node_group = dict(leaf_group)
    for i, (a, b, *_ ) in enumerate(L):
        ga, gb = node_group.get(int(a)), node_group.get(int(b))
        node_group[n + i] = ga if ga == gb else None
    dendrogram(L, labels=list(cls), ax=ax, leaf_rotation=60,
               link_color_func=lambda k: GCOL[node_group[k]] if node_group.get(k) else AXIS)
    for t in ax.get_xticklabels():
        t.set_color(INK); t.set_ha("right")
    cut = (L[-6, 2] + L[-5, 2]) / 2
    ax.axhline(cut, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(ax.get_xlim()[1], cut, "  cut = 6 groups", va="center", ha="left", color=INK2, fontsize=9)
    ax.set_title("Hierarchical clustering of the 18 crops (Ward linkage)", pad=24)
    ax.text(0, 1.015, "Crops are joined by similarity of their average climate, soil and previous-crop profile.",
            transform=ax.transAxes, color=INK2, fontsize=9.5)
    ax.set_ylabel("Merge distance"); ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([0], [0], color=GCOL[g], linewidth=2, label=g) for g in GROUPS],
              loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(); save(fig, os.path.join(HERE, "crop_dendrogram.png"))

    # 4. Choosing the number of groups: silhouette (separation) and group accuracy, two panels
    P = cross_val_predict(RandomForestClassifier(200, n_jobs=-1, random_state=SEED), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")
    ks, sil, acc = list(range(2, 11)), [], []
    for k in ks:
        lab = fcluster(L, k, "maxclust"); m = dict(zip(cls, lab))
        sil.append(silhouette_score(prof.values, lab))
        G = pd.DataFrame(P, columns=cls).T.groupby(pd.Series(cls).map(m).values).sum().T
        acc.append(np.mean(G.columns.values[G.values.argmax(1)] == y.map(m).values) * 100)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, vals, ttl, yl, fmt in [(axs[0], sil, "Silhouette: how well separated the groups are", "Silhouette score", "{:.2f}"),
                                   (axs[1], acc, "Group accuracy: how often the model picks the right group", "Accuracy (%)", "{:.1f}%")]:
        ax.plot(ks, vals, color=COLORS[0], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        i6 = ks.index(6)
        ax.scatter([6], [vals[i6]], s=160, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=4)
        ax.annotate("6 groups: " + fmt.format(vals[i6]), (6, vals[i6]), xytext=(10, 12),
                    textcoords="offset points", fontsize=9.5, color=INK)
        ax.set_title(ttl, fontsize=11.5); ax.set_xlabel("Number of groups"); ax.set_ylabel(yl)
        ax.set_xticks(ks); ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, os.path.join(HERE, "choosing_k.png"))
    pd.DataFrame({"groups": ks, "silhouette": np.round(sil, 3), "group_accuracy_pct": np.round(acc, 1)}).to_csv(
        os.path.join(HERE, "choosing_k.csv"), index=False)


if __name__ == "__main__":
    main()
