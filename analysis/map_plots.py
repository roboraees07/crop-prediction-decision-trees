"""Geographic plots of gee_crops_v2_2021_2023.csv using latitude / longitude.

Produces (in this folder):
  1. map_groups.png  - all 27,000 fields at their real location, coloured by the 6 crop groups
  2. map_crops.png   - 18 small maps (one per crop), same colours, so each crop's growing area is visible
No basemap library is needed: grey state abbreviations (placed at the median position of each
state's fields) give geographic reference, and the axes use an equal-distance aspect ratio.
Run:  python map_plots.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from clustering_plots import GROUPS, GCOL, C2G, INK, INK2, GRID, AXIS, save, HERE, DATA

ASPECT = 1 / np.cos(np.radians(39))       # 1 degree of longitude is shorter than 1 degree of latitude at ~39 N
XLIM, YLIM = (-125, -66), (25, 50)


def state_labels(ax, df, fontsize=9, min_fields=40):
    pos = df.groupby("state")[["lon", "lat"]].median()
    n = df.state.value_counts()
    for st, (x, y) in pos.iterrows():
        if n[st] >= min_fields:
            ax.text(x, y, st, fontsize=fontsize, color=INK2, ha="center", va="center", alpha=0.9,
                    fontweight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.6))


def style_map(ax, ticks=True):
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect(ASPECT)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    if ticks:
        ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    else:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GRID)


def main():
    df = pd.read_csv(DATA)
    df["group"] = df.label.map(C2G)

    # 1. One map, all fields, coloured by group
    fig, ax = plt.subplots(figsize=(14, 8.2))
    for g in GROUPS:
        d = df[df.group == g]
        ax.scatter(d.lon, d.lat, s=5, color=GCOL[g], alpha=0.45, linewidth=0, rasterized=True)
    state_labels(ax, df)
    style_map(ax)
    ax.set_title("Where the 27,000 fields are: each crop group occupies its own region", pad=24)
    ax.text(0, 1.015, "Each dot is one field (2021-2023), plotted at its latitude and longitude. "
            "Grey letters mark the typical location of each state's fields.",
            transform=ax.transAxes, color=INK2, fontsize=9.5)
    ax.legend(handles=[Line2D([0], [0], marker="o", linestyle="", markersize=9, markerfacecolor=GCOL[g],
                              markeredgecolor="white", label=f"{g}  ({', '.join(GROUPS[g])})") for g in GROUPS],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(); save(fig, os.path.join(HERE, "map_groups.png"))

    # 2. Small multiples: one map per crop, ordered by group
    crops = [c for g in GROUPS for c in GROUPS[g]]
    fig, axs = plt.subplots(6, 3, figsize=(15, 19))
    for ax, crop in zip(axs.flat, crops):
        ax.scatter(df.lon, df.lat, s=1.5, color="#dcdcdc", linewidth=0, rasterized=True)   # all fields as context
        d = df[df.label == crop]
        ax.scatter(d.lon, d.lat, s=6, color=GCOL[C2G[crop]], alpha=0.6, linewidth=0, rasterized=True)
        style_map(ax, ticks=False)
        top = d.state.value_counts().head(3)
        ax.set_title(crop, fontsize=12, loc="left", pad=4)
        ax.text(0.01, 0.02, "Top states: " + ", ".join(f"{s} {v/len(d):.0%}" for s, v in top.items()),
                transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
        ax.text(0.99, 0.97, C2G[crop], transform=ax.transAxes, fontsize=8.5, color=INK, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GCOL[C2G[crop]], lw=1.5))
    fig.suptitle("Where each crop is grown (coloured) against all 27,000 fields (grey)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); save(fig, os.path.join(HERE, "map_crops.png"))


if __name__ == "__main__":
    main()
