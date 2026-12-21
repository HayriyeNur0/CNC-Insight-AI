"""Rapor ve ödev için grafikler (PNG)."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

INK = "#1B262C"
TEAL = "#0E6B7F"
AMBER = "#C77700"
GREY = "#8A969C"
plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "font.size": 10,
})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pred_vs_actual(df: pd.DataFrame, oofs: dict, path: Path):
    keys = list(oofs)
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.4), squeeze=False)
    y = df[C.TARGET].to_numpy()
    lim = max(y.max(), max(np.max(p) for p in oofs.values())) * 1.05
    for ax, key in zip(axes[0], keys):
        for mat, color in (("nuaa", TEAL), ("phm2010", AMBER)):
            m = (df[C.MATERIAL_COL] == mat).to_numpy()
            if m.any():
                ax.scatter(y[m], oofs[key][m], s=6, alpha=0.35, color=color,
                           label=C.MATERIAL_LABELS[mat])
        ax.plot([0, lim], [0, lim], color=INK, lw=1, ls="--")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("Gerçek aşınma (µm)"); ax.set_ylabel("Tahmin (µm)")
        ax.set_title(C.MODEL_NAMES[key])
        ax.legend(frameon=False, markerscale=2)
    fig.suptitle("Tahmin ve gerçek değer (test takımları, leave-one-experiment-out)")
    _save(fig, path)


def wear_curves(df: pd.DataFrame, oof, model_name: str, path: Path):
    groups = sorted(df[C.GROUP].unique())
    ncols = 3
    nrows = math.ceil(len(groups) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, g in zip(axes.ravel(), groups):
        ax.axis("on")
        m = (df[C.GROUP] == g).to_numpy()
        t = df.loc[m, C.TIME_COL]
        ax.plot(t, df.loc[m, C.TARGET], color=INK, lw=1.6, label="Gerçek")
        ax.plot(t, oof[m], color=AMBER, lw=1, alpha=0.9, label="Tahmin")
        ax.set_title(g, fontsize=10)
        ax.set_xlabel("Süre (sn)"); ax.set_ylabel("Aşınma (µm)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Her takım için aşınma eğrisi ({model_name})", y=1.0)
    _save(fig, path)


def metric_bars(cv: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    short = {"sensor": "tek ölçüm", "window": "pencere", "window_time": "pencere+süre"}
    palette = {"sensor": GREY, "window": TEAL, "window_time": AMBER}
    labels = [f"{C.MODEL_NAMES[r.model]}\n{short[r.feature_set]}" for r in cv.itertuples()]
    colors = [palette[r.feature_set] for r in cv.itertuples()]
    for ax, col, title in zip(axes, ["MAE", "RMSE", "R2"], ["MAE (µm)", "RMSE (µm)", "R²"]):
        vals = cv[col].to_numpy()
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(title)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}" if col != "R2" else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    _save(fig, path)


def feature_importance(models: dict, features: list[str], path: Path):
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 5.0), squeeze=False)
    for ax, (key, model) in zip(axes[0], models.items()):
        imp = pd.Series(model.feature_importances_, index=features).sort_values()
        names = [C.feature_label(n) for n in imp.index]
        ax.barh(names, imp.values, color=TEAL)
        ax.set_title(C.MODEL_NAMES[key]); ax.set_xlabel("Önem")
    _save(fig, path)
