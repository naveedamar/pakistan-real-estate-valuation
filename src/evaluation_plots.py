from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from src.eda import format_pkr

COLORS = ("#234c70", "#168578")
MONEY = FuncFormatter(format_pkr)
SIGNED_PRICE_TICKS = [-1e9, -1e8, -1e7, 0, 1e7, 1e8, 1e9]


def _save(fig, folder: Path, filename: str) -> None:
    fig.savefig(folder / filename, dpi=150, facecolor="white")
    plt.close(fig)


def save_evaluation_figures(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    models: dict,
    knn_candidates: list[dict],
    folder: Path,
    labels: dict[str, str],
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        style="whitegrid",
        rc={
            "grid.color": "#e5eaf0",
            "axes.spines.top": False,
            "axes.spines.right": False,
        },
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5.1), sharex=True, sharey=True, layout="constrained"
    )
    lower = min(0.0, *(float(values.min()) for values in predictions.values()))
    upper = max(
        float(actual.max()), *(float(values.max()) for values in predictions.values())
    )
    for (name, predicted), ax, color in zip(predictions.items(), axes, COLORS):
        ax.scatter(actual, predicted, color=color, alpha=0.15, s=5, linewidths=0)
        ax.plot([0, upper], [0, upper], linestyle="--", color="#8d542b", linewidth=1)
        ax.set_xscale("symlog", linthresh=5e6)
        ax.set_yscale("symlog", linthresh=5e6)
        ax.set(
            title=labels[name],
            xlabel="Actual asking price (PKR)",
            ylabel="Predicted asking price (PKR)",
            xlim=(0, upper * 1.05),
            ylim=(lower, upper * 1.05),
        )
        ax.xaxis.set_major_locator(FixedLocator([0, 1e7, 1e8, 1e9]))
        ax.yaxis.set_major_locator(FixedLocator(SIGNED_PRICE_TICKS))
        ax.xaxis.set_major_formatter(MONEY)
        ax.yaxis.set_major_formatter(MONEY)
    fig.suptitle("Actual and predicted asking prices (symmetric log axes)")
    _save(fig, folder, "08_actual_vs_predicted.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    error_limit = np.quantile(
        np.concatenate([np.abs(values - actual) for values in predictions.values()]),
        0.99,
    )
    error_limit = max(error_limit, 1.0)
    bins = np.linspace(-error_limit, error_limit, 61)
    for (name, predicted), (hist, scatter), color in zip(
        predictions.items(), axes.T, COLORS
    ):
        errors = predicted - actual
        visible = np.abs(errors) <= error_limit
        hist.hist(errors[visible], bins=bins, color=color)
        hist.axvline(0, linestyle="--", color="#8d542b", linewidth=1)
        hist.set(
            title=f"{labels[name]} · {visible.sum():,} errors in view",
            xlabel="Prediction error (PKR)",
            ylabel="Listings",
        )
        hist.xaxis.set_major_formatter(MONEY)
        scatter.scatter(predicted, errors, color=color, alpha=0.14, s=5, linewidths=0)
        scatter.axhline(0, linestyle="--", color="#8d542b", linewidth=1)
        scatter.set_xscale("symlog", linthresh=5e6)
        scatter.set_yscale("symlog", linthresh=5e6)
        scatter.set(
            xlabel="Predicted asking price (PKR)", ylabel="Prediction error (PKR)"
        )
        scatter.xaxis.set_major_locator(FixedLocator(SIGNED_PRICE_TICKS))
        scatter.yaxis.set_major_locator(FixedLocator(SIGNED_PRICE_TICKS))
        scatter.xaxis.set_major_formatter(MONEY)
        scatter.yaxis.set_major_formatter(MONEY)
    fig.suptitle("Prediction errors (predicted minus actual)")
    _save(fig, folder, "09_residual_diagnostics.png")

    fig, (ax, score_ax) = plt.subplots(1, 2, figsize=(9.6, 4.5), layout="constrained")
    for offset, ((name, metrics), color) in enumerate(zip(models.items(), COLORS)):
        ax.bar(
            np.arange(2) + (offset - 0.5) * 0.34,
            [metrics["mae_pkr"], metrics["rmse_pkr"]],
            width=0.34,
            color=color,
            label=labels[name],
        )
    ax.set(
        title="Absolute and root mean squared error",
        ylabel="Test error (PKR)",
        xticks=[0, 1],
        xticklabels=["MAE", "RMSE"],
    )
    ax.yaxis.set_major_formatter(MONEY)
    ax.legend(frameon=False)
    scores = [metrics["r2"] for metrics in models.values()]
    bars = score_ax.bar([labels[name] for name in models], scores, color=COLORS)
    score_ax.bar_label(bars, fmt="%.3f", padding=4)
    score_ax.set(
        title="Coefficient of determination",
        ylabel="Test R²",
        ylim=(min(0.0, min(scores) * 1.1), max(1.0, max(scores) * 1.15)),
    )
    _save(fig, folder, "10_test_metric_comparison.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for weight, color in zip(("uniform", "distance"), COLORS):
        points = sorted(
            (row for row in knn_candidates if row["weights"] == weight),
            key=lambda row: row["n_neighbors"],
        )
        ax.plot(
            [row["n_neighbors"] for row in points],
            [row["mean_rmse_pkr"] for row in points],
            marker="o",
            color=color,
            label=weight.capitalize(),
        )
    best = min(knn_candidates, key=lambda row: row["mean_rmse_pkr"])
    ax.scatter(
        best["n_neighbors"],
        best["mean_rmse_pkr"],
        s=100,
        facecolors="none",
        edgecolors="#8d542b",
        linewidths=1.5,
        zorder=4,
        label="Selected on training CV",
    )
    ax.set(
        title="KNN hyperparameter search",
        xlabel="Number of neighbors (K)",
        ylabel="Mean five-fold CV RMSE (PKR)",
        xticks=sorted({row["n_neighbors"] for row in knn_candidates}),
    )
    ax.yaxis.set_major_formatter(MONEY)
    ax.legend(frameon=False)
    _save(fig, folder, "11_knn_cv_search.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, key, label in zip(
        axes, ("by_city", "by_property_type"), ("City", "Property type")
    ):
        rows = {
            name: {row["segment"]: row for row in result["error_analysis"][key]}
            for name, result in models.items()
        }
        baseline = next(iter(rows.values()))
        segments = sorted(
            baseline, key=lambda segment: baseline[segment]["mae_pkr"] or -1
        )
        segments = [
            segment for segment in segments if baseline[segment]["mae_pkr"] is not None
        ]
        positions = np.arange(len(segments))
        for offset, (name, color) in enumerate(zip(models, COLORS)):
            ax.barh(
                positions + (offset - 0.5) * 0.34,
                [rows[name][segment]["mae_pkr"] for segment in segments],
                height=0.34,
                color=color,
                label=labels[name],
            )
        ax.set(
            title=f"Mean absolute error by {label.lower()}",
            xlabel="Test MAE (PKR)",
            ylabel=label,
            yticks=positions,
            yticklabels=[
                f"{segment} ({baseline[segment]['listings']:,})" for segment in segments
            ],
        )
        ax.xaxis.set_major_formatter(MONEY)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", visible=False)
    axes[1].legend(frameon=False, loc="lower right")
    _save(fig, folder, "12_test_error_by_segment.png")
