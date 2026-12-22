"""Descriptive summaries and labels for the exploratory analysis."""

from __future__ import annotations

import pandas as pd


def format_pkr(value: float, _position: int | None = None) -> str:
    """Format a PKR amount using lakh and crore at the corresponding scales."""
    if abs(value) >= 10_000_000:
        return f"{value / 10_000_000:g} cr"
    if abs(value) >= 100_000:
        return f"{value / 100_000:g} lakh"
    return f"{value:,.0f}"


def describe_numeric(data: pd.DataFrame) -> pd.DataFrame:
    summary = data.describe().T.rename(
        columns={"25%": "Q1", "50%": "median", "75%": "Q3"}
    )
    summary["IQR"] = summary["Q3"] - summary["Q1"]
    return summary


def summarize_prices(data: pd.DataFrame, group: str) -> pd.DataFrame:
    """Summarize asking prices and the median of listing-level price per sq ft."""
    prices = data[["price", "area_sqft", group]].assign(
        price_per_sqft=data["price"] / data["area_sqft"]
    )
    return (
        prices.groupby(group, dropna=False, observed=True)
        .agg(
            listings=("price", "size"),
            median_pkr=("price", "median"),
            mean_pkr=("price", "mean"),
            sd_pkr=("price", "std"),
            min_pkr=("price", "min"),
            max_pkr=("price", "max"),
            q1_pkr=("price", lambda values: values.quantile(0.25)),
            q3_pkr=("price", lambda values: values.quantile(0.75)),
            median_pkr_per_sqft=("price_per_sqft", "median"),
        )
        .assign(iqr_pkr=lambda table: table["q3_pkr"] - table["q1_pkr"])
        .sort_values("median_pkr", ascending=False, kind="stable")
    )
