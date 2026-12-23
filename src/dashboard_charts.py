from __future__ import annotations

import altair as alt
import pandas as pd


def styled(chart):
    return (
        chart.configure(background="transparent")
        .configure_axis(
            domain=False,
            labelFontSize=12,
            titleFontSize=12,
            labelPadding=5,
        )
        .configure_view(stroke=None)
    )


def comparison_chart(
    rows: list[dict], category: str, metric: str, title: str, highlight: str | None
):
    frame = pd.DataFrame(
        [
            {
                "Segment": row[category],
                "Value": row[metric],
                "Listings": row["listings"],
            }
            for row in rows
            if row[metric] is not None
        ]
    )
    if frame.empty:
        return None
    frame["Emphasis"] = frame["Segment"].map(
        lambda name: "Selected" if highlight is None or name == highlight else "Context"
    )
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, height=13)
        .encode(
            x=alt.X("Value:Q", title=title, axis=alt.Axis(format="~s", tickCount=4)),
            y=alt.Y(
                "Segment:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelLimit=155, labelOverlap=False),
            ),
            color=alt.Color(
                "Emphasis:N",
                scale=alt.Scale(domain=["Selected", "Context"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Segment:N", title=category.replace("_", " ").title()),
                alt.Tooltip("Value:Q", title=title, format=",.0f"),
                alt.Tooltip("Listings:Q", format=","),
            ],
        )
        .properties(height=194)
    )
    return styled(chart)


def price_distribution(data: dict, segment: dict):
    frame = pd.DataFrame(
        [
            {"Band": band, "Listings": count}
            for band, count in zip(data["price_bands"], segment["price_counts"])
            if count is not None
        ]
    )
    if frame.empty:
        return None
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "Band:N",
                sort=data["price_bands"],
                title="Asking price (PKR)",
                axis=alt.Axis(labelAngle=-28),
            ),
            y=alt.Y("Listings:Q", axis=alt.Axis(format="~s", tickCount=4)),
            tooltip=["Band:N", alt.Tooltip("Listings:Q", format=",")],
        )
        .properties(height=265)
    )
    return styled(chart)


def area_price_density(data: dict, segment: dict):
    frame = pd.DataFrame(
        segment["area_price_counts"], columns=["Area", "Price", "Listings"]
    )
    if frame.empty:
        return None
    chart = (
        alt.Chart(frame)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X(
                "Area:N",
                sort=data["area_bands_sqft"],
                title="Area (sq ft)",
                axis=alt.Axis(labelAngle=-28),
            ),
            y=alt.Y(
                "Price:N",
                sort=list(reversed(data["price_bands"])),
                title="Asking price (PKR)",
                axis=alt.Axis(labelOverlap=False),
            ),
            color=alt.Color(
                "Listings:Q",
                scale=alt.Scale(type="log"),
                legend=alt.Legend(title="Listings", orient="bottom", format="~s"),
            ),
            tooltip=["Area:N", "Price:N", alt.Tooltip("Listings:Q", format=",")],
        )
        .properties(height=325)
    )
    return styled(chart)
