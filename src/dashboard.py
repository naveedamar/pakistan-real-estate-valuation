from __future__ import annotations

import logging
from datetime import date
from html import escape
from pathlib import Path

import streamlit as st

from src.dashboard_charts import (
    area_price_density,
    comparison_chart,
    price_distribution,
)
from src.dashboard_data import (
    AREA_UNITS,
    HISTORICAL_NOTICE,
    MARKET_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    TRAINING_PATH,
    ArtifactError,
    format_currency,
    load_market,
    load_metadata,
    load_model,
    load_performance,
    market_segment,
    property_inputs,
)
from src.data_loader import PROJECT_ROOT
from src.prediction import predict_prices
from src.preprocessing import SQFT_PER_MARLA, SQFT_PER_UNIT

PAGES = ("Property Valuation", "Market Analytics", "About")
SOURCE = "https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan"
REPOSITORY = "https://github.com/naveedamar/pakistan-real-estate-valuation"
LOGGER = logging.getLogger(__name__)


@st.cache_data(show_spinner=False)
def _metadata(path: Path) -> dict:
    return load_metadata(path)


@st.cache_data(show_spinner=False)
def _market(path: Path, metadata: dict) -> dict:
    return load_market(path, metadata)


@st.cache_data(show_spinner=False)
def _performance(
    path: Path, training_path: Path, metadata: dict
) -> tuple[dict, list[dict]]:
    return load_performance(path, training_path, metadata)


@st.cache_resource(show_spinner=False)
def _pipeline(path: Path, metadata: dict):
    return load_model(path, metadata)


def _brand() -> str:
    st.html(Path(__file__).with_name("dashboard.css"))
    with st.container(key="dashboard_header"):
        brand, navigation = st.columns([1, 3], vertical_alignment="center")
    with brand:
        st.html(
            '<div class="dashboard-brand"><span class="dashboard-mark" aria-hidden="true">'
            '<i></i><i></i><i></i></span><div><div class="brand-title">Pakistan Real Estate</div>'
            '<div class="brand-subtitle">Valuation Engine</div></div></div>'
        )
    with navigation:
        page = st.segmented_control(
            "Dashboard navigation",
            PAGES,
            default=PAGES[0],
            required=True,
            key="primary_nav",
            label_visibility="collapsed",
            width="stretch",
            wrap=True,
        )
    return page or PAGES[0]


def _history() -> None:
    st.html(f'<div class="history-note">{escape(HISTORICAL_NOTICE)}</div>')


def _reset_city_options() -> None:
    st.session_state.pop("neighborhood", None)
    st.session_state.pop("property_type", None)


def _reference(data: dict, city: str, property_type: str) -> None:
    reference = market_segment(data, city, property_type)
    description = f"{property_type} listings in {city}"
    if reference["median_pkr"] is None:
        reference = market_segment(data, city)
        description = f"Residential listings in {city}"
    if reference["median_pkr"] is None:
        st.caption("A regional median is unavailable for this selection.")
        return
    st.html(
        '<div class="comparison-note"><div class="dashboard-subtext">Historical regional median</div>'
        f"<strong>{escape(format_currency(reference['median_pkr']))}</strong>"
        f'<div class="dashboard-subtext">{escape(description)} · {reference["listings"]:,} listings</div></div>'
    )


def valuation(data: dict, metadata: dict) -> None:
    st.title("Estimate a property’s value")
    st.caption(
        "Explore historical asking prices across Pakistan’s five covered cities."
    )
    with st.container(key="valuation_layout"):
        form_col, result_col = st.columns([0.45, 0.55])
    catalog = data["catalog"]
    cities = sorted(catalog)
    with form_col, st.container(
        border=True, key="property_panel", height="stretch"
    ):
        st.subheader("Property details")
        city_col, type_col = st.columns([1, 1])
        with city_col:
            city = st.selectbox(
                "City",
                cities,
                index=cities.index("Karachi") if "Karachi" in cities else 0,
                key="city",
                on_change=_reset_city_options,
            )
        with type_col:
            kinds = catalog[city]["property_types"]
            property_type = st.selectbox(
                "Property type",
                kinds,
                index=kinds.index("House") if "House" in kinds else 0,
                key="property_type",
            )
        neighborhood = st.selectbox(
            "Neighborhood", catalog[city]["neighborhoods"], key="neighborhood"
        )
        area_col, unit_col = st.columns([1.2, 1])
        with area_col:
            area = st.number_input("Property area", value=5.0, step=0.5, format="%.2f")
        with unit_col:
            unit = st.selectbox(
                "Area unit", list(AREA_UNITS), index=list(AREA_UNITS).index("Marla")
            )
        beds_col, baths_col = st.columns(2)
        with beds_col:
            bedrooms = st.number_input(
                "Bedrooms", min_value=0, value=3, step=1, help="Leave blank if unknown."
            )
        with baths_col:
            baths = st.number_input(
                "Bathrooms",
                min_value=0,
                max_value=20,
                value=3,
                step=1,
                help="Leave blank if unknown.",
            )
        st.caption(
            f"Area convention: 1 Marla = {SQFT_PER_MARLA:g} sq ft; "
            f"1 Kanal = {SQFT_PER_UNIT['kanal']:,.0f} sq ft. Marla sizes vary by region."
        )
        available = MODEL_PATH.is_file()
        if not available:
            st.error(
                "The production model file is missing. Restore models/production_model.joblib."
            )
        run = st.button(
            "Estimate property value",
            key="estimate_action",
            type="primary",
            width="stretch",
            disabled=not available,
        )

    signature = (city, neighborhood, property_type, area, unit, bedrooms, baths)
    with result_col, st.container(
        border=True, key="estimate_panel", height="stretch"
    ):
        st.subheader("Valuation result")
        if run:
            st.session_state.pop("last_estimate", None)
            try:
                features = property_inputs(catalog, *signature)
                with st.spinner("Estimating historical asking price…"):
                    pipeline = _pipeline(MODEL_PATH, metadata)
                    amount = float(predict_prices(pipeline, features)[0])
                st.session_state["last_estimate"] = (
                    signature,
                    amount,
                    float(features.iloc[0]["area_sqft"]),
                )
            except ValueError as error:
                st.error(str(error))
            except Exception:
                LOGGER.exception("Valuation prediction failed")
                st.error(
                    "The estimate could not be calculated. Check your inputs and try again."
                )

        estimate = st.session_state.get("last_estimate")
        if estimate and estimate[0] == signature:
            _, amount, area_sqft = estimate
            st.html(
                '<div class="estimate-price"><span class="estimate-label">Estimated historical asking price</span>'
                f'<div class="estimate-value">{escape(format_currency(amount))}</div>'
                f'<div class="estimate-description">PKR {amount:,.0f} · '
                f"PKR {amount / area_sqft:,.0f} per sq ft</div></div>"
            )
            rooms = f"{bedrooms if bedrooms is not None else 'Unknown'} bedrooms"
            rooms += f" · {baths if baths is not None else 'Unknown'} bathrooms"
            st.caption(
                f"{property_type} · {neighborhood}, {city} · {area_sqft:,.0f} sq ft · {rooms}"
            )
            limits = next(
                (
                    (low, high)
                    for place, kind, low, high in data["training_area_ranges_sqft"]
                    if (place, kind) == (city, property_type)
                ),
                None,
            )
            if limits is None:
                st.warning(
                    "The training snapshot has limited coverage for this city and property type."
                )
            elif not limits[0] <= area_sqft <= limits[1]:
                st.warning(
                    f"The area falls outside the central training range for {property_type.lower()} "
                    f"listings in {city} ({limits[0]:,.0f}–{limits[1]:,.0f} sq ft). "
                    "Treat this estimate with extra care."
                )
        else:
            st.html(
                '<div class="estimate-description">Confirm the property details and select '
                "Estimate property value to calculate an asking price.</div>"
            )
        _reference(data, city, property_type)
        _history()


def _chart(chart, *, alt: str, height="content") -> None:
    if chart is None:
        st.caption("There are too few listings to display this chart.")
    else:
        st.altair_chart(chart, width="stretch", height=height, alt=alt)


def market_analytics(data: dict) -> None:
    st.title("Explore the market")
    first = date.fromisoformat(data["first_listing_date"])
    last = date.fromisoformat(data["last_listing_date"])
    st.caption(f"Historical residential listings · {first:%B %Y} to {last:%B %Y}")
    left, right = st.columns(2)
    with left:
        city = st.selectbox(
            "Filter by city",
            [None, *data["catalog"]],
            format_func=lambda x: x or "All cities",
        )
    with right:
        types = sorted(
            {row["property_type"] for row in data["markets"] if row["property_type"]}
        )
        kind = st.selectbox(
            "Filter by property type",
            [None, *types],
            format_func=lambda x: x or "All property types",
        )
    current = market_segment(data, city, kind)
    with st.container(key="dashboard_metrics"):
        metrics = st.columns(4)
    metrics[0].metric(
        "Historical listings", f"{current['listings']:,}", border=True, height="stretch"
    )
    metrics[1].metric(
        "Median asking price",
        format_currency(current["median_pkr"])
        if current["median_pkr"] is not None
        else "Unavailable",
        border=True,
        height="stretch",
    )
    metrics[2].metric(
        "Median price / sq ft",
        f"PKR {current['median_pkr_per_sqft']:,.0f}"
        if current["median_pkr_per_sqft"] is not None
        else "Unavailable",
        border=True,
        height="stretch",
    )

    cities_represented = sum(
        row["listings"] > 0
        for row in data["markets"]
        if row["city"] is not None
        and row["property_type"] == kind
        and (city is None or row["city"] == city)
    )
    metrics[3].metric(
        "Cities represented", cities_represented, border=True, height="stretch"
    )

    with st.container(key="market_charts"):
        city_col, property_col = st.columns(2)
        price_col, area_col = st.columns(2)
    with city_col, st.container(
        border=True, key="dashboard_card_city", height="stretch"
    ):
        st.subheader("City comparison")
        st.caption("Applies the property type filter.")
        choice = st.segmented_control(
            "City comparison metric",
            ["Listings", "Median asking price"],
            default="Listings",
            label_visibility="collapsed",
        )
        metric, label = (
            ("median_pkr", "Median asking price (PKR)")
            if choice == "Median asking price"
            else ("listings", "Listings")
        )
        rows = [
            row
            for row in data["markets"]
            if row["city"] and row["property_type"] == kind
        ]
        _chart(
            comparison_chart(rows, "city", metric, label, city), alt=f"{label} by city"
        )
    with property_col, st.container(
        border=True, key="dashboard_card_type", height="stretch"
    ):
        st.subheader("Property type comparison")
        st.caption("Applies the city filter.")
        choice = st.segmented_control(
            "Property type comparison metric",
            ["Median price", "Price per sq ft"],
            default="Median price",
            label_visibility="collapsed",
        )
        metric, label = (
            ("median_pkr_per_sqft", "Median price per sq ft (PKR)")
            if choice == "Price per sq ft"
            else ("median_pkr", "Median asking price (PKR)")
        )
        rows = [
            row
            for row in data["markets"]
            if row["property_type"] and row["city"] == city
        ]
        _chart(
            comparison_chart(rows, "property_type", metric, label, kind),
            alt=f"{label} by property type",
        )

    with price_col, st.container(
        border=True, key="dashboard_card_distribution", height="stretch"
    ):
        st.subheader("Asking price distribution")
        _chart(
            price_distribution(data, current),
            alt="Historical listings by asking-price band",
        )
    with area_col, st.container(
        border=True, key="dashboard_card_density", height="stretch"
    ):
        st.subheader("Area and asking price")
        _chart(
            area_price_density(data, current),
            alt="Historical listing counts by property area and asking-price band",
            height=325,
        )
    st.caption(
        f"Both filters apply to the distributions. Chart groups below {data['min_public_count']} listings are omitted."
    )


def _performance_table(rows: list[dict]) -> None:
    headings = (
        "Model",
        "Internal R²",
        "MAE",
        "RMSE",
        "Development CV RMSE",
        "Full-fit artifact",
    )
    head = "".join(f'<th scope="col">{title}</th>' for title in headings)
    body = []
    for row in rows:
        values = (
            f"{row['r2']:.4f}",
            format_currency(row["mae"]),
            format_currency(row["rmse"]),
            format_currency(row["cv_rmse"]),
            f"{row['bytes'] / 1024:,.1f} KiB",
        )
        cells = "".join(
            f'<td data-label="{label}">{escape(value)}</td>'
            for label, value in zip(headings[1:], values)
        )
        tag = (
            '<span class="estimate-label">Production model</span>'
            if row["selected"]
            else ""
        )
        style = ' class="production-row"' if row["selected"] else ""
        body.append(
            f'<tr{style}><th scope="row">{escape(row["name"])}{tag}</th>{cells}</tr>'
        )
    st.html(
        f'<table class="performance-table" aria-label="Model comparison">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _model_performance(metadata: dict) -> None:
    st.header("Model performance")
    try:
        protocol, rows = _performance(METRICS_PATH, TRAINING_PATH, metadata)
    except ArtifactError as error:
        st.error(str(error))
        return
    st.caption(
        f"Phase 7.1 internal assessment · {protocol['internal_assessment_rows']:,} listings from the original training partition. "
        f"The earlier {protocol['historical_holdout_rows_excluded']:,}-listing holdout was excluded."
    )
    with st.container(border=True, key="performance_panel"):
        _performance_table(rows)
    st.caption(
        "Model sizes refer to the saved full-fit artifacts. CV and internal assessment scores use their respective group partitions."
    )
    st.markdown(
        "Gamma boosting had the lowest development RMSE among positive-price models eligible for public release. "
        "KNN stays local because its artifact stores training vectors and asking prices."
    )
    with st.expander("Earlier KNN hyperparameter search"):
        st.caption(
            "Phase 6 training cross-validation. This chart uses a separate protocol from the metrics above."
        )
        figure = PROJECT_ROOT / "reports/figures/11_knn_cv_search.png"
        if figure.is_file():
            st.image(
                str(figure),
                caption="KNN cross-validation RMSE by neighbor count and weighting.",
                width="stretch",
            )
        else:
            st.caption("The earlier search figure is unavailable in this installation.")


def about(data: dict, metadata: dict) -> None:
    st.title("About the engine")
    with st.container(key="about_layout"):
        left, right = st.columns(2)
    with left, st.container(
        border=True, key="dashboard_card_coverage", height="stretch"
    ):
        st.header("Project overview")
        st.markdown(
            "The Pakistan Real Estate Valuation Engine is a data science and machine learning "
            "project developed to bring greater transparency to Pakistan's residential property market. "
            "It estimates historical property asking prices based on location, property type, area, "
            "bedrooms, and bathrooms. The platform combines price prediction, interactive market "
            "analytics, and model evaluation in a single accessible dashboard."
        )
        st.markdown("**Cities**  \n" + ", ".join(sorted(data["catalog"])))
    with right, st.container(
        border=True, key="dashboard_card_method", height="stretch"
    ):
        st.header("Dataset and methodology")
        st.markdown(f"[Zameen.com Property Data Pakistan]({SOURCE})")
        st.markdown(
            "**Property types:** "
            + ", ".join(
                sorted(
                    {
                        kind
                        for item in data["catalog"].values()
                        for kind in item["property_types"]
                    }
                )
            )
        )
        st.markdown(
            "The scikit-learn pipeline was fitted on cleaned sale listings. "
            "Histogram Gradient Boosting with Gamma loss produces positive PKR estimates. "
            "Five-fold grouped cross-validation kept potentially related listings together."
        )
    _model_performance(metadata)
    st.header("Limitations and GitHub repository")
    _history()
    st.markdown(
        "The assessment measures generalization within the historical snapshot. "
        "Expensive listings remain harder to estimate. Neighborhoods come from the training catalog, "
        "and residential plots fall outside the model’s coverage."
    )
    st.link_button("View the GitHub repository", REPOSITORY)


def render_dashboard() -> None:
    page = _brand()
    try:
        metadata = _metadata(METADATA_PATH)
        data = _market(MARKET_PATH, metadata)
        if page == "Market Analytics":
            market_analytics(data)
        elif page == "About":
            about(data, metadata)
        else:
            valuation(data, metadata)
    except ArtifactError as error:
        st.error(str(error))
        st.caption(
            "Restore the repository’s dashboard and model artifacts, then reload this page."
        )
