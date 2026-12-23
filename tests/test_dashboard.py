import json
import tomllib

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import dashboard
from src.dashboard_data import (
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
    to_sqft,
)
from src.data_loader import PROJECT_ROOT
from src.prediction import predict_prices

APP = PROJECT_ROOT / "app.py"


@pytest.fixture(scope="module")
def artifacts():
    metadata = load_metadata(METADATA_PATH)
    return metadata, load_market(MARKET_PATH, metadata)


def app_page(page):
    app = AppTest.from_file(str(APP)).run()
    if page != "Property Valuation":
        app.button_group(key="primary_nav").set_value(page).run()
    assert not app.exception
    return app


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("sq ft", 1),
        ("sq yd", 9),
        ("Marla", 272.25),
        ("Kanal", 5445),
    ],
)
def test_area_units(unit, expected):
    assert to_sqft(1, unit) == expected


@pytest.mark.parametrize("area", [None, 0, -5, float("nan"), float("inf")])
def test_invalid_area(area):
    with pytest.raises(ValueError, match="greater than zero"):
        to_sqft(area, "Marla")


@pytest.mark.parametrize(
    ("amount", "display"),
    [
        (56_750, "PKR 56,750"),
        (750_000, "PKR 7.50 lakh"),
        (26_250_000, "PKR 2.62 crore"),
    ],
)
def test_currency(amount, display):
    assert format_currency(amount) == display


def test_real_artifact_and_supported_catalog(artifacts):
    metadata, data = artifacts
    catalog = data["catalog"]
    assert set(catalog) == {
        "Karachi",
        "Lahore",
        "Islamabad",
        "Rawalpindi",
        "Faisalabad",
    }
    model = load_model(MODEL_PATH, metadata)
    normalized_categories = (
        model.named_steps["features"].named_steps["columns"].named_transformers_
    )
    vocab = set(normalized_categories["neighborhood"].categories_[0])
    for city, options in catalog.items():
        assert "Residential Plot" not in options["property_types"]
        assert {
            f"{city.casefold()} / {name.casefold()}"
            for name in options["neighborhoods"]
        } <= vocab
    location = catalog["Karachi"]["neighborhoods"][0]
    inputs = property_inputs(catalog, "Karachi", location, "House", 5, "Marla", 3, 3)
    assert tuple(inputs.columns) == tuple(metadata["required_input_features"])
    assert inputs.at[0, "area_sqft"] == 1361.25
    price = predict_prices(model, inputs)[0]
    assert np.isfinite(price) and price > 0
    with pytest.raises(ValueError, match="property type"):
        property_inputs(
            catalog, "Karachi", location, "Residential Plot", 5, "Marla", 3, 3
        )
    with pytest.raises(ValueError, match="neighborhood"):
        property_inputs(
            catalog, "Karachi", "Unknown locality", "House", 5, "Marla", 3, 3
        )


def test_market_totals_and_minimum_cell_counts(artifacts):
    _, data = artifacts
    total = market_segment(data)["listings"]
    assert total == sum(
        market_segment(data, city)["listings"] for city in data["catalog"]
    )
    assert market_segment(data, "Karachi", "Flat")["listings"] > 0
    assert market_segment(data, "Rawalpindi", "Room")["listings"] == 0
    for row in data["markets"]:
        assert all(
            count >= data["min_public_count"]
            for _, _, count in row["area_price_counts"]
        )


def test_missing_or_invalid_files(tmp_path, artifacts):
    metadata, _ = artifacts
    with pytest.raises(ArtifactError, match="production model"):
        load_model(tmp_path / MODEL_PATH.name, metadata)
    with pytest.raises(ArtifactError, match="market_summary"):
        load_market(tmp_path / MARKET_PATH.name, metadata)
    damaged = tmp_path / METADATA_PATH.name
    damaged.write_text('{"required_input_features": ["city"]}')
    with pytest.raises(ArtifactError, match="metadata"):
        load_metadata(damaged)
    model = tmp_path / MODEL_PATH.name
    model.write_bytes(b"invalid")
    with pytest.raises(ArtifactError, match="saved metadata"):
        load_model(model, metadata)


def test_startup_prediction_and_dependent_options(artifacts):
    metadata, data = artifacts
    app = app_page("Property Valuation")
    assert app.title[0].value == "Estimate a property’s value"
    app = app.selectbox(key="city").select("Islamabad").run()
    assert (
        app.selectbox(key="neighborhood").options
        == data["catalog"]["Islamabad"]["neighborhoods"]
    )
    assert (
        app.selectbox(key="property_type").options
        == data["catalog"]["Islamabad"]["property_types"]
    )
    neighborhood = app.selectbox(key="neighborhood").value
    kind = app.selectbox(key="property_type").value
    app = app.button[0].click().run()
    inputs = property_inputs(
        data["catalog"], "Islamabad", neighborhood, kind, 5, "Marla", 3, 3
    )
    price = predict_prices(load_model(MODEL_PATH, metadata), inputs)[0]
    assert any(format_currency(price) in element.value for element in app.get("html"))
    assert not app.exception and not app.error
    app = app.number_input[0].set_value(-1).run()
    assert not any(
        format_currency(price) in element.value for element in app.get("html")
    )
    app = app.button[0].click().run()
    assert "greater than zero" in app.error[0].value


def test_missing_artifacts_display_messages(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "MODEL_PATH", tmp_path / MODEL_PATH.name)
    app = app_page("Property Valuation")
    assert "missing" in app.error[0].value
    assert app.button[0].disabled
    monkeypatch.setattr(dashboard, "MARKET_PATH", tmp_path / MARKET_PATH.name)
    app = app_page("Market Analytics")
    assert "market_summary" in app.error[0].value


def test_market_filters_and_about_page(artifacts):
    _, data = artifacts
    app = app_page("Market Analytics")
    assert len(app.get("vega_lite_chart")) == 4
    assert len(app.metric) == 4
    assert app.metric[3].label == "Cities represented"
    assert app.metric[3].value == str(len(data["catalog"]))
    app = app.selectbox[0].select("Karachi").run()
    app = app.selectbox[1].select("Flat").run()
    assert (
        app.metric[0].value
        == f"{market_segment(data, 'Karachi', 'Flat')['listings']:,}"
    )
    assert app.metric[3].value == "1"
    about = app_page("About")
    assert about.button_group(key="primary_nav").options == [
        "Property Valuation",
        "Market Analytics",
        "About",
    ]
    assert any("kaggle.com" in element.value for element in about.markdown)
    assert any(
        "developed to bring greater transparency" in element.value
        for element in about.markdown
    )


def test_performance_uses_saved_assessment_protocol(artifacts):
    metadata, _ = artifacts
    protocol, rows = load_performance(METRICS_PATH, TRAINING_PATH, metadata)
    source = json.loads(METRICS_PATH.read_text())
    selected = next(row for row in rows if row["selected"])
    key = metadata["model"]
    assert selected["r2"] == source["internal_assessment"][key]["r2"]
    assert selected["rmse"] == source["internal_assessment"][key]["rmse_pkr"]
    assert (
        selected["cv_rmse"]
        == source["development_candidates"][key]["mean_fold_rmse_pkr"]
    )
    app = app_page("About")
    assert [header.value for header in app.header] == [
        "Project overview",
        "Dataset and methodology",
        "Model performance",
        "Limitations and GitHub repository",
    ]
    table = next(
        element.value
        for element in app.get("html")
        if "performance-table" in element.value
    )
    for row in rows:
        assert row["name"] in table
        assert f"{row['r2']:.4f}" in table
        assert format_currency(row["mae"]) in table
        assert format_currency(row["rmse"]) in table
        assert format_currency(row["cv_rmse"]) in table
    assert table.count('class="production-row"') == 1
    assert any(
        f"{protocol['internal_assessment_rows']:,}" in caption.value
        for caption in app.caption
    )
    assert app.expander[0].label == "Earlier KNN hyperparameter search"
    assert app.get("image")


def test_native_themes_use_the_approved_palettes():
    with (PROJECT_ROOT / ".streamlit/config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    theme = config["theme"]
    assert theme["base"] == "light"
    assert config["client"]["toolbarMode"] == "viewer"
    for mode, accent, background in [
        ("light", "#5359C9", "#F6F7FB"),
        ("dark", "#818CF8", "#101012"),
    ]:
        assert theme[mode]["primaryColor"] == accent
        assert theme[mode]["backgroundColor"] == background
        assert theme[mode]["chartCategoricalColors"][0] == accent
