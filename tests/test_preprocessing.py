import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data_loader import DATASET_HANDLE, download_raw_dataset, load_raw_dataset
from src.preprocessing import (
    SQFT_PER_MARLA,
    apply_fitted_preprocessing,
    clean_raw_dataset,
    compute_iqr_bounds,
    fit_preprocessing_params,
    listing_groups,
    main,
)


def listing(property_id=1, **changes):
    return {
        "property_id": property_id,
        "location_id": 1,
        "property_type": "House",
        "price": 4_000_000,
        "location": "DHA Defence",
        "city": "Lahore",
        "province_name": "Punjab",
        "latitude": 31.5,
        "longitude": 74.3,
        "baths": 3,
        "area": "5 Marla",
        "purpose": "For Sale",
        "bedrooms": 4,
        "date_added": "08-06-2019",
        **changes,
    }


@pytest.mark.parametrize(
    ("area", "sqft"),
    [
        (" 5 MARLA ", 1361.25),
        ("1 Kanal", 5445),
        ("1,000.5 sq. ft.", 1000.5),
        (".5 sqyd", 4.5),
        ("3 sq. m.", 3 / 0.3048**2),
        ("1 acre", 43560),
    ],
)
def test_area_units(area, sqft):
    cleaned, _ = clean_raw_dataset(pd.DataFrame([listing(area=area)]))
    assert cleaned.loc[0, "area_sqft"] == pytest.approx(sqft)
    assert cleaned.loc[0, "area_marla"] == pytest.approx(sqft / SQFT_PER_MARLA)


@pytest.mark.parametrize(
    "invalid",
    [
        {"area": "0 Marla"},
        {"area": "-5 Marla"},
        {"area": "10 unknown"},
        {"area": "1,20 Marla"},
        {"area": None},
        {"price": 0},
        {"price": -1},
        {"price": float("inf")},
        {"price": "unknown"},
        {"price": None},
        {"purpose": " For Rent "},
        {"purpose": None},
        {"property_type": "Commercial Plot"},
        {"property_type": "Agricultural Land"},
        {"property_type": "Plot"},
        {"property_type": None},
    ],
)
def test_excludes_invalid_or_out_of_scope_rows(invalid):
    cleaned, _ = clean_raw_dataset(pd.DataFrame([listing(**invalid)]))
    assert cleaned.empty


def test_deduplication_scope_and_listing_groups():
    raw = pd.DataFrame(
        [
            listing(),
            listing(),
            listing(location="Another neighbourhood"),
            listing(2, location=" dha  defence ", area="1361.25 sq ft"),
            listing(3, price=5_000_000, date_added="2019-08-07"),
            listing(4, date_added="2019-08-08"),
            listing(None, area="7 Marla"),
            listing(None, area="8 Marla"),
        ],
        index=[0] * 8,
    )
    cleaned, audit = clean_raw_dataset(raw)
    assert cleaned["property_id"].dropna().tolist() == [1, 3, 4]
    assert cleaned["property_id"].isna().sum() == 2
    assert cleaned["date_added"].tolist()[:3] == [
        "2019-08-06",
        "2019-08-07",
        "2019-08-08",
    ]
    groups = listing_groups(cleaned)
    assert groups.iloc[:3].nunique() == 1
    assert groups.nunique() == 3
    assert sum(step["rows_removed"] for step in audit) == len(raw) - len(cleaned)
    assert_frame_equal(cleaned, clean_raw_dataset(raw)[0])


def test_medians_missing_values_and_structural_zeros():
    train, _ = clean_raw_dataset(
        pd.DataFrame(
            [
                listing(bedrooms=2, baths=2),
                listing(2, bedrooms=4, baths=4, latitude=31.7, longitude=74.4),
                listing(3, property_type="residential plot", bedrooms=99, baths=99),
            ]
        )
    )
    held_out, _ = clean_raw_dataset(
        pd.DataFrame(
            [
                listing(
                    4,
                    city=" lahore ",
                    location="  ",
                    bedrooms=0,
                    baths=403,
                    latitude=50,
                    longitude=74.4,
                ),
                listing(5, city="Unknown City", bedrooms=1.5, baths=-4, longitude=None),
                listing(6, property_type="Residential Plot", bedrooms=None, baths=None),
            ]
        )
    )
    params = fit_preprocessing_params(train)
    assert params.numeric_medians["bedrooms"] == 3
    transformed = apply_fitted_preprocessing(held_out, params)
    assert transformed["bedrooms"].tolist() == [3, 3, 0]
    assert transformed["baths"].tolist() == [3, 3, 0]
    assert transformed["location"].tolist() == ["dha defence"] * 3
    lahore_latitude = params.city_coord_medians["latitude"]["Lahore"]
    assert transformed.loc[0, "latitude"] == lahore_latitude
    assert transformed.loc[1, "latitude"] == params.numeric_medians["latitude"]
    assert held_out["baths"].isna().sum() == 2


def test_iqr_treats_training_price_only_by_explicit_opt_in():
    train = pd.DataFrame({"price": [1, 2, 3, 4, 5], "area_sqft": [2, 4, 6, 8, 10]})
    holdout = pd.DataFrame(
        {
            "price": [100, 2, 3],
            "area_sqft": [6, 100, 14],
            "area_marla": [
                6 / SQFT_PER_MARLA,
                100 / SQFT_PER_MARLA,
                14 / SQFT_PER_MARLA,
            ],
        }
    )
    params = fit_preprocessing_params(train)
    bounds = params.iqr_bounds["price"]
    assert (bounds.q1, bounds.q3, bounds.iqr) == (2, 4, 2)
    assert (bounds.lower, bounds.upper) == (-1, 7)
    assert_frame_equal(apply_fitted_preprocessing(holdout, params), holdout)
    filtered = apply_fitted_preprocessing(holdout, params, "filter")
    assert filtered["price"].tolist() == [100, 3]
    assert apply_fitted_preprocessing(holdout, params, "filter", treat_price=True)[
        "price"
    ].tolist() == [3]
    flagged = apply_fitted_preprocessing(holdout, params, "flag")
    assert flagged["area_sqft_is_outlier"].tolist() == [False, True, False]
    assert "price_is_outlier" not in flagged
    clipped = apply_fitted_preprocessing(holdout, params, "clip")
    assert clipped["area_sqft"].tolist() == [6, 14, 14]
    assert clipped["price"].equals(holdout["price"])
    assert clipped["area_marla"].equals(clipped["area_sqft"] / SQFT_PER_MARLA)
    with pytest.raises(ValueError, match="Unsupported"):
        apply_fitted_preprocessing(holdout, params, "invalid")


def test_iqr_handles_nonfinite_values_and_zero_spread():
    bounds = compute_iqr_bounds(pd.Series([-2, -2, None, float("inf")]))
    assert bounds.lower == bounds.upper == -2
    with pytest.raises(ValueError, match="finite values"):
        compute_iqr_bounds(pd.Series([None, float("inf")]))
    with pytest.raises(ValueError, match="multiplier"):
        compute_iqr_bounds(pd.Series([1]), multiplier=-1)


def test_loader_validates_schema(tmp_path):
    raw_file = tmp_path / "Property.csv"
    raw_file.write_text("price;area\n100;3 Marla\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_dataset(raw_dir=tmp_path)
    raw_file.write_text("price;price\n100;200\n")
    with pytest.raises(ValueError, match="Repeated column"):
        load_raw_dataset(raw_dir=tmp_path)


def test_manual_and_download_entry_points(tmp_path, monkeypatch):
    raw = pd.DataFrame([listing(price_bin="High", page_url="example", agent="Agent")])
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw.to_csv(raw_dir / "Property.csv", sep=";", index=False)
    manual, download = tmp_path / "manual", tmp_path / "download"

    monkeypatch.setattr(
        "sys.argv",
        ["preprocessing", "--raw-dir", str(raw_dir), "--output-dir", str(manual)],
    )
    main()

    def cached_dataset(handle: str) -> str:
        assert handle == DATASET_HANDLE
        return str(raw_dir)

    # Stub only the optional client; the pipeline still reads the returned path.
    monkeypatch.setitem(
        sys.modules,
        "kagglehub",
        SimpleNamespace(
            dataset_download=cached_dataset,
        ),
    )
    assert download_raw_dataset() == raw_dir
    monkeypatch.setattr(
        "sys.argv", ["preprocessing", "--download", "--output-dir", str(download)]
    )
    main()
    manual_file = manual / "cleaned_properties.csv"
    assert manual_file.read_bytes() == (download / manual_file.name).read_bytes()
    assert {"price_bin", "page_url", "agent"}.isdisjoint(pd.read_csv(manual_file))
