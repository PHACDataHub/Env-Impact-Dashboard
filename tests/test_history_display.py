import pandas as pd
import pytest

import app


def test_saved_history_uses_unique_display_columns(monkeypatch) -> None:
    displayed: list[pd.DataFrame] = []
    monkeypatch.setattr(app.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.st, "dataframe", lambda frame, **_kwargs: displayed.append(frame))
    monkeypatch.setattr(app.st, "selectbox", lambda label, options, **_kwargs: options[0])
    monkeypatch.setattr(app.st, "pyplot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.st, "number_input", lambda *_args, **kwargs: kwargs.get("value", 365))

    app._summarize_history(
        pd.DataFrame(
            [
                {
                    "captured_at": "2026-10-19T00:00:00Z",
                    "estimation_id": "estimation-1",
                    "metrics_period_days": 7,
                    "runtime_vendor": "manual",
                    "eco_provider": "openai",
                    "eco_model_name": "catalog-model",
                    "output_tokens": 42,
                    "impact_gwp_min": 0.1,
                    "impact_gwp_max": 0.2,
                    "impact_energy_min": 0.1,
                    "impact_energy_max": 0.2,
                    "impact_adpe_min": 0.1,
                    "impact_adpe_max": 0.2,
                    "impact_pe_min": 0.1,
                    "impact_pe_max": 0.2,
                    "impact_wcf_min": 0.1,
                    "impact_wcf_max": 0.2,
                }
            ]
        )
    )

    assert len(displayed) == 1
    assert displayed[0].columns.is_unique
    assert displayed[0].columns.tolist()[:3] == [
        "ID",
        "Runtime",
        "Metrics period (days)",
    ]
    assert "Provider" in displayed[0].columns
    assert displayed[0]["Runtime"].tolist() == ["manual"]


def test_saved_history_groups_models_by_estimation_second_and_numbers_groups(monkeypatch) -> None:
    displayed: list[pd.DataFrame] = []
    monkeypatch.setattr(app.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.st, "dataframe", lambda frame, **_kwargs: displayed.append(frame))
    monkeypatch.setattr(app.st, "selectbox", lambda label, options, **_kwargs: options[0])
    monkeypatch.setattr(app.st, "pyplot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.st, "number_input", lambda *_args, **kwargs: kwargs.get("value", 365))

    base_record = {
        "runtime_vendor": "azure",
        "eco_provider": "openai",
        "metrics_period_days": 7,
        "output_tokens": 42,
        "impact_gwp_min": 0.1,
        "impact_gwp_max": 0.2,
        "impact_energy_min": 0.1,
        "impact_energy_max": 0.2,
        "impact_adpe_min": 0.1,
        "impact_adpe_max": 0.2,
        "impact_pe_min": 0.1,
        "impact_pe_max": 0.2,
        "impact_wcf_min": 0.1,
        "impact_wcf_max": 0.2,
    }
    app._summarize_history(
        pd.DataFrame(
            [
                {**base_record, "estimation_id": "estimation-1", "captured_at": "2026-10-19T00:00:00.100Z", "eco_model_name": "model-a"},
                {**base_record, "estimation_id": "estimation-1", "captured_at": "2026-10-19T00:00:00.900Z", "eco_model_name": "model-b"},
                {**base_record, "estimation_id": "estimation-2", "captured_at": "2026-10-18T00:00:00.000Z", "eco_model_name": "model-c"},
            ]
        )
    )

    history = displayed[0]
    assert history["ID"].tolist() == [1, 1, 2]
    assert dict(zip(history["Model"], history["ID"])) == {
        "model-a": 1,
        "model-b": 1,
        "model-c": 2,
    }
    assert "Captured at" not in history.columns


def test_transform_history_for_graph_converts_timezone_and_normalizes_metrics() -> None:
    transformed = app.transform_history_for_graph(
        pd.DataFrame(
            [
                {
                    "estimation_id": "estimation-1",
                    "captured_at": "2026-07-15T18:30:00Z",
                    "metrics_period_days": 7,
                    "impact_gwp_min": 7.0,
                    "impact_gwp_max": 14.0,
                    "impact_energy_min": 7.0,
                    "impact_energy_max": 14.0,
                    "impact_adpe_min": 7.0,
                    "impact_adpe_max": 14.0,
                    "impact_pe_min": 7.0,
                    "impact_pe_max": 14.0,
                    "impact_wcf_min": 7.0,
                    "impact_wcf_max": 14.0,
                }
            ]
        )
    )

    assert transformed["display_id"].tolist() == [1]
    assert transformed["captured_at_est"].iloc[0].hour == 13
    assert transformed["captured_at_est"].iloc[0].utcoffset().total_seconds() == -5 * 60 * 60
    assert transformed["impact_gwp_mid"].tolist() == [10.5]
    assert transformed["impact_gwp_daily_min"].tolist() == [1.0]
    assert transformed["impact_gwp_daily_max"].tolist() == [2.0]


def test_calculate_projection_combines_all_model_daily_rates() -> None:
    projection = app.calculate_projection(
        pd.DataFrame(
            [
                {
                    "metrics_period_days": 7,
                    "impact_energy_min": 0.05,
                    "impact_energy_max": 0.06,
                },
                {
                    "metrics_period_days": 1,
                    "impact_energy_min": 0.1,
                    "impact_energy_max": 0.2,
                },
            ]
        ),
        "energy",
        365,
    )

    assert projection["minimum"] == pytest.approx(2.607142857142857 + 36.5)
    assert projection["maximum"] == pytest.approx(3.1285714285714286 + 73.0)
    assert projection["midpoint"] == pytest.approx(
        (2.607142857142857 + 36.5 + 3.1285714285714286 + 73.0) / 2
    )


def test_period_label_uses_last_day_for_one_day_period() -> None:
    assert app._period_label(1) == "last day"
    assert app._period_label(7) == "last 7 days"


def test_calculate_smartphone_charges_combines_energy_and_primary_energy() -> None:
    charges = app.calculate_smartphone_charges(
        {"minimum": 1.0, "maximum": 2.0, "midpoint": 1.5},
        {"minimum": 3.6, "maximum": 7.2, "midpoint": 5.4},
    )

    assert charges == {
        "minimum": 100.0,
        "maximum": 200.0,
        "midpoint": 150.0,
    }


def test_format_energy_equivalent_switches_to_laptop_charges_above_9999() -> None:
    assert app.format_energy_equivalent(
        {"minimum": 9000.0, "maximum": 12000.0, "midpoint": 10000.0}
    ) == ("Full laptop charges", "3,333", "Range: 3,000–4,000")


def test_format_energy_equivalent_keeps_smartphone_charges_at_9999() -> None:
    assert app.format_energy_equivalent(
        {"minimum": 9000.0, "maximum": 9999.0, "midpoint": 9999.0}
    ) == ("Full smartphone charges", "9,999", "Range: 9,000–9,999")


def test_calculate_flight_equivalents_uses_180_kgco2eq_per_flight() -> None:
    flights = app.calculate_flight_equivalents(
        {"minimum": 180.0, "maximum": 540.0, "midpoint": 360.0}
    )

    assert flights == {"minimum": 1.0, "maximum": 3.0, "midpoint": 2.0}


def test_format_gwp_equivalent_switches_to_gasoline_car_kilometres_below_two_flights() -> None:
    assert app.format_gwp_equivalent(
        {"minimum": 18.0, "maximum": 54.0, "midpoint": 36.0}
    ) == ("Kilometres driven by gasoline car", "150", "Range: 75–225")


def test_format_gwp_equivalent_keeps_flights_at_two() -> None:
    assert app.format_gwp_equivalent(
        {"minimum": 180.0, "maximum": 540.0, "midpoint": 360.0}
    ) == ("Pearson–Montréal one-way economy flights", "2", "Range: 1–3")


def test_calculate_olympic_pool_equivalents_uses_2_5_million_litres_per_pool() -> None:
    pools = app.calculate_olympic_pool_equivalents(
        {"minimum": 2_500_000.0, "maximum": 7_500_000.0, "midpoint": 5_000_000.0}
    )

    assert pools == {"minimum": 1.0, "maximum": 3.0, "midpoint": 2.0}


def test_format_water_equivalent_switches_to_household_usage_below_two_pools() -> None:
    assert app.format_water_equivalent(
        {"minimum": 100_000.0, "maximum": 300_000.0, "midpoint": 200_000.0}
    ) == ("4-person households' annual water usage", "2", "Range: 1–3")


def test_format_water_equivalent_keeps_olympic_pools_at_two() -> None:
    assert app.format_water_equivalent(
        {"minimum": 2_500_000.0, "maximum": 7_500_000.0, "midpoint": 5_000_000.0}
    ) == ("Olympic pools", "2", "Range: 1–3")


def test_calculate_iphone_equivalents_uses_0_0035_kg_sbeq_per_iphone() -> None:
    iphones = app.calculate_iphone_equivalents(
        {"minimum": 0.0035, "maximum": 0.0105, "midpoint": 0.007}
    )

    assert iphones == {"minimum": 1.0, "maximum": 3.0, "midpoint": 2.0}


def test_format_whole_number_rounds_and_adds_thousands_separators() -> None:
    assert app._format_whole_number(54749.6) == "54,750"
    assert app._format_whole_number(36500.4) == "36,500"
    assert app._format_whole_number(None) == "Not available"


def test_history_graph_displays_smartphone_equivalent_regardless_of_selected_metric(monkeypatch) -> None:
    displayed_metrics: list[tuple[str, str, str | None]] = []
    captions: list[str] = []
    monkeypatch.setattr(app.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.st,
        "selectbox",
        lambda label, options, **_kwargs: "Energy" if label == "Impact metric" else options[0],
    )
    monkeypatch.setattr(
        app.st,
        "number_input",
        lambda *_args, **kwargs: kwargs.get("value", 365),
    )
    monkeypatch.setattr(app.st, "pyplot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.st, "caption", lambda text: captions.append(text))
    monkeypatch.setattr(
        app.st,
        "metric",
        lambda label, value, delta=None: displayed_metrics.append((label, value, delta)),
    )

    app._display_history_graph(
        pd.DataFrame(
            [
                {
                    "estimation_id": "estimation-1",
                    "captured_at": "2026-10-19T00:00:00Z",
                    "metrics_period_days": 1,
                    "impact_gwp_min": 180.0,
                    "impact_gwp_max": 540.0,
                    "impact_energy_min": 1.0,
                    "impact_energy_max": 2.0,
                    "impact_pe_min": 3.6,
                    "impact_pe_max": 7.2,
                    "impact_wcf_min": 2_500_000.0,
                    "impact_wcf_max": 7_500_000.0,
                    "impact_adpe_min": 0.0035,
                    "impact_adpe_max": 0.0105,
                }
            ]
        )
    )

    assert displayed_metrics == [
        ("Full laptop charges", "18,250", "Range: 12,167–24,333"),
        ("Pearson–Montréal one-way economy flights", "730", "Range: 365–1,095"),
        ("4-person households' annual water usage", "18,250", "Range: 9,125–27,375"),
        ("iPhones", "730", "Range: 365–1,095"),
    ]
    assert any("20 Wh" in caption for caption in captions)
    assert any("180 kgCO2eq" in caption for caption in captions)
    assert any("2.5 million litres" in caption for caption in captions)
    assert any("0.0035 kg Sb eq" in caption for caption in captions)