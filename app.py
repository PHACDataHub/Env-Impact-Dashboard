# --- diagnostics bootstrap: install crash/exception logging before app code ---
import os as _diag_os
import os
import sys as _diag_sys
from datetime import timedelta, timezone
from uuid import uuid4

from dotenv import load_dotenv

_diag_dir = _diag_os.path.dirname(_diag_os.path.abspath(__file__))
if _diag_dir not in _diag_sys.path:
    _diag_sys.path.insert(0, _diag_dir)
import app_diagnostics  # noqa: E402

app_diagnostics.install_diagnostics()
# --- end diagnostics bootstrap ---


def _load_local_environment() -> None:
    """Load local environment values without overriding process environment values."""
    env_path = _diag_os.path.join(_diag_dir, ".env")
    load_dotenv(dotenv_path=env_path, override=False)


_load_local_environment()

import httpx
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from azure_metrics import AzureMetricsClient
from ecologits_client import EcoLogitsClient
from models import CatalogIndex, EstimationRequest, ImpactRecord, ParsedInferencePayload
from resolver import resolve_ecologits_target
from storage import RecordStore


EXCLUDED_PROVIDERS = {"cohere", "mistralai", "mistral"}
CANADIAN_EST = timezone(timedelta(hours=-5))
SMARTPHONE_CHARGE_KWH = 0.02
LAPTOP_CHARGE_KWH = 0.06
PRIMARY_ENERGY_MJ_PER_KWH = 3.6
PEARSON_MONTREAL_FLIGHT_KGCO2EQ = 180.0
GASOLINE_CAR_KGCO2EQ_PER_KM = 0.24
OLYMPIC_POOL_LITRES = 2_500_000.0
HOUSEHOLD_DAILY_WATER_LITRES = 1_000.0
WATER_CUP_LITRES = 0.25
IPHONE_ADPE_KG_SBEQ = 0.0035
ALUMINUM_CAN_ADPE_KG_SBEQ = 0.000002


st.set_page_config(page_title="Environment Impact Dashboard", layout="wide")


@st.cache_resource
def get_ecologits_client() -> EcoLogitsClient:
    return EcoLogitsClient()


@st.cache_data(ttl=3600)
def get_catalog_snapshot() -> dict[str, list[str]]:
    client = get_ecologits_client()
    providers = [provider for provider in client.get_providers() if provider not in EXCLUDED_PROVIDERS]
    return {
        provider: [model.name for model in client.get_models(provider)]
        for provider in providers
    }


@st.cache_resource
def get_record_store() -> RecordStore:
    return RecordStore()


@st.cache_resource
def get_azure_metrics_client() -> AzureMetricsClient:
    return AzureMetricsClient()


def _format_number(value: float | int | None) -> str:
    if value is None:
        return "Not available"
    absolute_value = abs(float(value))
    decimals = 6 if 0 < absolute_value < 1 else 3
    formatted = f"{float(value):.{decimals}f}".rstrip("0").rstrip(".")
    return formatted or "0"


def _format_whole_number(value: float | int | None) -> str:
    if value is None:
        return "Not available"
    return f"{float(value):,.0f}"


def _format_projected_value(value: float | int | None) -> str:
    if value is None:
        return "Not available"
    return f"{float(value):,.3f}".rstrip("0").rstrip(".")


def _format_range(record: ImpactRecord, prefix: str, unit: str) -> str:
    min_value = getattr(record, f"impact_{prefix}_min")
    max_value = getattr(record, f"impact_{prefix}_max")
    if min_value is None or max_value is None:
        return "Not available"
    return f"{_format_number(min_value)} – {_format_number(max_value)} {unit}"


def transform_history_for_graph(
    records_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return graph-ready history using fixed Canadian EST (UTC-5)."""
    if records_df.empty:
        return records_df.copy()

    history_df = records_df.copy()
    history_df["captured_at"] = pd.to_datetime(history_df["captured_at"], utc=True)
    history_df["captured_at_est"] = history_df["captured_at"].dt.tz_convert(CANADIAN_EST)
    history_df = history_df.sort_values("captured_at", ascending=False)
    display_ids = {
        estimation_id: display_id
        for display_id, estimation_id in enumerate(
            history_df["estimation_id"].drop_duplicates(), start=1
        )
    }
    history_df.insert(0, "display_id", history_df["estimation_id"].map(display_ids))
    for metric_name in ["energy", "gwp", "adpe", "pe", "wcf"]:
        minimum = f"impact_{metric_name}_min"
        maximum = f"impact_{metric_name}_max"
        if minimum not in history_df or maximum not in history_df:
            continue
        midpoint = f"impact_{metric_name}_mid"
        history_df[midpoint] = (history_df[minimum] + history_df[maximum]) / 2
        if "metrics_period_days" in history_df:
            period = history_df["metrics_period_days"]
            history_df[f"impact_{metric_name}_daily_min"] = history_df[minimum].div(period)
            history_df[f"impact_{metric_name}_daily_max"] = history_df[maximum].div(period)
            history_df[f"impact_{metric_name}_daily_mid"] = history_df[midpoint].div(period)
    return history_df


def calculate_projection(
    selected_df: pd.DataFrame,
    metric_name: str,
    projection_days: int,
) -> dict[str, float]:
    """Project the combined metric from every model in the selected estimation."""
    minimum_column = f"impact_{metric_name}_min"
    maximum_column = f"impact_{metric_name}_max"
    daily_minimum = 0.0
    daily_maximum = 0.0
    for _, record in selected_df.iterrows():
        period_days = float(record["metrics_period_days"])
        daily_minimum += float(record[minimum_column]) / period_days
        daily_maximum += float(record[maximum_column]) / period_days
    return {
        "minimum": daily_minimum * projection_days,
        "maximum": daily_maximum * projection_days,
        "midpoint": (daily_minimum + daily_maximum) / 2 * projection_days,
    }


def _period_label(period_days: int) -> str:
    return "last day" if period_days == 1 else f"last {period_days} days"


def calculate_smartphone_charges(
    energy_projection: dict[str, float],
    primary_energy_projection: dict[str, float],
) -> dict[str, float]:
    """Convert combined projected energy and primary energy into smartphone charges."""
    return {
        bound: (
            energy_projection[bound]
            + primary_energy_projection[bound] / PRIMARY_ENERGY_MJ_PER_KWH
        )
        / SMARTPHONE_CHARGE_KWH
        for bound in ("minimum", "maximum", "midpoint")
    }


def format_energy_equivalent(charges: dict[str, float]) -> tuple[str, str, str]:
    """Format projected energy as smartphone or laptop charges."""
    if charges["midpoint"] > 9999:
        laptop_charges = {
            bound: value * SMARTPHONE_CHARGE_KWH / LAPTOP_CHARGE_KWH
            for bound, value in charges.items()
        }
        return (
            "Full laptop charges",
            _format_whole_number(laptop_charges["midpoint"]),
            f"Range: {_format_whole_number(laptop_charges['minimum'])}–"
            f"{_format_whole_number(laptop_charges['maximum'])}",
        )
    return (
        "Full smartphone charges",
        _format_projected_value(charges["midpoint"]),
        f"Range: {_format_projected_value(charges['minimum'])}–"
        f"{_format_projected_value(charges['maximum'])}",
    )


def calculate_flight_equivalents(gwp_projection: dict[str, float]) -> dict[str, float]:
    """Convert projected GWP into Pearson-to-Montréal economy flight equivalents."""
    return {
        bound: gwp_projection[bound] / PEARSON_MONTREAL_FLIGHT_KGCO2EQ
        for bound in ("minimum", "maximum", "midpoint")
    }


def format_gwp_equivalent(gwp_projection: dict[str, float]) -> tuple[str, str, str]:
    """Format projected GWP as flights or gasoline-car kilometres."""
    flight_equivalents = calculate_flight_equivalents(gwp_projection)
    if flight_equivalents["midpoint"] < 2:
        kilometres = {
            bound: value / GASOLINE_CAR_KGCO2EQ_PER_KM
            for bound, value in gwp_projection.items()
        }
        return (
            "Kilometres driven by gasoline car",
            _format_projected_value(kilometres["midpoint"]),
            f"Range: {_format_projected_value(kilometres['minimum'])}–"
            f"{_format_projected_value(kilometres['maximum'])}",
        )
    return (
        "Pearson–Montréal one-way economy flights",
        _format_projected_value(flight_equivalents["midpoint"]),
        f"Range: {_format_projected_value(flight_equivalents['minimum'])}–"
        f"{_format_projected_value(flight_equivalents['maximum'])}",
    )


def calculate_olympic_pool_equivalents(water_projection: dict[str, float]) -> dict[str, float]:
    """Convert projected water consumption into Olympic-pool equivalents."""
    return {
        bound: water_projection[bound] / OLYMPIC_POOL_LITRES
        for bound in ("minimum", "maximum", "midpoint")
    }


def format_water_equivalent(water_projection: dict[str, float]) -> tuple[str, str, str]:
    """Format projected water as cups, household usage, or Olympic pools."""
    pool_equivalents = calculate_olympic_pool_equivalents(water_projection)
    household_equivalents = {
        bound: water_projection[bound] / HOUSEHOLD_DAILY_WATER_LITRES
        for bound in ("minimum", "maximum", "midpoint")
    }
    if household_equivalents["midpoint"] < 2:
        cups = {
            bound: value / WATER_CUP_LITRES
            for bound, value in water_projection.items()
        }
        return (
            "Cups of water",
            _format_projected_value(cups["midpoint"]),
            f"Range: {_format_whole_number(cups['minimum'])}–"
            f"{_format_whole_number(cups['maximum'])}",
        )
    if pool_equivalents["midpoint"] < 2:
        return (
            "4-person households' daily water usage",
            _format_projected_value(household_equivalents["midpoint"]),
            f"Range: {_format_whole_number(household_equivalents['minimum'])}–"
            f"{_format_whole_number(household_equivalents['maximum'])}",
        )
    return (
        "Olympic pools",
        _format_projected_value(pool_equivalents["midpoint"]),
        f"Range: {_format_whole_number(pool_equivalents['minimum'])}–"
        f"{_format_whole_number(pool_equivalents['maximum'])}",
    )


def calculate_iphone_equivalents(adpe_projection: dict[str, float]) -> dict[str, float]:
    """Convert projected mineral consumption into iPhone equivalents."""
    return {
        bound: adpe_projection[bound] / IPHONE_ADPE_KG_SBEQ
        for bound in ("minimum", "maximum", "midpoint")
    }


def format_adpe_equivalent(adpe_projection: dict[str, float]) -> tuple[str, str, str]:
    """Format projected mineral consumption as iPhones or aluminum cans."""
    iphone_equivalents = calculate_iphone_equivalents(adpe_projection)
    if iphone_equivalents["midpoint"] < 2:
        aluminum_cans = {
            bound: value / ALUMINUM_CAN_ADPE_KG_SBEQ
            for bound, value in adpe_projection.items()
        }
        return (
            "Aluminum cans",
            _format_projected_value(aluminum_cans["midpoint"]),
            f"Range: {_format_whole_number(aluminum_cans['minimum'])}–"
            f"{_format_whole_number(aluminum_cans['maximum'])}",
        )
    return (
        "iPhones",
        _format_projected_value(iphone_equivalents["midpoint"]),
        f"Range: {_format_whole_number(iphone_equivalents['minimum'])}–"
        f"{_format_whole_number(iphone_equivalents['maximum'])}",
    )


def _display_history_graph(records_df: pd.DataFrame) -> None:
    graph_df = transform_history_for_graph(records_df)
    estimation_options = graph_df["display_id"].drop_duplicates().tolist()
    if not estimation_options:
        return

    st.subheader("History graph")
    selected_display_id = st.selectbox(
        "Estimation ID",
        options=estimation_options,
        format_func=lambda value: f"Estimation {value}",
    )
    metric_options = {
        "GWP": ("gwp", "kgCO2eq"),
        "Energy": ("energy", "kWh"),
        "ADPe": ("adpe", "kgSbeq"),
        "Primary energy": ("pe", "MJ"),
        "Water": ("wcf", "L"),
    }
    selected_metric = st.selectbox("Impact metric", list(metric_options), index=0)
    metric_name, unit = metric_options[selected_metric]
    projection_days = st.number_input(
        "Projection horizon (days)",
        min_value=1,
        value=365,
        step=1,
    )
    selected_df = graph_df[graph_df["display_id"] == selected_display_id].sort_values("captured_at")
    projection = calculate_projection(selected_df, metric_name, int(projection_days))
    period_days = int(selected_df["metrics_period_days"].iloc[-1])
    figure, axis = plt.subplots()
    x_values = list(range(len(selected_df)))
    minimum = selected_df[f"impact_{metric_name}_min"].to_numpy()
    maximum = selected_df[f"impact_{metric_name}_max"].to_numpy()
    midpoint = selected_df[f"impact_{metric_name}_mid"].to_numpy()
    axis.errorbar(
        x_values,
        midpoint,
        yerr=[midpoint - minimum, maximum - midpoint],
        marker="o",
        linestyle="-",
        capsize=4,
        label="Historical",
    )
    projection_x = [len(selected_df) - 1, len(selected_df)]
    latest_midpoint = float(midpoint[-1])
    latest_minimum = float(minimum[-1])
    latest_maximum = float(maximum[-1])
    axis.plot(
        projection_x,
        [latest_midpoint, projection["midpoint"]],
        linestyle="--",
        color="tab:orange",
        label=f"Projected {projection_days} days",
    )
    axis.fill_between(
        projection_x,
        [latest_minimum, projection["minimum"]],
        [latest_maximum, projection["maximum"]],
        color="tab:orange",
        alpha=0.2,
        label="Projected range",
    )
    labels = selected_df["captured_at_est"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    labels.append(f"+{int(projection_days)} days")
    axis.set_xticks(list(range(len(labels))))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_title(f"Estimation {selected_display_id}: {selected_metric}")
    axis.set_xlabel(
        f"UTC-5"
    )
    axis.set_ylabel(unit)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption(
        f"Historical {_period_label(period_days)} value: "
        f"{_format_number(latest_midpoint)} {unit} "
        f"({_format_number(latest_minimum)}–{_format_number(latest_maximum)} {unit}). "
        f"Projected next {int(projection_days)} days: "
        f"{_format_projected_value(projection['midpoint'])} {unit} "
        f"({_format_projected_value(projection['minimum'])}–{_format_projected_value(projection['maximum'])} {unit})."
    )
    primary_energy_projection = calculate_projection(
        selected_df,
        "pe",
        int(projection_days),
    )
    smartphone_charges = calculate_smartphone_charges(
        projection,
        primary_energy_projection,
    )
    energy_equivalent_label, energy_equivalent_value, energy_equivalent_delta = format_energy_equivalent(
        smartphone_charges
    )
    st.subheader("Projected energy equivalent")
    st.metric(
        energy_equivalent_label,
        energy_equivalent_value,
        delta=energy_equivalent_delta,
    )
    st.caption(
        "Combines projected energy and primary energy. One full smartphone charge "
        "is treated as 20 Wh; projections above 9,999 smartphone charges are shown "
        "as full laptop charges, treated as 60 Wh each."
    )
    gwp_projection = calculate_projection(selected_df, "gwp", int(projection_days))
    gwp_equivalent_label, gwp_equivalent_value, gwp_equivalent_delta = format_gwp_equivalent(
        gwp_projection
    )
    st.subheader("Projected GWP equivalent")
    st.metric(
        gwp_equivalent_label,
        gwp_equivalent_value,
        delta=gwp_equivalent_delta,
    )
    st.caption(
        "One one-way economy flight from Toronto Pearson to Montréal–Trudeau "
        "is treated as 180 kgCO2eq; projections below 2 flights are shown as "
        "kilometres driven by a gasoline car, treated as 0.24 kgCO2eq per km."
    )
    water_projection = calculate_projection(selected_df, "wcf", int(projection_days))
    water_equivalent_label, water_equivalent_value, water_equivalent_delta = format_water_equivalent(
        water_projection
    )
    st.subheader("Projected water equivalent")
    st.metric(
        water_equivalent_label,
        water_equivalent_value,
        delta=water_equivalent_delta,
    )
    st.caption(
        "One Olympic pool is treated as 2.5 million litres of water; projections "
        "below 2 pools are shown as 4-person households' daily water usage, "
        "treated as 1,000 litres per day; projections below 2 households are "
        "shown as cups of water, treated as 0.25 litres per cup."
    )
    adpe_projection = calculate_projection(selected_df, "adpe", int(projection_days))
    adpe_equivalent_label, adpe_equivalent_value, adpe_equivalent_delta = format_adpe_equivalent(
        adpe_projection
    )
    st.subheader("Projected mineral consumption")
    st.metric(
        adpe_equivalent_label,
        adpe_equivalent_value,
        delta=adpe_equivalent_delta,
    )
    st.caption(
        "One iPhone is treated as 0.0035 kg Sb eq of mineral consumption; "
        "projections below 2 iPhones are shown as aluminum cans, treated as "
        "0.000002 kg Sb eq per can."
    )


def _prepare_history_summary(records_df: pd.DataFrame) -> pd.DataFrame:
    history_columns = [
        "estimation_id", "captured_at", "metrics_period_days", "runtime_vendor",
        "eco_provider", "eco_model_name", "output_tokens", "impact_gwp_min",
        "impact_gwp_max", "impact_energy_min", "impact_energy_max", "impact_adpe_min",
        "impact_adpe_max", "impact_pe_min", "impact_pe_max", "impact_wcf_min",
        "impact_wcf_max",
    ]
    history_df = records_df[history_columns].copy()
    history_df["_captured_group"] = history_df["estimation_id"]
    history_df = history_df.sort_values("captured_at", ascending=False)
    history_ids = {
        captured_group: history_id
        for history_id, captured_group in enumerate(
            history_df["_captured_group"].drop_duplicates(), start=1
        )
    }
    history_df.insert(0, "history_id", history_df["_captured_group"].map(history_ids))
    history_df = history_df.drop(columns=["_captured_group", "estimation_id", "captured_at"])
    history_df = history_df.rename(columns={"runtime_vendor": "runtime"})
    history_df.insert(1, "runtime", history_df.pop("runtime"))
    rename_map = {
        "history_id": "ID", "metrics_period_days": "Metrics period (days)",
        "runtime": "Runtime", "eco_provider": "Provider", "eco_model_name": "Model",
        "output_tokens": "Output tokens", "impact_gwp_min": "GWP min (kgCO2eq)",
        "impact_gwp_max": "GWP max (kgCO2eq)", "impact_energy_min": "Energy min (kWh)",
        "impact_energy_max": "Energy max (kWh)", "impact_adpe_min": "ADPe min (kgSbeq)",
        "impact_adpe_max": "ADPe max (kgSbeq)", "impact_pe_min": "Primary energy min (MJ)",
        "impact_pe_max": "Primary energy max (MJ)", "impact_wcf_min": "Water min (L)",
        "impact_wcf_max": "Water max (L)",
    }
    metric_columns = [column for column in history_df if column.startswith("impact_")]
    for column in metric_columns:
        history_df[column] = history_df[column].map(_format_number)
    return history_df.rename(columns=rename_map)


def _display_normalized_payload(parsed_payload: ParsedInferencePayload, heading: str) -> None:
    st.caption(heading)
    payload_cols = st.columns(2)
    payload_cols[0].metric("Source", parsed_payload.runtime_vendor)
    payload_cols[1].metric("Output tokens", _format_number(parsed_payload.output_tokens))
    for message in parsed_payload.parse_messages:
        st.caption(f"• {message}")


def _summarize_history(records_df: pd.DataFrame) -> None:
    st.subheader("Saved history")
    if records_df.empty:
        st.info("No impact records saved yet.")
        return

    st.dataframe(
        _prepare_history_summary(records_df),
        width="stretch",
        hide_index=True,
    )
    _display_history_graph(records_df)


st.title("Environment Impact Dashboard")
st.caption(
    "Estimate environmental impact for a selected provider/model pair with EcoLogits."
)


catalog_error: str | None = None
catalog_snapshot: dict[str, list[str]] = {}
catalog_index: CatalogIndex | None = None

try:
    catalog_snapshot = get_catalog_snapshot()
    catalog_index = CatalogIndex(
        providers=list(catalog_snapshot.keys()),
        models_by_provider=catalog_snapshot,
    )
except Exception as exc:  # pragma: no cover
    catalog_error = str(exc)

if catalog_error:
    st.warning(f"EcoLogits catalog unavailable: {catalog_error}")


estimation_mode = st.radio(
    "Estimation mode",
    options=["Endpoint estimate", "Manual EcoLogits estimate"],
    horizontal=True,
)

if estimation_mode == "Endpoint estimate":
    st.subheader("Endpoint estimate")
    endpoint_runtime = st.selectbox("Endpoint type", options=["azure", "databricks"], index=0)
    endpoint_period_days = st.selectbox(
        "Metrics period",
        options=[1, 7, 14, 30, 60, 90, 120],
        format_func=lambda days: f"{days} day{'s' if days != 1 else ''}",
    )
    endpoint_timespan = timedelta(days=endpoint_period_days)
    endpoint_metrics = {}
    endpoint_model_metrics = {}
    try:
        metrics_client = get_azure_metrics_client()
        endpoint_metrics = {
            "response_model": metrics_client.get_response_model(endpoint_timespan),
            "output_tokens": metrics_client.get_output_tokens(endpoint_timespan),
            "request_latency": metrics_client.get_request_latency(endpoint_timespan),
        }
        endpoint_model_metrics = metrics_client.get_model_metrics(endpoint_timespan)
    except Exception as exc:  # pragma: no cover - exercised by deployment configuration
        source_name = "Azure Monitor" if endpoint_runtime == "azure" else "Databricks AI Gateway"
        st.error(f"Unable to read {source_name} metrics: {exc}")
    endpoint_payload = ParsedInferencePayload(
        runtime_vendor=endpoint_runtime,
        response_model=endpoint_metrics.get("response_model"),
        output_tokens=endpoint_metrics.get("output_tokens"),
        latency_seconds=endpoint_metrics.get("request_latency"),
    )
    _display_normalized_payload(endpoint_payload, "Normalized endpoint payload")
    preview_requests = []
    for model_name, model_metrics in endpoint_model_metrics.items():
        model_payload = endpoint_payload.model_copy(update={
            "response_model": model_name,
            "output_tokens": model_metrics["output_tokens"],
            "latency_seconds": model_metrics["request_latency"],
            "response_provider_hint": "openai" if endpoint_runtime == "azure" else "anthropic",
        })
        resolution = resolve_ecologits_target(model_payload, catalog_index)
        preview_requests.append({
            "request": EstimationRequest(
                provider=resolution.eco_provider or "openai",
                model_name=resolution.eco_model_name or model_name,
                output_token_count=model_metrics["output_tokens"],
                request_latency=model_metrics["request_latency"],
                electricity_mix_zone=os.getenv("ELECTRICITY_MIX_ZONE"),
            ).model_dump(exclude_none=True),
            "resolution_status": resolution.status,
            "resolution_messages": resolution.messages,
        })
    if not preview_requests:
        preview_requests = [{
            "request": None,
            "resolution_status": "unresolved",
            "resolution_messages": [
                f"No per-model {('Azure Monitor' if endpoint_runtime == 'azure' else 'Databricks AI Gateway')} series were returned, so there is no model-specific request body to preview."
            ],
            "aggregate_metrics": {
                "response_model": endpoint_payload.response_model,
                "output_tokens": endpoint_payload.output_tokens,
                "request_latency": endpoint_payload.latency_seconds,
                "provider": "openai" if endpoint_runtime == "azure" else "anthropic",
                "electricity_mix_zone": os.getenv("ELECTRICITY_MIX_ZONE"),
            },
        }]
    st.caption("EcoLogits request body diagnostic")
    st.json(preview_requests)
    estimate_clicked = st.button(
        "Estimate impact",
        type="primary",
        width="stretch",
        key="endpoint_estimate_button",
    )

if estimation_mode == "Endpoint estimate" and estimate_clicked:
    validation_errors: list[str] = []
    if not endpoint_model_metrics and endpoint_payload.output_tokens is None:
        validation_errors.append(
            f"No {('Azure Monitor' if endpoint_runtime == 'azure' else 'Databricks AI Gateway')} model metrics were available."
        )

    if validation_errors:
        for validation_error in validation_errors:
            st.error(validation_error)
    elif not endpoint_model_metrics:
        st.warning(
            f"{('Azure Monitor' if endpoint_runtime == 'azure' else 'Databricks AI Gateway')} returned aggregate output tokens but no per-model series. "
            "No model-specific EcoLogits estimate was sent."
        )
    elif not endpoint_payload.output_tokens:
        st.warning(
            f"{('Azure Monitor' if endpoint_runtime == 'azure' else 'Databricks AI Gateway')} returned zero output tokens. The normalized payload "
            "is shown above, but no EcoLogits request was sent."
        )
    else:
        client = get_ecologits_client()
        store = get_record_store()
        try:
            with st.spinner("Requesting EcoLogits estimations..."):
                impact_records = []
                estimation_id = str(uuid4())
                for model_name, model_metrics in endpoint_model_metrics.items():
                    model_payload = endpoint_payload.model_copy(update={
                        "response_model": model_name,
                        "output_tokens": model_metrics["output_tokens"],
                        "latency_seconds": model_metrics["request_latency"],
                    })
                    # Azure endpoint models are Azure OpenAI models.
                    model_payload = model_payload.model_copy(
                        update={"response_provider_hint": "openai" if endpoint_runtime == "azure" else "anthropic"}
                    )
                    resolution = resolve_ecologits_target(model_payload, catalog_index)
                    if resolution.eco_provider is None or resolution.eco_model_name is None:
                        st.warning(
                            f"Could not map {endpoint_runtime} model '{model_name}' to an EcoLogits model: "
                            + "; ".join(resolution.messages)
                        )
                        continue
                    model_request = EstimationRequest(
                        provider=resolution.eco_provider,
                        model_name=resolution.eco_model_name,
                        output_token_count=model_metrics["output_tokens"],
                        request_latency=model_metrics["request_latency"],
                        electricity_mix_zone=os.getenv("ELECTRICITY_MIX_ZONE"),
                    )
                    estimation_result = client.estimate(model_request)
                    impact_records.append(ImpactRecord.from_estimation(
                        parsed_payload=model_payload,
                        estimation_id=estimation_id,
                        metrics_period_days=endpoint_period_days,
                        eco_provider=model_request.provider,
                        eco_model_name=model_request.model_name,
                        resolution_status=resolution.status,
                        resolution_notes=resolution.messages,
                        electricity_mix_zone=model_request.electricity_mix_zone,
                        estimation_result=estimation_result,
                    ))
                for impact_record in impact_records:
                    store.append(impact_record)
            if impact_records:
                st.session_state["latest_record"] = impact_records[-1].model_dump(mode="json")
            st.success(
                f"{endpoint_runtime.capitalize()} endpoint impact estimated for "
                f"{len(impact_records)} model(s) and saved."
            )
        except httpx.HTTPStatusError as exc:
            st.error(f"EcoLogits request failed: {exc.response.text}")
        except httpx.HTTPError as exc:
            st.error(f"Unable to reach EcoLogits: {exc}")
if estimation_mode == "Manual EcoLogits estimate":
    st.subheader("Manual estimation")

    provider_options = catalog_index.providers if catalog_index else []
    selected_provider = None
    selected_model = None

    if provider_options:
        selected_provider = st.selectbox("Provider", provider_options, index=0)
        model_options = catalog_snapshot.get(selected_provider, [])
        if model_options:
            selected_model = st.selectbox("Model", model_options, index=0)
    else:
        selected_provider = st.text_input("Provider")
        selected_model = st.text_input("Model")

    output_tokens = st.number_input(
        "Output tokens",
        min_value=0,
        step=1,
        value=0,
    )
    request_latency = st.number_input(
        "Request latency (seconds)",
        min_value=0.0,
        step=0.1,
        value=0.0,
    )
    electricity_mix_zone = st.selectbox(
        "Electricity mix zone",
        options=["WOR"],
        index=0,
        help="EcoLogits accepts ISO 3166-1 alpha-3 zone codes. WOR is the world average.",
    )

    manual_payload = ParsedInferencePayload(
        runtime_vendor="manual",
        response_model=str(selected_model).strip() or None,
        output_tokens=output_tokens if output_tokens > 0 else None,
        latency_seconds=request_latency if request_latency > 0 else None,
        parse_messages=["Manual estimation uses the selected provider/model pair directly."],
    )
    _display_normalized_payload(manual_payload, "Normalized manual payload")
    estimate_clicked = st.button(
        "Estimate impact",
        type="primary",
        width="stretch",
        key="manual_estimate_button",
    )

if estimation_mode == "Manual EcoLogits estimate" and estimate_clicked:
    validation_errors: list[str] = []
    if output_tokens <= 0:
        validation_errors.append("Output tokens must be greater than 0.")
    if not selected_provider:
        validation_errors.append("Provider is required.")
    if not selected_model:
        validation_errors.append("Model is required.")
    if request_latency <= 0:
        validation_errors.append("Request latency must be greater than 0 seconds.")

    if validation_errors:
        for validation_error in validation_errors:
            st.error(validation_error)
    else:
        normalized_payload = manual_payload.model_copy(update={"output_tokens": output_tokens, "parse_messages": []})
        estimation_request = EstimationRequest(
            provider=str(selected_provider),
            model_name=str(selected_model),
            output_token_count=output_tokens,
            request_latency=float(request_latency),
            electricity_mix_zone=electricity_mix_zone,
        )
        client = get_ecologits_client()
        store = get_record_store()
        try:
            with st.spinner("Requesting EcoLogits estimation..."):
                estimation_result = client.estimate(estimation_request)
            impact_record = ImpactRecord.from_estimation(
                parsed_payload=normalized_payload,
                metrics_period_days=1,
                eco_provider=str(selected_provider),
                eco_model_name=str(selected_model),
                resolution_status="manual_override",
                resolution_notes=[],
                electricity_mix_zone=electricity_mix_zone,
                estimation_result=estimation_result,
            )
            store.append(impact_record)
            st.session_state["latest_record"] = impact_record.model_dump(mode="json")
            st.success("Impact record estimated and saved.")
        except httpx.HTTPStatusError as exc:
            st.error(f"EcoLogits request failed: {exc.response.text}")
        except httpx.HTTPError as exc:
            st.error(f"Unable to reach EcoLogits: {exc}")


latest_record_payload = st.session_state.get("latest_record")
if latest_record_payload:
    latest_record = ImpactRecord.model_validate(latest_record_payload)
    st.subheader("Latest estimation")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Energy", _format_range(latest_record, "energy", "kWh"))
    metric_cols[1].metric("GWP", _format_range(latest_record, "gwp", "kgCO2eq"))
    metric_cols[2].metric("Water", _format_range(latest_record, "wcf", "L"))
    more_metric_cols = st.columns(2)
    more_metric_cols[0].metric("ADPe", _format_range(latest_record, "adpe", "kgSbeq"))
    more_metric_cols[1].metric("Primary energy", _format_range(latest_record, "pe", "MJ"))
    if latest_record.estimation_warnings:
        st.warning(
            "Warnings: " + "; ".join(warning.message for warning in latest_record.estimation_warnings)
        )


history_store = get_record_store()
history_df = history_store.to_dataframe()
_summarize_history(history_df)