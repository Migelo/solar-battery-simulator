#!/usr/bin/env python3
"""NiceGUI frontend for the Power Flow Simulator."""

import asyncio
import base64
import contextlib
import gzip
import inspect
import io
import json
import math
import os
import socket
import tempfile
import threading
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from nicegui import app, ui

from solar_battery_simulator.data_readers import (
    ALIGN_AUTO,
    ALIGN_CALENDAR,
    BUNDLED_TARIFF_FILE,
    DEFAULT_TARIFF_GROUP,
    NETWORK_TARIFF_FILE,
    SUPPORTED_EXTENSIONS,
    load_network_tariffs,
)
from solar_battery_simulator.price_cache import (
    DEFAULT_CACHE_DIR,
    cached_price_file,
    market_price_file,
    update_price_cache,
)
from solar_battery_simulator.simulator import (
    BATTERY_SUBSIDY_BASES,
    DEFAULT_ENERGY_EFFICIENCY_FEE,
    DEFAULT_EXCISE_FEE,
    DEFAULT_MARKET_OPERATOR_FEE,
    DEFAULT_OVE_SPTE_FEE,
    DEFAULT_POWER_FEES,
    DEFAULT_REFERENCE_SOLAR_KW,
    DEFAULT_TRANSMISSION_COSTS,
    DRAFT_OVE_SPTE_KWH_FEE,
    MultiScenarioAnalyzer,
    PowerFlowSimulator,
    SubsidyConfig,
)

# Headless backend: the simulator may draw figures from worker threads
matplotlib.use("Agg")

_ACCEPT = ",".join(SUPPORTED_EXTENSIONS)

# Persistent temp dir for uploaded files (lives for the process lifetime)
_upload_dir = Path(tempfile.mkdtemp(prefix="solar_sim_"))
# Original filename of each upload, by saved stem (e.g. "production" -> "my_pv.xlsx")
_upload_names: dict[str, str] = {}


def _display_name(path: str) -> str:
    """Short name for a data file: the original upload name, else the path as given."""
    p = Path(path)
    if p.parent == _upload_dir:
        return _upload_names.get(p.stem, p.name)
    return path


def _candidate_names(name: str) -> list[str]:
    """``name`` first, then the same stem with every other supported extension."""
    stem = Path(name).stem
    return [name] + [f"{stem}{ext}" for ext in SUPPORTED_EXTENSIONS if f"{stem}{ext}" != name]


def _find_data_file(name: str) -> str:
    """Locate a data file: uploaded files first, then data/ subdir, then cwd.

    Any supported extension (CSV, XLSX, XLSM, XLS) is accepted for the given stem,
    so ``"consumption.csv"`` also finds ``consumption.xlsx``.
    """
    for directory in (_upload_dir, Path("data"), None):
        for candidate_name in _candidate_names(name):
            candidate = directory / candidate_name if directory else Path(candidate_name)
            if candidate.exists():
                return str(candidate)
    return str(Path("data") / name)


async def _handle_upload(event, target_name: str, label_widget) -> bool:
    """Save an uploaded file under ``target_name``'s stem, keeping its own extension.

    ``event`` is NiceGUI's ``UploadEventArguments`` (file in ``event.file``). Returns
    whether the file was saved (False for an unsupported type).
    """
    name = event.file.name
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        label_widget.text = f"{name}: unsupported type (use {', '.join(SUPPORTED_EXTENSIONS)})"
        return False
    stem = Path(target_name).stem
    # Remove earlier uploads of this input in other formats so they can't shadow it.
    for old_ext in SUPPORTED_EXTENSIONS:
        (_upload_dir / f"{stem}{old_ext}").unlink(missing_ok=True)
    dest = _upload_dir / f"{stem}{ext}"
    dest.write_bytes(await event.file.read())
    _upload_names[stem] = name
    label_widget.text = f"{stem}: found ({name})"
    return True


def _data_files_section(inputs) -> Callable[[], None]:
    """Create file upload section — collapsed when files are already found.

    Also holds the reference capacity of the production file (registered in ``inputs``),
    since it describes that file rather than the simulated system. Returns a function that
    updates the section after files changed elsewhere.
    """

    def found(name: str) -> str | None:
        path = _find_data_file(name)
        return path if Path(path).exists() else None

    def refresh() -> None:
        prod, cons = found("production.csv"), found("consumption.csv")
        if prod and cons:
            summary.text = f"Using: {_display_name(prod)}, {_display_name(cons)}"
            summary.classes(replace="text-caption text-positive")
        else:
            summary.text = "Upload production and consumption files (CSV, XLSX or XLS)"
            summary.classes(replace="text-caption text-warning")
        for label, stem, path in (
            (prod_label, "production", prod),
            (cons_label, "consumption", cons),
        ):
            uploaded = path and Path(path).parent == _upload_dir
            label.text = f"{stem}: " + (
                f"found ({_display_name(path)})" if uploaded else "found" if path else "missing"
            )

    async def on_upload(event, target_name: str, label_widget) -> None:
        if await _handle_upload(event, target_name, label_widget):
            refresh()

    both_found = bool(found("production.csv") and found("consumption.csv"))
    with ui.expansion("Data Files", icon="folder_open", value=not both_found).classes("w-full"):
        summary = ui.label()

        with ui.row().classes("w-full q-gutter-sm items-center"):
            prod_label = ui.label().classes("text-caption")
            ui.upload(
                label="Upload",
                auto_upload=True,
                on_upload=lambda e: on_upload(e, "production.csv", prod_label),
            ).props(f"accept={_ACCEPT} flat dense").classes("max-w-[180px]")
            _number(
                "Reference power", "reference_solar_kw", inputs, step=0.1, min=0.1, suffix="kWp"
            ).classes("w-36").tooltip(
                "Installed capacity of the plant that recorded the production file; "
                "generation is scaled from it to the simulated solar size"
            )

        with ui.row().classes("w-full q-gutter-sm items-center"):
            cons_label = ui.label().classes("text-caption")
            ui.upload(
                label="Upload",
                auto_upload=True,
                on_upload=lambda e: on_upload(e, "consumption.csv", cons_label),
            ).props(f"accept={_ACCEPT} flat dense").classes("max-w-[180px]")

    refresh()
    return refresh


EXPORT_MODE_FIXED = "Fixed price"
EXPORT_MODE_MARKET = "Market price (SI day-ahead, last 365 days)"
EXPORT_PRICES_NAME = "export_prices.csv"
# Copy of the rolling price cache that came with a project file (upload dir only)
MARKET_PRICES_NAME = "market_prices.csv"


def _project_market_prices() -> Path | None:
    path = _upload_dir / MARKET_PRICES_NAME
    return path if path.exists() else None


def _export_prices(params: dict) -> tuple[str | None, str]:
    """(price file, alignment) for the selected export pricing mode.

    Fixed price -> (None, ...). Market price -> an uploaded / data/ ``export_prices``
    file (matched by exact time when it covers the consumption dates), otherwise the
    rolling last-year cache, always matched by month/day/time so any consumption year
    is compared against the latest 365 days of prices. Cached prices that came with a
    project file replace the cache, and any price file outside the uploads.
    """
    if params.get("export_price_mode", EXPORT_MODE_FIXED) != EXPORT_MODE_MARKET:
        return None, ALIGN_AUTO
    path = params.get("export_price_file") or _find_data_file(EXPORT_PRICES_NAME)
    from_project = _project_market_prices()
    if from_project and Path(path).parent != _upload_dir and not params.get("export_price_file"):
        return str(from_project), ALIGN_CALENDAR
    if Path(path).exists():
        return path, ALIGN_AUTO
    cached = cached_price_file(DEFAULT_CACHE_DIR)
    if cached is None:  # startup refresh not finished (or offline): try once now
        try:
            cached = market_price_file(DEFAULT_CACHE_DIR)
        except RuntimeError as exc:
            raise FileNotFoundError(f"Market export pricing: {exc}") from exc
    return cached, ALIGN_CALENDAR


# Rolling 1-year price cache: refreshed at startup and then every few hours, so new
# day-ahead prices (published ~13:00 for the next day) are picked up and old ones dropped.
PRICE_CACHE_REFRESH_SECONDS = 6 * 3600
_price_cache_status = {"text": "price cache: not updated yet"}


def _price_cache_status_text(summary: dict) -> str:
    if "path" not in summary:
        return f"price cache: unavailable ({'; '.join(summary['errors'])})"
    text = (
        f"1-year price cache: {summary['start']} \u2192 {summary['end']} ({summary['days']} days)"
    )
    if summary["errors"]:
        text += f" \u2014 {'; '.join(summary['errors'])}"
    return text


async def _price_cache_loop() -> None:
    while True:
        try:
            summary = await asyncio.to_thread(update_price_cache, DEFAULT_CACHE_DIR)
            _price_cache_status["text"] = _price_cache_status_text(summary)
        except Exception as exc:  # never let the refresher take the app down
            _price_cache_status["text"] = f"price cache: update failed ({exc})"
        print(_price_cache_status["text"])
        await asyncio.sleep(PRICE_CACHE_REFRESH_SECONDS)


async def _start_price_cache() -> None:
    if os.environ.get("PRICE_CACHE_AUTO_UPDATE", "1") != "0":
        app.state.price_cache_task = asyncio.create_task(_price_cache_loop())


app.on_startup(_start_price_cache)


def make_transmission_costs(b1, b2, b3, b4, b5):
    return {"block1": b1, "block2": b2, "block3": b3, "block4": b4, "block5": b5}


def make_monthly_power_fees(b1, b2, b3, b4, b5, jan_feb=None, nov_dec=None):
    """Power fees by block; block 1's season-part rates default to ``b1``."""
    return {
        "block1": b1,
        "block2": b2,
        "block3": b3,
        "block4": b4,
        "block5": b5,
        "block1_jan_feb": b1 if jan_feb is None else jan_feb,
        "block1_nov_dec": b1 if nov_dec is None else nov_dec,
    }


# Block 1 rates by part of the high season: (input key, tariff key, label)
SEASON_PART_INPUTS = (
    ("pf1_jan_feb", "block1_jan_feb", "Block 1 Jan\u2013Feb"),
    ("pf1_nov_dec", "block1_nov_dec", "Block 1 Nov\u2013Dec"),
)
# Sidebar inputs that show the network tariff rates
RATE_INPUTS = (
    *(f"tb{i}" for i in range(1, 6)),
    *(f"pf{i}" for i in range(1, 6)),
    *(key for key, _, _ in SEASON_PART_INPUTS),
)


TARIFF_MANUAL = "manual"


def _tariff_file() -> Path:
    """Network tariff file: upload / data/ / cwd, else the copy shipped next to the code."""
    found = Path(_find_data_file(NETWORK_TARIFF_FILE))
    if found.exists():
        return found
    return BUNDLED_TARIFF_FILE


def _load_tariffs() -> tuple[dict, str | None]:
    """(tariffs by user group, error text); empty tariffs when the file is missing/invalid."""
    path = _tariff_file()
    try:
        return load_network_tariffs(path), None
    except (OSError, ValueError) as exc:
        return {}, f"{path.name}: {exc}"


def _tariff_options(tariffs: dict) -> dict[str, str]:
    options = {group: f"User group {group}" for group in tariffs}
    options[TARIFF_MANUAL] = "Manual"
    return options


def _default_tariff_group(tariffs: dict) -> str:
    if DEFAULT_TARIFF_GROUP in tariffs:
        return DEFAULT_TARIFF_GROUP
    return next(iter(tariffs), TARIFF_MANUAL)


def resolve_network_tariffs(params: dict) -> tuple[dict, dict]:
    """(transmission_costs, monthly_power_fees) for the selected source.

    A user group is read from the tariff file at run time; ``"manual"`` (or no
    selection) uses the tb1-5 / pf1-5 / pf1_jan_feb / pf1_nov_dec inputs.
    """
    group = params.get("tariff_group", TARIFF_MANUAL)
    if group and group != TARIFF_MANUAL:
        tariffs = load_network_tariffs(_tariff_file())
        if group not in tariffs:
            raise ValueError(f"User group {group} not found in {NETWORK_TARIFF_FILE}")
        return (
            dict(tariffs[group]["transmission_costs"]),
            dict(tariffs[group]["monthly_power_fees"]),
        )
    return (
        make_transmission_costs(*(params[f"tb{i}"] for i in range(1, 6))),
        make_monthly_power_fees(
            *(params[f"pf{i}"] for i in range(1, 6)),
            jan_feb=params.get("pf1_jan_feb"),
            nov_dec=params.get("pf1_nov_dec"),
        ),
    )


def _ove_spte_kwh_fee(params: dict) -> float:
    value = params.get("ove_spte_kwh_fee")
    return DRAFT_OVE_SPTE_KWH_FEE if value is None else float(value)


def _levy_fees(params: dict) -> dict[str, float]:
    """Per-kWh levy rates; a missing or cleared input counts as its default."""
    keys = ("excise_fee", "energy_efficiency_fee", "market_operator_fee")
    return {k: float(DEFAULTS[k] if params.get(k) is None else params[k]) for k in keys}


def _show_input_warnings(warnings: list[str]) -> None:
    """Toast plus a line that stays with the results, e.g. when the input was trimmed."""
    for warning in warnings:
        ui.notify(warning, type="warning", multi_line=True, timeout=10000)
        with ui.row().classes("items-center no-wrap text-warning"):
            ui.icon("warning")
            ui.label(warning)


async def run_single_simulation(params: dict, results_container, spinner):
    """Run a single scenario simulation in a background thread."""
    spinner.visible = True
    results_container.clear()

    def _run():
        heating_config = None
        if params["add_heating_load"]:
            heating_config = {
                "heating_kwh": params["heating_kwh"],
                "start_hour": params["heating_start_hour"],
                "end_hour": params["heating_end_hour"],
            }

        max_power_by_block = None
        if params["enable_power_smoothing"]:
            max_power_by_block = {
                1: params["max_power_block1"],
                2: params["max_power_block2"],
                3: params["max_power_block3"],
                4: params["max_power_block4"],
                5: params["max_power_block5"],
            }

        export_price_file, export_price_alignment = _export_prices(params)
        transmission_costs, monthly_power_fees = resolve_network_tariffs(params)
        sim = PowerFlowSimulator(
            solar_panel_power_kw=params["solar_power"],
            inverter_power_kw=params["inverter_power"],
            battery_capacity_kwh=params["battery_capacity"],
            battery_c_rate=params["battery_c_rate"],
            battery_efficiency=params["battery_efficiency"],
            peak_price=params["peak_price"],
            off_peak_price=params["off_peak_price"],
            transmission_costs=transmission_costs,
            monthly_power_fees=monthly_power_fees,
            ove_spte_fee=params["ove_spte_fee"],
            ove_spte_per_kwh=params.get("ove_spte_per_kwh", False),
            ove_spte_kwh_fee=_ove_spte_kwh_fee(params),
            **_levy_fees(params),
            enable_power_smoothing=params["enable_power_smoothing"],
            min_soc_reserve=params["min_soc_reserve"],
            max_power_by_block=max_power_by_block,
            heating_config=heating_config,
            production_file=params.get("production_file", _find_data_file("production.csv")),
            consumption_file=params.get("consumption_file", _find_data_file("consumption.csv")),
            export_price_file=export_price_file,
            export_price_alignment=export_price_alignment,
            export_fee_eur_mwh=params.get("export_fee", 0.0),
            reference_solar_kw=params.get("reference_solar_kw") or DEFAULT_REFERENCE_SOLAR_KW,
        )

        sim.load_and_align_data()
        sim.scale_solar_generation()
        sim.simulate_power_flows()

        cost_analysis = sim.calculate_costs_and_savings(
            peak_price=params["peak_price"],
            off_peak_price=params["off_peak_price"],
            export_price=params["export_price"],
        )

        transmission_breakdown = sim.calculate_transmission_cost_breakdown()
        ove_spte = sim.calculate_ove_spte_cost(sim.max_power_by_block_simulated)

        # Full-year power flow chart (zoomable ECharts, built in the worker thread)
        r = sim.simulation_results
        chart_options = power_flow_chart_options(r, sim.kw_factor)
        # Summary stats
        total_consumption = r["consumption_kwh"].sum()
        total_solar = r["solar_generation_kwh"].sum()
        total_import = r["grid_import_kwh"].sum()
        total_export = r["grid_export_kwh"].sum()
        self_sufficiency = (
            (1 - total_import / total_consumption) * 100 if total_consumption > 0 else 0
        )
        avg_soc = r["battery_soc_percent"].mean()
        cycles = (
            (r["battery_charge_kwh"].sum() + r["battery_discharge_kwh"].sum())
            / (2 * params["battery_capacity"])
            if params["battery_capacity"] > 0
            else 0
        )

        return {
            "cost_analysis": cost_analysis,
            "input_warnings": sim.input_warnings,
            "transmission_breakdown": transmission_breakdown,
            "ove_spte": ove_spte,
            "chart_options": chart_options,
            "market_export": sim.export_price_file is not None,
            "total_consumption": total_consumption,
            "total_solar": total_solar,
            "total_import": total_import,
            "total_export": total_export,
            "self_sufficiency": self_sufficiency,
            "avg_soc": avg_soc,
            "cycles": cycles,
        }

    try:
        result = await asyncio.to_thread(_run)
    except Exception as e:
        spinner.visible = False
        with results_container:
            ui.notify(f"Simulation failed: {e}", type="negative")
        return

    spinner.visible = False
    ca = result["cost_analysis"]

    with results_container:
        ui.label("Results").classes("text-h5 q-mt-md")
        _show_input_warnings(result["input_warnings"])

        # Summary cards
        with ui.row().classes("q-gutter-md q-mt-sm"):
            _metric_card("Baseline Cost", f"\u20ac{ca['baseline_cost']:,.0f}/yr")
            _metric_card("Solar+Battery Cost", f"\u20ac{ca['solar_battery_cost']:,.0f}/yr")
            _metric_card("Annual Savings", f"\u20ac{ca['savings_vs_baseline']:,.0f}/yr")
            _metric_card("Self-Sufficiency", f"{result['self_sufficiency']:.1f}%")

        with ui.row().classes("q-gutter-md q-mt-sm"):
            _metric_card("Solar Generation", f"{result['total_solar']:,.0f} kWh/yr")
            _metric_card("Grid Import", f"{result['total_import']:,.0f} kWh/yr")
            _metric_card("Grid Export", f"{result['total_export']:,.0f} kWh/yr")
            _metric_card("Export Revenue", f"\u20ac{ca['export_revenue']:,.0f}/yr")
            _metric_card(
                "Avg Export Price" + (" (market)" if result["market_export"] else ""),
                f"\u20ac{ca['avg_export_price']:.4f}/kWh",
            )
            _metric_card("Avg SOC", f"{result['avg_soc']:.1f}%")
            _metric_card("Battery Cycles", f"{result['cycles']:.1f}/yr")

        # Power flow plot: whole year, zoomable, with a date window selector above it
        ui.label("Power Flow Visualization").classes("text-h6 q-mt-lg")
        _power_flow_chart(result["chart_options"])

        # Levies on top of the energy price and network charges
        ui.label("Levies").classes("text-h6 q-mt-lg")
        with ui.row().classes("q-gutter-md q-mt-sm"):
            for label, key in (
                ("OVE-SPTE", "ove_spte_cost"),
                ("Excise Duty", "excise_cost"),
                ("Energy Efficiency", "energy_efficiency_cost"),
                ("Market Operator", "market_operator_cost"),
            ):
                _metric_card(label, f"\u20ac{ca[key]:,.0f}/yr")

        # Transmission breakdown table
        tb = result["transmission_breakdown"]
        if tb:
            ui.label("Transmission Cost Breakdown").classes("text-h6 q-mt-lg")
            rows = []
            for block_name, data in tb.items():
                rows.append(
                    {
                        "Block": block_name.replace("_", " ").title(),
                        "Intervals": data["intervals"],
                        "% of Year": f"{data['percentage_of_year']:.1f}",
                        "Import (kWh)": f"{data['total_import_kwh']:.1f}",
                        "Rate (\u20ac/kWh)": f"{data['transmission_rate_eur_per_kwh']:.5f}",
                        "Trans. Cost (\u20ac)": f"{data['transmission_cost_eur']:.2f}",
                        "Max Power (kW)": f"{data['max_import_power_kw']:.1f}",
                        "Annual Fee (\u20ac)": f"{data['annual_power_fee_eur']:.2f}",
                    }
                )
            columns = [{"name": k, "label": k, "field": k, "sortable": True} for k in rows[0]]
            ui.table(columns=columns, rows=rows).classes("q-mt-sm")


# Days shown when the power flow chart first opens; None = the whole period (yearly overview).
# The user narrows it with the start/end dates or by zooming.
POWER_FLOW_INITIAL_DAYS: int | None = None
_CHART_TIME_FMT = "%Y-%m-%d %H:%M"
# ECharts cascading time-axis labels (picked by tick granularity)
_TIME_LABELS = {
    "year": "{yyyy}",
    "month": "{MMM} {yyyy}",
    "day": "{d} {MMM}",
    "hour": "{HH}:{mm}",
    "minute": "{HH}:{mm}",
}
_CHART_AXIS = {
    "axisLabel": {"color": "#9e9e9e"},
    "axisLine": {"lineStyle": {"color": "#757575"}},
    "splitLine": {"lineStyle": {"color": "rgba(128,128,128,0.25)"}},
    "nameTextStyle": {"color": "#9e9e9e"},
}


def power_flow_days(first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last calendar day covered by interval-end labels ``first``..``last``.

    A label at midnight closes the previous day's last interval, so it belongs to that day.
    """
    return first.normalize(), (last - pd.Timedelta(minutes=1)).normalize()


def power_flow_range(
    start: str, end: str, first: pd.Timestamp, last: pd.Timestamp
) -> tuple[str, str]:
    """Zoom range (chart time strings) showing the days ``start``..``end``, both inclusive.

    Swapped dates are reordered and the range is clamped to the data ``first``..``last``.
    """
    day = pd.Timedelta(days=1)
    s, e = sorted((pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()))
    begin = max(first, min(s, last - day))  # at least one day shown, never before the data
    stop = min(e + day, last)
    if stop <= begin:
        stop = min(begin + day, last)
    return begin.strftime(_CHART_TIME_FMT), stop.strftime(_CHART_TIME_FMT)


POWER_FLOW_PRESET_LAST7 = "last7"
POWER_FLOW_PRESET_WINTER = "winter"


def power_flow_preset_range(
    first_day: pd.Timestamp, last_day: pd.Timestamp, preset: str
) -> tuple[str, str]:
    """Start/end dates (``YYYY-MM-DD``, inclusive) for a chart preset button.

    ``last7`` is the last 7 days of data (clamped when the data is shorter);
    ``winter`` is Dec 1 .. Jan 31 around the turn of the year inside the data
    (December of the last year present, January of the next), falling back to
    the whole period when the data holds neither December nor January.
    """
    first_day = pd.Timestamp(first_day).normalize()
    last_day = pd.Timestamp(last_day).normalize()
    if last_day < first_day:
        first_day, last_day = last_day, first_day
    if preset == POWER_FLOW_PRESET_LAST7:
        start = max(first_day, last_day - pd.Timedelta(days=6))
        return start.strftime("%Y-%m-%d"), last_day.strftime("%Y-%m-%d")
    if preset == POWER_FLOW_PRESET_WINTER:
        dec1 = pd.Timestamp(year=last_day.year, month=12, day=1)
        if last_day < dec1:
            dec1 = pd.Timestamp(year=last_day.year - 1, month=12, day=1)
        jan31 = pd.Timestamp(year=dec1.year + 1, month=1, day=31)
        start, end = max(first_day, dec1), min(last_day, jan31)
        if start > end:  # no Dec/Jan in the data: show everything
            start, end = first_day, last_day
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    raise ValueError(f"Unknown power flow preset: {preset!r}")


_DEFAULT_DAYS: Any = object()  # sentinel: read POWER_FLOW_INITIAL_DAYS at call time


def power_flow_chart_options(
    results: pd.DataFrame, kw_factor: float, initial_days: int | None = _DEFAULT_DAYS
) -> dict:
    """ECharts options for the full-period power flow plot (power, SOC, grid; linked zoom).

    ``initial_days`` (default ``POWER_FLOW_INITIAL_DAYS``) is the opening span from the first
    day; ``None`` or ``<= 0`` opens on the whole period.
    """
    if initial_days is _DEFAULT_DAYS:
        initial_days = POWER_FLOW_INITIAL_DAYS
    times = pd.to_datetime(results["datetime"])
    values = pd.DataFrame(
        {
            "solar": results["solar_generation_kwh"] * kw_factor,
            "consumption": results["consumption_kwh"] * kw_factor,
            "soc": results["battery_soc_percent"],
            "import": results["grid_import_kwh"] * kw_factor,
            "export": -results["grid_export_kwh"] * kw_factor,
        }
    ).round(2)
    values.insert(0, "time", times.dt.strftime(_CHART_TIME_FMT))
    first, last = times.min(), times.max()
    first_day, last_day = power_flow_days(first, last)
    end_day = (
        last_day
        if initial_days is None or initial_days <= 0
        else first_day + pd.Timedelta(days=initial_days - 1)
    )
    zoom = power_flow_range(str(first_day.date()), str(end_day.date()), first, last)

    def series(name, dim, color, grid, area=True):
        return {
            "name": name,
            "type": "line",
            "encode": {"x": "time", "y": dim},
            "xAxisIndex": grid,
            "yAxisIndex": grid,
            "showSymbol": False,
            "sampling": "lttb",
            "lineStyle": {"width": 1.2},
            "color": color,
            **({"areaStyle": {"opacity": 0.2}} if area else {}),
        }

    grids = [("8%", "28%"), ("44%", "18%"), ("70%", "18%")]
    y_names = ["Power (kW)", "Battery SOC (%)", "Grid (kW)"]
    zoom_range = {"startValue": zoom[0], "endValue": zoom[1]}
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "textStyle": {"color": "#bdbdbd"},
        "dataset": {
            "dimensions": list(values.columns),
            "source": values.values.tolist(),
        },
        "legend": {"top": 0, "textStyle": {"color": "#bdbdbd"}},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "toolbox": {
            "right": 10,
            "feature": {"dataZoom": {"yAxisIndex": "none"}, "restore": {}},
            "iconStyle": {"borderColor": "#9e9e9e"},
        },
        "grid": [{"left": 70, "right": 30, "top": top, "height": height} for top, height in grids],
        "xAxis": [
            {
                "type": "time",
                "gridIndex": i,
                **_CHART_AXIS,
                "axisLabel": {
                    "color": "#9e9e9e",
                    "show": i == len(grids) - 1,
                    "hideOverlap": True,
                    "formatter": _TIME_LABELS,
                },
            }
            for i in range(len(grids))
        ],
        "yAxis": [
            {
                "type": "value",
                "gridIndex": i,
                "name": name,
                "nameLocation": "middle",
                "nameGap": 50,
                **_CHART_AXIS,
                **({"min": 0, "max": 100} if i == 1 else {}),
            }
            for i, name in enumerate(y_names)
        ],
        "dataZoom": [
            {"type": "inside", "xAxisIndex": [0, 1, 2], **zoom_range},
            {
                "type": "slider",
                "xAxisIndex": [0, 1, 2],
                "bottom": 10,
                "height": 28,
                "textStyle": {"color": "#9e9e9e"},
                "labelFormatter": "{yyyy}-{MM}-{dd}",
                **zoom_range,
            },
        ],
        "series": [
            series("Solar", "solar", "#ff9800", 0),
            series("Consumption", "consumption", "#42a5f5", 0, area=False),
            series("Battery SOC", "soc", "#66bb6a", 1),
            series("Grid import", "import", "#ef5350", 2),
            series("Grid export", "export", "#ab47bc", 2),
        ],
    }


def zoom_dates(event: dict, first: pd.Timestamp, last: pd.Timestamp) -> tuple[str, str] | None:
    """Start and end dates (``YYYY-MM-DD``, inclusive) of a manual ``datazoom`` event.

    Slider events carry ``start``/``end`` (percent of the data range), inside zoom/pan a
    ``batch`` of them. Zooms dispatched by the date fields themselves carry ``startValue``
    and are ignored (``None``), as are events without percentages.
    """
    zoom = (event.get("batch") or [event])[0]
    if "startValue" in zoom:
        return None
    start, end = zoom.get("start"), zoom.get("end")
    if not isinstance(start, int | float) or not isinstance(end, int | float):
        return None
    span = last - first
    t0 = first + span * (start / 100)
    t1 = first + span * (end / 100) - pd.Timedelta(minutes=1)  # midnight end = previous day
    d0, d1 = t0.normalize(), max(t1.normalize(), t0.normalize())
    return d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d")


def _date_field(label: str, value: str, min_d: str, max_d: str) -> ui.input:
    """Date input (``YYYY-MM-DD``) with a calendar popup limited to ``min_d``..``max_d``."""
    with ui.input(label, value=value).props("dense outlined").classes("w-40") as field:
        with ui.menu().props("no-parent-event") as menu:
            ui.date(mask="YYYY-MM-DD").bind_value(field).props(
                f":options=\"d => d >= '{min_d}' && d <= '{max_d}'\""
                f' default-year-month="{min_d[:7]}"'
            ).on_value_change(menu.close)
        with field.add_slot("append"):
            ui.icon("edit_calendar").on("click", menu.open).classes("cursor-pointer")
    return field


def _power_flow_chart(options: dict) -> None:
    """Start/end date selector above a zoomable full-period power flow chart."""
    source = options["dataset"]["source"]
    first, last = pd.Timestamp(source[0][0]), pd.Timestamp(source[-1][0])
    first_day, last_day = power_flow_days(first, last)
    zoom = options["dataZoom"][0]
    init_start = pd.Timestamp(zoom["startValue"]).strftime("%Y-%m-%d")
    init_end = (pd.Timestamp(zoom["endValue"]) - pd.Timedelta(minutes=1)).strftime("%Y-%m-%d")

    syncing = False  # fields updated programmatically: don't re-zoom from their change events

    def set_dates(start: str, end: str) -> None:
        nonlocal syncing
        syncing = True
        try:
            start_input.value, end_input.value = start, end
        finally:
            syncing = False

    def apply(_=None) -> None:
        if syncing:
            return
        try:
            rng = power_flow_range(start_input.value, end_input.value, first, last)
        except ValueError:  # half-typed date
            return
        chart.run_chart_method(
            "dispatchAction", {"type": "dataZoom", "startValue": rng[0], "endValue": rng[1]}
        )

    history = {"prev": None}  # range before the last preset/zoom, for Back

    def remember() -> None:
        history["prev"] = (start_input.value, end_input.value)

    def shift(direction: int) -> None:
        try:
            s, e = sorted((pd.Timestamp(start_input.value), pd.Timestamp(end_input.value)))
        except ValueError:
            return
        span = e - s + pd.Timedelta(days=1)
        s, e = s + direction * span, e + direction * span
        if s < first_day:
            s, e = first_day, first_day + span - pd.Timedelta(days=1)
        if e > last_day:
            s, e = max(first_day, last_day - span + pd.Timedelta(days=1)), last_day
        remember()
        set_dates(str(s.date()), str(e.date()))
        apply()

    def whole_period() -> None:
        remember()
        set_dates(str(first_day.date()), str(last_day.date()))
        apply()

    def apply_preset(preset: str) -> None:
        start, end = power_flow_preset_range(first_day, last_day, preset)
        remember()
        set_dates(start, end)
        apply()

    def go_back() -> None:
        prev = history["prev"]
        if prev is None:
            ui.notify("Nothing to go back to yet", type="info")
            return
        current = (start_input.value, end_input.value)
        set_dates(*prev)
        apply()
        history["prev"] = current

    min_d, max_d = first_day.strftime("%Y/%m/%d"), last_day.strftime("%Y/%m/%d")
    with ui.row().classes("items-center q-gutter-sm q-mt-sm"):
        ui.button(icon="chevron_left", on_click=lambda: shift(-1)).props(
            "flat round dense"
        ).tooltip("Previous period of the same length")
        start_input = _date_field("Start date", init_start, min_d, max_d)
        end_input = _date_field("End date", init_end, min_d, max_d)
        ui.button(icon="chevron_right", on_click=lambda: shift(1)).props(
            "flat round dense"
        ).tooltip("Next period of the same length")
        ui.button("Whole period", icon="zoom_out_map", on_click=whole_period).props(
            "flat dense no-caps"
        )
        ui.button(
            "Last 7 days",
            icon="date_range",
            on_click=lambda: apply_preset(POWER_FLOW_PRESET_LAST7),
        ).props("flat dense no-caps")
        ui.button(
            "Winter peak (Dec-Jan)",
            icon="ac_unit",
            on_click=lambda: apply_preset(POWER_FLOW_PRESET_WINTER),
        ).props("flat dense no-caps")
        ui.button("Back", icon="undo", on_click=go_back).props("flat dense no-caps").tooltip(
            "Restore the range before the last preset or zoom"
        )
        ui.label("Scroll / drag on the chart or use the slider to zoom").classes(
            "text-caption text-grey"
        )
    chart = ui.echart(options).classes("w-full").style("height: 680px")
    start_input.on_value_change(apply)
    end_input.on_value_change(apply)

    def follow_zoom(e) -> None:
        dates = zoom_dates(e.args or {}, first, last)
        if dates and dates != (start_input.value, end_input.value):
            history["prev"] = (start_input.value, end_input.value)
            set_dates(*dates)

    # Toolbox "restore" resets the zoom to the opening range without a datazoom event
    chart.on("chart:restore", lambda _: set_dates(init_start, init_end))
    chart.on(
        "chart:datazoom",
        follow_zoom,
        ["start", "end", "batch", "startValue"],
        throttle=0.2,
        leading_events=False,
    )


def _metric_card(label: str, value: str):
    with ui.card().classes("p-4 text-center min-w-[140px]"):
        ui.label(value).classes("text-h6 text-weight-bold")
        ui.label(label).classes("text-caption text-grey-7")


@dataclass(frozen=True)
class HeatmapSpec:
    """One batch heatmap: a result column over the solar × battery grid."""

    key: str  # tab / file name
    tab: str
    column: str  # column in MultiScenarioAnalyzer.results
    best: str  # "max" or "min": which inverter size wins a (solar, battery) cell
    title: str
    unit: str
    decimals: int
    colors: tuple[str, ...]  # low -> high
    cap: float | None = None  # values above are shown as "<cap>+" (e.g. never paid back)


_VIRIDIS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")
_RDYLGN = ("#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#91cf60", "#1a9850")
_YLGN = ("#ffffe5", "#d9f0a3", "#78c679", "#238443", "#004529")
PAYBACK_CAP_YEARS = 20

BATCH_HEATMAPS = (
    HeatmapSpec(
        "savings", "Savings", "savings_vs_baseline", "max", "Annual savings", "€/yr", 0, _VIRIDIS
    ),
    HeatmapSpec(
        "payback",
        "ROI",
        "payback_years",
        "min",
        "Payback period",
        "years",
        1,
        _RDYLGN[::-1],
        cap=PAYBACK_CAP_YEARS,
    ),
    HeatmapSpec(
        "self_sufficiency",
        "Self-Sufficiency",
        "self_sufficiency_percent",
        "max",
        "Self-sufficiency",
        "%",
        1,
        _YLGN,
    ),
    HeatmapSpec("npv", "NPV", "npv", "max", "NPV", "€", 0, _RDYLGN),  # title gets the horizon
)
_PLOT_BG = "#1d1d1d"  # background of downloaded PNGs (chart text is light grey)


def heatmap_grid(results: pd.DataFrame, spec: HeatmapSpec) -> pd.DataFrame:
    """Best value per (solar, battery) cell over all inverter sizes, with that inverter.

    Columns: ``solar_kw``, ``battery_kwh``, ``inverter_kw``, ``value`` (capped at
    ``spec.cap``), ``capped`` (raw value was above the cap, e.g. never paid back).
    """
    df = results[["solar_panel_power_kw", "battery_capacity_kwh", "inverter_power_kw"]].copy()
    df["raw"] = pd.to_numeric(results[spec.column], errors="coerce")
    df = df[df["raw"].notna()]
    if df.empty:
        return pd.DataFrame(columns=["solar_kw", "battery_kwh", "inverter_kw", "value", "capped"])
    # Pick the winner on raw values (so 25 beats 30 years even though both show as "20+")
    keys = ["solar_panel_power_kw", "battery_capacity_kwh"]
    values = df.groupby(keys)["raw"]
    best = df.loc[values.idxmax() if spec.best == "max" else values.idxmin()].copy()
    best["capped"] = best["raw"] > spec.cap if spec.cap is not None else False
    best["value"] = best["raw"].clip(upper=spec.cap) if spec.cap is not None else best["raw"]
    best = best.drop(columns="raw")
    return (
        best.rename(
            columns={
                "solar_panel_power_kw": "solar_kw",
                "battery_capacity_kwh": "battery_kwh",
                "inverter_power_kw": "inverter_kw",
            }
        )
        .sort_values(["battery_kwh", "solar_kw"])
        .reset_index(drop=True)
    )


def _fmt_kw(x: float) -> str:
    return f"{x:g}"


def _fmt_value(spec: HeatmapSpec, value: float, capped: bool) -> str:
    text = f"{value:,.{spec.decimals}f}"
    return f"{text}+" if capped else text


def heatmap_chart_options(grid: pd.DataFrame, spec: HeatmapSpec) -> dict:
    """ECharts heatmap: solar on x, battery on y; each cell shows best value + inverter."""
    solars = sorted(grid["solar_kw"].unique())
    batteries = sorted(grid["battery_kwh"].unique())
    data = []
    for row in grid.itertuples():
        label = _fmt_value(spec, row.value, row.capped)
        inverter = f"{_fmt_kw(row.inverter_kw)} kW"
        data.append(
            {
                "value": [
                    solars.index(row.solar_kw),
                    batteries.index(row.battery_kwh),
                    round(float(row.value), spec.decimals),
                ],
                "name": (
                    f"Solar {_fmt_kw(row.solar_kw)} kW · Battery {_fmt_kw(row.battery_kwh)} kWh"
                    f"<br>Best inverter: {inverter}"
                    f"<br><b>{spec.title}: {label} {spec.unit}</b>"
                ),
                "label": {"formatter": f"{{main|{label}}}\n{{inv|{inverter}}}"},
            }
        )
    lo = float(grid["value"].min()) if len(grid) else 0
    hi = float(grid["value"].max()) if len(grid) else 1
    axis_style = {
        "axisLabel": {"color": "#9e9e9e"},
        "axisLine": {"lineStyle": {"color": "#757575"}},
        "nameTextStyle": {"color": "#9e9e9e"},
        "nameLocation": "middle",
        "splitArea": {"show": False},
    }
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "title": {
            "text": f"{spec.title} ({spec.unit}) — best inverter per cell",
            "left": "center",
            "textStyle": {"color": "#e0e0e0", "fontSize": 15},
        },
        "tooltip": {"position": "top", ":formatter": "p => p.name"},
        "toolbox": {
            "right": 10,
            "feature": {
                "saveAsImage": {
                    "name": f"batch_{spec.key}",
                    "pixelRatio": 2,
                    "backgroundColor": _PLOT_BG,
                    "title": "Save PNG",
                }
            },
            "iconStyle": {"borderColor": "#9e9e9e"},
        },
        "grid": {"left": 80, "right": 110, "top": 50, "bottom": 60, "containLabel": False},
        "xAxis": {
            "type": "category",
            "data": [_fmt_kw(s) for s in solars],
            "name": "Solar (kW)",
            "nameGap": 32,
            **axis_style,
        },
        "yAxis": {
            "type": "category",
            "data": [_fmt_kw(b) for b in batteries],
            "name": "Battery (kWh)",
            "nameGap": 50,
            **axis_style,
        },
        "visualMap": {
            "min": lo,
            "max": hi if hi > lo else lo + 1,
            "calculable": True,
            "orient": "vertical",
            "right": 10,
            "top": "middle",
            "precision": spec.decimals,
            "inRange": {"color": list(spec.colors)},
            "textStyle": {"color": "#bdbdbd"},
            "text": [spec.unit, ""],
        },
        "series": [
            {
                "type": "heatmap",
                "data": data,
                "label": {
                    "show": len(solars) * len(batteries) <= 400,
                    "color": "#fff",
                    "textBorderColor": "rgba(0,0,0,0.7)",
                    "textBorderWidth": 2,
                    "fontSize": 11,
                    "lineHeight": 14,
                    "rich": {
                        "main": {
                            "fontSize": 11,
                            "lineHeight": 14,
                            "color": "#fff",
                            "textBorderColor": "rgba(0,0,0,0.7)",
                            "textBorderWidth": 2,
                        },
                        "inv": {
                            "fontSize": 10,
                            "lineHeight": 13,
                            "color": "#e0e0e0",
                            "textBorderColor": "rgba(0,0,0,0.7)",
                            "textBorderWidth": 2,
                        },
                    },
                },
                "itemStyle": {"borderColor": _PLOT_BG, "borderWidth": 1},
                "emphasis": {"itemStyle": {"borderColor": "#fff", "borderWidth": 2}},
            }
        ],
    }


def heatmap_csv_bytes(grid: pd.DataFrame, spec: HeatmapSpec) -> bytes:
    """Heatmap grid as CSV (battery rows × solar columns), Slovenian locale like the table export."""
    pivot = grid.pivot(index="battery_kwh", columns="solar_kw", values="value").round(
        max(spec.decimals, 2)
    )
    pivot.columns = [f"Solar {_fmt_kw(c)} kW" for c in pivot.columns]
    pivot.index = [_fmt_kw(i) for i in pivot.index]
    pivot.index.name = f"Battery (kWh) \\ {spec.title} ({spec.unit})"
    text = pivot.to_csv(sep=";", decimal=",", lineterminator="\r\n")
    return text.encode("utf-8-sig")


def heatmap_cell(grid: pd.DataFrame, data_index) -> tuple[float, float, float] | None:
    """(solar kW, inverter kW, battery kWh) of a clicked heatmap cell.

    ``data_index`` is the ECharts ``dataIndex``: the series data is built from ``grid`` in
    row order, so it is the grid's positional row index.
    """
    if not isinstance(data_index, int) or not 0 <= data_index < len(grid):
        return None
    row = grid.iloc[data_index]
    return float(row["solar_kw"]), float(row["inverter_kw"]), float(row["battery_kwh"])


def scenario_text(cell: tuple[float, float, float]) -> str:
    solar, inverter, battery = cell
    return (
        f"Solar {_fmt_kw(solar)} kW · Inverter {_fmt_kw(inverter)} kW · "
        f"Battery {_fmt_kw(battery)} kWh"
    )


# Callback for a picked heatmap cell: (solar kW, inverter kW, battery kWh), run now?
ScenarioPick = Callable[[tuple[float, float, float], bool], Awaitable[None] | None]


def _heatmap_height(grid: pd.DataFrame) -> int:
    rows = max(grid["battery_kwh"].nunique(), 1)
    return max(360, min(900, 42 * rows + 150))


def _batch_heatmap(
    grid: pd.DataFrame,
    spec: HeatmapSpec,
    on_pick: ScenarioPick | None = None,
    params: dict | None = None,
) -> None:
    """Interactive heatmap with PNG / CSV download buttons.

    With ``on_pick``, a left click on a cell adopts its scenario into the Single Scenario
    tab; a right click opens a menu to adopt it or to run it right away. ``params``
    names the download files after the System Specs sizes when available.
    """
    if grid.empty:
        ui.label("No valid scenarios for this metric.").classes("text-grey q-pa-md")
        return
    png_name = heatmap_download_name(spec.key, params, "png")
    csv_name = heatmap_download_name(spec.key, params, "csv")

    async def download_png() -> None:
        url = await chart.run_chart_method(
            "getDataURL",
            {
                "type": "png",
                "pixelRatio": 2,
                "backgroundColor": _PLOT_BG,
                "excludeComponents": ["toolbox"],
            },
        )
        if isinstance(url, str) and "," in url:
            ui.download.content(base64.b64decode(url.split(",", 1)[1]), png_name)
        else:
            ui.notify("Could not export the chart image", type="warning")

    with ui.row().classes("items-center q-gutter-sm"):
        ui.button("PNG", icon="image", on_click=download_png).props("outline dense")
        ui.button(
            "CSV",
            icon="download",
            on_click=lambda: ui.download.content(heatmap_csv_bytes(grid, spec), csv_name),
        ).props("outline dense")
        hint = "Hover a cell for details; drag the colour bar to filter."
        if on_pick:
            hint += " Click a cell to use it in Single Scenario; right-click for more."
        ui.label(hint).classes("text-caption text-grey")
    with ui.element("div").classes("w-full"):
        chart = (
            ui.echart(heatmap_chart_options(grid, spec))
            .classes("w-full")
            .style(f"height: {_heatmap_height(grid)}px")
        )
        if on_pick is None:
            return
        picked: dict = {"cell": None, "fresh": False}

        async def pick(run: bool) -> None:
            if picked["cell"] is not None:
                await _maybe_await(on_pick(picked["cell"], run))

        async def left_click(e) -> None:
            cell = heatmap_cell(grid, e.data_index)
            if cell is not None:
                await _maybe_await(on_pick(cell, False))

        def right_click(e) -> None:
            picked["cell"] = heatmap_cell(grid, (e.args or {}).get("dataIndex"))
            picked["fresh"] = picked["cell"] is not None
            if picked["cell"] is not None:
                header.set_text(scenario_text(picked["cell"]))

        def menu_shown() -> None:
            # The chart's contextmenu event reaches the server before the menu opens; without
            # one (right-click beside the cells) there is nothing to pick, so close again.
            if not picked["fresh"]:
                menu.close()
            picked["fresh"] = False

        chart.on_point_click(left_click)
        chart.on("chart:contextmenu", right_click, ["dataIndex", "componentType"])
        with ui.context_menu() as menu:
            header = ui.item_label("").props("header").classes("text-weight-bold")
            ui.separator()
            ui.menu_item("Set parameters to Single Scenario tab", lambda: pick(False))
            ui.menu_item("Run this scenario now", lambda: pick(True))
        menu.on("show", menu_shown)


async def _maybe_await(result) -> None:
    if inspect.isawaitable(result):
        await result


class _BatchStopped(Exception):
    """Raised inside the batch worker when the user pressed Stop Analysis."""


async def run_batch_analysis(
    params: dict,
    results_container,
    spinner,
    stop_event: threading.Event | None = None,
    on_pick: ScenarioPick | None = None,
    view: dict | None = None,
):
    """Run batch analysis in a background thread with progress tracking.

    Setting ``stop_event`` ends the run after the scenario currently simulating.
    ``on_pick`` is called when a heatmap cell is picked (see ``_batch_heatmap``).
    ``view`` keeps the selected heatmap subtab from one run to the next.
    """
    view = {} if view is None else view
    stop_event = stop_event or threading.Event()
    spinner.visible = True
    results_container.clear()

    # Progress tracking — shared between background thread and UI timer
    progress = {"current": 0, "total": 0, "phase": "Initializing..."}

    with results_container:
        progress_bar = ui.linear_progress(value=0, show_value=False).classes("w-full q-mt-sm")
        progress_label = ui.label("Initializing...").classes("text-caption")

    def _update_progress():
        total = progress["total"]
        analyzer = progress.get("analyzer")
        current = len(analyzer.results) if analyzer and hasattr(analyzer, "results") else 0
        if total > 0:
            progress_bar.set_value(current / total)
            progress_label.set_text(f"{progress['phase']}: {current}/{total} scenarios")
        else:
            progress_label.set_text(progress["phase"])

    timer = ui.timer(0.5, _update_progress)

    def _run():
        def parse_range(s):
            return [float(x.strip()) for x in s.split(",") if x.strip()]

        heating_config = None
        if params["add_heating_load"]:
            heating_config = {
                "heating_kwh": params["heating_kwh"],
                "start_hour": params["heating_start_hour"],
                "end_hour": params["heating_end_hour"],
            }

        max_power_by_block = None
        if params["enable_power_smoothing"]:
            max_power_by_block = {
                1: params["max_power_block1"],
                2: params["max_power_block2"],
                3: params["max_power_block3"],
                4: params["max_power_block4"],
                5: params["max_power_block5"],
            }

        export_price_file, export_price_alignment = _export_prices(params)
        transmission_costs, monthly_power_fees = resolve_network_tariffs(params)
        analyzer = MultiScenarioAnalyzer(
            solar_range=parse_range(params["solar_range"]),
            inverter_range=parse_range(params["inverter_range"]),
            battery_range=parse_range(params["battery_range"]),
            battery_c_rate=params["battery_c_rate"],
            battery_efficiency=params["battery_efficiency"],
            peak_price=params["peak_price"],
            off_peak_price=params["off_peak_price"],
            export_price=params["export_price"],
            solar_cost_per_kw=params["solar_cost_per_kw"],
            inverter_cost_per_kw=params["inverter_cost_per_kw"],
            battery_cost_per_kwh=params["battery_cost_per_kwh"],
            maintenance_fee_per_kw=params["maintenance_fee_per_kw"],
            battery_maintenance_fee_per_kwh=params["battery_maintenance_fee_per_kwh"],
            discount_rate=params["discount_rate"],
            loan_rate=params["loan_rate"],
            loan_years=_loan_years(params),
            npv_years=_npv_years(params),
            subsidy=_subsidy_config(params),
            transmission_costs=transmission_costs,
            monthly_power_fees=monthly_power_fees,
            ove_spte_fee=params["ove_spte_fee"],
            ove_spte_per_kwh=params.get("ove_spte_per_kwh", False),
            ove_spte_kwh_fee=_ove_spte_kwh_fee(params),
            **_levy_fees(params),
            enable_power_smoothing=params["enable_power_smoothing"],
            min_soc_reserve=params["min_soc_reserve"],
            max_power_by_block=max_power_by_block,
            heating_config=heating_config,
            production_file=params.get("production_file", _find_data_file("production.csv")),
            consumption_file=params.get("consumption_file", _find_data_file("consumption.csv")),
            export_price_file=export_price_file,
            export_price_alignment=export_price_alignment,
            export_fee_eur_mwh=params.get("export_fee", 0.0),
            reference_solar_kw=params.get("reference_solar_kw") or DEFAULT_REFERENCE_SOLAR_KW,
        )

        progress["phase"] = "Generating scenarios"
        analyzer.generate_scenarios()
        progress["total"] = len(analyzer.scenarios)
        progress["phase"] = "Running simulations"
        # Store analyzer ref so the timer can poll len(analyzer.results)
        progress["analyzer"] = analyzer

        analyzer.run_all_scenarios(should_stop=stop_event.is_set)
        if stop_event.is_set():
            raise _BatchStopped

        progress["current"] = progress["total"]
        progress["phase"] = "Generating plots"
        analyzer.create_comparison_summary(output_path=None)

        # Heatmap grids (rendered client-side as interactive ECharts)
        df = pd.DataFrame(analyzer.results)
        specs = [
            replace(s, title=f"{analyzer.npv_years}-year NPV") if s.key == "npv" else s
            for s in BATCH_HEATMAPS
        ]
        heatmaps = [(spec, heatmap_grid(df, spec)) for spec in specs if spec.column in df.columns]

        comparison_df = comparison_dataframe(analyzer.results)
        return {
            "heatmaps": heatmaps,
            "comparison_df": comparison_df,
            "table_rows": comparison_table_rows(comparison_df),
            "n_scenarios": len(analyzer.results),
            "input_warnings": analyzer.input_warnings,
            "params": dict(params),
        }

    try:
        result = await asyncio.to_thread(_run)
    except _BatchStopped:
        timer.deactivate()
        spinner.visible = False
        results_container.clear()
        with results_container:
            ui.notify("Batch analysis stopped", type="warning")
        return
    except Exception as e:
        timer.deactivate()
        spinner.visible = False
        results_container.clear()
        with results_container:
            ui.notify(f"Batch analysis failed: {e}", type="negative")
        return

    timer.deactivate()
    spinner.visible = False
    results_container.clear()

    with results_container:
        ui.label(f"Batch Results — {result['n_scenarios']} scenarios").classes("text-h5 q-mt-md")
        _show_input_warnings(result["input_warnings"])

        # Heatmaps: interactive, each with PNG / CSV download
        with ui.tabs().classes("q-mt-md") as tabs:
            heatmap_tabs = [ui.tab(spec.tab) for spec, _ in result["heatmaps"]]
        names = [spec.tab for spec, _ in result["heatmaps"]]
        selected = view.get("heatmap")
        if selected not in names:
            selected = names[0] if names else None
        tabs.on_value_change(lambda e: view.update(heatmap=_tab_name(e.value)))
        with ui.tab_panels(tabs, value=selected).classes("w-full"):
            for tab, (spec, grid) in zip(heatmap_tabs, result["heatmaps"], strict=True):
                with ui.tab_panel(tab):
                    _batch_heatmap(grid, spec, on_pick, result.get("params"))

        # Comparison table
        ui.label("Scenario Comparison").classes("text-h6 q-mt-lg")
        ui.label(
            "GUI shows plain numbers; Excel and CSV downloads use Slovenian "
            "format ([$-424], ';' separator, decimal comma)."
        ).classes("text-caption text-grey")
        if result["table_rows"]:
            columns = [
                {"name": k, "label": k, "field": k, "sortable": True}
                for k in result["table_rows"][0]
            ]
            comparison_df = result["comparison_df"]
            xlsx_name = comparison_download_name(result.get("params"), "xlsx")
            csv_name = comparison_download_name(result.get("params"), "csv")
            with ui.row().classes("q-mt-sm items-center"):
                ui.button(
                    "Download Excel",
                    icon="download",
                    on_click=lambda: ui.download.content(
                        comparison_xlsx_bytes(comparison_df), xlsx_name
                    ),
                ).props("outline")
                ui.button(
                    "Download CSV",
                    icon="download",
                    on_click=lambda: ui.download.content(
                        comparison_csv_bytes(comparison_df), csv_name
                    ),
                ).props("outline")
            ui.table(columns=columns, rows=result["table_rows"]).classes("q-mt-sm")


# ---------------------------------------------------------------------------
# Scenario comparison table + Slovenian-locale exports
# ---------------------------------------------------------------------------
# (column label, result key, decimals shown in the GUI table / Excel number format)
COMPARISON_COLUMNS: list[tuple[str, str, int]] = [
    ("Solar (kW)", "solar_panel_power_kw", 1),
    ("Inverter (kW)", "inverter_power_kw", 1),
    ("Battery (kWh)", "battery_capacity_kwh", 1),
    ("Savings (\u20ac/yr)", "savings_vs_baseline", 0),
    ("Payback (yr)", "payback_years", 1),
    ("NPV (\u20ac)", "npv", 0),
    ("Self-Suff (%)", "self_sufficiency_percent", 1),
    ("Investment (\u20ac)", "total_investment", 0),
    ("Subsidy (\u20ac)", "subsidy", 0),
    ("Solar produced (kWh)", "annual_solar_generation", 0),
    ("Exported (kWh)", "annual_grid_export", 0),
    ("Imported (kWh)", "annual_grid_import", 0),
    ("Consumed (kWh)", "annual_consumption", 0),
    ("Variable cost (\u20ac/yr)", "variable_energy_cost", 0),
    ("Fixed cost (\u20ac/yr)", "fixed_cost", 0),
]


def comparison_dataframe(results: list[dict]) -> pd.DataFrame:
    """Numeric scenario comparison, best savings first.

    Variable cost = imported kWh x (energy price + transmission block rate + levies); fixed
    cost = monthly power fees + OVE-SPTE, both for the solar+battery system.
    """
    rows = sorted(results, key=lambda r: r["savings_vs_baseline"], reverse=True)
    return pd.DataFrame(
        [{label: float(r.get(key, 0.0)) for label, key, _ in COMPARISON_COLUMNS} for r in rows],
        columns=[label for label, _, _ in COMPARISON_COLUMNS],
    )


def comparison_table_rows(df: pd.DataFrame) -> list[dict]:
    """Display rows for ``ui.table`` (thousands separators, fixed decimals)."""
    rows = []
    for record in df.to_dict("records"):
        row = {}
        for label, _, decimals in COMPARISON_COLUMNS:
            value = record[label]
            if label in ("Solar (kW)", "Inverter (kW)", "Battery (kWh)"):
                row[label] = value
            else:
                row[label] = f"{value:,.{decimals}f}"
        rows.append(row)
    return rows


def comparison_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV in Slovenian locale: ``;`` delimiter, decimal comma, UTF-8 BOM for Excel."""
    rounded = df.round({label: max(d, 2) for label, _, d in COMPARISON_COLUMNS})
    text = rounded.to_csv(sep=";", decimal=",", index=False, lineterminator="\r\n")
    return text.encode("utf-8-sig")


# Slovenian locale tag (LCID 0x424): LibreOffice renders tagged formats as ``1.234,5`` / ``45,3 %``
# whatever the viewer's locale; Excel takes separators from the OS, so Slovenian Excel matches.
XLSX_LOCALE = "[$-424]"
XLSX_PERCENT_COLUMNS = {"Self-Suff (%)"}


def xlsx_number_format(label: str, decimals: int) -> str:
    """Slovenian-tagged Excel number format: ``.`` thousands, ``,`` decimals, ``45,3 %``."""
    frac = "." + "0" * decimals if decimals else ""
    if label in XLSX_PERCENT_COLUMNS:
        return f"{XLSX_LOCALE}0{frac}\\ %"
    return f"{XLSX_LOCALE}#,##0{frac}"


def comparison_xlsx_bytes(df: pd.DataFrame) -> bytes:
    """Excel workbook in Slovenian number formatting, with real numbers in the cells.

    Values stay numeric (sortable, usable in formulas); percentages are stored as fractions
    (0.453) in a ``0,0 %`` cell so they display as ``45,3 %``.
    """
    from openpyxl.utils import get_column_letter

    out = df.copy()
    for label in XLSX_PERCENT_COLUMNS:
        out[label] = out[label] / 100.0

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        out.to_excel(writer, index=False, sheet_name="Scenarios")
        writer.book.properties.language = "sl-SI"
        ws = writer.sheets["Scenarios"]
        ws.freeze_panes = "A2"
        for idx, (label, _, decimals) in enumerate(COMPARISON_COLUMNS, start=1):
            fmt = xlsx_number_format(label, decimals)
            letter = get_column_letter(idx)
            for (cell,) in ws.iter_rows(min_row=2, min_col=idx, max_col=idx):
                cell.number_format = fmt
            ws.column_dimensions[letter].width = max(12, len(label) + 2)
    return buf.getvalue()


def _compact_number(value: Any) -> str | None:
    """Compact filename part for a numeric param (``400.0`` -> ``"400"``), else ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return f"{number:g}"


def scenario_filename_stem(params: dict | None) -> str:
    """``400kW_300kW_250kWh`` from the System Specs sizes, or ``""`` when any is missing."""
    parts = [
        _compact_number((params or {}).get(key))
        for key in ("solar_power", "inverter_power", "battery_capacity")
    ]
    if any(part is None for part in parts):
        return ""
    solar, inverter, battery = parts
    return f"{solar}kW_{inverter}kW_{battery}kWh"


def comparison_download_name(params: dict | None, ext: str) -> str:
    """``scenario_comparison_<solar>kW_<inv>kW_<bat>kWh.<ext>``, else the plain name."""
    stem = scenario_filename_stem(params)
    base = f"scenario_comparison_{stem}" if stem else "scenario_comparison"
    return f"{base}.{ext}"


def heatmap_download_name(spec_key: str, params: dict | None, ext: str) -> str:
    """``batch_<key>_<solar>kW_<inv>kW_<bat>kWh.<ext>``, else the plain name."""
    stem = scenario_filename_stem(params)
    base = f"batch_{spec_key}_{stem}" if stem else f"batch_{spec_key}"
    return f"{base}.{ext}"


# ---------------------------------------------------------------------------
# Shared parameter state with defaults
# ---------------------------------------------------------------------------
DEFAULTS = {
    # Middle of the batch grid below, sized for the bundled ~100-300 kW site
    "solar_power": 400.0,
    "inverter_power": 300.0,
    "battery_capacity": 250.0,
    "battery_c_rate": 0.5,
    "battery_efficiency": 0.9,
    "peak_price": 0.14683,
    "off_peak_price": 0.10664,
    "export_price": 0.01,
    "export_fee": 0.0,
    "reference_solar_kw": DEFAULT_REFERENCE_SOLAR_KW,
    "export_price_mode": EXPORT_MODE_FIXED,
    **{f"tb{i}": DEFAULT_TRANSMISSION_COSTS[f"block{i}"] for i in range(1, 6)},
    **{f"pf{i}": DEFAULT_POWER_FEES[f"block{i}"] for i in range(1, 6)},
    "pf1_jan_feb": DEFAULT_POWER_FEES["block1_jan_feb"],
    "pf1_nov_dec": DEFAULT_POWER_FEES["block1_nov_dec"],
    "ove_spte_fee": DEFAULT_OVE_SPTE_FEE,
    "ove_spte_per_kwh": False,
    "ove_spte_kwh_fee": DRAFT_OVE_SPTE_KWH_FEE,
    "excise_fee": DEFAULT_EXCISE_FEE,
    "energy_efficiency_fee": DEFAULT_ENERGY_EFFICIENCY_FEE,
    "market_operator_fee": DEFAULT_MARKET_OPERATOR_FEE,
    "enable_power_smoothing": False,
    "min_soc_reserve": 0.2,
    "max_power_block1": 250.0,
    "max_power_block2": 250.0,
    "max_power_block3": 340.0,
    "max_power_block4": 2000.0,
    "max_power_block5": 2000.0,
    "add_heating_load": False,
    "heating_kwh": 3333.0,
    "heating_start_hour": 7,
    "heating_end_hour": 0,
    # Batch-specific
    # Sized for the bundled data (a site drawing ~100-300 kW): smaller PV never has surplus,
    # so the battery would never charge. 6 solar/inverter pairs x 3 batteries = 18 scenarios.
    "solar_range": "200,400,600",
    "inverter_range": "150,300,450",
    "battery_range": "0,250,500",
    "solar_cost_per_kw": 450.0,
    "inverter_cost_per_kw": 130.0,
    "battery_cost_per_kwh": 250.0,
    "maintenance_fee_per_kw": 10.0,
    "battery_maintenance_fee_per_kwh": 5.0,
    "discount_rate": 0.05,
    "use_loan": True,
    "loan_rate": 0.03,
    "loan_years": 10,
    "npv_years": 20,
    # One-off investment subsidies (batch)
    "use_subsidies": False,
    "subsidy_solar_enabled": True,
    "subsidy_solar_per_kw": 0.0,
    "subsidy_inverter_enabled": False,
    "subsidy_inverter_per_kw": 0.0,
    "subsidy_battery_enabled": True,
    "subsidy_battery_per_kwh": 0.0,
    "subsidy_battery_min_ratio": 0.5,
    "subsidy_battery_max_ratio": 2.0,
    "subsidy_battery_basis": "solar",
    "subsidy_cap_enabled": False,
    "subsidy_cap_percent": 50.0,
}

SUBSIDY_BASIS_LABELS = {
    "solar": "Solar kW",
    "inverter": "Inverter kW",
    "sum": "Solar + inverter kW",
}
assert set(SUBSIDY_BASIS_LABELS) == set(BATTERY_SUBSIDY_BASES)


def _subsidy_config(params: dict) -> SubsidyConfig:
    """Subsidies for the analyzer; all off unless the "Apply subsidies" switch is on."""
    if not params.get("use_subsidies"):
        return SubsidyConfig()

    def num(key: str) -> float:
        value = params.get(key, DEFAULTS[key])
        return float(DEFAULTS[key] if value is None else value)

    return SubsidyConfig(
        solar_enabled=bool(params.get("subsidy_solar_enabled")),
        solar_eur_per_kw=num("subsidy_solar_per_kw"),
        inverter_enabled=bool(params.get("subsidy_inverter_enabled")),
        inverter_eur_per_kw=num("subsidy_inverter_per_kw"),
        battery_enabled=bool(params.get("subsidy_battery_enabled")),
        battery_eur_per_kwh=num("subsidy_battery_per_kwh"),
        battery_min_ratio=num("subsidy_battery_min_ratio"),
        battery_max_ratio=num("subsidy_battery_max_ratio"),
        battery_basis=params.get("subsidy_battery_basis") or DEFAULTS["subsidy_battery_basis"],
        cap_enabled=bool(params.get("subsidy_cap_enabled")),
        cap_fraction=num("subsidy_cap_percent") / 100.0,
    )


def _npv_years(params: dict) -> int:
    """NPV horizon for the analyzer, at least 1 year."""
    return max(int(params.get("npv_years") or DEFAULTS["npv_years"]), 1)


def _loan_years(params: dict) -> int:
    """Loan term for the analyzer: 0 (cash) when the loan is off or < 1, at most the horizon."""
    if not params.get("use_loan", True):
        return 0
    return min(max(int(params.get("loan_years") or 0), 0), _npv_years(params))


SIDEBAR_PARAMS_KEY = "sidebar_params_v1"
DATA_NOTE_KEY = "show_data_note"  # footer with the data folder, hideable per browser


def sidebar_params_subset(params: dict) -> dict:
    """Storable sidebar params: known keys only (tariff group included, files excluded)."""
    return {key: params[key] for key in PRESET_KEYS if key in params}


def save_sidebar_params(params: dict) -> None:
    """Remember the sidebar inputs for this browser (best effort, never raises)."""
    with contextlib.suppress(Exception):
        app.storage.user[SIDEBAR_PARAMS_KEY] = sidebar_params_subset(params)


def load_sidebar_params() -> dict:
    """Sidebar inputs saved by an earlier visit, or ``{}`` when none/invalid."""
    try:
        saved = app.storage.user.get(SIDEBAR_PARAMS_KEY)
    except Exception:
        return {}
    if not isinstance(saved, dict):
        return {}
    return {key: saved[key] for key in PRESET_KEYS if key in saved}


def reset_sidebar_defaults(inputs: dict) -> list:
    """Restore ``DEFAULTS`` in the sidebar (tariff group reloads its block rates)."""
    applied = apply_batch_preset(inputs, dict(DEFAULTS))
    if "tariff_group" in inputs:
        try:
            tariffs, _ = _load_tariffs()
        except Exception:
            tariffs = {}
        inputs["tariff_group"].value = _default_tariff_group(tariffs)
        applied.append("tariff_group")
    build_shared_params(inputs)  # persist the restored values
    return applied


def build_shared_params(inputs: dict) -> dict:
    """Collect current values from all input widgets (and remember them for next visit)."""
    params = {}
    for key, widget in inputs.items():
        params[key] = widget.value
    save_sidebar_params(params)
    return params


# ---------------------------------------------------------------------------
# Batch presets: export / import the batch analysis settings as JSON
# ---------------------------------------------------------------------------
BATCH_PRESET_APP = "solar-battery-simulator"
BATCH_PRESET_KIND = "batch-preset"
BATCH_PRESET_VERSION = 1
# Everything the batch run reads: all DEFAULTS keys plus the tariff-group select
# (data files are not settings; a project file carries them separately, see PROJECT_FILES).
PRESET_KEYS = tuple(sorted(set(DEFAULTS) | {"tariff_group"}))


# Input files a project file carries, by the name they are looked up under
PROJECT_FILES = (
    "production.csv",
    "consumption.csv",
    NETWORK_TARIFF_FILE,
    EXPORT_PRICES_NAME,
    MARKET_PRICES_NAME,
)


def collect_project_files(params: dict) -> tuple[dict[str, tuple[str, bytes]], list[str]]:
    """({stem: (file name, content)}, missing inputs): every file a run with ``params`` reads.

    Market prices are the ones the run would use now, so the project keeps its results when
    the rolling cache moves on. May download them when nothing is cached yet.
    """
    paths = {name: Path(_find_data_file(name)) for name in ("production.csv", "consumption.csv")}
    paths[NETWORK_TARIFF_FILE] = _tariff_file()
    missing = [Path(name).stem for name, path in paths.items() if not path.exists()]
    try:
        prices, alignment = _export_prices(params)
    except FileNotFoundError:
        missing.append("market prices")
    else:
        if prices is not None:
            name = MARKET_PRICES_NAME if alignment == ALIGN_CALENDAR else EXPORT_PRICES_NAME
            paths[name] = Path(prices)
    files = {}
    for name, path in paths.items():
        if path.exists():
            shown = name if name == MARKET_PRICES_NAME else Path(_display_name(str(path))).name
            files[Path(name).stem] = (shown, path.read_bytes())
    return files, missing


def install_project_files(files: dict[str, tuple[str, bytes]]) -> None:
    """Use a project's files as the uploads, replacing all earlier ones."""
    for name in PROJECT_FILES:
        stem = Path(name).stem
        for ext in SUPPORTED_EXTENSIONS:
            (_upload_dir / f"{stem}{ext}").unlink(missing_ok=True)
        _upload_names.pop(stem, None)
        if stem in files:
            shown, content = files[stem]
            (_upload_dir / f"{stem}{Path(shown).suffix.lower()}").write_bytes(content)
            _upload_names[stem] = shown


def _encode_file(name: str, content: bytes) -> dict[str, str]:
    packed = base64.b64encode(gzip.compress(content, mtime=0)).decode("ascii")
    return {"name": name, "gzip_base64": packed}


def _decode_files(entries: Any) -> dict[str, tuple[str, bytes]]:
    """Files of a project envelope; ``ValueError`` when one is damaged or not a data file."""
    if not isinstance(entries, dict):
        raise ValueError("Project files must be a JSON object")
    files = {}
    for stem in (Path(name).stem for name in PROJECT_FILES):
        if stem not in entries:
            continue
        try:
            shown = Path(entries[stem]["name"]).name
            content = gzip.decompress(base64.b64decode(entries[stem]["gzip_base64"], validate=True))
        except (KeyError, TypeError, ValueError, OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"Damaged {stem} file in the project") from exc
        if Path(shown).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported {stem} file in the project: {shown}")
        files[stem] = (shown, content)
    return files


def dumps_project(params: dict, name: str, files: dict[str, tuple[str, bytes]]) -> bytes:
    """Standalone project file: the preset envelope plus the input files."""
    envelope = batch_preset_dict(params, name)
    envelope["files"] = {stem: _encode_file(*file) for stem, file in files.items()}
    return json.dumps(envelope, indent=2, sort_keys=True).encode("utf-8")


def loads_project(raw: bytes | str) -> tuple[str, dict, dict[str, tuple[str, bytes]] | None]:
    """(name, params, files) of a project file; files is None for a settings-only file."""
    data = _loads_json(raw)
    name, params = parse_batch_preset(data)
    return name, params, _decode_files(data["files"]) if "files" in data else None


def batch_preset_dict(params: dict, name: str = "") -> dict:
    """Wrap ``params`` in the versioned preset envelope (JSON-serializable)."""
    return {
        "app": BATCH_PRESET_APP,
        "kind": BATCH_PRESET_KIND,
        "version": BATCH_PRESET_VERSION,
        "name": name,
        "params": {key: params[key] for key in PRESET_KEYS if key in params},
    }


def dumps_batch_preset(params: dict, name: str = "") -> bytes:
    """Preset envelope as UTF-8 JSON bytes, ready for download or file storage."""
    return json.dumps(batch_preset_dict(params, name), indent=2, sort_keys=True).encode("utf-8")


def parse_batch_preset(data: dict) -> tuple[str, dict]:
    """(name, params) from a decoded JSON preset; tolerates a bare params mapping.

    Unknown keys are dropped; a wrong app/kind or version raises ``ValueError``.
    """
    if not isinstance(data, dict):
        raise ValueError("Preset must be a JSON object")
    params = data.get("params", data)
    if "params" in data:
        if data.get("app", BATCH_PRESET_APP) != BATCH_PRESET_APP:
            raise ValueError(f"Not a {BATCH_PRESET_APP} preset")
        if data.get("kind", BATCH_PRESET_KIND) != BATCH_PRESET_KIND:
            raise ValueError(f"Not a {BATCH_PRESET_KIND} preset")
        if data.get("version", BATCH_PRESET_VERSION) != BATCH_PRESET_VERSION:
            raise ValueError(f"Unsupported preset version: {data.get('version')!r}")
    if not isinstance(params, dict):
        raise ValueError("Preset has no params object")
    known = {key: params[key] for key in PRESET_KEYS if key in params}
    if not known:
        raise ValueError("Preset contains no known settings")
    name = data.get("name", "") if "params" in data else ""
    return (name if isinstance(name, str) else ""), known


def _loads_json(raw: bytes | str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid preset file: {exc}") from exc


def loads_batch_preset(raw: bytes | str) -> tuple[str, dict]:
    """(name, params) from raw JSON bytes/str (a preset file's content)."""
    return parse_batch_preset(_loads_json(raw))


def group_rate_inputs(rates: dict) -> dict[str, float]:
    """Sidebar rate inputs (``RATE_INPUTS``) for one user group of the tariff file."""
    fees = rates["monthly_power_fees"]
    return {
        **{f"tb{i}": rates["transmission_costs"][f"block{i}"] for i in range(1, 6)},
        **{f"pf{i}": fees[f"block{i}"] for i in range(1, 6)},
        **{key: fees.get(tariff_key, fees["block1"]) for key, tariff_key, _ in SEASON_PART_INPUTS},
    }


def keep_saved_rates(preset: dict) -> tuple[dict, str | None]:
    """(preset, notice) with the saved block rates kept when the tariff file has others.

    A preset with a user group whose saved rates differ from the current tariff file (or
    whose group is not in it) becomes a manual one with those rates; else it is unchanged.
    """
    group = preset.get("tariff_group")
    saved = {k: preset[k] for k in RATE_INPUTS if preset.get(k) is not None}
    if group in (None, TARIFF_MANUAL) or not saved:
        return preset, None
    if "pf1" in saved:  # saved before block 1 had season-part rates
        saved = {key: saved["pf1"] for key, _, _ in SEASON_PART_INPUTS} | saved
    tariffs, _ = _load_tariffs()
    current = group_rate_inputs(tariffs[group]) if group in tariffs else {}
    if current and all(math.isclose(saved[k], current[k]) for k in saved):
        return preset, None
    notice = (
        f"Using the saved block rates (Manual): user group {group} "
        f"{'has other rates' if current else 'is missing'} in {NETWORK_TARIFF_FILE}"
    )
    return {**preset, **current, **saved, "tariff_group": TARIFF_MANUAL}, notice


def apply_batch_preset(inputs: dict, preset: dict) -> list:
    """Set sidebar widgets from preset params; returns the applied keys.

    The tariff group goes last: picking it reloads the block rates from the
    tariff file when the group is known, so manual rates stay as saved.
    """
    applied = []
    # Settings saved before block 1 had season-part rates: its one rate covered them all
    if "pf1" in preset:
        preset = {key: preset["pf1"] for key, _, _ in SEASON_PART_INPUTS} | preset
    # A user group's rates come from the tariff file: saved copies may be from an older file,
    # and re-selecting the current group would not overwrite them
    if preset.get("tariff_group", TARIFF_MANUAL) != TARIFF_MANUAL:
        preset = {k: v for k, v in preset.items() if k not in RATE_INPUTS}
    for key, value in preset.items():
        if key == "tariff_group":
            continue
        widget = inputs.get(key)
        if widget is None:
            continue
        widget.value = value
        applied.append(key)
    group = preset.get("tariff_group")
    if group is not None and "tariff_group" in inputs:
        inputs["tariff_group"].value = group
        applied.append("tariff_group")
    try:  # remember the applied preset for the next visit
        merged = load_sidebar_params()
        merged.update(sidebar_params_subset(preset))
        save_sidebar_params(merged)
    except Exception:
        pass
    return applied


def _number(label, key, inputs, *, step=None, suffix="", **kwargs):
    """Create a number input and register it."""
    n = ui.number(label=label, value=DEFAULTS[key], step=step, suffix=suffix, **kwargs)
    inputs[key] = n
    return n


def _pricing_section(inputs) -> Callable[[], None]:
    """Create the pricing section; returns a function that updates its price file label."""
    with ui.expansion("Electricity Pricing", icon="payments").classes("w-full"):
        with ui.row().classes("q-gutter-sm"):
            _number("Peak price", "peak_price", inputs, step=0.001, suffix="\u20ac/kWh")
            _number("Off-peak price", "off_peak_price", inputs, step=0.001, suffix="\u20ac/kWh")
        mode = ui.select(
            options=[EXPORT_MODE_FIXED, EXPORT_MODE_MARKET],
            label="Export pricing",
            value=DEFAULTS["export_price_mode"],
        ).classes("w-full")
        inputs["export_price_mode"] = mode
        fixed = _number("Export price", "export_price", inputs, step=0.001, suffix="\u20ac/kWh")
        fixed.bind_visibility_from(mode, "value", value=EXPORT_MODE_FIXED)
        _number("Export fee", "export_fee", inputs, step=0.5, suffix="\u20ac/MWh").tooltip(
            "Deducted from every exported MWh (fixed or market price)"
        )
        with ui.column().classes("w-full gap-1") as market:
            ui.label(
                "SI day-ahead prices of the last 365 days (rolling cache, Energy-Charts, "
                "CC BY 4.0), matched to the consumption by month/day/time whatever its "
                "year. An uploaded HUPX download / timestamp,price file overrides it."
            ).classes("text-caption")
            ui.label().classes("text-caption text-positive").bind_text_from(
                _price_cache_status, "text"
            )
            with ui.row().classes("w-full q-gutter-sm items-center"):
                label = ui.label().classes("text-caption")
                ui.upload(
                    label="Upload",
                    auto_upload=True,
                    on_upload=lambda e: _handle_upload(e, EXPORT_PRICES_NAME, label),
                ).props(f"accept={_ACCEPT} flat dense").classes("max-w-[180px]")
        market.bind_visibility_from(mode, "value", value=EXPORT_MODE_MARKET)

    def refresh() -> None:
        found = _find_data_file(EXPORT_PRICES_NAME)
        if _project_market_prices() and Path(found).parent != _upload_dir:
            label.text = "export_prices: saved market prices from the project file"
        else:
            found = _display_name(found) if Path(found).exists() else "missing"
            label.text = f"export_prices: {found}"

    refresh()
    return refresh


def _transmission_section(inputs) -> Callable[[], None]:
    """Create the network tariff section; returns a function that rereads the tariff file."""
    tariffs, error = _load_tariffs()
    with ui.expansion("Transmission Costs", icon="electrical_services").classes("w-full"):
        source = ui.select(
            options=_tariff_options(tariffs),
            label="Network tariff",
            value=_default_tariff_group(tariffs),
        ).classes("w-full")
        source.tooltip(f"User group rates from {NETWORK_TARIFF_FILE}, or enter them manually")
        inputs["tariff_group"] = source
        status = ui.label(error or f"{NETWORK_TARIFF_FILE}: {len(tariffs)} user groups")
        status.classes("text-caption " + ("text-warning" if error else "text-positive"))

        ui.label("Transmission costs (\u20ac/kWh)").classes("text-caption")
        with ui.row().classes("q-gutter-sm"):
            for i in range(1, 6):
                _number(f"Block {i}", f"tb{i}", inputs, step=0.0001)
        ui.separator()
        ui.label("Monthly power fees (\u20ac/kW/month)").classes("text-caption")
        with ui.row().classes("q-gutter-sm"):
            for i in range(1, 6):
                _number(f"Block {i}", f"pf{i}", inputs, step=0.01)
        ui.label("Block 1 by part of the high season (\u20ac/kW/month)").classes("text-caption")
        with ui.row().classes("q-gutter-sm"):
            for key, _, label in SEASON_PART_INPUTS:
                _number(label, key, inputs, step=0.01)

        rate_inputs = [inputs[key] for key in RATE_INPUTS]

        def _apply(group) -> None:
            manual = group == TARIFF_MANUAL or group not in tariffs
            if not manual:
                for key, rate in group_rate_inputs(tariffs[group]).items():
                    inputs[key].value = rate
            for widget in rate_inputs:
                if manual:
                    widget.props(remove="readonly")
                else:
                    widget.props("readonly")

        async def _on_upload(event) -> None:
            if await _handle_upload(event, NETWORK_TARIFF_FILE, status):
                _reload()

        def _reload() -> None:
            new, err = _load_tariffs()
            tariffs.clear()
            tariffs.update(new)
            status.text = err or f"{NETWORK_TARIFF_FILE}: {len(tariffs)} user groups"
            source.set_options(
                _tariff_options(tariffs),
                value=source.value if source.value in tariffs else _default_tariff_group(tariffs),
            )
            _apply(source.value)

        ui.upload(
            label="Replace tariff file",
            auto_upload=True,
            on_upload=_on_upload,
        ).props(f"accept={_ACCEPT} flat dense").classes("max-w-[220px]")
        source.on_value_change(lambda e: _apply(e.value))
        _apply(source.value)

        ui.separator()
        per_kw = _number("OVE-SPTE fee", "ove_spte_fee", inputs, step=0.01, suffix="\u20ac/kW/mo")
        draft = ui.switch(
            "OVE-SPTE per kWh (draft 2027, not adopted)", value=DEFAULTS["ove_spte_per_kwh"]
        )
        draft.tooltip("Proposed decree: charge every kWh taken from the grid instead of per kW")
        inputs["ove_spte_per_kwh"] = draft
        per_kwh = _number(
            "Draft OVE-SPTE fee", "ove_spte_kwh_fee", inputs, step=0.0001, suffix="\u20ac/kWh"
        )
        per_kw.bind_visibility_from(draft, "value", value=False)
        per_kwh.bind_visibility_from(draft, "value", value=True)
        for label, key, step, tip in (
            (
                "Excise duty",
                "excise_fee",
                0.0001,
                "Trošarina on grid energy; set 0 if your electricity prices already include it",
            ),
            (
                "Energy efficiency",
                "energy_efficiency_fee",
                0.0001,
                "Prispevek za energetsko učinkovitost (URE); an increase to 0.0012 is proposed",
            ),
            (
                "Market operator",
                "market_operator_fee",
                0.00001,
                "Prispevek za delovanje operaterja trga",
            ),
        ):
            _number(label, key, inputs, step=step, suffix="\u20ac/kWh").tooltip(tip)
    return _reload


def _smoothing_section(inputs):
    with ui.expansion("Power Smoothing", icon="tune").classes("w-full"):
        sw = ui.switch("Enable power smoothing", value=DEFAULTS["enable_power_smoothing"])
        inputs["enable_power_smoothing"] = sw
        _number("Min SOC reserve", "min_soc_reserve", inputs, step=0.05)
        ui.label("Block power thresholds (kW)").classes("text-caption")
        with ui.row().classes("q-gutter-sm"):
            for i in range(1, 6):
                _number(f"Block {i}", f"max_power_block{i}", inputs, step=10)


def _heating_section(inputs):
    with ui.expansion("Heating Load", icon="whatshot").classes("w-full"):
        sw = ui.switch("Add heating load (Oct\u2013Mar)", value=DEFAULTS["add_heating_load"])
        inputs["add_heating_load"] = sw
        _number("Heating energy", "heating_kwh", inputs, step=100, suffix="kWh/season")
        with ui.row().classes("q-gutter-sm"):
            _number("Start hour", "heating_start_hour", inputs, step=1)
            _number("End hour (0=midnight)", "heating_end_hour", inputs, step=1)


SINGLE_TAB = "Single Scenario"
BATCH_TAB = "Batch Analysis"


def _tab_name(value) -> str | None:
    """Name of the selected tab (``ui.tabs.value`` may be a tab element or its name)."""
    return value.props["name"] if isinstance(value, ui.tab | ui.tab_panel) else value


def _only_on(element, tabs, name: str):
    """Show ``element`` only while the tab called ``name`` is selected."""
    return element.bind_visibility_from(tabs, "value", backward=lambda v: _tab_name(v) == name)


def apply_scenario(inputs: dict, cell: tuple[float, float, float]) -> None:
    """Set the System Specs solar / inverter / battery inputs to a batch scenario."""
    solar, inverter, battery = cell
    inputs["solar_power"].value = solar
    inputs["inverter_power"].value = inverter
    inputs["battery_capacity"].value = battery
    try:  # remember the adopted sizes for the next visit
        merged = load_sidebar_params()
        merged.update(
            {"solar_power": solar, "inverter_power": inverter, "battery_capacity": battery}
        )
        save_sidebar_params(merged)
    except Exception:
        pass


def _system_specs_section(inputs):
    with (
        ui.expansion("System Specs", icon="solar_power", value=True)
        .classes("w-full")
        .props("dense") as section
    ):
        with ui.grid(columns=1).classes("w-full gap-1"):
            _number("Solar", "solar_power", inputs, step=0.5, suffix="kW")
            _number("Inverter", "inverter_power", inputs, step=0.5, suffix="kW")
            _number("Battery", "battery_capacity", inputs, step=1, suffix="kWh")
            _number("C-rate", "battery_c_rate", inputs, step=0.1)
            _number("Efficiency", "battery_efficiency", inputs, step=0.05)
    return section


def _parameter_ranges_section(inputs):
    with (
        ui.expansion("Parameter Ranges", icon="grid_view", value=True)
        .classes("w-full")
        .props("dense") as section
    ):
        inputs["solar_range"] = ui.input(
            label="Solar range (kW)", value=DEFAULTS["solar_range"]
        ).classes("w-full")
        inputs["inverter_range"] = ui.input(
            label="Inverter range (kW)", value=DEFAULTS["inverter_range"]
        ).classes("w-full")
        inputs["battery_range"] = ui.input(
            label="Battery range (kWh)", value=DEFAULTS["battery_range"]
        ).classes("w-full")
    return section


def _battery_section(inputs):
    """Batch copy of the System Specs battery inputs, two-way bound so both show one value."""
    with (
        ui.expansion("Battery", icon="battery_charging_full")
        .classes("w-full")
        .props("dense") as section
    ):
        with ui.grid(columns=2).classes("w-full gap-1"):
            for label, key, step in (
                ("C-rate", "battery_c_rate", 0.1),
                ("Efficiency", "battery_efficiency", 0.05),
            ):
                ui.number(label=label, value=DEFAULTS[key], step=step).bind_value(
                    inputs[key], "value"
                )
    return section


def _equipment_costs_section(inputs):
    with (
        ui.expansion("Equipment Costs", icon="euro", value=True)
        .classes("w-full")
        .props("dense") as section
    ):
        with ui.grid(columns=1).classes("w-full gap-1"):
            _number("Solar", "solar_cost_per_kw", inputs, step=10, suffix="\u20ac/kW")
            _number("Inverter", "inverter_cost_per_kw", inputs, step=10, suffix="\u20ac/kW")
            _number("Battery", "battery_cost_per_kwh", inputs, step=10, suffix="\u20ac/kWh")
            _number("Solar maint.", "maintenance_fee_per_kw", inputs, step=1, suffix="\u20ac/kW/yr")
            _number(
                "Batt. maint.",
                "battery_maintenance_fee_per_kwh",
                inputs,
                step=1,
                suffix="\u20ac/kWh/yr",
            )
    return section


def _financial_section(inputs):
    with (
        ui.expansion("Financial", icon="account_balance")
        .classes("w-full")
        .props("dense") as section
    ):
        use_loan = ui.switch("Use loan", value=DEFAULTS["use_loan"])
        use_loan.tooltip("Off: the investment is paid in cash upfront")
        inputs["use_loan"] = use_loan
        with ui.grid(columns=2).classes("w-full gap-1"):
            _number("Discount", "discount_rate", inputs, step=0.01).tooltip(
                "Fraction per year: 0.05 = 5%"
            )
            npv_years = _number("NPV yrs", "npv_years", inputs, step=1, min=1, precision=0)
            npv_years.tooltip("NPV horizon in years; the loan term can't be longer")
            loan_rate = _number("Loan rate", "loan_rate", inputs, step=0.01)
            loan_rate.tooltip("Fraction per year: 0.03 = 3%")
            loan_years = _number(
                "Loan yrs", "loan_years", inputs, step=1, min=0, max=DEFAULTS["npv_years"]
            )
            loan_years.tooltip(
                "Loan term in years, at most the NPV years; 0 = cash purchase "
                "(also used when 'Use loan' is off)"
            )
            loan_rate.bind_enabled_from(use_loan, "value")
            loan_years.bind_enabled_from(use_loan, "value")

        def follow_horizon(_=None) -> None:
            # Max follows every keystroke; the value is only cut once the horizon is final
            loan_years.max = _npv_years({"npv_years": npv_years.value})

        def cap_loan_years() -> None:
            follow_horizon()
            if loan_years.value is not None and loan_years.value > loan_years.max:
                loan_years.value = loan_years.max

        npv_years.on_value_change(follow_horizon)
        npv_years.on("blur", cap_loan_years, [])
    return section


def _subsidies_section(inputs):
    with ui.expansion("Subsidies", icon="savings").classes("w-full").props("dense") as section:
        use = ui.switch("Apply subsidies", value=DEFAULTS["use_subsidies"])
        use.tooltip("One-off payments deducted from the initial investment")
        inputs["use_subsidies"] = use
        with ui.column().classes("w-full gap-1") as body:

            def part(label: str, key: str, suffix: str):
                with ui.row().classes("w-full items-center no-wrap gap-1"):
                    sw = ui.switch(value=DEFAULTS[f"{key}_enabled"])
                    inputs[f"{key}_enabled"] = sw
                    rate_key = key + ("_per_kwh" if suffix.endswith("kWh") else "_per_kw")
                    n = _number(label, rate_key, inputs, step=10, min=0, suffix=suffix)
                    n.classes("grow").bind_enabled_from(sw, "value")
                return sw

            part("Solar", "subsidy_solar", "\u20ac/kW")
            part("Inverter", "subsidy_inverter", "\u20ac/kW")
            battery = part("Battery", "subsidy_battery", "\u20ac/kWh")
            ui.label("Battery subsidy only if kWh per kW is within").classes("text-caption")
            with ui.row().classes("w-full items-center no-wrap gap-1") as ratio_row:
                _number("Min", "subsidy_battery_min_ratio", inputs, step=0.1, min=0)
                _number("Max", "subsidy_battery_max_ratio", inputs, step=0.1, min=0)
                inputs["subsidy_battery_basis"] = ui.select(
                    options=SUBSIDY_BASIS_LABELS,
                    label="of",
                    value=DEFAULTS["subsidy_battery_basis"],
                ).classes("grow")
            for el in ratio_row.default_slot.children:
                el.bind_enabled_from(battery, "value")
            with ui.row().classes("w-full items-center no-wrap gap-4"):
                cap = ui.switch("Cap", value=DEFAULTS["subsidy_cap_enabled"])
                cap.tooltip("Limit the total subsidy to a share of the investment")
                inputs["subsidy_cap_enabled"] = cap
                frac = _number(
                    "Max", "subsidy_cap_percent", inputs, step=5, min=0, max=100, suffix="%"
                )
                frac.classes("grow").bind_enabled_from(cap, "value")
        body.bind_visibility_from(use, "value")
    return section


def _browser_preset_store() -> dict:
    """Named presets kept for this browser (per-user server storage)."""
    try:
        store = app.storage.user.setdefault("batch_presets", {})
    except Exception:
        return {}
    return store if isinstance(store, dict) else {}


def _batch_presets_section(inputs, on_files: list[Callable[[], None]]):
    """Save / load the settings: named presets in the browser, or a standalone project file.

    ``on_files`` are called after a project file replaced the data files.
    """
    with (
        ui.expansion("Batch Presets", icon="bookmarks").classes("w-full").props("dense") as section
    ):
        ui.label(
            "Save the settings in this browser, or everything in a project file: settings, "
            "production, consumption, network tariffs and market prices. A project file "
            "opens on any computer; loading it applies it immediately."
        ).classes("text-caption")

        def _options() -> dict:
            names = sorted(_browser_preset_store())
            return {name: name for name in names}

        name_input = ui.input(label="Preset name", placeholder="e.g. 400 kW + subsidies").classes(
            "w-full"
        )
        saved = ui.select(options=_options(), label="Saved in this browser").classes("w-full")

        def _apply_saved(preset: dict) -> list:
            preset, notice = keep_saved_rates(preset)
            applied = apply_batch_preset(inputs, preset)
            if notice:
                ui.notify(notice, type="warning", multi_line=True, timeout=10000)
            return applied

        def _save_to_browser() -> None:
            name = (name_input.value or "").strip()
            if not name:
                ui.notify("Enter a preset name first", type="warning")
                return
            _browser_preset_store()[name] = batch_preset_dict(build_shared_params(inputs), name)[
                "params"
            ]
            saved.set_options(_options(), value=name)
            ui.notify(f"Preset '{name}' saved in this browser", type="positive")

        def _load_saved() -> None:
            store = _browser_preset_store()
            if not saved.value or saved.value not in store:
                ui.notify("Pick a saved preset first", type="warning")
                return
            applied = _apply_saved(store[saved.value])
            name_input.value = saved.value
            ui.notify(f"Preset '{saved.value}' applied ({len(applied)} settings)", type="positive")

        def _delete_saved() -> None:
            store = _browser_preset_store()
            if not saved.value or saved.value not in store:
                ui.notify("Pick a saved preset first", type="warning")
                return
            del store[saved.value]
            saved.set_options(_options(), value=None)
            ui.notify(f"Preset '{saved.value}' deleted", type="positive")

        async def _download_file() -> None:
            name = (name_input.value or saved.value or "").strip() or "solar_project"
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
            params = build_shared_params(inputs)
            try:
                files, missing = await asyncio.to_thread(collect_project_files, params)
                content = await asyncio.to_thread(dumps_project, params, name, files)
            except OSError as exc:
                ui.notify(f"Could not save the project: {exc}", type="negative")
                return
            if missing:
                ui.notify(
                    f"Saved without {', '.join(missing)}: not found, so the project file is "
                    "incomplete",
                    type="warning",
                    multi_line=True,
                    timeout=10000,
                )
            ui.download.content(content, f"{safe}.json")

        async def _upload_file(event) -> None:
            try:
                raw = await event.file.read()
            except Exception as exc:
                ui.notify(f"Could not read {event.file.name}: {exc}", type="negative")
                return
            try:
                name, preset, files = await asyncio.to_thread(loads_project, raw)
            except ValueError as exc:
                ui.notify(str(exc), type="negative")
                return
            if files is not None:  # before the settings: the tariff group needs its table
                install_project_files(files)
                for refresh in on_files:
                    refresh()
            applied = _apply_saved(preset)
            store_name = name or Path(event.file.name).stem or "uploaded_preset"
            _browser_preset_store()[store_name] = preset
            saved.set_options(_options(), value=store_name)
            name_input.value = store_name
            ui.notify(
                f"Preset '{store_name}' loaded from file and saved in this browser "
                f"({len(applied)} settings, {len(files or {})} data files applied)",
                type="positive",
            )

        with ui.row().classes("w-full q-gutter-sm"):
            ui.button("Save", icon="save", on_click=_save_to_browser).props("outline dense")
            ui.button("Load", icon="folder_open", on_click=_load_saved).props("outline dense")
            ui.button("Delete", icon="delete", on_click=_delete_saved).props("outline dense")
        with ui.row().classes("w-full q-gutter-sm items-center"):
            ui.button("Save to file", icon="download", on_click=_download_file).props(
                "outline dense"
            )
            ui.upload(
                label="Load file",
                auto_upload=True,
                on_upload=_upload_file,
            ).props("accept=.json,application/json flat dense").classes("max-w-[180px]")
    return section


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
@ui.page("/")
def index():
    # One sidebar for both tabs: every input exists once, so the tabs always share their
    # values. Each tab shows the sections it had before: System Specs is single-only;
    # Batch Presets, Parameter Ranges, Battery, Equipment Costs, Financial and Subsidies
    # are batch-only.
    inputs: dict = {}
    app.storage.user.setdefault("dark_mode", True)
    ui.dark_mode().bind_value(app.storage.user, "dark_mode")
    app.storage.user.setdefault(DATA_NOTE_KEY, True)

    def toggle_data_note() -> None:
        # Flip the footer itself (instant); its binding saves the choice for this browser
        data_note.value = not data_note.value

    # Sidebar sections: outlined boxes with bold titles; hide the uploader's empty file list
    ui.add_css(
        """
        .q-uploader__list:empty { display: none; }
        /* Results panels: keep content at the viewport width so charts fit and wide tables
           scroll inside themselves instead of stretching the whole panel */
        .results-scroll .q-scrollarea__content { width: 100%; }
        .results-scroll .q-table__container { max-width: 100%; }
        .q-expansion-item {
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-radius: 6px;
            margin-bottom: 6px;
        }
        .q-expansion-item > .q-expansion-item__container > .q-item { font-weight: 700; }
        .q-expansion-item--expanded > .q-expansion-item__container > .q-item {
            border-bottom: 1px solid rgba(128, 128, 128, 0.35);
        }
        """
    )

    with ui.header().classes("items-center justify-between"):
        ui.label("Solar Battery Simulator").classes("text-h5 text-weight-bold")
        with ui.row().classes("items-center gap-2"):
            ui.button(icon="folder_open", on_click=toggle_data_note).props(
                "flat round dense color=white"
            ).tooltip("Show/hide where data files are read from").mark("toggle-data-note")
            ui.switch("Dark mode").bind_value(app.storage.user, "dark_mode").props(
                "keep-color color=grey-6"
            )

    with ui.element("div").classes("w-full relative"):
        with ui.tabs().classes("w-full") as tabs:
            batch_tab = ui.tab(BATCH_TAB)
            single_tab = ui.tab(SINGLE_TAB)

        # Run button of the selected tab, right-aligned in the tab bar
        with ui.row().classes("absolute-right items-center q-pr-md"):
            run_single = ui.button(
                "Run Simulation",
                icon="play_arrow",
                on_click=lambda: run_single_simulation(
                    build_shared_params(inputs), single_results, single_spinner
                ),
            ).props("color=primary no-wrap")
            _only_on(run_single, tabs, SINGLE_TAB)
            batch_stop = threading.Event()
            batch_running = False
            batch_view: dict = {}  # selected heatmap subtab, kept across runs

            async def _toggle_batch():
                """Run Analysis, or request a stop while a run is in progress."""
                nonlocal batch_running
                if batch_running:
                    batch_stop.set()
                    batch_button.set_text("Stopping...")
                    batch_button.disable()
                    return
                batch_running = True
                batch_stop.clear()
                batch_button.set_text("Stop Analysis")
                batch_button.props("icon=stop color=negative")
                try:
                    await run_batch_analysis(
                        build_shared_params(inputs),
                        batch_results,
                        batch_spinner,
                        stop_event=batch_stop,
                        on_pick=adopt_scenario,
                        view=batch_view,
                    )
                finally:
                    batch_running = False
                    batch_button.set_text("Run Analysis")
                    batch_button.props("icon=play_arrow color=primary")
                    batch_button.enable()

            async def adopt_scenario(cell: tuple[float, float, float], run: bool) -> None:
                """Copy a batch heatmap cell into System Specs; optionally run it there."""
                apply_scenario(inputs, cell)
                if run:
                    tabs.set_value(SINGLE_TAB)
                    await run_single_simulation(
                        build_shared_params(inputs), single_results, single_spinner
                    )
                else:
                    ui.notify(f"Single Scenario set to {scenario_text(cell)}", type="positive")

            batch_button = ui.button("Run Analysis", icon="play_arrow", on_click=_toggle_batch)
            _only_on(batch_button.props("color=primary no-wrap"), tabs, BATCH_TAB)

    with (
        ui.splitter(value=25).classes("w-full").style("min-height: calc(100vh - 160px)") as splitter
    ):
        with splitter.before:
            with ui.scroll_area().classes("w-full").style("height: calc(100vh - 170px)"):
                with ui.column().classes("q-gutter-xs p-2 w-full"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Configuration").classes("text-h6")

                        def _reset_sidebar() -> None:
                            reset_sidebar_defaults(inputs)
                            ui.notify("Sidebar reset to defaults", type="positive")

                        ui.button(
                            "Reset defaults", icon="restart_alt", on_click=_reset_sidebar
                        ).props("flat dense no-caps")
                    on_files = [_data_files_section(inputs)]
                    _only_on(_system_specs_section(inputs), tabs, SINGLE_TAB)
                    _only_on(_batch_presets_section(inputs, on_files), tabs, BATCH_TAB)
                    _only_on(_parameter_ranges_section(inputs), tabs, BATCH_TAB)
                    _only_on(_battery_section(inputs), tabs, BATCH_TAB)
                    _only_on(_equipment_costs_section(inputs), tabs, BATCH_TAB)
                    _only_on(_financial_section(inputs), tabs, BATCH_TAB)
                    _only_on(_subsidies_section(inputs), tabs, BATCH_TAB)
                    on_files.append(_pricing_section(inputs))
                    on_files.append(_transmission_section(inputs))
                    _smoothing_section(inputs)
                    _heating_section(inputs)
                    saved_sidebar = load_sidebar_params()
                    if saved_sidebar:
                        apply_batch_preset(inputs, saved_sidebar)

        with splitter.after:
            with ui.tab_panels(tabs, value=batch_tab).classes("w-full"):
                with ui.tab_panel(batch_tab):
                    with (
                        ui.scroll_area()
                        .classes("w-full results-scroll")
                        .style("height: calc(100vh - 170px)")
                    ):
                        batch_spinner = ui.spinner("dots", size="xl")
                        batch_spinner.visible = False
                        batch_results = ui.column().classes("w-full")
                with ui.tab_panel(single_tab):
                    with (
                        ui.scroll_area()
                        .classes("w-full results-scroll")
                        .style("height: calc(100vh - 170px)")
                    ):
                        single_spinner = ui.spinner("dots", size="xl")
                        single_spinner.visible = False
                        single_results = ui.column().classes("w-full")
    with (
        ui.footer()
        .classes("q-px-md q-py-xs items-center no-wrap")
        .bind_value(app.storage.user, DATA_NOTE_KEY)
        .mark("data-note") as data_note
    ):
        ui.label(
            f"Reading data files from {Path.cwd() / 'data'} "
            f"(working dir {Path.cwd()}) — put production/consumption files there or upload them above"
        ).classes("text-caption col")
        ui.button(icon="close", on_click=toggle_data_note).props(
            "flat round dense size=sm color=white"
        ).tooltip("Hide (the folder icon at the top brings it back)").mark("hide-data-note")


def _pick_port(host: str) -> int:
    """GUI_PORT if set; else 8080, or a free port when 8080 is taken (e.g. a second launch)."""
    if "GUI_PORT" in os.environ:
        return int(os.environ["GUI_PORT"])
    with socket.socket() as sock:
        try:
            sock.bind((host, 8080))
            return 8080
        except OSError:
            pass
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def main() -> None:
    # Localhost only by default: nobody else on the network can connect. The Docker image
    # sets GUI_HOST=0.0.0.0 inside the container; compose publishes it on 127.0.0.1 only.
    host = os.environ.get("GUI_HOST", "127.0.0.1")
    ui.run(
        title="Solar Battery Simulator",
        host=host,
        port=_pick_port(host),
        show=os.environ.get("GUI_OPEN_BROWSER", "1") != "0",
        reload=False,
        storage_secret=os.environ.get("NICEGUI_STORAGE_SECRET", "solar-sim-dev-only"),
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
