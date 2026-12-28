#!/usr/bin/env python3
"""
Power Flow Simulator for Solar + Battery Systems

A comprehensive simulation and analysis tool for solar photovoltaic (PV) and battery energy
storage systems (BESS). This simulator models realistic power flows, equipment constraints,
and economic performance to optimize system sizing and configuration.

Key Features:
    - Individual scenario simulation with detailed power flow analysis
    - Multi-scenario batch analysis across parameter combinations
    - Real-world equipment modeling (inverter limits, battery C-rates, efficiency losses)
    - Economic analysis with ROI, payback periods, and cost savings
    - Comprehensive visualization suite (time series, heatmaps, Pareto analysis)
    - Export capabilities for further analysis and reporting

Input Data Requirements:
    - production.csv: Solar generation data with timestamp_id and solar_power_kw columns
    - consumption.csv: Electricity consumption with datetime, energy (kWh) and power (kW)
      columns (network tariff time blocks follow from the timestamps)

Output Files Generated (all inside ``--out-dir``, default ``outputs/run-YYYYMMDD-HHMMSS``):
    Single Mode:
        - power_flow_simulation_results.csv: Detailed simulation data
        - system_summary.csv: System configuration and performance summary

    Batch Mode:
        - multi_scenario_comparison.csv: Ranked comparison of all scenarios
        - multi_scenario_savings_heatmap.png: Annual savings across configurations
        - multi_scenario_roi_heatmap.png: Payback period analysis
        - multi_scenario_self_sufficiency_heatmap.png: Energy independence analysis
        - multi_scenario_npv_heatmap.png: NPV (--npv-years horizon) across configurations
        - multi_scenario_pareto_analysis.png: Investment vs savings optimization
        - multi_scenario_comprehensive_results.xlsx (or .csv): Complete results dataset

Usage Examples:
    Single scenario analysis:
        $ uv run solar-sim --solar-power 15.0 --battery-capacity 20.0

    Batch analysis:
        $ uv run solar-sim --batch-mode \
          --solar-range 10,15,20 --battery-range 0,10,20 \
          --electricity-price 0.15 --export-price 0.0

Performance Notes:
    - Single simulations typically complete in 1-5 seconds
    - Batch analysis scales with parameter combinations (n_solar × n_inverter × n_battery)
    - Large datasets (>100k intervals) may require several GB of memory
    - Industrial-scale analysis (200+ scenarios) can take 10-30 minutes

Author: Claude Code
Version: 1.0
License: MIT
"""

import argparse
import contextlib
import datetime
import functools
import hashlib
import io
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from solar_battery_simulator.data_readers import (
    ALIGN_AUTO,
    ALIGN_CALENDAR,
    DEFAULT_TARIFF_GROUP,
    NETWORK_TARIFF_FILE,
    SUPPORTED_EXTENSIONS,
    align_export_prices,
    default_tariff_file,
    load_consumption,
    load_export_prices,
    load_network_tariffs,
    load_production,
    production_for_consumption,
    trim_consumption_to_one_year,
    trim_production_to_one_year,
)
from solar_battery_simulator.time_blocks import slovenian_holidays, transmission_blocks

warnings.filterwarnings("ignore")

# Installed capacity (kWp) of the plant that recorded the bundled production.csv
DEFAULT_REFERENCE_SOLAR_KW = 640.6

# What the battery-subsidy capacity ratio (kWh battery per kW) is measured against
BATTERY_SUBSIDY_BASES = ("solar", "inverter", "sum")

# Network tariffs used when none are given: user group 0 (households), 2027, excl. VAT.
# Energy rates in EUR/kWh, power rates in EUR/kW/month.
DEFAULT_TRANSMISSION_COSTS = {
    "block1": 0.02174,
    "block2": 0.02114,
    "block3": 0.01969,
    "block4": 0.01626,
    "block5": 0.01886,
}
DEFAULT_POWER_FEES = {
    "block1": 3.23942,
    "block2": 1.86803,
    "block3": 0.68853,
    "block4": 0.17385,
    "block5": 0.00544,
    # What block 1 is actually billed in 2027 (transitional discount)
    "block1_jan_feb": 2.26759,
    "block1_nov_dec": 2.91547,
}

# OVE-SPTE contribution: the current per-kW rate (EUR/kW/month), and the per-kWh rate
# (EUR/kWh) of the draft 2027 decree, which has not been adopted.
DEFAULT_OVE_SPTE_FEE = 3.44078
DRAFT_OVE_SPTE_KWH_FEE = 0.0037

# State levies on every kWh taken from the grid (EUR/kWh, excl. VAT), as of December 2026:
# excise duty (trošarina, up to 10,000 MWh/year), energy efficiency contribution (prispevek
# URE; an increase to 0.0012 is proposed) and market operator contribution (Borzen).
DEFAULT_EXCISE_FEE = 0.00153
DEFAULT_ENERGY_EFFICIENCY_FEE = 0.0008
DEFAULT_MARKET_OPERATOR_FEE = 0.00013

# Parent directory for default timestamped CLI output directories.
DEFAULT_OUT_DIR_PARENT = "outputs"


def default_out_dir() -> str:
    """Default CLI output directory: ``outputs/run-YYYYMMDD-HHMMSS`` (local time)."""
    stamp = datetime.datetime.now().strftime("run-%Y%m%d-%H%M%S")
    return os.path.join(DEFAULT_OUT_DIR_PARENT, stamp)


def _out_path(output_dir: str | Path | None, filename: str) -> str:
    """Resolve *filename* inside *output_dir* (plain *filename* when None)."""
    return str(Path(output_dir) / filename) if output_dir is not None else filename


def prepare_out_dir(path: str | Path, overwrite: bool = False) -> Path:
    """Create the CLI output directory (with parents).

    Fails when the directory already holds files unless *overwrite* is set,
    so a repeated run never silently mixes results from two configurations.
    """
    out = Path(path)
    if out.exists():
        existing = sorted(p.name for p in out.iterdir())
        if existing and not overwrite:
            shown = ", ".join(existing[:5])
            if len(existing) > 5:
                shown += f", ... ({len(existing)} entries)"
            raise SystemExit(
                f"Output directory '{out}' already exists and holds: {shown}. "
                "Pass --overwrite to reuse it or choose another --out-dir."
            )
    out.mkdir(parents=True, exist_ok=True)
    return out


@dataclass
class SubsidyConfig:
    """One-off investment subsidies, deducted from the initial investment.

    Each part is active when its switch is on and its rate > 0:
    - ``solar_eur_per_kw``: EUR per installed kW of solar panels
    - ``inverter_eur_per_kw``: EUR per installed kW of inverter
    - ``battery_eur_per_kwh``: EUR per installed kWh of battery, only when
      ``battery_min_ratio <= battery_kwh / basis_kw <= battery_max_ratio``; ``battery_basis``
      is ``"solar"``, ``"inverter"`` or ``"sum"`` (solar + inverter kW)
    - ``cap_fraction``: total subsidy capped at this fraction of the gross investment
    """

    solar_enabled: bool = False
    solar_eur_per_kw: float = 0.0
    inverter_enabled: bool = False
    inverter_eur_per_kw: float = 0.0
    battery_enabled: bool = False
    battery_eur_per_kwh: float = 0.0
    battery_min_ratio: float = 0.5
    battery_max_ratio: float = 2.5
    battery_basis: str = "solar"
    cap_enabled: bool = False
    cap_fraction: float = 1.0

    def __post_init__(self):
        if self.battery_basis not in BATTERY_SUBSIDY_BASES:
            raise ValueError(
                f"battery_basis must be one of {BATTERY_SUBSIDY_BASES}, got {self.battery_basis!r}"
            )

    @property
    def active(self) -> bool:
        return (
            (self.solar_enabled and self.solar_eur_per_kw > 0)
            or (self.inverter_enabled and self.inverter_eur_per_kw > 0)
            or (self.battery_enabled and self.battery_eur_per_kwh > 0)
        )

    def battery_eligible(self, solar_kw: float, inverter_kw: float, battery_kwh: float) -> bool:
        """Whether the battery/power ratio lies inside [battery_min_ratio, battery_max_ratio]."""
        basis_kw = {
            "solar": solar_kw,
            "inverter": inverter_kw,
            "sum": solar_kw + inverter_kw,
        }[self.battery_basis]
        if battery_kwh <= 0 or basis_kw <= 0:
            return False
        ratio = battery_kwh / basis_kw
        # Small tolerance so e.g. 10 kWh / 4 kW = 2.5 is not lost to float rounding
        return self.battery_min_ratio - 1e-9 <= ratio <= self.battery_max_ratio + 1e-9

    def calculate(
        self, solar_kw: float, inverter_kw: float, battery_kwh: float, gross_investment: float
    ) -> dict[str, float]:
        """Subsidy breakdown (EUR) for one system; ``subsidy`` is the capped total."""
        solar = solar_kw * self.solar_eur_per_kw if self.solar_enabled else 0.0
        inverter = inverter_kw * self.inverter_eur_per_kw if self.inverter_enabled else 0.0
        battery = (
            battery_kwh * self.battery_eur_per_kwh
            if self.battery_enabled and self.battery_eligible(solar_kw, inverter_kw, battery_kwh)
            else 0.0
        )
        solar, inverter, battery = (max(v, 0.0) for v in (solar, inverter, battery))
        total = solar + inverter + battery
        if self.cap_enabled:
            total = min(total, max(self.cap_fraction, 0.0) * gross_investment)
        # Never more than the investment itself
        total = min(total, max(gross_investment, 0.0))
        return {
            "subsidy_solar": solar,
            "subsidy_inverter": inverter,
            "subsidy_battery": battery,
            "subsidy": total,
        }


_fingerprint_memo: dict[tuple[str, int, int], str] = {}


def _file_fingerprint(path: str) -> str:
    """SHA-256 of a file's contents, memoized on (path, mtime, size) to avoid rehashing."""
    try:
        st = os.stat(path)
    except OSError:
        return "missing"  # Let the simulation itself report the missing file
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if key not in _fingerprint_memo:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _fingerprint_memo[key] = h.hexdigest()
    return _fingerprint_memo[key]


def _input_fingerprint(*paths: str | None) -> str:
    """Fingerprint of the input files (production, consumption, optional export prices),
    part of the input cache key so that replacing a file under the same name reloads it."""
    return ":".join("none" if p is None else _file_fingerprint(p) for p in paths)


@functools.lru_cache(maxsize=4)
def _load_aligned_inputs(
    production_file: str,
    consumption_file: str,
    export_price_file: str | None,
    price_region: str,
    export_price_alignment: str,
    input_fingerprint: str,  # noqa: ARG001 - cache key only: content changes reload
) -> tuple[pd.DataFrame, str]:
    """Memoized ``_build_aligned_inputs``: (frame, console output of the build). Callers must
    copy the frame before modifying it and print the output so every load logs the same."""
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            df = _build_aligned_inputs(
                production_file,
                consumption_file,
                export_price_file,
                price_region,
                export_price_alignment,
            )
    except Exception:
        print(log.getvalue(), end="")  # keep warnings that preceded the error
        raise
    return df, log.getvalue()


def _build_aligned_inputs(
    production_file: str,
    consumption_file: str,
    export_price_file: str | None,
    price_region: str,
    export_price_alignment: str,
) -> pd.DataFrame:
    """Production + consumption (+ export prices) aligned on the 15-min grid, with calendar
    and peak-hour columns."""
    # Load inputs (CSV / XLSX / XLS; consumption in legacy or smart-meter layout)
    production_df = load_production(production_file)
    consumption_df = load_consumption(consumption_file)

    production_df, production_warning = trim_production_to_one_year(production_df)
    consumption_df, consumption_warning = trim_consumption_to_one_year(consumption_df)
    input_warnings = [w for w in (consumption_warning, production_warning) if w]
    for warning in input_warnings:
        print(f"Warning: {warning}")

    # Create aligned dataset; production is matched by date, not by row position
    df = pd.DataFrame(
        {
            "datetime": consumption_df["datetime"],
            "baseline_solar_kw": production_for_consumption(
                production_df["solar_power_kw"], consumption_df["datetime"]
            ),
            "consumption_kwh": consumption_df["consumption_kwh"],
            "consumption_kw": consumption_df["consumption_kw"],
            "transmission_block": transmission_blocks(consumption_df["datetime"]),
        }
    )

    # Market export prices, aligned on the 15-min input grid
    if export_price_file:
        prices = load_export_prices(export_price_file, region=price_region)
        df["export_price_eur_kwh"] = align_export_prices(
            df["datetime"],
            prices,
            interval_minutes=15,
            method=export_price_alignment,
        ).to_numpy()

    df["hour"] = df["datetime"].dt.hour
    df["weekday"] = df["datetime"].dt.weekday  # 0=Monday, 6=Sunday
    df["month"] = df["datetime"].dt.month

    # Slovenian work-free holidays (off-peak pricing) for every year in the data
    years = df["datetime"].dt.year.unique()
    holiday_dates = set().union(*(slovenian_holidays(int(y)) for y in years))
    df["is_holiday"] = df["datetime"].dt.date.isin(holiday_dates)

    # Peak hours: 6am-10pm on weekdays, excluding holidays
    df["is_peak_hour"] = (
        (df["hour"] >= 6) & (df["hour"] < 22) & (df["weekday"] < 5) & (~df["is_holiday"])
    )

    df.attrs["input_warnings"] = input_warnings
    return df


class PowerFlowSimulator:
    """
    Power flow simulator for individual solar + battery system scenarios.

    This class models the operation of a solar photovoltaic system with battery energy storage,
    simulating realistic power flows with equipment constraints and calculating economic performance.
    The simulation operates on 15-minute intervals using real consumption and solar generation data.

    Key Capabilities:
        - Load and process real smart meter data (consumption) and solar generation data
        - Scale baseline solar generation to user-specified system capacity
        - Model realistic equipment constraints (inverter clipping, battery C-rates)
        - Simulate battery charge/discharge cycles with efficiency losses
        - Calculate comprehensive economic analysis (costs, savings, ROI)
        - Generate detailed visualizations and export results

    Simulation Algorithm:
        1. Scale solar generation from baseline system to target capacity
        2. Apply inverter power limits (clipping losses)
        3. For each 15-minute interval:
           - Calculate net energy demand (consumption - solar)
           - If surplus: charge battery (with efficiency losses), export remainder
           - If deficit: discharge battery first, import remainder from grid
           - Apply battery power limits and SOC constraints
        4. Track all energy flows and calculate costs using time-of-use pricing

    Equipment Modeling:
        - Solar panels: Proportional scaling from the reference system (default 640.6kW)
        - Inverter: Hard power limit with clipping losses
        - Battery: Round-trip efficiency, C-rate power limits, SOC bounds (0-100%)
        - Grid: Import/export with different pricing tiers

    Economic Analysis:
        - Baseline cost: Grid-only consumption at retail rates
        - Solar-only cost: With solar generation and export revenue
        - Solar+battery cost: With battery optimization of energy flows
        - Savings calculations relative to baseline and solar-only scenarios

    Attributes:
        solar_panel_power_kw (float): Solar panel DC capacity in kW
        inverter_power_kw (float): Inverter AC power limit in kW
        battery_capacity_kwh (float): Battery energy capacity in kWh
        battery_charge_power_kw (float): Maximum charging power in kW
        battery_discharge_power_kw (float): Maximum discharging power in kW
        battery_efficiency (float): Round-trip efficiency (0.0-1.0)
        production_file (str): Path to solar generation CSV file
        consumption_file (str): Path to electricity consumption CSV file
        df (pd.DataFrame): Aligned input data after loading
        simulation_results (pd.DataFrame): Detailed simulation outputs

    Typical Workflow:
        1. Initialize with system specifications
        2. load_and_align_data() - Load and process input files
        3. scale_solar_generation() - Scale to target system size
        4. simulate_power_flows() - Run core simulation
        5. calculate_costs_and_savings() - Economic analysis
        6. Create visualizations and export results

    Example:
        >>> simulator = PowerFlowSimulator(
        ...     solar_panel_power_kw=15.0,
        ...     battery_capacity_kwh=20.0,
        ...     battery_efficiency=0.95
        ... )
        >>> simulator.load_and_align_data()
        >>> simulator.scale_solar_generation()
        >>> simulator.simulate_power_flows()
        >>> cost_analysis = simulator.calculate_costs_and_savings()
        >>> simulator.create_power_flow_visualization()
    """

    def __init__(
        self,
        solar_panel_power_kw: float = 8.5,
        inverter_power_kw: float = 8.0,
        battery_capacity_kwh: float = 10.0,
        battery_charge_power_kw: float = None,
        battery_discharge_power_kw: float = None,
        battery_c_rate: float = 0.5,
        battery_efficiency: float = 0.9,
        production_file: str = "data/production.csv",
        consumption_file: str = "data/consumption.csv",
        transmission_costs: dict[str, float] = None,
        monthly_power_fees: dict[str, float] = None,
        ove_spte_fee: float = DEFAULT_OVE_SPTE_FEE,
        ove_spte_per_kwh: bool = False,
        ove_spte_kwh_fee: float = DRAFT_OVE_SPTE_KWH_FEE,
        excise_fee: float = DEFAULT_EXCISE_FEE,
        energy_efficiency_fee: float = DEFAULT_ENERGY_EFFICIENCY_FEE,
        market_operator_fee: float = DEFAULT_MARKET_OPERATOR_FEE,
        peak_price: float = 0.14683,
        off_peak_price: float = 0.10664,
        enable_power_smoothing: bool = False,
        min_soc_reserve: float = 0.2,
        max_power_threshold: float = None,
        max_power_by_block: dict[int, float] = None,
        heating_config: dict = None,
        export_price_file: str | None = None,
        price_region: str = "SI",
        export_price_alignment: str = ALIGN_AUTO,
        export_fee_eur_mwh: float = 0.0,
        reference_solar_kw: float = DEFAULT_REFERENCE_SOLAR_KW,
    ):
        """
        Initialize the power flow simulator

        Args:
            solar_panel_power_kw (float): Solar panel capacity in kW
            inverter_power_kw (float): Inverter maximum AC output in kW
            battery_capacity_kwh (float): Battery storage capacity in kWh
            battery_charge_power_kw (float): Maximum battery charging power in kW
            battery_discharge_power_kw (float): Maximum battery discharging power in kW
            battery_efficiency (float): Battery round-trip efficiency (0.0-1.0)
            production_file (str): Path to solar production CSV file
            consumption_file (str): Path to consumption CSV file
            transmission_costs (Dict[str, float]): Transmission costs by block (block1-block5)
            monthly_power_fees (Dict[str, float]): Monthly power fees by block (EUR/kW/month for max power)
            ove_spte_fee (float): OVE-SPTE fee rate in EUR/kW/month (default: 3.44078)
            ove_spte_per_kwh (bool): Charge OVE-SPTE per kWh imported from the grid instead,
                as in the draft 2027 decree (not adopted; default: off)
            ove_spte_kwh_fee (float): Rate for ove_spte_per_kwh in EUR/kWh (default: 0.0037)
            excise_fee (float): Excise duty (trošarina) per kWh from the grid in EUR/kWh
            energy_efficiency_fee (float): Energy efficiency contribution (URE) in EUR/kWh
            market_operator_fee (float): Market operator contribution in EUR/kWh
            peak_price (float): Peak hour electricity price in EUR/kWh (6am-10pm weekdays)
            off_peak_price (float): Off-peak hour electricity price in EUR/kWh (nights and weekends)
            heating_config (dict): Heating load configuration with keys:
                - heating_kwh (float): Total heating energy for season in kWh
                - start_hour (int): Daily start hour (default: 7)
                - end_hour (int): Daily end hour (0 = midnight, default: 0)
            export_price_file (str): Optional market price file (HUPX DAM download or
                timestamp,price CSV). When set, exports are paid the price of their own
                interval instead of the fixed ``export_price``.
            price_region (str): Region to read from a multi-region HUPX file (default SI).
            export_price_alignment (str): "auto" (exact timestamps when the prices cover
                the simulated dates, else month/day/time) or "calendar" (always
                month/day/time — used with the rolling last-year price cache).
            export_fee_eur_mwh (float): Fee deducted from every exported MWh (EUR/MWh),
                in both fixed and market pricing (e.g. a supplier's spot margin).
            reference_solar_kw (float): Installed DC capacity (kWp) of the plant that
                recorded the production file; generation is scaled by
                solar_panel_power_kw / reference_solar_kw (default: 640.6).
        """
        # System specifications
        self.solar_panel_power_kw = solar_panel_power_kw
        self.inverter_power_kw = inverter_power_kw
        self.battery_capacity_kwh = battery_capacity_kwh
        self.battery_c_rate = battery_c_rate

        # Calculate battery power based on C-rate if not explicitly provided
        if battery_charge_power_kw is None:
            self.battery_charge_power_kw = battery_capacity_kwh * battery_c_rate
        else:
            self.battery_charge_power_kw = battery_charge_power_kw

        if battery_discharge_power_kw is None:
            self.battery_discharge_power_kw = battery_capacity_kwh * battery_c_rate
        else:
            self.battery_discharge_power_kw = battery_discharge_power_kw

        self.battery_efficiency = battery_efficiency

        # Data files
        self.production_file = production_file
        self.consumption_file = consumption_file
        self.export_price_file = export_price_file or None
        self.price_region = price_region
        self.export_price_alignment = export_price_alignment
        self.export_fee_eur_mwh = export_fee_eur_mwh

        # Network tariffs per block (1 = most expensive)
        if transmission_costs is None:
            transmission_costs = dict(DEFAULT_TRANSMISSION_COSTS)
        self.transmission_costs = transmission_costs
        if monthly_power_fees is None:
            monthly_power_fees = dict(DEFAULT_POWER_FEES)
        self.monthly_power_fees = monthly_power_fees
        self.ove_spte_fee = ove_spte_fee
        self.ove_spte_per_kwh = ove_spte_per_kwh
        self.ove_spte_kwh_fee = ove_spte_kwh_fee
        self.excise_fee = excise_fee
        self.energy_efficiency_fee = energy_efficiency_fee
        self.market_operator_fee = market_operator_fee

        # Electricity pricing (EUR/kWh)
        self.peak_price = peak_price  # 6am-10pm weekdays
        self.off_peak_price = off_peak_price  # nights and weekends

        # Power smoothing settings
        self.enable_power_smoothing = enable_power_smoothing
        self.min_soc_reserve = min_soc_reserve  # Minimum SOC reserve for power smoothing (0-1)
        self.max_power_threshold = max_power_threshold  # Maximum power threshold in kW (global)

        # Block-specific power thresholds for power smoothing (kW)
        if max_power_by_block is None:
            self.max_power_by_block = {
                1: 250.0,  # Block 1: Most expensive, lowest threshold
                2: 250.0,  # Block 2: Second most expensive
                3: 340.0,  # Block 3: Medium cost (daytime peaks of low-season workdays)
                4: 2000.0,  # Block 4: High threshold (low monthly fee)
                5: 2000.0,  # Block 5: High threshold (negligible monthly fee)
            }
        else:
            self.max_power_by_block = max_power_by_block

        # Heating load configuration
        self.heating_config = heating_config

        # 15-min intervals: interval duration in hours + kWh→kW factor
        self.interval_hours = 0.25
        self.kw_factor = 4.0

        # Reference system: installed capacity of the plant behind the production file
        if not reference_solar_kw or reference_solar_kw <= 0:
            raise ValueError(f"reference_solar_kw must be positive, got {reference_solar_kw!r}")
        self.baseline_solar_kw = float(reference_solar_kw)

        # Data storage
        self.df = None
        self.simulation_results = None

        # Max power by block
        self.max_power_by_block_baseline = None
        self.max_power_by_block_simulated = None

        print("Power Flow Simulator initialized:")
        print(f"  Solar panels: {self.solar_panel_power_kw} kW")
        print(f"  Inverter: {self.inverter_power_kw} kW")
        print(
            f"  Battery: {self.battery_capacity_kwh} kWh ({self.battery_charge_power_kw}kW charge / {self.battery_discharge_power_kw}kW discharge)"
        )
        print(f"  Battery efficiency: {self.battery_efficiency * 100:.0f}%")

    def load_and_align_data(self) -> None:
        """
        Load production and consumption data from CSV files and align by timestamp.

        This method loads solar generation data from the production file and electricity
        consumption data from the consumption file, processes them into a consistent format,
        and matches production to each consumption interval by month, day and time.

        Input File Requirements:
            production.csv format:
                - Column 1: timestamp_id (sequential identifier, not used for alignment)
                - Column 2: solar_power_kw (instantaneous power in kW)
                A full-year profile: one row per 15 minutes from 1 January 00:00 in
                CET standard time (UTC+1, no DST), at least 35040 rows.

            consumption.csv format:
                - Column 1: datetime (format: 'DD. MM. YYYY HH:MM:SS')
                - Column 2: energy_wh (energy consumed in 15-min interval, actually kWh)
                - Column 3: power_w (average power during interval, actually kW)
                - Further columns (e.g. a block number) are ignored

        Processing Steps:
            1. Load both CSV files and standardize column names
            2. Parse consumption datetime strings to pandas datetime objects
            3. Keep the latest 12 months of consumption (shorter is allowed)
            4. Take the production of the same month/day/time as each consumption interval
               start (label - 15 min, local time converted to CET); 29 February reuses
               28 February unless the production profile has it
            5. Add the network tariff time block of each interval and time-based features
               (hour, weekday, month, peak hour flags)

        Side Effects:
            - Sets self.df with the aligned dataset
            - Prints data loading summary and statistics

        Raises:
            FileNotFoundError: If either input file is not found
            ValueError: If a file type is unsupported, the layout is unrecognised,
                or timestamps/values fail to parse (see data_readers), or the
                production file is shorter than a full year

        Notes:
            - Data is expected to be in 15-minute intervals
            - Consumption data units are actually kWh and kW despite column names
            - Peak hours defined as 6am-10pm on weekdays (Monday-Friday)
            - Production is scaled from the reference capacity (reference_solar_kw)
        """
        print("\nLoading and aligning data...")

        # Parsing and aligning the inputs dominates per-scenario cost in batch mode,
        # so it is memoized per input set; each simulator works on its own copy.
        aligned, load_log = _load_aligned_inputs(
            self.production_file,
            self.consumption_file,
            self.export_price_file,
            self.price_region,
            self.export_price_alignment,
            _input_fingerprint(self.production_file, self.consumption_file, self.export_price_file),
        )
        print(load_log, end="")
        self.df = aligned.copy()
        self.input_warnings: list[str] = list(aligned.attrs["input_warnings"])

        print(
            f"Loaded {len(self.df)} data points from {self.df['datetime'].min()} to {self.df['datetime'].max()}"
        )
        print(f"Reference system (production file): {self.baseline_solar_kw}kW solar")
        print(f"Max baseline solar output: {self.df['baseline_solar_kw'].max():.1f} kW")
        print(f"Total consumption: {self.df['consumption_kwh'].sum():.1f} kWh/year")

        # Apply heating load if configured
        self.apply_heating_load()

    def apply_heating_load(self) -> None:
        """
        Add synthetic heating load to consumption during heating season (Oct-Mar).

        Distributes total heating energy across winter months with weighted factors
        based on typical Slovenian climate patterns. Energy is spread across
        specified daily hours within each month.

        Monthly distribution factors (normalized to sum = 6.6):
            - January: 1.5 (coldest)
            - February: 1.4
            - December: 1.3
            - November: 1.0
            - March: 0.8
            - October: 0.6 (mildest)
        """
        if self.heating_config is None:
            return

        heating_kwh = self.heating_config.get("heating_kwh", 3333)
        start_hour = self.heating_config.get("start_hour", 7)
        end_hour = self.heating_config.get("end_hour", 0)  # 0 = midnight

        # Monthly heating factors
        heating_factors = {
            10: 0.6,  # October
            11: 1.0,  # November
            12: 1.3,  # December
            1: 1.5,  # January (coldest)
            2: 1.4,  # February
            3: 0.8,  # March
        }

        total_factor = sum(heating_factors.values())  # 6.6
        base_monthly_kwh = heating_kwh / total_factor

        print(f"\nApplying heating load: {heating_kwh} kWh total (Oct-Mar)")
        print(
            f"  Daily hours: {start_hour}:00 - {'midnight' if end_hour == 0 else f'{end_hour}:00'}"
        )

        for month, factor in heating_factors.items():
            month_kwh = base_monthly_kwh * factor

            # Build mask for this month during heating hours
            if end_hour == 0:  # Midnight case
                mask = (self.df["month"] == month) & (self.df["hour"] >= start_hour)
            else:
                mask = (
                    (self.df["month"] == month)
                    & (self.df["hour"] >= start_hour)
                    & (self.df["hour"] < end_hour)
                )

            intervals = mask.sum()
            if intervals > 0:
                kwh_per_interval = month_kwh / intervals
                kw_per_interval = kwh_per_interval / self.interval_hours

                self.df.loc[mask, "consumption_kwh"] += kwh_per_interval
                self.df.loc[mask, "consumption_kw"] += kw_per_interval

                print(f"  {month:02d}: {month_kwh:6.1f} kWh across {intervals:4d} intervals")

        print(f"  New total consumption: {self.df['consumption_kwh'].sum():.1f} kWh/year")

    def scale_solar_generation(self) -> None:
        """Scale solar generation from baseline system to user-specified system"""
        print(
            f"\nScaling solar generation from {self.baseline_solar_kw}kW baseline to {self.solar_panel_power_kw}kW..."
        )

        # Scale solar output proportionally
        scaling_factor = self.solar_panel_power_kw / self.baseline_solar_kw
        self.df["scaled_solar_kw"] = self.df["baseline_solar_kw"] * scaling_factor

        # Apply inverter limits
        interval_hours = self.interval_hours
        max_inverter_output_per_interval = self.inverter_power_kw

        # Clip at zero: baseline shows small negative standby draw at night
        # (-0.08 kW inverter self-consumption), not negative generation
        self.df["solar_output_kw"] = np.clip(
            np.minimum(self.df["scaled_solar_kw"], max_inverter_output_per_interval),
            0.0,
            None,
        )

        # Convert average power to energy per 15-min interval
        self.df["solar_generation_kwh"] = self.df["solar_output_kw"] * interval_hours

        # Calculate clipping losses
        clipped_power = np.maximum(0, self.df["scaled_solar_kw"] - max_inverter_output_per_interval)
        annual_clipping_kwh = (clipped_power * interval_hours).sum()

        total_scaled_generation = (np.maximum(0, self.df["scaled_solar_kw"]) * interval_hours).sum()
        total_actual_generation = (np.maximum(0, self.df["solar_output_kw"]) * interval_hours).sum()

        print(f"Solar scaling factor: {scaling_factor:.3f}x")
        print(f"Annual solar generation (after inverter): {total_actual_generation:.1f} kWh")
        print(
            f"Annual clipping losses: {annual_clipping_kwh:.1f} kWh ({annual_clipping_kwh / total_scaled_generation * 100:.1f}%)"
        )

    def simulate_power_flows(self) -> None:
        """
        Execute the core power flow simulation with battery energy management.

        This method simulates the operation of the solar + battery system over all time intervals
        in the dataset, modeling realistic energy flows, equipment constraints, and battery
        state management. The simulation follows a priority-based energy management strategy.

        Simulation Algorithm:
            For each 15-minute interval:
            1. Calculate net energy demand: consumption - solar_generation
            2. If surplus energy (net_demand ≤ 0):
               a. Charge battery with available surplus (respecting power and SOC limits)
               b. Account for charging efficiency losses
               c. Export any remaining surplus to grid
            3. If energy deficit (net_demand > 0):
               a. Discharge battery to meet demand (respecting power and SOC limits)
               b. Import remaining demand from grid
            4. Enforce battery SOC bounds (0-100%) and power constraints
            5. Log all energy flows and battery state

        Energy Flow Priority:
            1. Solar generation first meets consumption directly
            2. Surplus solar charges battery (with efficiency losses)
            3. Remaining surplus exported to grid
            4. Battery discharges to meet unmet demand
            5. Grid import covers any remaining demand

        Battery Modeling:
            - Initial SOC: 100% (full battery start)
            - Power limits: charge_power_kw and discharge_power_kw
            - Round-trip efficiency applied to charging only
            - SOC bounds: 0-100% capacity
            - No degradation or calendar aging effects

        Side Effects:
            - Sets self.simulation_results with detailed interval data
            - Prints simulation summary statistics

        Requires:
            - self.df must be populated (call load_and_align_data() first)
            - self.df must contain 'solar_generation_kwh' (call scale_solar_generation() first)

        Raises:
            AttributeError: If required data not loaded or solar not scaled
            ValueError: If invalid battery or power specifications

        Notes:
            - Simulation assumes perfect forecasting (no predictive control)
            - Battery efficiency losses only applied to charging, not discharging
            - All energy flows tracked at 15-minute resolution
            - Results suitable for detailed energy and economic analysis
        """
        print("\nSimulating power flows...")

        # Initialize simulation
        soc_kwh = self.battery_capacity_kwh  # Start with full battery for testing
        soc_kwh = 0  # Start with empty battery for testing
        initial_soc_percent = (
            (soc_kwh / self.battery_capacity_kwh * 100) if self.battery_capacity_kwh > 0 else 0
        )
        print(f"Initial battery SOC: {soc_kwh:.1f} kWh ({initial_soc_percent:.0f}%)")
        interval_hours = self.interval_hours

        # Calculate max charge/discharge energy per interval
        max_charge_kwh_per_interval = self.battery_charge_power_kw * interval_hours
        max_discharge_kwh_per_interval = self.battery_discharge_power_kw * interval_hours

        # Plain Python lists: indexing them is far cheaper than DataFrame.iterrows()
        solar_series = self.df["solar_generation_kwh"].tolist()
        consumption_series = self.df["consumption_kwh"].tolist()
        block_series = self.df["transmission_block"].astype(int).tolist()
        datetimes = self.df["datetime"].array
        n_intervals = len(self.df)
        battery_capacity_kwh = self.battery_capacity_kwh

        # Storage for results, one list per output column
        soc_kwh_out = [0.0] * n_intervals
        soc_percent_out = [0.0] * n_intervals
        charge_out = [0.0] * n_intervals
        discharge_out = [0.0] * n_intervals
        smoothing_out = [0.0] * n_intervals
        import_out = [0.0] * n_intervals
        export_out = [0.0] * n_intervals

        # Initialize power smoothing tracking
        max_power_by_block = {
            "block_1": 0.0,
            "block_2": 0.0,
            "block_3": 0.0,
            "block_4": 0.0,
            "block_5": 0.0,
        }
        power_smoothing_discharge_total = 0.0

        # Track peak smoothing failures
        smoothing_failures = []

        for i in range(n_intervals):
            solar_generation = solar_series[i]
            consumption = consumption_series[i]
            transmission_block = block_series[i]

            # Initialize interval values
            battery_charge = 0.0
            battery_discharge = 0.0
            grid_import = 0.0
            grid_export = 0.0
            power_smoothing_discharge = 0.0

            # Calculate net demand (positive = need to import, negative = surplus to export)
            net_demand = consumption - solar_generation

            if net_demand <= 0:
                # Solar surplus available
                surplus = -net_demand

                # Try to charge battery first
                available_battery_capacity = self.battery_capacity_kwh - soc_kwh
                max_charge_this_interval = min(
                    max_charge_kwh_per_interval, available_battery_capacity
                )

                if surplus > 0 and max_charge_this_interval > 0:
                    # Account for charging efficiency
                    energy_to_charge = min(
                        surplus, max_charge_this_interval / self.battery_efficiency
                    )
                    actual_charge = energy_to_charge * self.battery_efficiency

                    battery_charge = energy_to_charge
                    soc_kwh += actual_charge
                    surplus -= energy_to_charge

                # Export remaining surplus
                if surplus > 0:
                    grid_export = surplus

            else:
                # Need to import energy
                demand = net_demand

                # Try to discharge battery first (but respect min_soc_reserve for normal operation)
                if self.enable_power_smoothing:
                    # With power smoothing: respect reserve during normal discharge
                    min_soc_kwh = self.min_soc_reserve * self.battery_capacity_kwh
                    available_above_reserve = max(0, soc_kwh - min_soc_kwh)
                    available_discharge = min(
                        available_above_reserve, max_discharge_kwh_per_interval
                    )
                else:
                    # Without power smoothing: can discharge to 0% (original behavior)
                    available_discharge = min(soc_kwh, max_discharge_kwh_per_interval)

                if demand > 0 and available_discharge > 0:
                    discharge_amount = min(demand, available_discharge)
                    battery_discharge = discharge_amount
                    soc_kwh -= discharge_amount
                    demand -= discharge_amount

                # Import remaining demand from grid
                if demand > 0:
                    grid_import = demand

            # Power smoothing logic: use battery reserve to minimize max power
            target_power = None
            if self.enable_power_smoothing and grid_import > 0:
                # Convert to power (kW) for 15-minute interval
                grid_power_kw = grid_import / interval_hours

                # Determine target power threshold for this block
                # First try block-specific threshold
                if transmission_block in self.max_power_by_block:
                    target_power = self.max_power_by_block[transmission_block]
                # Fall back to global threshold
                elif self.max_power_threshold is not None:
                    target_power = self.max_power_threshold
                else:
                    # Default: try to keep power under 200kW for all blocks
                    target_power = 200.0

                # Check if current grid power exceeds our target
                if target_power is not None and grid_power_kw > target_power:
                    # Calculate power reduction needed
                    power_reduction_needed = grid_power_kw - target_power
                    energy_reduction_needed = power_reduction_needed * interval_hours

                    # Power smoothing can discharge below the reserve (down to 0 SOC if needed)
                    # Available capacity = all current SOC for power smoothing
                    available_for_smoothing = soc_kwh
                    # Normal discharge above already spent part of this interval's
                    # C-rate budget; smoothing gets only the remainder
                    remaining_discharge_budget = max(
                        0.0, max_discharge_kwh_per_interval - battery_discharge
                    )
                    max_discharge_from_reserve = min(
                        available_for_smoothing, remaining_discharge_budget
                    )

                    # Use reserve to reduce grid power if beneficial
                    if max_discharge_from_reserve > 0 and energy_reduction_needed > 0:
                        actual_reduction = min(energy_reduction_needed, max_discharge_from_reserve)
                        power_smoothing_discharge = actual_reduction
                        battery_discharge += actual_reduction
                        soc_kwh -= actual_reduction
                        grid_import -= actual_reduction
                        power_smoothing_discharge_total += actual_reduction

            # Update maximum power tracking (after power smoothing)
            final_grid_power_kw = grid_import / interval_hours if grid_import > 0 else 0
            max_power_by_block[f"block_{transmission_block}"] = max(
                max_power_by_block[f"block_{transmission_block}"], final_grid_power_kw
            )

            # Track peak smoothing failures
            if (
                self.enable_power_smoothing
                and target_power is not None
                and final_grid_power_kw > target_power
            ):
                # Record this failure
                smoothing_failures.append(
                    {
                        "timestamp": datetimes[i],
                        "block": transmission_block,
                        "target_kw": target_power,
                        "actual_kw": final_grid_power_kw,
                        "excess_kw": final_grid_power_kw - target_power,
                        "soc_percent": (soc_kwh / self.battery_capacity_kwh) * 100
                        if self.battery_capacity_kwh > 0
                        else 0,
                    }
                )

            # Ensure SOC stays within bounds
            soc_kwh = max(0, min(self.battery_capacity_kwh, soc_kwh))

            # Store results
            soc_kwh_out[i] = soc_kwh
            soc_percent_out[i] = (
                (soc_kwh / battery_capacity_kwh) * 100 if battery_capacity_kwh > 0 else 0
            )
            charge_out[i] = battery_charge
            discharge_out[i] = battery_discharge
            smoothing_out[i] = power_smoothing_discharge
            import_out[i] = grid_import
            export_out[i] = grid_export

        # Convert to DataFrame
        self.simulation_results = pd.DataFrame(
            {
                "datetime": datetimes,
                "solar_generation_kwh": solar_series,
                "consumption_kwh": consumption_series,
                "battery_soc_kwh": soc_kwh_out,
                "battery_soc_percent": soc_percent_out,
                "battery_charge_kwh": charge_out,
                "battery_discharge_kwh": discharge_out,
                "power_smoothing_discharge_kwh": smoothing_out,
                "grid_import_kwh": import_out,
                "grid_export_kwh": export_out,
                "transmission_block": self.df["transmission_block"].to_numpy(),
            }
        )

        # Store power smoothing results
        if self.enable_power_smoothing:
            self.power_smoothing_max_power = max_power_by_block
            self.power_smoothing_total_discharge = power_smoothing_discharge_total
            self.smoothing_failures = smoothing_failures

        # Calculate summary statistics
        total_consumption = self.simulation_results["consumption_kwh"].sum()
        total_solar = self.simulation_results["solar_generation_kwh"].sum()
        total_grid_import = self.simulation_results["grid_import_kwh"].sum()
        total_grid_export = self.simulation_results["grid_export_kwh"].sum()
        total_battery_charge = self.simulation_results["battery_charge_kwh"].sum()
        total_battery_discharge = self.simulation_results["battery_discharge_kwh"].sum()
        total_power_smoothing = self.simulation_results["power_smoothing_discharge_kwh"].sum()

        # Battery utilization
        avg_soc = self.simulation_results["battery_soc_percent"].mean()

        # Estimate annual cycles
        total_throughput = total_battery_charge + total_battery_discharge
        annual_cycles = (
            total_throughput / (2 * self.battery_capacity_kwh)
            if self.battery_capacity_kwh > 0
            else 0
        )

        print("Simulation complete!")
        print(f"  Total consumption: {total_consumption:.1f} kWh")
        print(f"  Total solar generation: {total_solar:.1f} kWh")
        print(f"  Grid import: {total_grid_import:.1f} kWh")
        print(f"  Grid export: {total_grid_export:.1f} kWh")
        print(
            f"  Energy consumed from battery: {total_battery_discharge:.1f} kWh ({total_battery_discharge / total_consumption * 100:.1f}%)"
        )
        print(
            f"  Energy consumed from grid: {total_grid_import:.1f} kWh ({total_grid_import / total_consumption * 100:.1f}%)"
        )
        if self.enable_power_smoothing and total_power_smoothing > 0:
            print(
                f"  Power smoothing discharge: {total_power_smoothing:.1f} kWh (from {self.min_soc_reserve * 100:.0f}% reserve)"
            )
            print(
                f"  Maximum power achieved by block: Block 1: {max_power_by_block['block_1']:.1f}kW, Block 2: {max_power_by_block['block_2']:.1f}kW, Block 3: {max_power_by_block['block_3']:.1f}kW"
            )
        print(f"  Battery cycles: {annual_cycles:.1f} per year")
        print(f"  Average SOC: {avg_soc:.1f}%")

        # Print peak smoothing failure warnings
        if self.enable_power_smoothing and smoothing_failures:
            print("\n⚠️  Peak Smoothing Failures Detected:")
            print(f"  Total failures: {len(smoothing_failures)} intervals")

            # Group by block
            failures_by_block = {}
            for failure in smoothing_failures:
                block = failure["block"]
                if block not in failures_by_block:
                    failures_by_block[block] = []
                failures_by_block[block].append(failure)

            # Print summary for each block
            for block in sorted(failures_by_block.keys()):
                block_failures = failures_by_block[block]
                worst_failure = max(block_failures, key=lambda x: x["excess_kw"])
                avg_excess = sum(f["excess_kw"] for f in block_failures) / len(block_failures)

                print(f"\n  Block {block}:")
                print(f"    Failed intervals: {len(block_failures)}")
                print(f"    Target threshold: {block_failures[0]['target_kw']:.1f} kW")
                print(
                    f"    Worst peak: {worst_failure['actual_kw']:.1f} kW (exceeded by {worst_failure['excess_kw']:.1f} kW)"
                )
                print(f"    Average excess: {avg_excess:.1f} kW")
                print(
                    f"    Worst failure at: {worst_failure['timestamp']} (SOC: {worst_failure['soc_percent']:.1f}%)"
                )

            print(
                "\n  💡 Tip: Consider increasing battery capacity, C-rate, or SOC reserve to reduce failures."
            )

    def calculate_costs_and_savings(
        self,
        peak_price: float = None,
        off_peak_price: float = None,
        export_price: float = 0.0,
        base_price: float = None,
    ) -> dict[str, float] | None:
        """
        Calculate comprehensive economic analysis of the solar + battery system.

        This method computes annual electricity costs for three scenarios and calculates
        savings relative to baseline grid-only consumption. The analysis provides key
        economic metrics for investment decision-making.

        Economic Scenarios:
            1. Baseline: Grid-only consumption at retail electricity price
            2. Solar-only: Solar generation with grid import/export, no battery
            3. Solar+battery: Full system with battery energy management

        Args:
            peak_price (float): Peak hour electricity price in EUR/kWh (6am-10pm weekdays).
                               If None, uses self.peak_price
            off_peak_price (float): Off-peak electricity price in EUR/kWh (nights and weekends).
                                   If None, uses self.off_peak_price
            export_price (float): Solar export feed-in tariff in EUR/kWh. Default: 0.0.
                Ignored when the simulator was given an ``export_price_file``: each
                interval's export is then paid that interval's market price.
            base_price (float): Legacy parameter - flat electricity price. Used if peak/off-peak are None

        Returns:
            Optional[Dict[str, float]]: Economic analysis results containing:
                - baseline_cost: Annual cost for grid-only scenario (EUR/year)
                - solar_only_cost: Annual cost with solar but no battery (EUR/year)
                - solar_battery_cost: Annual cost with full system (EUR/year)
                - savings_vs_baseline: Annual savings vs grid-only (EUR/year)
                - savings_vs_solar_only: Additional savings from battery (EUR/year)
            Returns None if simulation results not available.

        Calculation Methodology:
            - Grid import cost: total_grid_import_kwh × base_price, plus the per-kWh levies
            - Export revenue: total_grid_export_kwh × export_price
            - Net cost: grid_import_cost - export_revenue
            - Savings: baseline_cost - system_cost

        Side Effects:
            - Prints detailed cost breakdown and savings analysis

        Requires:
            - self.simulation_results must be populated (call simulate_power_flows() first)
            - self.df must contain 'solar_generation_kwh' column

        Notes:
            - All costs calculated as annual totals
            - Export price typically lower than import price (0.05 vs 0.12 EUR/kWh)
            - Savings calculations exclude equipment capital costs
            - Time-of-use pricing not implemented (flat rate pricing assumed)
            - No consideration of demand charges or connection fees

        Example:
            >>> cost_analysis = simulator.calculate_costs_and_savings(
            ...     base_price=0.15, export_price=0.0
            ... )
            >>> annual_savings = cost_analysis['savings_vs_baseline']
            >>> battery_benefit = cost_analysis['savings_vs_solar_only']
        """
        if self.simulation_results is None:
            print("No simulation results available. Run simulation first.")
            return

        print("\nCalculating costs and savings...")

        # Determine pricing approach
        if peak_price is None:
            peak_price = self.peak_price
        if off_peak_price is None:
            off_peak_price = self.off_peak_price

        # Use time-based pricing if available, otherwise fall back to flat rate
        if peak_price is not None and off_peak_price is not None:
            use_time_based_pricing = True
            print("Using time-based pricing:")
            print(f"  Peak hours (6am-10pm weekdays): €{peak_price:.3f}/kWh")
            print(f"  Off-peak hours (nights/weekends): €{off_peak_price:.3f}/kWh")
        else:
            use_time_based_pricing = False
            if base_price is None:
                base_price = 0.12
            print(f"Using flat pricing: €{base_price:.3f}/kWh")

        use_market_export = "export_price_eur_kwh" in self.df
        if use_market_export:
            print(f"Export price: market prices from {self.export_price_file}")
        else:
            print(f"Export price: €{export_price:.3f}/kWh")
        if self.export_fee_eur_mwh:
            print(f"Export fee: €{self.export_fee_eur_mwh:.2f}/MWh")

        # Per-interval import price: energy (peak/off-peak or flat) + transmission block rate
        blocks = self.df["transmission_block"].astype(int)
        transmission_price = blocks.map(
            lambda block: self.transmission_costs.get(f"block{block}", 0.0)
        ).to_numpy(dtype=float)
        if use_time_based_pricing:
            energy_price = np.where(
                self.df["is_peak_hour"].to_numpy(dtype=bool), peak_price, off_peak_price
            )
        else:
            energy_price = np.full(len(self.df), base_price)
        import_price = energy_price + transmission_price

        grid_import_kwh = self.simulation_results["grid_import_kwh"].to_numpy()
        grid_import_cost = float((grid_import_kwh * import_price[: len(grid_import_kwh)]).sum())

        # Export revenue (no transmission cost on exports). Market prices can be
        # negative, in which case exporting in that interval costs money.
        export_kwh = self.simulation_results["grid_export_kwh"].to_numpy()
        total_export_kwh = float(export_kwh.sum())
        if use_market_export:
            export_revenue = float(
                (export_kwh * self.df["export_price_eur_kwh"].to_numpy()[: len(export_kwh)]).sum()
            )
        else:
            export_revenue = total_export_kwh * export_price
        # Fee per exported MWh (e.g. supplier margin on spot prices), net of revenue
        export_fee_cost = total_export_kwh * self.export_fee_eur_mwh / 1000.0
        export_revenue -= export_fee_cost
        avg_export_price = export_revenue / total_export_kwh if total_export_kwh > 0 else 0.0

        # Calculate block-wise max power for monthly fees
        max_power_by_block = self.calculate_block_power("grid_import_kwh")
        self.max_power_by_block_simulated = max_power_by_block

        # Calculate OVE-SPTE cost
        ove_spte_cost_details = self.calculate_ove_spte_cost(
            max_power_by_block, float(grid_import_kwh.sum())
        )
        annual_ove_spte_cost = ove_spte_cost_details.get("annual_ove_spte_cost_eur", 0)

        # Calculate monthly power fees for solar+battery system
        annual_monthly_power_fees = self._calculate_monthly_power_fees(max_power_by_block)

        # Levies on every kWh taken from the grid
        system_levies = self.calculate_levy_costs(float(grid_import_kwh.sum()))
        system_levy_cost = sum(system_levies.values())

        net_cost_battery = (
            grid_import_cost
            + system_levy_cost
            - export_revenue
            + annual_ove_spte_cost
            + annual_monthly_power_fees
        )
        # Solar+battery breakdown: per-kWh (energy + transmission) vs per-kW (fixed) charges
        system_ove_spte_cost = annual_ove_spte_cost
        system_power_fee_cost = annual_monthly_power_fees

        # Baseline (no battery, no solar): all consumption imported at the same prices
        baseline_grid_cost = float((self.df["consumption_kwh"].to_numpy() * import_price).sum())

        # Calculate block-wise max power for monthly fees
        max_power_by_block = self.calculate_block_power("consumption_kwh")
        self.max_power_by_block_baseline = max_power_by_block

        # Calculate baseline OVE-SPTE cost (consumption without any generation)
        baseline_ove_spte_cost = self.calculate_ove_spte_cost(
            max_power_by_block, float(self.df["consumption_kwh"].sum())
        )
        annual_ove_spte_cost = baseline_ove_spte_cost.get("annual_ove_spte_cost_eur", 0)

        # Calculate baseline monthly power fees (consumption without any generation)
        annual_monthly_power_fees = self._calculate_monthly_power_fees(max_power_by_block)

        baseline_levies = self.calculate_levy_costs(float(self.df["consumption_kwh"].sum()))
        baseline_cost = (
            baseline_grid_cost
            + sum(baseline_levies.values())
            + annual_ove_spte_cost
            + annual_monthly_power_fees
        )

        # Calculate savings
        savings_vs_baseline = baseline_cost - net_cost_battery

        print("\nCost Analysis:")
        print(f"  Baseline (grid only): €{baseline_cost:.2f}/year")
        print(f"  Solar + Battery: €{net_cost_battery:.2f}/year")
        print(
            f"  Export revenue: €{export_revenue:.2f}/year "
            f"({total_export_kwh:.0f} kWh at avg €{avg_export_price:.4f}/kWh)"
        )
        if self.enable_power_smoothing:
            # Calculate potential power smoothing savings (this is already included in the costs above)
            total_power_smoothing = self.simulation_results["power_smoothing_discharge_kwh"].sum()
            if total_power_smoothing > 0:
                print(
                    f"  Power smoothing usage: {total_power_smoothing:.1f} kWh from {self.min_soc_reserve * 100:.0f}% reserve"
                )
                if hasattr(self, "power_smoothing_max_power"):
                    max_powers = self.power_smoothing_max_power
                    print(
                        f"  Achieved maximum power: Block 1: {max_powers['block_1']:.1f}kW, Block 2: {max_powers['block_2']:.1f}kW, Block 3: {max_powers['block_3']:.1f}kW"
                    )
        print(
            f"  Savings vs baseline: €{savings_vs_baseline:.2f}/year ({savings_vs_baseline / baseline_cost * 100:.1f}%)"
        )

        # The draft per-kWh OVE-SPTE contribution is a variable cost, the per-kW one a fixed one
        variable_ove_spte = system_ove_spte_cost if self.ove_spte_per_kwh else 0.0

        return {
            "baseline_cost": baseline_cost,
            "solar_battery_cost": net_cost_battery,
            "savings_vs_baseline": savings_vs_baseline,
            "export_revenue": export_revenue,
            "export_fee_cost": export_fee_cost,
            "export_kwh": total_export_kwh,
            "avg_export_price": avg_export_price,
            "variable_energy_cost": float(grid_import_cost + system_levy_cost + variable_ove_spte),
            **system_levies,
            "power_fee_cost": float(system_power_fee_cost),
            "ove_spte_cost": float(system_ove_spte_cost),
            "fixed_cost": float(system_power_fee_cost + system_ove_spte_cost - variable_ove_spte),
        }

    def calculate_transmission_cost_breakdown(self) -> dict[str, dict[str, float]]:
        """
        Calculate detailed transmission cost analysis by block including max power analysis.

        Returns:
            Dict with block analysis including intervals, energy, costs, and power metrics
        """
        if self.simulation_results is None:
            print("No simulation results available. Run simulation first.")
            return {}

        block_analysis = {}
        total_intervals = 0

        for block in [1, 2, 3, 4, 5]:
            block_data = self.simulation_results[
                self.simulation_results["transmission_block"] == block
            ]

            intervals = len(block_data)
            total_intervals += intervals

            total_import_kwh = block_data["grid_import_kwh"].sum()
            total_export_kwh = block_data["grid_export_kwh"].sum()
            transmission_rate = self.transmission_costs[f"block{block}"]
            transmission_cost = total_import_kwh * transmission_rate

            # Power analysis (convert interval energy to average power)
            max_import_power_kw = block_data["grid_import_kwh"].max() * self.kw_factor
            avg_import_power_kw = (
                block_data["grid_import_kwh"].mean() * self.kw_factor if intervals > 0 else 0
            )
            max_export_power_kw = block_data["grid_export_kwh"].max() * self.kw_factor
            avg_export_power_kw = (
                block_data["grid_export_kwh"].mean() * self.kw_factor if intervals > 0 else 0
            )

            # Consumption power analysis
            max_consumption_power_kw = (
                block_data["consumption_kwh"].max() * self.kw_factor
                if "consumption_kwh" in block_data.columns
                else 0
            )
            avg_consumption_power_kw = (
                block_data["consumption_kwh"].mean() * self.kw_factor
                if intervals > 0 and "consumption_kwh" in block_data.columns
                else 0
            )

            # Monthly power fee (EUR/month); annual uses shared MONTHS_BLOCK_ACTIVE
            # so the displayed table matches the billed costs
            power_fee_rate = self._power_fee_rate(block)
            monthly_power_fee_eur = max_import_power_kw * power_fee_rate
            annual_power_fee_eur = monthly_power_fee_eur * self.MONTHS_BLOCK_ACTIVE[block]

            block_analysis[f"block_{block}"] = {
                "intervals": intervals,
                "percentage_of_year": (intervals / len(self.simulation_results)) * 100,
                "total_import_kwh": total_import_kwh,
                "total_export_kwh": total_export_kwh,
                "transmission_rate_eur_per_kwh": transmission_rate,
                "transmission_cost_eur": transmission_cost,
                "max_import_power_kw": max_import_power_kw,
                "avg_import_power_kw": avg_import_power_kw,
                "max_export_power_kw": max_export_power_kw,
                "avg_export_power_kw": avg_export_power_kw,
                "max_consumption_power_kw": max_consumption_power_kw,
                "avg_consumption_power_kw": avg_consumption_power_kw,
                "power_fee_rate_eur_per_kw_per_month": power_fee_rate,
                "monthly_power_fee_eur": monthly_power_fee_eur,
                "annual_power_fee_eur": annual_power_fee_eur,
            }

        # Fix max power ordering: Block 1 <= Block 2 <= Block 3 <= Block 4 <= Block 5
        # Enforce constraint that no block can have lower max power than preceding blocks
        max_powers = []
        for block in [1, 2, 3, 4, 5]:
            max_powers.append(block_analysis[f"block_{block}"]["max_import_power_kw"])

        # Apply ordering constraint from Block 1 to Block 5
        for i in range(1, 5):  # blocks 2, 3, 4, 5 (indices 1, 2, 3, 4)
            if max_powers[i] < max_powers[i - 1]:
                # Current block has lower max power than previous block - adjust it up
                max_powers[i] = max_powers[i - 1]
                block_num = i + 1
                block_analysis[f"block_{block_num}"]["max_import_power_kw"] = max_powers[i]

                # Recalculate power fees with adjusted max power
                power_fee_rate = self._power_fee_rate(block_num)
                monthly_power_fee_eur = max_powers[i] * power_fee_rate
                annual_power_fee_eur = monthly_power_fee_eur * self.MONTHS_BLOCK_ACTIVE[block_num]
                block_analysis[f"block_{block_num}"]["monthly_power_fee_eur"] = (
                    monthly_power_fee_eur
                )
                block_analysis[f"block_{block_num}"]["annual_power_fee_eur"] = annual_power_fee_eur

        return block_analysis

    def calculate_block_power(self, column: str, debug: bool = False) -> dict[str, float]:
        """
        Calculate the maximum power for each block.

        Args:
            column: The column to calculate max power from ("grid_import_kwh" or "consumption_kwh")
            debug: Whether to print debug information
        """
        block_power = {}
        for block in [1, 2, 3, 4, 5]:
            block_data = self.simulation_results[
                self.simulation_results["transmission_block"] == block
            ]
            max_power_kw = block_data[column].max() * self.kw_factor if len(block_data) > 0 else 0.0
            block_power[f"block_{block}"] = max_power_kw
            if block > 1:
                # Ensure max power ordering: Block 1 <= Block 2 <= Block 3 <= Block 4 <= Block 5
                previous_block_power = block_power[f"block_{block - 1}"]
                if max_power_kw < previous_block_power:
                    max_power_kw = previous_block_power
                    block_power[f"block_{block}"] = max_power_kw
        if debug:
            print("Block Power (kW):", block_power)
        return block_power

    def calculate_levy_costs(self, grid_import_kwh: float) -> dict[str, float]:
        """Annual excise duty, energy efficiency and market operator cost of grid energy (EUR)."""
        return {
            "excise_cost": grid_import_kwh * self.excise_fee,
            "energy_efficiency_cost": grid_import_kwh * self.energy_efficiency_fee,
            "market_operator_cost": grid_import_kwh * self.market_operator_fee,
        }

    def calculate_ove_spte_cost(
        self, max_power_by_block: dict[str, float], grid_import_kwh: float | None = None
    ) -> dict[str, float]:
        """
        Calculate the annual OVE-SPTE contribution.

        Per kW (current rule): the fee (EUR/kW/month) applies to block 1 power in the 4
        high-season months and to block 2 power in the other 8, so the annual cost is
        (4 × Block1_max_power + 8 × Block2_max_power) × ove_spte_fee. Block 2 only occurs
        in the high season, but its billing power (never below block 1's) still exists for
        the low-season months.

        Per kWh (``ove_spte_per_kwh``, draft 2027 decree, not adopted): ove_spte_kwh_fee
        for every kWh taken from the grid.

        Args:
            max_power_by_block: Billing power per block, from calculate_block_power.
            grid_import_kwh: Energy taken from the grid, used per kWh only. Defaults to
                the simulated system's.

        Returns:
            Dict with OVE-SPTE cost details
        """
        if self.simulation_results is None:
            print("No simulation results available. Run simulation first.")
            return {}

        if self.ove_spte_per_kwh:
            if grid_import_kwh is None:
                grid_import_kwh = float(self.simulation_results["grid_import_kwh"].sum())
            annual_cost = grid_import_kwh * self.ove_spte_kwh_fee
            return {
                "grid_import_kwh": grid_import_kwh,
                "ove_spte_rate_eur_per_kwh": self.ove_spte_kwh_fee,
                "monthly_ove_spte_cost_eur": annual_cost / 12,
                "annual_ove_spte_cost_eur": annual_cost,
            }

        # Calculate weighted power: 4 × Block1 + 8 × Block2
        weighted_power_kw = 4 * max_power_by_block["block_1"] + 8 * max_power_by_block["block_2"]

        # The 4 + 8 weights already add up to 12 months
        annual_ove_spte_cost = weighted_power_kw * self.ove_spte_fee
        monthly_ove_spte_cost = annual_ove_spte_cost / 12

        return {
            "weighted_power_kw": weighted_power_kw,
            "ove_spte_rate_eur_per_kw_per_month": self.ove_spte_fee,
            "monthly_ove_spte_cost_eur": monthly_ove_spte_cost,
            "annual_ove_spte_cost_eur": annual_ove_spte_cost,
        }

    # Months each transmission block occurs per year under the 2027 schedule (high season
    # Nov-Feb: blocks 1 and 2 on its workdays only, block 5 in the low season only).
    # Single source of truth for charged costs AND displayed breakdown.
    MONTHS_BLOCK_ACTIVE = {1: 4, 2: 4, 3: 12, 4: 12, 5: 8}

    def _power_fee_rate(self, block: int) -> float:
        """Power rate (EUR/kW/month) of a block, averaged over the months it is billed.

        Block 1 may be priced differently in January-February and November-December.
        """
        rate = self.monthly_power_fees[f"block{block}"]
        if block != 1:
            return rate
        jan_feb = self.monthly_power_fees.get("block1_jan_feb", rate)
        nov_dec = self.monthly_power_fees.get("block1_nov_dec", rate)
        return (jan_feb + nov_dec) / 2  # two months each

    def _calculate_monthly_power_fees(self, max_power_by_block: dict[str, float]) -> float:
        """Calculate monthly power fees for solar+battery scenario"""
        if self.simulation_results is None:
            return 0.0

        total_annual_power_fees = 0.0

        # Calculate power fees for each block based on max grid import power
        for block in [1, 2, 3, 4, 5]:
            max_power_kw = max_power_by_block[f"block_{block}"]
            monthly_power_fee = max_power_kw * self._power_fee_rate(block)
            months_block_is_active = self.MONTHS_BLOCK_ACTIVE[block]
            annual_power_fee = monthly_power_fee * months_block_is_active
            total_annual_power_fees += annual_power_fee

        return total_annual_power_fees

    def create_power_flow_visualization(
        self, days_to_show: int = 7, output_dir: str | Path | None = None
    ) -> str | None:
        """Create visualization of power flows over time.

        Returns the written PNG path, or None when there is nothing to plot.
        """
        import matplotlib.pyplot as plt

        if self.simulation_results is None:
            print("No simulation results available. Run simulation first.")
            return None

        print(f"\nCreating power flow visualization for {days_to_show} days...")

        # Select data for visualization (first week)
        intervals_per_hour = int(1 / self.interval_hours)
        plot_data = self.simulation_results.head(days_to_show * 24 * intervals_per_hour).copy()
        plot_data["hour_of_day"] = (
            plot_data["datetime"].dt.hour + plot_data["datetime"].dt.minute / 60
        )

        # Create figure
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12))

        # Plot 1: Power generation and consumption
        ax1.plot(
            plot_data["hour_of_day"],
            plot_data["solar_generation_kwh"] * self.kw_factor,
            label="Solar Generation",
            color="orange",
            linewidth=2,
        )
        ax1.plot(
            plot_data["hour_of_day"],
            plot_data["consumption_kwh"] * self.kw_factor,
            label="Consumption",
            color="blue",
            linewidth=2,
        )
        ax1.fill_between(
            plot_data["hour_of_day"],
            0,
            plot_data["solar_generation_kwh"] * self.kw_factor,
            alpha=0.3,
            color="orange",
        )
        ax1.set_ylabel("Power (kW)")
        ax1.set_title(f"Solar Generation vs Consumption - First {days_to_show} Days")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Battery state of charge
        ax2.plot(
            plot_data["hour_of_day"], plot_data["battery_soc_percent"], color="green", linewidth=2
        )
        ax2.fill_between(
            plot_data["hour_of_day"], 0, plot_data["battery_soc_percent"], alpha=0.3, color="green"
        )
        ax2.set_ylabel("Battery SOC (%)")
        ax2.set_title("Battery State of Charge")
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Grid import/export
        ax3.plot(
            plot_data["hour_of_day"],
            plot_data["grid_import_kwh"] * self.kw_factor,
            label="Grid Import",
            color="red",
            linewidth=2,
        )
        ax3.plot(
            plot_data["hour_of_day"],
            -plot_data["grid_export_kwh"] * self.kw_factor,
            label="Grid Export",
            color="purple",
            linewidth=2,
        )
        ax3.fill_between(
            plot_data["hour_of_day"],
            0,
            plot_data["grid_import_kwh"] * self.kw_factor,
            alpha=0.3,
            color="red",
        )
        ax3.fill_between(
            plot_data["hour_of_day"],
            0,
            -plot_data["grid_export_kwh"] * self.kw_factor,
            alpha=0.3,
            color="purple",
        )
        ax3.set_ylabel("Power (kW)")
        ax3.set_xlabel("Time (hours)")
        ax3.set_title("Grid Import/Export (Export shown as negative)")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        path = _out_path(output_dir, f"power_flow_analysis_{days_to_show}days.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Power flow visualization saved as '{path}'")
        plt.close()
        return path

    def export_results(self, output_dir: str | Path | None = None) -> list[str]:
        """Export detailed results to CSV files. Returns the written paths."""
        if self.simulation_results is None:
            print("No simulation results available. Run simulation first.")
            return []

        print("\nExporting results...")

        # Export detailed simulation results
        export_df = self.simulation_results.copy()
        detailed_path = _out_path(output_dir, "power_flow_simulation_results.csv")
        export_df.to_csv(detailed_path, index=False)
        print(f"Detailed results exported to '{detailed_path}'")

        # Create summary statistics
        summary_stats = {
            "System Configuration": [
                f"{self.solar_panel_power_kw} kW solar panels",
                f"{self.inverter_power_kw} kW inverter",
                f"{self.battery_capacity_kwh} kWh battery",
                f"{self.battery_charge_power_kw} kW charge power",
                f"{self.battery_discharge_power_kw} kW discharge power",
                f"{self.battery_efficiency * 100:.0f}% battery efficiency",
            ],
            "Annual Totals (kWh)": [
                f"Solar generation: {self.simulation_results['solar_generation_kwh'].sum():.1f}",
                f"Consumption: {self.simulation_results['consumption_kwh'].sum():.1f}",
                f"Grid import: {self.simulation_results['grid_import_kwh'].sum():.1f}",
                f"Grid export: {self.simulation_results['grid_export_kwh'].sum():.1f}",
                f"Battery charge: {self.simulation_results['battery_charge_kwh'].sum():.1f}",
                f"Battery discharge: {self.simulation_results['battery_discharge_kwh'].sum():.1f}",
            ],
            "Battery Statistics": [
                f"Average SOC: {self.simulation_results['battery_soc_percent'].mean():.1f}%",
                f"Minimum SOC: {self.simulation_results['battery_soc_percent'].min():.1f}%",
                f"Maximum SOC: {self.simulation_results['battery_soc_percent'].max():.1f}%",
                f"Annual cycles: {(self.simulation_results['battery_charge_kwh'].sum() + self.simulation_results['battery_discharge_kwh'].sum()) / (2 * self.battery_capacity_kwh):.1f}"
                if self.battery_capacity_kwh > 0
                else "Annual cycles: 0.0 (no battery)",
                "",
                "",
            ],
        }

        summary_df = pd.DataFrame(summary_stats)
        summary_path = _out_path(output_dir, "system_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"System summary exported to '{summary_path}'")
        return [detailed_path, summary_path]


def _batch_simulation_func(
    solar_kw: float,
    inverter_kw: float,
    battery_kwh: float,
    battery_charge_power_kw: float,
    battery_discharge_power_kw: float,
    battery_efficiency: float,
    peak_price: float,
    off_peak_price: float,
    export_price: float,
    production_file: str,
    consumption_file: str,
    transmission_costs: dict[str, float],
    monthly_power_fees: dict[str, float],
    ove_spte_fee: float,
    enable_power_smoothing: bool = True,
    max_power_block1: float = 300.0,
    max_power_block2: float = 320.0,
    max_power_block3: float = 340.0,
    max_power_block4: float = 2000.0,
    max_power_block5: float = 2000.0,
    min_soc_reserve: float = 0.5,
    heating_config_tuple: tuple = None,
    export_price_file: str | None = None,
    export_price_alignment: str = ALIGN_AUTO,
    export_fee_eur_mwh: float = 0.0,
    reference_solar_kw: float = DEFAULT_REFERENCE_SOLAR_KW,
    ove_spte_per_kwh: bool = False,
    ove_spte_kwh_fee: float = DRAFT_OVE_SPTE_KWH_FEE,
    excise_fee: float = DEFAULT_EXCISE_FEE,
    energy_efficiency_fee: float = DEFAULT_ENERGY_EFFICIENCY_FEE,
    market_operator_fee: float = DEFAULT_MARKET_OPERATOR_FEE,
) -> dict[str, Any]:
    """
    Run one batch scenario with its console output suppressed.

    heating_config_tuple is (heating_kwh, start_hour, end_hour) or None.
    """
    try:
        # Suppress all output for batch mode (including constructor)
        import sys
        from io import StringIO

        # Capture output
        old_stdout = sys.stdout
        sys.stdout = StringIO()

        try:
            # Create simulator instance
            simulator = PowerFlowSimulator(
                solar_panel_power_kw=solar_kw,
                inverter_power_kw=inverter_kw,
                battery_capacity_kwh=battery_kwh,
                battery_charge_power_kw=battery_charge_power_kw,
                battery_discharge_power_kw=battery_discharge_power_kw,
                battery_efficiency=battery_efficiency,
                production_file=production_file,
                consumption_file=consumption_file,
                transmission_costs=transmission_costs,
                monthly_power_fees=monthly_power_fees,
                ove_spte_fee=ove_spte_fee,
                ove_spte_per_kwh=ove_spte_per_kwh,
                ove_spte_kwh_fee=ove_spte_kwh_fee,
                excise_fee=excise_fee,
                energy_efficiency_fee=energy_efficiency_fee,
                market_operator_fee=market_operator_fee,
                peak_price=peak_price,
                off_peak_price=off_peak_price,
                enable_power_smoothing=enable_power_smoothing,
                min_soc_reserve=min_soc_reserve,
                max_power_by_block={
                    1: max_power_block1,
                    2: max_power_block2,
                    3: max_power_block3,
                    4: max_power_block4,
                    5: max_power_block5,
                },
                heating_config=dict(
                    zip(
                        ["heating_kwh", "start_hour", "end_hour"],
                        heating_config_tuple,
                        strict=False,
                    )
                )
                if heating_config_tuple
                else None,
                export_price_file=export_price_file,
                export_price_alignment=export_price_alignment,
                export_fee_eur_mwh=export_fee_eur_mwh,
                reference_solar_kw=reference_solar_kw,
            )

            # Run simulation
            simulator.load_and_align_data()
            simulator.scale_solar_generation()
            simulator.simulate_power_flows()
            cost_analysis = simulator.calculate_costs_and_savings(
                peak_price=peak_price, off_peak_price=off_peak_price, export_price=export_price
            )
        finally:
            sys.stdout = old_stdout

        if cost_analysis is None:
            return {"simulation_failed": True}

        return {
            "simulation_failed": False,
            "cost_analysis": cost_analysis,
            "input_warnings": simulator.input_warnings,
            "simulation_results": simulator.simulation_results.copy()
            if simulator.simulation_results is not None
            else None,
        }

    except Exception as e:
        return {"simulation_failed": True, "error": str(e)}


class MultiScenarioAnalyzer:
    """
    Multi-scenario batch analyzer for solar + battery system optimization.

    This class automates the execution of hundreds of PowerFlowSimulator scenarios across
    different combinations of solar panel capacity, inverter power, and battery storage.
    It provides comprehensive comparison analysis, economic optimization, and visualization
    tools to identify optimal system configurations.

    Key Capabilities:
        - Generate all valid parameter combinations from user-specified ranges
        - Execute batch simulations with output suppression for clean processing
        - Rank scenarios by economic performance (annual savings, ROI, payback period)
        - Generate comprehensive visualization suite (heatmaps, Pareto analysis, time series)
        - Export detailed results for further analysis and reporting
        - Economic optimization with equipment cost modeling

    Analysis Features:
        - Annual savings comparison across all scenarios
        - ROI analysis with customizable equipment costs
        - Self-sufficiency analysis (grid independence metrics)
        - Pareto frontier identification (cost vs performance trade-offs)
        - Battery utilization analysis across different capacities
        - Inverter sizing optimization and clipping loss analysis

    Performance Considerations:
        - Automatically validates scenario combinations (inverter ≤ solar capacity)
        - Calculates battery power ratings from capacity using C-rate methodology
        - Suppresses individual simulation output for batch processing efficiency
        - Stores detailed battery logs for scenarios with storage systems
        - Memory usage scales with: n_scenarios × data_points × stored_variables

    Visualization Outputs:
        - Savings heatmap: Annual savings across solar/battery combinations
        - ROI heatmap: Payback periods for investment analysis
        - Self-sufficiency heatmap: Energy independence percentages
        - Pareto analysis: Investment vs savings optimization scatter plot
        - SOC time series (by battery): Battery SOC organized by battery capacity
        - SOC time series (by solar+inverter): Battery SOC organized by solar+inverter combinations

    Economic Modeling:
        - Configurable equipment costs (€/kW solar, €/kWh battery)
        - Electricity pricing (import and export rates)
        - ROI calculations with payback period analysis
        - Savings calculations relative to grid-only baseline

    Attributes:
        solar_range (List[float]): Solar panel capacities to test (kW)
        inverter_range (List[float]): Inverter powers to test (kW)
        battery_range (List[float]): Battery capacities to test (kWh)
        battery_c_rate (float): C-rate for battery power calculations
        electricity_price (float): Grid import price (EUR/kWh)
        export_price (float): Solar export price (EUR/kWh)
        solar_cost_per_kw (float): Solar installation cost (EUR/kW)
        battery_cost_per_kwh (float): Battery cost (EUR/kWh)
        scenarios (List[Dict]): Generated parameter combinations
        results (List[Dict]): Comprehensive simulation results

    Typical Workflow:
        1. Initialize with parameter ranges and economic assumptions
        2. generate_scenarios() - Create all valid combinations
        3. run_all_scenarios() - Execute batch simulations
        4. create_comparison_summary() - Rank and export results
        5. Create visualization suite with various heatmaps and plots
        6. export_comprehensive_results() - Generate detailed reports

    Example:
        >>> analyzer = MultiScenarioAnalyzer(
        ...     solar_range=[10, 15, 20, 25],
        ...     battery_range=[0, 10, 20, 30],
        ...     peak_price=0.15,
        ...     off_peak_price=0.12,
        ...     solar_cost_per_kw=1000,
        ...     battery_cost_per_kwh=600
        ... )
        >>> analyzer.run_complete_analysis()  # Full analysis pipeline
        >>> # Results available in generated CSV and PNG files
    """

    def __init__(
        self,
        solar_range: list[float] | None = None,
        inverter_range: list[float] | None = None,
        battery_range: list[float] | None = None,
        battery_c_rate: float = 0.5,
        battery_efficiency: float = 0.9,
        peak_price: float = 0.14683,
        off_peak_price: float = 0.10664,
        export_price: float = 0.01,
        solar_cost_per_kw: float = 450,
        inverter_cost_per_kw: float = 130,
        battery_cost_per_kwh: float = 250,
        maintenance_fee_per_kw: float = 10.0,
        battery_maintenance_fee_per_kwh: float = 5.0,
        discount_rate: float = 0.05,
        loan_rate: float = 0.03,
        loan_years: int = 10,
        npv_years: int = 20,
        production_file: str = "data/production.csv",
        consumption_file: str = "data/consumption.csv",
        transmission_costs: dict[str, float] = None,
        monthly_power_fees: dict[str, float] = None,
        ove_spte_fee: float = DEFAULT_OVE_SPTE_FEE,
        ove_spte_per_kwh: bool = False,
        ove_spte_kwh_fee: float = DRAFT_OVE_SPTE_KWH_FEE,
        excise_fee: float = DEFAULT_EXCISE_FEE,
        energy_efficiency_fee: float = DEFAULT_ENERGY_EFFICIENCY_FEE,
        market_operator_fee: float = DEFAULT_MARKET_OPERATOR_FEE,
        enable_power_smoothing: bool = False,
        min_soc_reserve: float = 0.2,
        max_power_by_block: dict[int, float] = None,
        heating_config: dict = None,
        export_price_file: str | None = None,
        export_price_alignment: str = ALIGN_AUTO,
        export_fee_eur_mwh: float = 0.0,
        reference_solar_kw: float = DEFAULT_REFERENCE_SOLAR_KW,
        subsidy: SubsidyConfig | None = None,
    ):
        """
        Multi-scenario analyzer for solar + battery systems

        Args:
            solar_range (list): List of solar panel capacities to test (kW)
            inverter_range (list): List of inverter powers to test (kW)
            battery_range (list): List of battery capacities to test (kWh)
            battery_c_rate (float): C-rate for calculating battery power (default: 0.5)
            battery_efficiency (float): Battery round-trip efficiency
            peak_price (float): Peak hour electricity price (EUR/kWh) - weekdays 6am-10pm
            off_peak_price (float): Off-peak hour electricity price (EUR/kWh) - nights/weekends
            export_price (float): Export electricity price (EUR/kWh)
            solar_cost_per_kw (float): Solar installation cost per kW
            inverter_cost_per_kw (float): Inverter cost per kW
            battery_cost_per_kwh (float): Battery cost per kWh
            maintenance_fee_per_kw (float): Annual maintenance fee per kW of solar (EUR/kW/year)
            battery_maintenance_fee_per_kwh (float): Annual maintenance fee per kWh of battery (EUR/kWh/year)
            discount_rate (float): Annual discount rate for NPV calculations (default: 0.05 = 5%)
            loan_rate (float): Annual loan interest rate (default: 0.03 = 3%)
            loan_years (int): Loan term in years; 0 = no loan, paid in cash (default: 10)
            npv_years (int): NPV horizon in years; loan_years may not exceed it (default: 20)
            transmission_costs (Dict[str, float]): Transmission costs by block (block1-block5)
            heating_config (dict): Heating load configuration with keys:
                - heating_kwh (float): Total heating energy for season in kWh
                - start_hour (int): Daily start hour (default: 7)
                - end_hour (int): Daily end hour (0 = midnight, default: 0)
            export_price_file (str): Optional market price file; overrides export_price
            export_price_alignment (str): "auto" or "calendar", see PowerFlowSimulator
            export_fee_eur_mwh (float): Fee deducted per exported MWh (EUR/MWh)
            reference_solar_kw (float): Installed capacity (kWp) behind the production file
            subsidy (SubsidyConfig): One-off subsidies deducted from the initial investment
        """
        self.solar_range = solar_range or [5, 8.5, 10, 15, 20]
        self.inverter_range = inverter_range or [5, 8, 10, 15]
        self.battery_range = battery_range or [0, 10, 15, 20]
        self.battery_c_rate = battery_c_rate
        self.battery_efficiency = battery_efficiency
        self.peak_price = peak_price
        self.off_peak_price = off_peak_price
        self.export_price = export_price
        self.export_price_file = export_price_file or None
        self.export_price_alignment = export_price_alignment
        self.export_fee_eur_mwh = export_fee_eur_mwh
        self.reference_solar_kw = reference_solar_kw
        self.solar_cost_per_kw = solar_cost_per_kw
        self.inverter_cost_per_kw = inverter_cost_per_kw
        self.battery_cost_per_kwh = battery_cost_per_kwh
        self.maintenance_fee_per_kw = maintenance_fee_per_kw
        self.battery_maintenance_fee_per_kwh = battery_maintenance_fee_per_kwh
        self.discount_rate = discount_rate
        self.loan_rate = loan_rate
        if npv_years < 1:
            raise ValueError(f"npv_years must be at least 1, got {npv_years}")
        if loan_years > npv_years:
            raise ValueError(f"loan_years ({loan_years}) may not exceed npv_years ({npv_years})")
        self.loan_years = loan_years
        self.npv_years = int(npv_years)
        self.subsidy = subsidy or SubsidyConfig()
        self.production_file = production_file
        self.consumption_file = consumption_file

        # Network tariffs per block (1 = most expensive)
        if transmission_costs is None:
            transmission_costs = dict(DEFAULT_TRANSMISSION_COSTS)
        self.transmission_costs = transmission_costs
        if monthly_power_fees is None:
            monthly_power_fees = dict(DEFAULT_POWER_FEES)
        self.monthly_power_fees = monthly_power_fees
        self.ove_spte_fee = ove_spte_fee
        self.ove_spte_per_kwh = ove_spte_per_kwh
        self.ove_spte_kwh_fee = ove_spte_kwh_fee
        self.excise_fee = excise_fee
        self.energy_efficiency_fee = energy_efficiency_fee
        self.market_operator_fee = market_operator_fee

        # Power smoothing parameters
        self.enable_power_smoothing = enable_power_smoothing
        self.min_soc_reserve = min_soc_reserve
        self.max_power_by_block = max_power_by_block or {
            1: 300.0,
            2: 320.0,
            3: 340.0,
            4: 2000.0,
            5: 2000.0,
        }

        # Heating load configuration
        self.heating_config = heating_config

        self.scenarios = []
        self.results = []

    def generate_scenarios(self) -> list[dict[str, float]]:
        """Generate all parameter combinations"""
        print("Generating scenario combinations...")

        # Calculate total combinations
        total_combinations = (
            len(self.solar_range) * len(self.inverter_range) * len(self.battery_range)
        )
        print(f"Evaluating {total_combinations} parameter combinations...")

        self.scenarios = []
        combinations = list(product(self.solar_range, self.inverter_range, self.battery_range))

        for solar_kw, inverter_kw, battery_kwh in tqdm(
            combinations, desc="Generating scenarios", unit="combo"
        ):
            # Calculate battery power based on C-rate
            battery_charge_power = battery_kwh * self.battery_c_rate
            battery_discharge_power = battery_kwh * self.battery_c_rate

            scenario = {
                "solar_panel_power_kw": solar_kw,
                "inverter_power_kw": inverter_kw,
                "battery_capacity_kwh": battery_kwh,
                "battery_charge_power_kw": battery_charge_power,
                "battery_discharge_power_kw": battery_discharge_power,
                "battery_efficiency": self.battery_efficiency,
            }
            self.scenarios.append(scenario)

        print(f"Generated {len(self.scenarios)} scenarios")
        return self.scenarios

    def _batch_simulation(
        self,
        solar_kw: float,
        inverter_kw: float,
        battery_kwh: float,
        battery_charge_power_kw: float,
        battery_discharge_power_kw: float,
        battery_efficiency: float,
        peak_price: float,
        off_peak_price: float,
        export_price: float,
    ) -> dict[str, Any]:
        """
        Run one batch scenario with this analyzer's shared settings.

        Args:
            solar_kw: Solar panel capacity in kW
            inverter_kw: Inverter capacity in kW
            battery_kwh: Battery capacity in kWh
            battery_charge_power_kw: Battery charge power in kW
            battery_discharge_power_kw: Battery discharge power in kW
            battery_efficiency: Battery round-trip efficiency
            peak_price: Peak hour electricity price
            off_peak_price: Off-peak hour electricity price
            export_price: Grid export price

        Returns:
            Dictionary with simulation results and cost analysis
        """
        return _batch_simulation_func(
            solar_kw,
            inverter_kw,
            battery_kwh,
            battery_charge_power_kw,
            battery_discharge_power_kw,
            battery_efficiency,
            peak_price,
            off_peak_price,
            export_price,
            self.production_file,
            self.consumption_file,
            self.transmission_costs,
            self.monthly_power_fees,
            self.ove_spte_fee,
            enable_power_smoothing=self.enable_power_smoothing,
            max_power_block1=self.max_power_by_block.get(1, 300.0),
            max_power_block2=self.max_power_by_block.get(2, 320.0),
            max_power_block3=self.max_power_by_block.get(3, 340.0),
            max_power_block4=self.max_power_by_block.get(4, 2000.0),
            max_power_block5=self.max_power_by_block.get(5, 2000.0),
            min_soc_reserve=self.min_soc_reserve,
            heating_config_tuple=tuple(
                self.heating_config.get(k) for k in ["heating_kwh", "start_hour", "end_hour"]
            )
            if self.heating_config
            else None,
            export_price_file=self.export_price_file,
            export_price_alignment=self.export_price_alignment,
            export_fee_eur_mwh=self.export_fee_eur_mwh,
            reference_solar_kw=self.reference_solar_kw,
            ove_spte_per_kwh=self.ove_spte_per_kwh,
            ove_spte_kwh_fee=self.ove_spte_kwh_fee,
            excise_fee=self.excise_fee,
            energy_efficiency_fee=self.energy_efficiency_fee,
            market_operator_fee=self.market_operator_fee,
        )

    def _check_inputs(self) -> None:
        """Raise on unusable inputs: scenarios would only report them as failed runs."""
        paths = (self.production_file, self.consumption_file, self.export_price_file)
        _load_aligned_inputs(*paths, "SI", self.export_price_alignment, _input_fingerprint(*paths))

    def run_all_scenarios(
        self, should_stop: Callable[[], bool] | None = None
    ) -> list[dict[str, Any]]:
        """Run simulations for all scenarios.

        ``should_stop`` is checked before each scenario; when it returns True the loop ends
        early and the results gathered so far are kept.
        """
        self._check_inputs()
        if not self.scenarios:
            self.generate_scenarios()

        print(f"\nRunning {len(self.scenarios)} simulations...")
        self.results = []
        self.input_warnings: list[str] = []

        for scenario in tqdm(
            self.scenarios,
            desc="Simulating scenarios",
            unit="scenario",
            postfix=f"Total: {len(self.scenarios)}",
        ):
            if should_stop is not None and should_stop():
                print("  Stopped by request")
                break
            result = self._batch_simulation(
                solar_kw=scenario["solar_panel_power_kw"],
                inverter_kw=scenario["inverter_power_kw"],
                battery_kwh=scenario["battery_capacity_kwh"],
                battery_charge_power_kw=scenario["battery_charge_power_kw"],
                battery_discharge_power_kw=scenario["battery_discharge_power_kw"],
                battery_efficiency=scenario["battery_efficiency"],
                peak_price=self.peak_price,
                off_peak_price=self.off_peak_price,
                export_price=self.export_price,
            )

            if result["simulation_failed"]:
                print(f"    Simulation failed: {result.get('error', 'Unknown error')}")
                continue

            self.input_warnings = result["input_warnings"]
            cost_analysis = result["cost_analysis"]
            simulation_results = result["simulation_results"]

            # Calculate equipment costs and ROI
            investment = self.calculate_investment(
                scenario["solar_panel_power_kw"],
                scenario["inverter_power_kw"],
                scenario["battery_capacity_kwh"],
            )
            gross_investment = investment["gross_investment"]
            total_investment = investment["total_investment"]

            annual_savings = cost_analysis["savings_vs_baseline"]
            payback_years = (
                total_investment / annual_savings if annual_savings > 0 else float("inf")
            )

            # Calculate maintenance costs and NPV with financing
            annual_solar_maintenance = (
                scenario["solar_panel_power_kw"] * self.maintenance_fee_per_kw
            )
            annual_battery_maintenance = (
                scenario["battery_capacity_kwh"] * self.battery_maintenance_fee_per_kwh
            )
            # Maintenance follows the equipment value, not what was paid after subsidies
            annual_general_one_percent_maintenance = gross_investment * 0.01
            annual_maintenance_cost = (
                annual_solar_maintenance
                + annual_battery_maintenance
                + annual_general_one_percent_maintenance
            )
            annual_loan_payment = self.calculate_loan_payment(total_investment)

            # Net annual cash flow = savings - maintenance - loan payments
            net_annual_cash_flow = annual_savings - annual_maintenance_cost - annual_loan_payment

            npv = self.calculate_npv(total_investment, annual_savings, annual_maintenance_cost)

            # Calculate key metrics
            total_consumption = simulation_results["consumption_kwh"].sum()
            total_solar = simulation_results["solar_generation_kwh"].sum()
            total_grid_import = simulation_results["grid_import_kwh"].sum()
            self_sufficiency = (1 - total_grid_import / total_consumption) * 100

            # Store comprehensive results
            result = {
                **scenario,
                **cost_analysis,
                **investment,
                "payback_years": payback_years,
                "annual_solar_maintenance": annual_solar_maintenance,
                "annual_battery_maintenance": annual_battery_maintenance,
                "annual_maintenance_cost": annual_maintenance_cost,
                "net_annual_cash_flow": net_annual_cash_flow,
                "annual_loan_payment": annual_loan_payment,
                "npv": npv,
                "npv_years": self.npv_years,
                "discount_rate": self.discount_rate,
                "annual_solar_generation": total_solar,
                "annual_consumption": total_consumption,
                "annual_grid_import": total_grid_import,
                "annual_grid_export": simulation_results["grid_export_kwh"].sum(),
                "self_sufficiency_percent": self_sufficiency,
                "battery_cycles_per_year": (
                    simulation_results["battery_charge_kwh"].sum()
                    + simulation_results["battery_discharge_kwh"].sum()
                )
                / (2 * scenario["battery_capacity_kwh"])
                if scenario["battery_capacity_kwh"] > 0
                else 0,
                "avg_battery_soc_percent": simulation_results["battery_soc_percent"].mean(),
                "battery_log": simulation_results.copy()
                if scenario["battery_capacity_kwh"] > 0
                else None,
            }

            self.results.append(result)

        print(f"\nCompleted all {len(self.scenarios)} simulations!")
        for warning in self.input_warnings:  # scenario output is suppressed, so repeat here
            print(f"Warning: {warning}")
        return self.results

    def create_comparison_summary(
        self,
        output_path: str | None = "multi_scenario_comparison.csv",
        output_dir: str | Path | None = None,
    ):
        """Create summary table comparing all scenarios.

        Args:
            output_path: CSV path to write, or None to skip file write (GUI/server use).
            output_dir: directory the CSV is written into (CLI runs); the file name
                keeps its basename. Ignored when *output_path* is None.
        """
        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating comparison summary...")

        # Create comprehensive DataFrame
        df = pd.DataFrame(self.results)

        # Sort by annual savings (descending)
        df = df.sort_values("savings_vs_baseline", ascending=False)

        # Create summary columns
        summary_df = pd.DataFrame(
            {
                "Rank": range(1, len(df) + 1),
                "Solar (kW)": df["solar_panel_power_kw"],
                "Inverter (kW)": df["inverter_power_kw"],
                "Battery (kWh)": df["battery_capacity_kwh"],
                "Annual Savings (€)": df["savings_vs_baseline"].round(2),
                "Investment (€)": df["total_investment"].round(0),
                "Subsidy (€)": df["subsidy"].round(0),
                "Payback (years)": df["payback_years"].round(1),
                "Self-Sufficiency (%)": df["self_sufficiency_percent"].round(1),
                "Solar Generation (kWh)": df["annual_solar_generation"].round(0),
                "Grid Import (kWh)": df["annual_grid_import"].round(1),
                "Battery Cycles/year": df["battery_cycles_per_year"].round(1),
            }
        )

        # Export to CSV (skipped when output_path is None, e.g. GUI server runs)
        if output_path is not None:
            output_path = _out_path(output_dir, Path(output_path).name)
            summary_df.to_csv(output_path, index=False)
            print(f"Comparison summary exported to '{output_path}'")

        # Print top 10 scenarios
        print("\nTop 10 Scenarios by Annual Savings:")
        print(summary_df.head(10).to_string(index=False))

        return summary_df

    def _get_parameters_string(self):
        """Generate parameter string for filenames including power smoothing settings"""
        params = []
        if hasattr(self, "enable_power_smoothing") and self.enable_power_smoothing:
            params.append("power_smoothing")
            if hasattr(self, "min_soc_reserve"):
                params.append(f"reserve_{self.min_soc_reserve:.0%}")
            if hasattr(self, "max_power_by_block") and self.max_power_by_block:
                for block_num in [1, 2, 3]:
                    if block_num in self.max_power_by_block:
                        power = self.max_power_by_block[block_num]
                        params.append(f"block{block_num}_{power:.0f}kW")

        # Add pricing parameters if different from defaults
        if hasattr(self, "peak_price") and abs(self.peak_price - 0.147) > 0.001:
            params.append(f"peak_{self.peak_price:.3f}")
        if hasattr(self, "off_peak_price") and abs(self.off_peak_price - 0.107) > 0.001:
            params.append(f"offpeak_{self.off_peak_price:.3f}")

        return "_" + "_".join(params) if params else ""

    def create_savings_heatmap(self, output_dir: str | Path | None = None) -> str | None:
        """Create heatmap of annual savings across solar and battery combinations"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating savings heatmap...")

        # Create pivot table for heatmap
        df = pd.DataFrame(self.results)
        pivot_data = df.pivot_table(
            values="savings_vs_baseline",
            index="battery_capacity_kwh",
            columns="solar_panel_power_kw",
            aggfunc="max",  # Take maximum savings if multiple inverter sizes
        )

        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            pivot_data,
            annot=True,
            fmt=".0f",
            cmap="viridis",
            cbar_kws={"label": "Annual Savings (€)"},
        )

        plt.title(
            "Annual Savings Heatmap: Solar Panel Size vs Battery Capacity",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Solar Panel Power (kW)")
        plt.ylabel("Battery Capacity (kWh)")
        plt.tight_layout()

        # Generate filename with power smoothing parameters
        params_str = self._get_parameters_string()
        filename = f"multi_scenario_savings_heatmap{params_str}.png"
        path = _out_path(output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Savings heatmap saved as '{path}'")
        plt.close()
        return path

    def create_roi_heatmap(self, output_dir: str | Path | None = None) -> str | None:
        """Create heatmap of payback periods (ROI analysis)"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating ROI heatmap...")

        # Create pivot table for ROI heatmap
        df = pd.DataFrame(self.results)

        # Cap payback years at 20 for visualization
        df["payback_years_capped"] = df["payback_years"].apply(lambda x: min(x, 20))

        pivot_data = df.pivot_table(
            values="payback_years_capped",
            index="battery_capacity_kwh",
            columns="solar_panel_power_kw",
            aggfunc="min",  # Take minimum payback time if multiple inverter sizes
        )

        # Auto-scale the colorbar to the data so narrow ranges keep contrast
        # (values are already capped at 20 years above).
        roi_min = pivot_data.min().min()
        roi_max = pivot_data.max().max()
        if pd.isna(roi_min) or pd.isna(roi_max):
            roi_min, roi_max = 0, 20
        elif roi_min == roi_max:
            roi_min -= 0.5
            roi_max += 0.5
        # Create heatmap with reversed colormap (green = good ROI, red = poor ROI)
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            pivot_data,
            annot=True,
            fmt=".1f",
            cmap="RdYlGn_r",
            vmin=roi_min,
            vmax=roi_max,
            cbar_kws={"label": "Payback Period (Years)"},
        )

        plt.title(
            f"ROI Payback Period Heatmap\n(Solar: €{self.solar_cost_per_kw}/kW, Inverter: €{self.inverter_cost_per_kw}/kW, Battery: €{self.battery_cost_per_kwh}/kWh)",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Solar Panel Power (kW)")
        plt.ylabel("Battery Capacity (kWh)")
        plt.tight_layout()

        # Generate filename with power smoothing parameters
        params_str = self._get_parameters_string()
        filename = f"multi_scenario_roi_heatmap{params_str}.png"
        path = _out_path(output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"ROI heatmap saved as '{path}'")
        plt.close()
        return path

    def create_self_sufficiency_heatmap(self, output_dir: str | Path | None = None) -> str | None:
        """Create heatmap of self-sufficiency percentages"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating self-sufficiency heatmap...")

        # Create pivot table for self-sufficiency heatmap
        df = pd.DataFrame(self.results)
        pivot_data = df.pivot_table(
            values="self_sufficiency_percent",
            index="battery_capacity_kwh",
            columns="solar_panel_power_kw",
            aggfunc="max",  # Take maximum self-sufficiency if multiple inverter sizes
        )

        # Auto-scale the colorbar to the data so narrow ranges keep contrast.
        ss_min = pivot_data.min().min()
        ss_max = pivot_data.max().max()
        if pd.isna(ss_min) or pd.isna(ss_max):
            ss_min, ss_max = 0, 100
        elif ss_min == ss_max:
            ss_min -= 0.5
            ss_max += 0.5
        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            pivot_data,
            annot=True,
            fmt=".1f",
            cmap="plasma",
            vmin=ss_min,
            vmax=ss_max,
            cbar_kws={"label": "Self-Sufficiency (%)"},
        )

        plt.title(
            "Self-Sufficiency Heatmap: Solar Panel Size vs Battery Capacity",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Solar Panel Power (kW)")
        plt.ylabel("Battery Capacity (kWh)")
        plt.tight_layout()

        # Generate filename with power smoothing parameters
        params_str = self._get_parameters_string()
        filename = f"multi_scenario_self_sufficiency_heatmap{params_str}.png"
        path = _out_path(output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Self-sufficiency heatmap saved as '{path}'")
        plt.close()
        return path

    def create_npv_heatmap(self, output_dir: str | Path | None = None) -> str | None:
        """Create heatmap of Net Present Value over the ``npv_years`` horizon"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating NPV heatmap...")

        # Create pivot table for NPV heatmap
        df = pd.DataFrame(self.results)

        # Find the optimal inverter power for each solar/battery combination
        idx = df.groupby(["battery_capacity_kwh", "solar_panel_power_kw"])["npv"].idxmax()
        optimal_scenarios = df.loc[idx]

        # Create pivot tables for NPV and optimal inverter power
        pivot_npv = optimal_scenarios.pivot_table(
            values="npv",
            index="battery_capacity_kwh",
            columns="solar_panel_power_kw",
            aggfunc="first",
        )

        pivot_inverter = optimal_scenarios.pivot_table(
            values="inverter_power_kw",
            index="battery_capacity_kwh",
            columns="solar_panel_power_kw",
            aggfunc="first",
        )

        # Create custom annotations combining NPV and inverter power
        annotations = []
        for i in range(len(pivot_npv.index)):
            row = []
            for j in range(len(pivot_npv.columns)):
                npv = pivot_npv.iloc[i, j]
                inverter = pivot_inverter.iloc[i, j]
                if pd.notna(npv) and pd.notna(inverter):
                    row.append(f"{npv:.0f}\n({inverter:.0f}kW)")
                else:
                    row.append("")
            annotations.append(row)

        # Create heatmap with colormap (green = positive NPV, red = negative NPV)
        plt.figure(figsize=(14, 10))

        # Use actual data range for better visualization
        actual_min = pivot_npv.min().min()
        actual_max = pivot_npv.max().max()

        # If all values are positive, use a sequential colormap
        if actual_min >= 0:
            sns.heatmap(
                pivot_npv,
                annot=annotations,
                fmt="",
                cmap="YlOrRd",  # Sequential colormap for all-positive values
                vmin=actual_min,
                vmax=actual_max,
                cbar_kws={"label": "Net Present Value (EUR)"},
                annot_kws={"fontsize": 9},
            )
        else:
            # Use diverging colormap centered at zero for mixed pos/neg values
            vmax = max(abs(actual_min), abs(actual_max))
            vmin = -vmax
            sns.heatmap(
                pivot_npv,
                annot=annotations,
                fmt="",
                cmap="RdYlGn",
                center=0,
                vmin=vmin,
                vmax=vmax,
                cbar_kws={"label": "Net Present Value (EUR)"},
                annot_kws={"fontsize": 9},
            )

        plt.title(
            f"NPV Heatmap ({self.npv_years} years, {self.discount_rate * 100:.1f}% discount rate)\n"
            f"Maintenance: €{self.maintenance_fee_per_kw}/kW/year + €{self.battery_maintenance_fee_per_kwh}/kWh/year, Solar: €{self.solar_cost_per_kw}/kW, Inverter: €{self.inverter_cost_per_kw}/kW, Battery: €{self.battery_cost_per_kwh}/kWh\n"
            f"Values show: NPV (Optimal Inverter Power)",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Solar Panel Power (kW)")
        plt.ylabel("Battery Capacity (kWh)")
        plt.tight_layout()

        # Generate filename with power smoothing parameters
        params_str = self._get_parameters_string()
        filename = f"multi_scenario_npv_heatmap{params_str}.png"
        path = _out_path(output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"NPV heatmap saved as '{path}'")
        plt.close()
        return path

    def create_pareto_analysis(self, output_dir: str | Path | None = None) -> str | None:
        """Create Pareto frontier analysis (cost vs performance)"""
        import matplotlib.pyplot as plt

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nCreating Pareto analysis...")

        df = pd.DataFrame(self.results)

        # Create scatter plot of investment vs annual savings
        plt.figure(figsize=(14, 10))

        # Color by battery capacity
        scatter = plt.scatter(
            df["total_investment"],
            df["savings_vs_baseline"],
            c=df["battery_capacity_kwh"],
            cmap="viridis",
            s=60,
            alpha=0.7,
            edgecolors="black",
            linewidth=0.5,
        )

        plt.colorbar(scatter, label="Battery Capacity (kWh)")
        plt.xlabel("Total Investment (€)")
        plt.ylabel("Annual Savings (€)")
        plt.title(
            "Investment vs Annual Savings\n(Color indicates battery capacity)",
            fontsize=14,
            fontweight="bold",
        )
        plt.grid(True, alpha=0.3)

        # Add annotations for best scenarios
        top_scenarios = df.nlargest(5, "savings_vs_baseline")
        for _, row in top_scenarios.iterrows():
            plt.annotate(
                f"{row['solar_panel_power_kw']}kW+{row['battery_capacity_kwh']}kWh",
                (row["total_investment"], row["savings_vs_baseline"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

        plt.tight_layout()
        pareto_path = _out_path(output_dir, "multi_scenario_pareto_analysis.png")
        plt.savefig(pareto_path, dpi=300, bbox_inches="tight")
        print(f"Pareto analysis saved as '{pareto_path}'")
        plt.close()
        return pareto_path

    def create_soc_time_plot(
        self, days_to_show=365, output_dir: str | Path | None = None
    ) -> str | None:
        """Create plot showing SOC vs time for all battery combinations"""
        import matplotlib.pyplot as plt

        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print(f"\nCreating SOC vs time plot for {days_to_show} days...")

        # Filter results to only include scenarios with batteries
        battery_results = [r for r in self.results if r["battery_capacity_kwh"] > 0]

        if not battery_results:
            print("No battery scenarios found to plot.")
            return

        # Get unique battery capacities and sort them
        battery_capacities = sorted({r["battery_capacity_kwh"] for r in battery_results})

        # Create subplots - one for each battery capacity
        n_capacities = len(battery_capacities)
        fig, axes = plt.subplots(n_capacities, 1, figsize=(16, 4 * n_capacities))

        # Handle single subplot case
        if n_capacities == 1:
            axes = [axes]

        # Define colors for different solar/inverter combinations
        colors = plt.cm.tab10(np.linspace(0, 1, 10))

        for i, capacity in enumerate(battery_capacities):
            ax = axes[i]

            # Get all scenarios with this battery capacity
            capacity_scenarios = [
                r for r in battery_results if r["battery_capacity_kwh"] == capacity
            ]

            # Plot each scenario
            for j, scenario in enumerate(capacity_scenarios):
                # Get battery log data from the simulation results
                # We need to find the corresponding simulation result
                matching_result = None
                for result in self.results:
                    if (
                        result["solar_panel_power_kw"] == scenario["solar_panel_power_kw"]
                        and result["inverter_power_kw"] == scenario["inverter_power_kw"]
                        and result["battery_capacity_kwh"] == scenario["battery_capacity_kwh"]
                    ):
                        matching_result = result
                        break

                if matching_result and "battery_log" in matching_result:
                    battery_log = matching_result["battery_log"]

                    # Select data for visualization (first N days)
                    interval_hours = 0.25
                    max_intervals = int(days_to_show * 24 / interval_hours)
                    plot_data = battery_log.head(max_intervals).copy()

                    # Create time axis in hours from start
                    plot_data["hours_from_start"] = range(len(plot_data))
                    plot_data["hours_from_start"] = plot_data["hours_from_start"] * interval_hours

                    # Create label for this scenario
                    label = f"{scenario['solar_panel_power_kw']:.0f}kW solar + {scenario['inverter_power_kw']:.0f}kW inv"

                    # Plot SOC
                    color = colors[j % len(colors)]
                    ax.plot(
                        plot_data["hours_from_start"],
                        plot_data["battery_soc_percent"],
                        linewidth=1.5,
                        alpha=0.8,
                        color=color,
                        label=label,
                    )

            # Customize subplot
            ax.set_xlabel("Time (hours from start)")
            ax.set_ylabel("Battery SOC (%)")
            ax.set_title(f"Battery State of Charge - {capacity:.0f} kWh Battery")
            ax.set_ylim(0, 100)
            ax.grid(True, alpha=0.3)

            # Add legend if there are multiple scenarios
            if len(capacity_scenarios) > 1:
                ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

        plt.tight_layout()
        soc_path = _out_path(output_dir, f"multi_scenario_soc_time_{days_to_show}days.png")
        plt.savefig(soc_path, dpi=300, bbox_inches="tight")
        print(f"SOC vs time plot saved as '{soc_path}'")
        plt.close()
        return soc_path

    def create_soc_by_solar_inverter_plot(self, output_dir: str | Path | None = None) -> list[str]:
        """
        Create separate SOC plots for each solar panel + inverter combination.

        This method generates individual plots for each unique solar panel and inverter
        combination, showing all battery capacities as different colored lines on each plot.
        This organization makes it easier to compare battery sizing effects for specific
        solar and inverter configurations.

        Monthly Pattern Analysis:
            Each plot shows 12 lines representing the SOC pattern for each month
            of the year, normalized to month progress (0-1 scale)

        Organization:
            - One individual plot file per solar panel + inverter combination
            - 12 monthly SOC patterns shown as separate colored lines
            - Normalized time axis (0-1) allows direct comparison of monthly patterns

        Output:
            - Multiple PNG files: 'soc_{solar}kW_solar_{inverter}kW_inverter_monthly.png'
            - Individual plot files showing monthly SOC patterns for each solar+inverter combination

        Side Effects:
            - Creates and saves multiple visualization files
            - Prints progress messages for each file created
            - Prints summary of total files generated

        Requires:
            - self.results must contain battery scenarios with 'battery_log' data
            - Battery logs must contain 'battery_soc_percent' and datetime columns

        Notes:
            - Complements the existing battery-organized SOC plots
            - Monthly patterns reveal seasonal behavior and solar resource variation
            - Each month normalized to 0-1 scale enables direct pattern comparison
            - Summer months typically show higher SOC patterns than winter months
            - Individual files allow focused analysis of each system configuration

        Example:
            >>> analyzer.create_soc_by_solar_inverter_plot()
            # Creates individual files like:
            # soc_800kW_solar_750kW_inverter_monthly.png
            # soc_700kW_solar_650kW_inverter_monthly.png
            # Each showing 12 monthly SOC patterns
        """
        import matplotlib.pyplot as plt

        if not self.results:
            print("No results available. Run simulations first.")
            return []

        print("\nCreating monthly SOC pattern plots by solar+inverter combination...")

        # Filter results to only include scenarios with batteries
        battery_results = [r for r in self.results if r["battery_capacity_kwh"] > 0]

        if not battery_results:
            print("No battery scenarios found to plot.")
            return []

        # Get unique solar+inverter combinations
        solar_inverter_combinations = set()
        for result in battery_results:
            combo = (result["solar_panel_power_kw"], result["inverter_power_kw"])
            solar_inverter_combinations.add(combo)

        # Sort combinations for consistent ordering
        combinations = sorted(solar_inverter_combinations)
        n_combinations = len(combinations)

        if n_combinations == 0:
            print("No solar+inverter combinations found.")
            return []

        # Create individual plots for each solar+inverter combination
        written: list[str] = []
        for solar_kw, inverter_kw in combinations:
            # Create new figure for this combination
            plt.figure(figsize=(12, 8))

            # Get all battery scenarios for this solar+inverter combination
            combination_scenarios = [
                r
                for r in battery_results
                if r["solar_panel_power_kw"] == solar_kw and r["inverter_power_kw"] == inverter_kw
            ]

            # Plot each battery capacity as a separate line
            for scenario in combination_scenarios:
                # Find the matching result with battery log
                matching_result = None
                for result in self.results:
                    if (
                        result["solar_panel_power_kw"] == scenario["solar_panel_power_kw"]
                        and result["inverter_power_kw"] == scenario["inverter_power_kw"]
                        and result["battery_capacity_kwh"] == scenario["battery_capacity_kwh"]
                    ):
                        matching_result = result
                        break

                if matching_result and "battery_log" in matching_result:
                    battery_log = matching_result["battery_log"]

                    # Add month column to battery log
                    battery_log["month"] = battery_log["datetime"].dt.month

                    # Plot each month as a separate line
                    month_names = [
                        "Jan",
                        "Feb",
                        "Mar",
                        "Apr",
                        "May",
                        "Jun",
                        "Jul",
                        "Aug",
                        "Sep",
                        "Oct",
                        "Nov",
                        "Dec",
                    ]
                    month_colors = plt.cm.tab20(np.linspace(0, 1, 12))

                    for month in range(1, 13):
                        month_data = battery_log[battery_log["month"] == month].copy()

                        if len(month_data) > 0:
                            # Create normalized time axis for the month (0-1 representing month progress)
                            month_data = month_data.reset_index(drop=True)
                            month_data["month_progress"] = np.linspace(0, 1, len(month_data))

                            # Plot this month's SOC pattern
                            month_color = month_colors[month - 1]
                            alpha = (
                                0.7 if scenario == combination_scenarios[0] else 0.7
                            )  # Same alpha for all

                            # Only add month labels for the first battery capacity to avoid legend clutter
                            if scenario == combination_scenarios[0]:
                                month_label = month_names[month - 1]
                            else:
                                month_label = None

                            plt.plot(
                                month_data["month_progress"],
                                month_data["battery_soc_percent"],
                                color=month_color,
                                linewidth=1.0,
                                alpha=alpha,
                                label=month_label,
                            )

            # Customize plot
            plt.xlabel("Month Progress (0 = Start of Month, 1 = End of Month)")
            plt.ylabel("Battery SOC (%)")
            plt.title(
                f"{solar_kw:.0f}kW Solar + {inverter_kw:.0f}kW Inverter - Monthly SOC Patterns"
            )
            plt.ylim(0, 100)
            plt.xlim(0, 1)
            plt.grid(True, alpha=0.3)

            # Add legend for months
            plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9, title="Months")

            # Save individual plot file
            filename = f"soc_{solar_kw:.0f}kW_solar_{inverter_kw:.0f}kW_inverter_monthly.png"
            plt.tight_layout()
            monthly_path = _out_path(output_dir, filename)
            plt.savefig(monthly_path, dpi=300, bbox_inches="tight")
            print(
                f"Created monthly SOC plot for {solar_kw:.0f}kW solar + {inverter_kw:.0f}kW inverter: {monthly_path}"
            )
            written.append(monthly_path)
            plt.close()

        print(
            f"Generated {len(combinations)} individual monthly SOC plots for solar+inverter combinations"
        )
        return written

    def export_comprehensive_results(self, output_dir: str | Path | None = None) -> str | None:
        """Export comprehensive results to Excel file. Returns the written path."""
        if not self.results:
            print("No results available. Run simulations first.")
            return None

        print("\nExporting comprehensive results to Excel...")

        # Create detailed DataFrame
        df = pd.DataFrame(self.results)

        # Round numeric columns for readability
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].round(2)

        # Sort by annual savings (descending)
        df = df.sort_values("savings_vs_baseline", ascending=False)

        try:
            xlsx_path = _out_path(output_dir, "multi_scenario_comprehensive_results.xlsx")
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                # Main results sheet
                df.to_excel(writer, sheet_name="All Results", index=False)

                # Summary sheet (top performers)
                summary_cols = [
                    "solar_panel_power_kw",
                    "inverter_power_kw",
                    "battery_capacity_kwh",
                    "savings_vs_baseline",
                    "total_investment",
                    "payback_years",
                    "self_sufficiency_percent",
                    "annual_solar_generation",
                ]
                df[summary_cols].head(20).to_excel(writer, sheet_name="Top 20 Summary", index=False)

                # Analysis by categories
                df[df["battery_capacity_kwh"] == 0].to_excel(
                    writer, sheet_name="Solar Only", index=False
                )
                df[df["battery_capacity_kwh"] > 0].to_excel(
                    writer, sheet_name="Solar + Battery", index=False
                )

            print(f"Comprehensive results exported to '{xlsx_path}'")
            return xlsx_path

        except ImportError:
            print("openpyxl not available, exporting to CSV instead...")
            csv_path = _out_path(output_dir, "multi_scenario_comprehensive_results.csv")
            df.to_csv(csv_path, index=False)
            print(f"Comprehensive results exported to '{csv_path}'")
            return csv_path

    def calculate_investment(
        self, solar_kw: float, inverter_kw: float, battery_kwh: float
    ) -> dict[str, float]:
        """Equipment costs, subsidies and the net initial investment (``total_investment``).

        ``total_investment`` = gross equipment cost minus the one-off subsidy; it drives
        payback, the loan principal and NPV.
        """
        solar = solar_kw * self.solar_cost_per_kw
        inverter = inverter_kw * self.inverter_cost_per_kw
        battery = battery_kwh * self.battery_cost_per_kwh
        gross = solar + inverter + battery
        subsidy = self.subsidy.calculate(solar_kw, inverter_kw, battery_kwh, gross)
        return {
            "solar_investment": solar,
            "inverter_investment": inverter,
            "battery_investment": battery,
            "gross_investment": gross,
            **subsidy,
            "total_investment": gross - subsidy["subsidy"],
        }

    def calculate_loan_payment(self, principal: float) -> float:
        """
        Calculate annual loan payment using loan amortization formula.

        Args:
            principal (float): Loan amount (total investment)

        Returns:
            float: Annual loan payment
        """
        if principal <= 0 or self.loan_years <= 0:
            return 0

        if self.loan_rate == 0:
            return principal / self.loan_years

        # Annual payment = P * [r(1+r)^n] / [(1+r)^n - 1]
        # where P = principal, r = annual rate, n = number of years
        r = self.loan_rate
        n = self.loan_years
        return principal * (r * (1 + r) ** n) / ((1 + r) ** n - 1)

    def calculate_npv(
        self, total_investment: float, annual_savings: float, annual_maintenance_cost: float
    ) -> float:
        """
        NPV of the system over ``npv_years``.

        With a loan (``loan_years > 0``) the investment is financed: no upfront payment,
        loan payments during the loan term, which never outlasts the horizon. Without a loan
        (``loan_years <= 0``) the investment is paid in cash at year 0.
        """
        annual_loan_payment = self.calculate_loan_payment(total_investment)
        npv = 0.0 if self.loan_years > 0 else -total_investment
        for year in range(1, self.npv_years + 1):
            cash_flow = annual_savings - annual_maintenance_cost
            if year <= self.loan_years:
                cash_flow -= annual_loan_payment
            npv += cash_flow / ((1 + self.discount_rate) ** year)
        return npv

    def optimize_npv_differential_evolution(
        self,
        maxiter: int = 1000,
        popsize: int = 15,
        seed: int = 42,
        polish: bool = True,
        verbose: bool = True,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Use scipy's differential evolution to find optimal solar + battery configuration
        that maximizes Net Present Value (NPV) over ``npv_years``.

        Args:
            maxiter: Maximum number of iterations (default: 1000)
            popsize: Population size multiplier (default: 15)
            seed: Random seed for reproducibility (default: 42)
            polish: Apply L-BFGS-B local search to best solution (default: True)
            verbose: Print optimization progress (default: True)

        Returns:
            Dict containing optimal configuration and optimization results
        """
        from scipy.optimize import differential_evolution

        print(f"\n{'=' * 70}")
        print("DIFFERENTIAL EVOLUTION OPTIMIZATION FOR NPV MAXIMIZATION")
        print(f"{'=' * 70}")
        print("Constraints:")
        print("  - Solar power: 100-1000 kW (50kW steps)")
        print("  - Inverter power: 50 kW to solar power (50kW steps)")
        print("  - Battery capacity: 0-1000 kWh (50kWh steps)")
        print("  - Block 1 max power: 200-500 kW (50kW steps)")
        print("  - Block 2 max power: 250-550 kW (50kW steps, ≥ Block 1)")
        print("  - Min SOC reserve: 10-80% (5% steps)")
        print(f"  - Objective: Maximize {self.npv_years}-year NPV")
        print("\nOptimization parameters:")
        print(f"  - Max iterations: {maxiter}")
        print(f"  - Population size: {popsize} × 6 = {popsize * 6}")
        print(f"  - Random seed: {seed}")
        print(f"  - Polish with L-BFGS-B: {polish}")

        # Track function evaluations for progress
        self._check_inputs()
        self._eval_count = 0
        self._best_npv = -np.inf
        self._best_config = None

        # Track parameter evolution for plotting
        self._evolution_history = {
            "evaluations": [],
            "best_solar": [],
            "best_inverter": [],
            "best_battery": [],
            "best_block1": [],
            "best_block2": [],
            "best_reserve": [],
            "best_npv": [],
        }

        def objective_function(x):
            """
            Objective function to minimize (negative NPV).
            x = [solar_kw, inverter_kw, battery_kwh, power_block_1, power_block_2, min_soc_reserve]
            """
            self._eval_count += 1

            solar_kw, inverter_kw, battery_kwh, power_block_1, power_block_2, min_soc_reserve = x

            # Enforce discrete steps: 50kW for solar/inverter, 50kWh for battery
            solar_kw = round(solar_kw / 50) * 50  # Round to nearest 50kW
            inverter_kw = round(inverter_kw / 50) * 50  # Round to nearest 50kW
            battery_kwh = round(battery_kwh / 50) * 50  # Round to nearest 50kWh
            power_block_1 = round(power_block_1 / 50) * 50  # Round to nearest 50kWh
            power_block_2 = round(power_block_2 / 50) * 50  # Round to nearest 50kWh
            min_soc_reserve *= 100
            min_soc_reserve = round(min_soc_reserve / 5) * 5 / 100

            if verbose and self._eval_count % 100 == 1:
                print(
                    f"  Eval #{self._eval_count}: Trying Solar={solar_kw:.0f}kW, Inverter={inverter_kw:.0f}kW, Battery={battery_kwh:.0f}kWh, Block1={power_block_1:.0f}kW, Block2={power_block_2:.0f}kW, Reserve={min_soc_reserve:.0%}"
                )

            # Constraint: inverter power <= solar power
            if inverter_kw > solar_kw:
                return 1e6  # Large penalty for constraint violation
            if power_block_2 < power_block_1:
                return 1e6  # Large penalty for constraint violation

            try:
                # Run simulation (same function batch mode uses)
                result = _batch_simulation_func(
                    solar_kw=float(solar_kw),
                    inverter_kw=float(inverter_kw),
                    battery_kwh=float(battery_kwh),
                    battery_charge_power_kw=float(battery_kwh * self.battery_c_rate),
                    battery_discharge_power_kw=float(battery_kwh * self.battery_c_rate),
                    battery_efficiency=self.battery_efficiency,
                    peak_price=self.peak_price,
                    off_peak_price=self.off_peak_price,
                    export_price=self.export_price,
                    production_file=self.production_file,
                    consumption_file=self.consumption_file,
                    transmission_costs=self.transmission_costs,
                    monthly_power_fees=self.monthly_power_fees,
                    ove_spte_fee=self.ove_spte_fee,
                    ove_spte_per_kwh=self.ove_spte_per_kwh,
                    ove_spte_kwh_fee=self.ove_spte_kwh_fee,
                    excise_fee=self.excise_fee,
                    energy_efficiency_fee=self.energy_efficiency_fee,
                    market_operator_fee=self.market_operator_fee,
                    enable_power_smoothing=True,
                    max_power_block1=float(power_block_1),
                    max_power_block2=float(power_block_2),
                    max_power_block3=self.max_power_by_block.get(3, 340.0),
                    max_power_block4=self.max_power_by_block.get(4, 2000.0),
                    max_power_block5=self.max_power_by_block.get(5, 2000.0),
                    min_soc_reserve=float(min_soc_reserve),
                    heating_config_tuple=tuple(
                        self.heating_config.get(k)
                        for k in ["heating_kwh", "start_hour", "end_hour"]
                    )
                    if self.heating_config
                    else None,
                    export_price_file=self.export_price_file,
                    export_price_alignment=self.export_price_alignment,
                    export_fee_eur_mwh=self.export_fee_eur_mwh,
                    reference_solar_kw=self.reference_solar_kw,
                )

                if result["simulation_failed"]:
                    return 1e6  # Penalty for failed simulation

                # Calculate NPV (same logic as in run_all_scenarios)
                self.input_warnings = result["input_warnings"]
                cost_analysis = result["cost_analysis"]
                annual_savings = cost_analysis["savings_vs_baseline"]

                # Calculate investment costs
                investment = self.calculate_investment(solar_kw, inverter_kw, battery_kwh)
                gross_investment = investment["gross_investment"]
                total_investment = investment["total_investment"]

                # Calculate maintenance costs (same as run_all_scenarios,
                # including 1% of investment general maintenance)
                annual_solar_maintenance = solar_kw * self.maintenance_fee_per_kw
                annual_battery_maintenance = battery_kwh * self.battery_maintenance_fee_per_kwh
                annual_general_one_percent_maintenance = gross_investment * 0.01
                annual_maintenance_cost = (
                    annual_solar_maintenance
                    + annual_battery_maintenance
                    + annual_general_one_percent_maintenance
                )
                npv = self.calculate_npv(total_investment, annual_savings, annual_maintenance_cost)

                # Track best solution
                if npv > self._best_npv:
                    self._best_npv = npv
                    self._best_config = {
                        "solar_kw": solar_kw,
                        "inverter_kw": inverter_kw,
                        "battery_kwh": battery_kwh,
                        "npv": npv,
                        "annual_savings": annual_savings,
                        "investment": total_investment,
                    }

                    # Track evolution for plotting
                    self._evolution_history["evaluations"].append(self._eval_count)
                    self._evolution_history["best_solar"].append(solar_kw)
                    self._evolution_history["best_inverter"].append(inverter_kw)
                    self._evolution_history["best_battery"].append(battery_kwh)
                    self._evolution_history["best_npv"].append(npv)

                if verbose and self._eval_count % 50 == 0:
                    print(f"  Evaluation {self._eval_count}: Best NPV = €{self._best_npv:,.0f}")

                return -npv  # Minimize negative NPV (maximize NPV)

            except Exception as e:
                if verbose and self._eval_count % 100 == 0:
                    print(f"  Evaluation {self._eval_count} failed: {str(e)}")
                return 1e6  # Large penalty for failed simulation

        # Define bounds: [solar_kw, inverter_kw, battery_kwh, power_block_1, power_block_2, min_soc_reserve]
        bounds = [
            (100, 1050),  # Solar power (kW)
            (50, 1050),  # Inverter power (kW)
            (0, 1050),  # Battery capacity (kWh)
            (200, 500),  # Block 1 max power threshold (kW)
            (250, 550),  # Block 2 max power threshold (kW)
            (0.1, 0.8),  # Min SOC reserve (10% to 80%)
        ]

        print("\nStarting optimization...")
        print(f"Expected ~{maxiter * popsize * 6} function evaluations")

        # Run differential evolution
        result = differential_evolution(
            objective_function,
            bounds,
            maxiter=maxiter,
            popsize=popsize,
            seed=seed,
            polish=polish,
            strategy="rand2bin",
            disp=verbose,
        )

        print(f"\n{'=' * 70}")
        print("OPTIMIZATION COMPLETE")
        print(f"{'=' * 70}")

        if result.success:
            print("✓ Optimization converged successfully")
        else:
            print(f"⚠ Optimization terminated: {result.message}")

        print(f"Total function evaluations: {result.nfev}")
        for warning in getattr(self, "input_warnings", []):
            print(f"Warning: {warning}")
        print(f"Iterations: {result.nit}")

        # Extract optimal solution
        (
            optimal_solar,
            optimal_inverter,
            optimal_battery,
            optimal_block1,
            optimal_block2,
            optimal_reserve,
        ) = result.x
        optimal_npv = -result.fun

        # Apply same rounding as objective function
        optimal_solar = round(optimal_solar / 50) * 50
        optimal_inverter = round(optimal_inverter / 50) * 50
        optimal_battery = round(optimal_battery / 50) * 50
        optimal_block1 = round(optimal_block1 / 50) * 50
        optimal_block2 = round(optimal_block2 / 50) * 50
        optimal_reserve *= 100
        optimal_reserve = round(optimal_reserve / 5) * 5 / 100

        print("\n🎯 OPTIMAL CONFIGURATION:")
        print(f"  Solar power: {optimal_solar:.0f} kW")
        print(f"  Inverter power: {optimal_inverter:.0f} kW")
        print(f"  Battery capacity: {optimal_battery:.0f} kWh")
        print(f"  Block 1 max power: {optimal_block1:.0f} kW")
        print(f"  Block 2 max power: {optimal_block2:.0f} kW")
        print(f"  Min SOC reserve: {optimal_reserve:.0%}")
        print(f"  Maximum NPV: €{optimal_npv:,.0f}")

        if self._best_config:
            print(f"  Annual savings: €{self._best_config['annual_savings']:,.0f}")
            print(f"  Total investment: €{self._best_config['investment']:,.0f}")

        # Save optimization plot
        optimization_plot = self._save_optimization_plot(result, output_dir=output_dir)

        return {
            "success": result.success,
            "message": result.message,
            "optimal_solar_kw": optimal_solar,
            "optimal_inverter_kw": optimal_inverter,
            "optimal_battery_kwh": optimal_battery,
            "optimal_block1_kw": optimal_block1,
            "optimal_block2_kw": optimal_block2,
            "optimal_min_soc_reserve": optimal_reserve,
            "optimal_npv": optimal_npv,
            "function_evaluations": result.nfev,
            "iterations": result.nit,
            "optimization_plot": optimization_plot,
            "full_result": result,
            "best_config": self._best_config,
        }

    def _save_optimization_plot(self, result, output_dir: str | Path | None = None) -> str | None:
        """Save optimization convergence and parameter evolution plots"""
        import matplotlib.pyplot as plt

        try:
            # Create comprehensive optimization visualization
            plt.figure(figsize=(15, 12))

            # Plot 1: Parameter Evolution over Time
            plt.subplot(2, 2, 1)
            if len(self._evolution_history["evaluations"]) > 1:
                evals = self._evolution_history["evaluations"]
                plt.plot(
                    evals,
                    self._evolution_history["best_solar"],
                    "o-",
                    color="orange",
                    label="Solar (kW)",
                    linewidth=2,
                    markersize=4,
                )
                plt.plot(
                    evals,
                    self._evolution_history["best_inverter"],
                    "s-",
                    color="blue",
                    label="Inverter (kW)",
                    linewidth=2,
                    markersize=4,
                )
                plt.plot(
                    evals,
                    self._evolution_history["best_battery"],
                    "^-",
                    color="green",
                    label="Battery (kWh)",
                    linewidth=2,
                    markersize=4,
                )
                plt.title("Parameter Evolution During Optimization")
                plt.xlabel("Function Evaluation")
                plt.ylabel("Parameter Value")
                plt.legend()
                plt.grid(True, alpha=0.3)

            # Plot 2: NPV Evolution
            plt.subplot(2, 2, 2)
            if len(self._evolution_history["evaluations"]) > 1:
                plt.plot(
                    self._evolution_history["evaluations"],
                    [npv / 1e6 for npv in self._evolution_history["best_npv"]],
                    "o-",
                    color="red",
                    linewidth=2,
                    markersize=4,
                )
                plt.title("NPV Evolution During Optimization")
                plt.xlabel("Function Evaluation")
                plt.ylabel("Best NPV (Million €)")
                plt.grid(True, alpha=0.3)

            # Plot 3: Convergence history (if available from differential evolution)
            plt.subplot(2, 2, 3)
            if hasattr(result, "convergence"):
                plt.plot(-np.array(result.convergence) / 1e6, linewidth=2)
                plt.title("Iteration-by-Iteration Convergence")
                plt.xlabel("Iteration")
                plt.ylabel("Best NPV (Million €)")
                plt.grid(True, alpha=0.3)
            else:
                # Show final parameters evolution as bars
                if len(self._evolution_history["evaluations"]) > 0:
                    final_idx = len(self._evolution_history["evaluations"]) - 1
                    params = [
                        self._evolution_history["best_solar"][final_idx],
                        self._evolution_history["best_inverter"][final_idx],
                        self._evolution_history["best_battery"][final_idx],
                    ]
                    labels = ["Solar\n(kW)", "Inverter\n(kW)", "Battery\n(kWh)"]
                    colors = ["orange", "blue", "green"]
                    bars = plt.bar(labels, params, color=colors, alpha=0.7)

                    # Add value labels
                    for bar, val in zip(bars, params, strict=False):
                        plt.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + max(params) * 0.01,
                            f"{val:.0f}",
                            ha="center",
                            va="bottom",
                            fontweight="bold",
                        )
                    plt.title("Final Optimal Configuration")
                    plt.ylabel("Value")

            # Plot 4: Parameter Trajectory in 3D (if enough history points)
            plt.subplot(2, 2, 4)
            if len(self._evolution_history["evaluations"]) > 3:
                # Create a 2D projection showing solar vs inverter evolution
                solar_vals = self._evolution_history["best_solar"]
                inverter_vals = self._evolution_history["best_inverter"]

                # Color points by progression (early = blue, late = red)
                n_points = len(solar_vals)
                colors = plt.cm.viridis(np.linspace(0, 1, n_points))

                scatter = plt.scatter(
                    solar_vals, inverter_vals, c=range(n_points), cmap="viridis", s=60, alpha=0.7
                )
                plt.plot(solar_vals, inverter_vals, "-", alpha=0.3, color="gray")
                plt.colorbar(scatter, label="Optimization Progress")
                plt.xlabel("Solar Power (kW)")
                plt.ylabel("Inverter Power (kW)")
                plt.title("Solar vs Inverter Evolution Path")
                plt.grid(True, alpha=0.3)
            else:
                # Show simple evaluation progress
                plt.text(
                    0.5,
                    0.5,
                    f"Total Evaluations: {result.nfev}\nIterations: {result.nit}\n\nFinal NPV: €{-result.fun:,.0f}",
                    ha="center",
                    va="center",
                    transform=plt.gca().transAxes,
                    fontsize=12,
                    bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.5},
                )
                plt.title("Optimization Summary")
                plt.axis("off")

            plt.tight_layout()
            opt_path = _out_path(output_dir, "optimization_evolution.png")
            plt.savefig(opt_path, dpi=300, bbox_inches="tight")
            print(f"\nOptimization evolution plot saved as '{opt_path}'")
            plt.close()
            return opt_path

        except Exception as e:
            print(f"Could not save optimization plot: {e}")
            return None

    def run_complete_analysis(self, output_dir: str | Path | None = None) -> list[str]:
        """Run complete multi-scenario analysis with all outputs.

        Returns the written file paths.
        """
        print("Starting complete multi-scenario analysis...")

        # Run all simulations
        self.run_all_scenarios()

        # Create summary
        self.create_comparison_summary(output_dir=output_dir)

        # Create visualizations
        written = [
            self.create_savings_heatmap(output_dir=output_dir),
            self.create_roi_heatmap(output_dir=output_dir),
            self.create_npv_heatmap(output_dir=output_dir),
            self.create_self_sufficiency_heatmap(output_dir=output_dir),
            self.create_pareto_analysis(output_dir=output_dir),
        ]

        # Export comprehensive results
        written.append(self.export_comprehensive_results(output_dir=output_dir))

        comparison_path = _out_path(output_dir, "multi_scenario_comparison.csv")
        paths = [comparison_path, *[p for p in written if p is not None]]

        print("\n" + "=" * 60)
        print("MULTI-SCENARIO ANALYSIS COMPLETE!")
        print("=" * 60)
        print("\nGenerated files:")
        for path in paths:
            print(f"- {path}")
        return paths


# Rates used by --tariff-group manual for per-block flags that are not given.
MANUAL_TRANSMISSION_DEFAULTS = tuple(DEFAULT_TRANSMISSION_COSTS[f"block{i}"] for i in range(1, 6))
MANUAL_POWER_FEE_DEFAULTS = tuple(DEFAULT_POWER_FEES[f"block{i}"] for i in range(1, 6))
# Block 1 rates by part of the high season: (args attribute, tariff key)
_SEASON_PART_FLAGS = (
    ("power_fee_block1_jan_feb", "block1_jan_feb"),
    ("power_fee_block1_nov_dec", "block1_nov_dec"),
)


def _manual_tariff_flags_error(args) -> str | None:
    """Error text if per-block tariff flags are given without --tariff-group manual.

    In manual mode, fills the flags that were not given with the manual defaults.
    """
    given = [
        f"--{kind.replace('_', '-')}{i}"
        for kind in ("transmission_block", "power_fee_block")
        for i in range(1, 6)
        if getattr(args, f"{kind}{i}") is not None
    ]
    given += [
        f"--{attr.replace('_', '-')}"
        for attr, _ in _SEASON_PART_FLAGS
        if getattr(args, attr, None) is not None
    ]
    if args.tariff_group.lower() != "manual":
        if given:
            verb = "requires" if len(given) == 1 else "require"
            return f"{', '.join(given)} {verb} --tariff-group manual"
        return None
    # --power-fee-block1 alone prices all four high-season months; without it, the defaults
    for attr, key in _SEASON_PART_FLAGS:
        if getattr(args, attr, None) is None:
            block1 = args.power_fee_block1
            setattr(args, attr, DEFAULT_POWER_FEES[key] if block1 is None else block1)
    for i in range(1, 6):
        if getattr(args, f"transmission_block{i}") is None:
            setattr(args, f"transmission_block{i}", MANUAL_TRANSMISSION_DEFAULTS[i - 1])
        if getattr(args, f"power_fee_block{i}") is None:
            setattr(args, f"power_fee_block{i}", MANUAL_POWER_FEE_DEFAULTS[i - 1])
    return None


def _cli_network_tariffs(args) -> tuple[dict[str, float], dict[str, float]]:
    """(transmission_costs, monthly_power_fees) from --tariff-group or the manual flags."""
    if args.tariff_group.lower() == "manual":
        print("Network tariff: manual")
        return (
            {f"block{i}": getattr(args, f"transmission_block{i}") for i in range(1, 6)},
            {f"block{i}": getattr(args, f"power_fee_block{i}") for i in range(1, 6)}
            | {
                key: value
                for attr, key in _SEASON_PART_FLAGS
                if (value := getattr(args, attr, None)) is not None
            },
        )
    if args.tariff_file is None:
        args.tariff_file = default_tariff_file()
    tariffs = load_network_tariffs(args.tariff_file)
    if args.tariff_group not in tariffs:
        raise SystemExit(
            f"User group {args.tariff_group!r} not in {args.tariff_file} "
            f"(available: {', '.join(tariffs)}, or 'manual')"
        )
    print(f"Network tariff: user group {args.tariff_group} from {args.tariff_file}")
    rates = tariffs[args.tariff_group]
    return dict(rates["transmission_costs"]), dict(rates["monthly_power_fees"])


def _cli_subsidy(args) -> SubsidyConfig:
    """Subsidy config from CLI flags: a part is enabled when its rate is > 0."""
    return SubsidyConfig(
        solar_enabled=args.subsidy_solar_per_kw > 0,
        solar_eur_per_kw=args.subsidy_solar_per_kw,
        inverter_enabled=args.subsidy_inverter_per_kw > 0,
        inverter_eur_per_kw=args.subsidy_inverter_per_kw,
        battery_enabled=args.subsidy_battery_per_kwh > 0,
        battery_eur_per_kwh=args.subsidy_battery_per_kwh,
        battery_min_ratio=args.subsidy_battery_min_ratio,
        battery_max_ratio=args.subsidy_battery_max_ratio,
        battery_basis=args.subsidy_battery_basis,
        cap_enabled=args.subsidy_cap is not None,
        cap_fraction=args.subsidy_cap if args.subsidy_cap is not None else 1.0,
    )


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Power Flow Simulator for Solar + Battery Systems")

    # System specifications
    parser.add_argument(
        "--solar-power", type=float, default=400.0, help="Solar panel capacity in kW (default: 400)"
    )
    parser.add_argument(
        "--inverter-power",
        type=float,
        default=300.0,
        help="Inverter maximum AC output in kW (default: 300)",
    )
    parser.add_argument(
        "--battery-capacity",
        type=float,
        default=250.0,
        help="Battery storage capacity in kWh (default: 250)",
    )
    parser.add_argument(
        "--battery-c-rate",
        type=float,
        default=0.5,
        help="Battery C-rate for charge/discharge power (default: 0.5)",
    )
    parser.add_argument(
        "--battery-efficiency",
        type=float,
        default=0.9,
        help="Battery round-trip efficiency (default: 0.9)",
    )

    # Pricing
    parser.add_argument(
        "--peak-price",
        type=float,
        default=0.14683,
        help="Peak hour electricity price in EUR/kWh (6am-10pm weekdays, default: 0.14683)",
    )
    parser.add_argument(
        "--off-peak-price",
        type=float,
        default=0.10664,
        help="Off-peak hour electricity price in EUR/kWh (nights and weekends, default: 0.10664)",
    )
    parser.add_argument(
        "--export-price",
        type=float,
        default=0.01,
        help="Solar export price in EUR/kWh (default: 0.01)",
    )
    parser.add_argument(
        "--export-price-file",
        default=None,
        help="Market export prices (HUPX DAM download, or timestamp,price CSV in EUR/MWh); "
        "overrides --export-price. Fetch recent data with solar-hupx-prices",
    )
    parser.add_argument(
        "--export-fee",
        type=float,
        default=0.0,
        help="Fee deducted from every exported MWh in EUR/MWh, fixed or market pricing "
        "(default: 0)",
    )
    parser.add_argument(
        "--export-pricing",
        choices=["fixed", "market"],
        default="fixed",
        help="fixed (default): --export-price for every kWh; market: SI day-ahead prices of "
        "the last 365 days from the rolling price cache (data/price_cache, refreshed on "
        "each run), matched by month/day/time whatever the consumption year",
    )

    # Power smoothing settings
    parser.add_argument(
        "--enable-power-smoothing",
        action="store_true",
        help="Enable power smoothing: use battery reserve to minimize maximum power draw",
    )
    parser.add_argument(
        "--min-soc-reserve",
        type=float,
        default=0.2,
        help="Minimum SOC reserve for power smoothing (0-1, default: 0.2)",
    )
    parser.add_argument(
        "--max-power-threshold",
        type=float,
        default=None,
        help="Maximum power threshold in kW (optional, auto-calculated if not specified)",
    )
    parser.add_argument(
        "--max-power-block1",
        type=float,
        default=None,
        help="Maximum power threshold for Block 1 in kW",
    )
    parser.add_argument(
        "--max-power-block2",
        type=float,
        default=None,
        help="Maximum power threshold for Block 2 in kW",
    )
    parser.add_argument(
        "--max-power-block3",
        type=float,
        default=None,
        help="Maximum power threshold for Block 3 in kW",
    )
    parser.add_argument(
        "--max-power-block4",
        type=float,
        default=None,
        help="Maximum power threshold for Block 4 in kW",
    )
    parser.add_argument(
        "--max-power-block5",
        type=float,
        default=None,
        help="Maximum power threshold for Block 5 in kW",
    )

    # Network tariffs: a user group from the tariff file, or the per-block flags below
    parser.add_argument(
        "--tariff-group",
        type=str,
        default=DEFAULT_TARIFF_GROUP,
        help=(
            f"User group from the network tariff file (default: {DEFAULT_TARIFF_GROUP}); "
            "'manual' uses --transmission-block* and --power-fee-block*"
        ),
    )
    parser.add_argument(
        "--tariff-file",
        type=str,
        default=None,
        help=f"Network tariff file (default: {NETWORK_TARIFF_FILE} in data/ or the working "
        "directory, else the bundled copy)",
    )

    # Transmission costs (used with --tariff-group manual)
    parser.add_argument(
        "--transmission-block1",
        type=float,
        default=None,
        help="Block 1 transmission cost in EUR/kWh (needs --tariff-group manual; default: 0.02174)",
    )
    parser.add_argument(
        "--transmission-block2",
        type=float,
        default=None,
        help="Block 2 transmission cost in EUR/kWh (needs --tariff-group manual; default: 0.02114)",
    )
    parser.add_argument(
        "--transmission-block3",
        type=float,
        default=None,
        help="Block 3 transmission cost in EUR/kWh (needs --tariff-group manual; default: 0.01969)",
    )
    parser.add_argument(
        "--transmission-block4",
        type=float,
        default=None,
        help="Block 4 transmission cost in EUR/kWh (needs --tariff-group manual; default: 0.01626)",
    )
    parser.add_argument(
        "--transmission-block5",
        type=float,
        default=None,
        help="Block 5 transmission cost in EUR/kWh (needs --tariff-group manual; default: 0.01886)",
    )

    # Monthly power fees
    parser.add_argument(
        "--power-fee-block1",
        type=float,
        default=None,
        help="Block 1 monthly power fee in EUR/kW/month (needs --tariff-group manual; default: 3.23942)",
    )
    parser.add_argument(
        "--power-fee-block2",
        type=float,
        default=None,
        help="Block 2 monthly power fee in EUR/kW/month (needs --tariff-group manual; default: 1.86803)",
    )
    parser.add_argument(
        "--power-fee-block3",
        type=float,
        default=None,
        help="Block 3 monthly power fee in EUR/kW/month (needs --tariff-group manual; default: 0.68853)",
    )
    parser.add_argument(
        "--power-fee-block4",
        type=float,
        default=None,
        help="Block 4 monthly power fee in EUR/kW/month (needs --tariff-group manual; default: 0.17385)",
    )
    parser.add_argument(
        "--power-fee-block5",
        type=float,
        default=None,
        help="Block 5 monthly power fee in EUR/kW/month (needs --tariff-group manual; default: 0.00544)",
    )

    for part, months, rate in (
        ("jan-feb", "January-February", DEFAULT_POWER_FEES["block1_jan_feb"]),
        ("nov-dec", "November-December", DEFAULT_POWER_FEES["block1_nov_dec"]),
    ):
        parser.add_argument(
            f"--power-fee-block1-{part}",
            type=float,
            default=None,
            help=f"Block 1 power fee in {months} in EUR/kW/month (needs --tariff-group manual; "
            f"default: --power-fee-block1 if given, else {rate})",
        )

    # OVE-SPTE fee
    parser.add_argument(
        "--ove-spte-fee",
        type=float,
        default=DEFAULT_OVE_SPTE_FEE,
        help="OVE-SPTE fee rate in EUR/kW/month (default: 3.44078)",
    )
    parser.add_argument(
        "--ove-spte-per-kwh",
        action="store_true",
        help="DRAFT 2027 decree, not yet adopted: charge OVE-SPTE per kWh taken from the grid "
        "instead of per kW (default: off)",
    )
    parser.add_argument(
        "--ove-spte-kwh-fee",
        type=float,
        default=None,
        help="Draft OVE-SPTE rate in EUR/kWh (needs --ove-spte-per-kwh; "
        f"default: {DRAFT_OVE_SPTE_KWH_FEE})",
    )

    # Levies per kWh taken from the grid
    parser.add_argument(
        "--excise-fee",
        type=float,
        default=DEFAULT_EXCISE_FEE,
        help="Excise duty (trošarina) in EUR/kWh taken from the grid; 0 if the electricity "
        f"prices already include it (default: {DEFAULT_EXCISE_FEE})",
    )
    parser.add_argument(
        "--energy-efficiency-fee",
        type=float,
        default=DEFAULT_ENERGY_EFFICIENCY_FEE,
        help="Energy efficiency contribution (prispevek URE) in EUR/kWh taken from the grid "
        f"(default: {DEFAULT_ENERGY_EFFICIENCY_FEE})",
    )
    parser.add_argument(
        "--market-operator-fee",
        type=float,
        default=DEFAULT_MARKET_OPERATOR_FEE,
        help="Market operator contribution (operater trga) in EUR/kWh taken from the grid "
        f"(default: {DEFAULT_MARKET_OPERATOR_FEE:.5f})",
    )

    # Multi-scenario analysis
    parser.add_argument(
        "--batch-mode", action="store_true", help="Enable multi-scenario analysis mode"
    )
    parser.add_argument(
        "--solar-range",
        type=str,
        default="200,400,600",
        help="Solar panel capacities to test in kW (comma-separated, default: 200,400,600)",
    )
    parser.add_argument(
        "--inverter-range",
        type=str,
        default="150,300,450",
        help="Inverter powers to test in kW (comma-separated, default: 150,300,450)",
    )
    parser.add_argument(
        "--battery-range",
        type=str,
        default="0,250,500",
        help='Battery capacities to test in kWh (comma-separated, default: "0,250,500")',
    )

    # Equipment costs for ROI analysis
    parser.add_argument(
        "--solar-cost-per-kw",
        type=float,
        default=450,
        help="Solar installation cost per kW (default: 450)",
    )
    parser.add_argument(
        "--inverter-cost-per-kw",
        type=float,
        default=130,
        help="Inverter cost per kW (default: 130)",
    )
    parser.add_argument(
        "--battery-cost-per-kwh",
        type=float,
        default=250,
        help="Battery cost per kWh (default: 250)",
    )
    parser.add_argument(
        "--maintenance-fee-per-kw",
        type=float,
        default=10.0,
        help="Annual maintenance fee per kW of solar power (default: 10.0)",
    )
    parser.add_argument(
        "--battery-maintenance-fee-per-kwh",
        type=float,
        default=5.0,
        help="Annual maintenance fee per kWh of battery (default: 5.0)",
    )
    parser.add_argument(
        "--discount-rate",
        type=float,
        default=0.05,
        help="Discount rate for NPV calculations (default: 0.05)",
    )
    parser.add_argument(
        "--loan-rate", type=float, default=0.03, help="Annual loan interest rate (default: 0.03)"
    )
    parser.add_argument(
        "--loan-years",
        type=int,
        default=10,
        help="Loan term in years; 0 = no loan, paid in cash (default: 10)",
    )
    parser.add_argument(
        "--npv-years",
        type=int,
        default=20,
        help="NPV horizon in years; --loan-years may not exceed it (default: 20)",
    )

    # One-off investment subsidies (each one is enabled by giving it a rate > 0)
    parser.add_argument(
        "--subsidy-solar-per-kw",
        type=float,
        default=0.0,
        help="Subsidy in EUR per installed kW of solar, deducted from the investment (default: 0)",
    )
    parser.add_argument(
        "--subsidy-inverter-per-kw",
        type=float,
        default=0.0,
        help="Subsidy in EUR per installed kW of inverter (default: 0)",
    )
    parser.add_argument(
        "--subsidy-battery-per-kwh",
        type=float,
        default=0.0,
        help="Subsidy in EUR per installed kWh of battery, only if the battery kWh / basis kW "
        "ratio is within --subsidy-battery-min-ratio..--subsidy-battery-max-ratio (default: 0)",
    )
    parser.add_argument(
        "--subsidy-battery-min-ratio",
        type=float,
        default=0.5,
        help="Minimum battery kWh per basis kW for the battery subsidy (default: 0.5)",
    )
    parser.add_argument(
        "--subsidy-battery-max-ratio",
        type=float,
        default=2.5,
        help="Maximum battery kWh per basis kW for the battery subsidy (default: 2.5)",
    )
    parser.add_argument(
        "--subsidy-battery-basis",
        choices=BATTERY_SUBSIDY_BASES,
        default="solar",
        help="Power the battery ratio is measured against: solar, inverter or sum "
        "(solar + inverter) kW (default: solar)",
    )
    parser.add_argument(
        "--subsidy-cap",
        type=float,
        default=None,
        help="Cap the total subsidy at this fraction of the investment, e.g. 0.3 (default: none)",
    )

    # Optimization parameters
    parser.add_argument(
        "--optimize-npv",
        action="store_true",
        help="Run differential evolution optimization to maximize NPV",
    )
    parser.add_argument(
        "--opt-maxiter",
        type=int,
        default=1000,
        help="Maximum iterations for optimization (default: 1000)",
    )
    parser.add_argument(
        "--opt-popsize", type=int, default=15, help="Population size for optimization (default: 15)"
    )
    parser.add_argument(
        "--opt-seed", type=int, default=42, help="Random seed for optimization (default: 42)"
    )
    parser.add_argument(
        "--opt-polish",
        action="store_true",
        default=True,
        help="Polish the optimization result (default: True)",
    )

    # Heating load arguments
    parser.add_argument(
        "--add-heating-load",
        action="store_true",
        help="Add synthetic heating load during winter months (Oct-Mar)",
    )
    parser.add_argument(
        "--heating-kwh",
        type=float,
        default=3333,
        help="Total heating energy per season in kWh (default: 3333)",
    )
    parser.add_argument(
        "--heating-start-hour",
        type=int,
        default=7,
        help="Daily heating start hour (default: 7)",
    )
    parser.add_argument(
        "--heating-end-hour",
        type=int,
        default=0,
        help="Daily heating end hour, 0=midnight (default: 0)",
    )

    parser.add_argument(
        "--production-file",
        default="data/production.csv",
        help="Solar production baseline file: "
        f"{', '.join(SUPPORTED_EXTENSIONS)} (default: data/production.csv)",
    )
    parser.add_argument(
        "--reference-solar-power",
        type=float,
        default=DEFAULT_REFERENCE_SOLAR_KW,
        help="Installed capacity (kWp) of the plant that recorded the production file; "
        f"generation is scaled from it to --solar-power (default: {DEFAULT_REFERENCE_SOLAR_KW})",
    )
    parser.add_argument(
        "--consumption-file",
        default="data/consumption.csv",
        help="Consumption file, legacy layout or smart-meter export: "
        f"{', '.join(SUPPORTED_EXTENSIONS)} (default: data/consumption.csv)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for result files (default: outputs/run-YYYYMMDD-HHMMSS, local time)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reuse a non-empty output directory instead of stopping with an error",
    )
    args = parser.parse_args()
    if tariff_error := _manual_tariff_flags_error(args):
        parser.error(tariff_error)
    if args.ove_spte_kwh_fee is None:
        args.ove_spte_kwh_fee = DRAFT_OVE_SPTE_KWH_FEE
    elif not args.ove_spte_per_kwh:
        parser.error("--ove-spte-kwh-fee requires --ove-spte-per-kwh")
    try:
        trim_production_to_one_year(load_production(args.production_file))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    if args.npv_years < 1:
        parser.error("--npv-years must be at least 1")
    if args.loan_years > args.npv_years:
        parser.error(
            f"--loan-years ({args.loan_years}) may not exceed --npv-years ({args.npv_years})"
        )

    out_dir = prepare_out_dir(args.out_dir or default_out_dir(), overwrite=args.overwrite)
    print(f"Output directory: {out_dir}")

    # Export pricing: own price file > market (last-year cache) > fixed price (default)
    export_price_alignment = ALIGN_AUTO
    if args.export_price_file:
        pass
    elif args.export_pricing == "market":
        from solar_battery_simulator.price_cache import market_price_file

        try:
            args.export_price_file = market_price_file()
        except RuntimeError as exc:
            raise SystemExit(f"{exc} (--export-pricing fixed)") from exc
        export_price_alignment = ALIGN_CALENDAR

    def parse_range(range_str):
        """Parse comma-separated range string to list of floats"""
        return [float(x.strip()) for x in range_str.split(",")]

    print("Power Flow Simulator for Solar + Battery Systems")
    print("=" * 60)

    if args.batch_mode:
        print("\nRunning in BATCH MODE - Multi-scenario analysis")
        print(f"Solar range: {args.solar_range}")
        print(f"Inverter range: {args.inverter_range}")
        print(f"Battery range: {args.battery_range}")
        print(f"Battery C-rate: {args.battery_c_rate}")
        print(
            f"Equipment costs: €{args.solar_cost_per_kw}/kW solar, €{args.inverter_cost_per_kw}/kW inverter, €{args.battery_cost_per_kwh}/kWh battery"
        )
        print(
            f"Electricity prices: €{args.peak_price:.3f}/kWh peak, €{args.off_peak_price:.3f}/kWh off-peak"
        )
        if _cli_subsidy(args).active:
            print(
                f"Subsidies: €{args.subsidy_solar_per_kw}/kW solar, "
                f"€{args.subsidy_inverter_per_kw}/kW inverter, "
                f"€{args.subsidy_battery_per_kwh}/kWh battery "
                f"({args.subsidy_battery_min_ratio}-{args.subsidy_battery_max_ratio} kWh per "
                f"{args.subsidy_battery_basis} kW)"
                + (f", capped at {args.subsidy_cap:.0%}" if args.subsidy_cap is not None else "")
            )
        if args.export_price_file:
            print(f"Export price: market prices from {args.export_price_file}")
        else:
            print(f"Export price: €{args.export_price:.3f}/kWh")
        if args.add_heating_load:
            print(
                f"Heating load: {args.heating_kwh} kWh/season, {args.heating_start_hour}:00-{'midnight' if args.heating_end_hour == 0 else f'{args.heating_end_hour}:00'}"
            )

        # Parse parameter ranges
        solar_range = parse_range(args.solar_range)
        inverter_range = parse_range(args.inverter_range)
        battery_range = parse_range(args.battery_range)

        transmission_costs, monthly_power_fees = _cli_network_tariffs(args)

        # Create max power by block dictionary from arguments (only if any values are provided)
        max_power_by_block = {}
        if any(
            [
                args.max_power_block1,
                args.max_power_block2,
                args.max_power_block3,
                args.max_power_block4,
                args.max_power_block5,
            ]
        ):
            max_power_by_block = {
                1: args.max_power_block1 or 300.0,
                2: args.max_power_block2 or 320.0,
                3: args.max_power_block3 or 340.0,
                4: args.max_power_block4 or 2000.0,
                5: args.max_power_block5 or 2000.0,
            }

        # Initialize multi-scenario analyzer
        analyzer = MultiScenarioAnalyzer(
            solar_range=solar_range,
            inverter_range=inverter_range,
            battery_range=battery_range,
            battery_c_rate=args.battery_c_rate,
            battery_efficiency=args.battery_efficiency,
            peak_price=args.peak_price,
            off_peak_price=args.off_peak_price,
            export_price=args.export_price,
            solar_cost_per_kw=args.solar_cost_per_kw,
            inverter_cost_per_kw=args.inverter_cost_per_kw,
            battery_cost_per_kwh=args.battery_cost_per_kwh,
            transmission_costs=transmission_costs,
            monthly_power_fees=monthly_power_fees,
            ove_spte_fee=args.ove_spte_fee,
            ove_spte_per_kwh=args.ove_spte_per_kwh,
            ove_spte_kwh_fee=args.ove_spte_kwh_fee,
            excise_fee=args.excise_fee,
            energy_efficiency_fee=args.energy_efficiency_fee,
            market_operator_fee=args.market_operator_fee,
            maintenance_fee_per_kw=args.maintenance_fee_per_kw,
            battery_maintenance_fee_per_kwh=args.battery_maintenance_fee_per_kwh,
            discount_rate=args.discount_rate,
            loan_rate=args.loan_rate,
            loan_years=args.loan_years,
            npv_years=args.npv_years,
            subsidy=_cli_subsidy(args),
            enable_power_smoothing=args.enable_power_smoothing,
            min_soc_reserve=args.min_soc_reserve,
            max_power_by_block=max_power_by_block if max_power_by_block else None,
            heating_config={
                "heating_kwh": args.heating_kwh,
                "start_hour": args.heating_start_hour,
                "end_hour": args.heating_end_hour,
            }
            if args.add_heating_load
            else None,
            export_price_file=args.export_price_file,
            export_price_alignment=export_price_alignment,
            export_fee_eur_mwh=args.export_fee,
            reference_solar_kw=args.reference_solar_power,
            production_file=args.production_file,
            consumption_file=args.consumption_file,
        )

        # Check if optimization is requested
        if args.optimize_npv:
            print("\nRunning NPV OPTIMIZATION using differential evolution...")
            print(
                "Constraints: Solar 100-1000kW (50kW steps), Inverter 50kW-Solar (50kW steps), Battery 0-1000kWh (50kWh steps)"
            )
            print(f"Max iterations: {args.opt_maxiter}, Population size: {args.opt_popsize}")
            result = analyzer.optimize_npv_differential_evolution(
                maxiter=args.opt_maxiter,
                popsize=args.opt_popsize,
                seed=args.opt_seed,
                polish=args.opt_polish,
                verbose=True,
                output_dir=out_dir,
            )

            print("\n" + "=" * 60)
            print("OPTIMIZATION RESULTS")
            print("=" * 60)
            print(f"Optimal Solar Power: {result['optimal_solar_kw']:.1f} kW")
            print(f"Optimal Inverter Power: {result['optimal_inverter_kw']:.1f} kW")
            print(f"Optimal Battery Capacity: {result['optimal_battery_kwh']:.1f} kWh")
            print(f"Maximum NPV: €{result['optimal_npv']:,.0f}")
            print(f"Optimization converged: {result['success']}")
            print(f"Function evaluations: {result['function_evaluations']}")

            if result["message"]:
                print(f"Message: {result['message']}")
            if result["optimization_plot"] is not None:
                print(f"\nGenerated files:\n- {result['optimization_plot']}")
        else:
            # Run complete analysis
            analyzer.run_complete_analysis(output_dir=out_dir)

    else:
        print("\nRunning in SINGLE MODE - Individual scenario")
        print(
            f"Solar: {args.solar_power}kW, Inverter: {args.inverter_power}kW, Battery: {args.battery_capacity}kWh"
        )
        if args.add_heating_load:
            print(
                f"Heating load: {args.heating_kwh} kWh/season, {args.heating_start_hour}:00-{'midnight' if args.heating_end_hour == 0 else f'{args.heating_end_hour}:00'}"
            )

        transmission_costs, monthly_power_fees = _cli_network_tariffs(args)

        # Initialize simulator
        simulator = PowerFlowSimulator(
            solar_panel_power_kw=args.solar_power,
            inverter_power_kw=args.inverter_power,
            battery_capacity_kwh=args.battery_capacity,
            battery_c_rate=args.battery_c_rate,
            battery_efficiency=args.battery_efficiency,
            transmission_costs=transmission_costs,
            monthly_power_fees=monthly_power_fees,
            ove_spte_fee=args.ove_spte_fee,
            ove_spte_per_kwh=args.ove_spte_per_kwh,
            ove_spte_kwh_fee=args.ove_spte_kwh_fee,
            excise_fee=args.excise_fee,
            energy_efficiency_fee=args.energy_efficiency_fee,
            market_operator_fee=args.market_operator_fee,
            peak_price=args.peak_price,
            off_peak_price=args.off_peak_price,
            enable_power_smoothing=args.enable_power_smoothing,
            min_soc_reserve=args.min_soc_reserve,
            max_power_threshold=args.max_power_threshold,
            max_power_by_block=None
            if all(
                v is None
                for v in [
                    args.max_power_block1,
                    args.max_power_block2,
                    args.max_power_block3,
                    args.max_power_block4,
                    args.max_power_block5,
                ]
            )
            else {
                k: v
                for k, v in {
                    1: args.max_power_block1,
                    2: args.max_power_block2,
                    3: args.max_power_block3,
                    4: args.max_power_block4,
                    5: args.max_power_block5,
                }.items()
                if v is not None
            },
            heating_config={
                "heating_kwh": args.heating_kwh,
                "start_hour": args.heating_start_hour,
                "end_hour": args.heating_end_hour,
            }
            if args.add_heating_load
            else None,
            export_price_file=args.export_price_file,
            export_price_alignment=export_price_alignment,
            export_fee_eur_mwh=args.export_fee,
            reference_solar_kw=args.reference_solar_power,
            production_file=args.production_file,
            consumption_file=args.consumption_file,
        )

        # Run simulation
        simulator.load_and_align_data()
        simulator.scale_solar_generation()
        simulator.simulate_power_flows()

        # Calculate costs and savings
        costs = simulator.calculate_costs_and_savings(
            peak_price=args.peak_price,
            off_peak_price=args.off_peak_price,
            export_price=args.export_price,
        )

        # Display transmission cost breakdown
        print("\nTransmission Cost Analysis by Block:")
        transmission_breakdown = simulator.calculate_transmission_cost_breakdown()
        for block, data in transmission_breakdown.items():
            print(
                f"  {block}: {data['intervals']:>5} intervals ({data['percentage_of_year']:>4.1f}% of year)"
            )
            print(
                f"    Import: {data['total_import_kwh']:>8.1f} kWh × €{data['transmission_rate_eur_per_kwh']:.5f} = €{data['transmission_cost_eur']:>6.2f}"
            )
            print(f"    Max power: {data['max_import_power_kw']:>6.1f} kW")
            if data["power_fee_rate_eur_per_kw_per_month"] > 0:
                print(
                    f"    Monthly power fee: {data['max_import_power_kw']:>6.1f} kW × €{data['power_fee_rate_eur_per_kw_per_month']:.5f}/kW/month = €{data['monthly_power_fee_eur']:>6.2f}/month"
                )
                if block == "block_1":
                    print(
                        "    (rate is the average of the Jan-Feb and Nov-Dec block 1 rates, "
                        f"billed {simulator.MONTHS_BLOCK_ACTIVE[1]} months)"
                    )
                print(f"    Annual power fee: €{data['annual_power_fee_eur']:>6.2f}")
            else:
                print("    Monthly power fee: €0.00/month (no fee for this block)")
                print("    Annual power fee: €0.00")

        # Display OVE-SPTE cost breakdown
        print("\nOVE-SPTE Cost Analysis:")
        ove_spte_breakdown = simulator.calculate_ove_spte_cost(
            simulator.max_power_by_block_simulated
        )
        if ove_spte_breakdown and simulator.ove_spte_per_kwh:
            print("  DRAFT per-kWh method (2027 proposal, not adopted)")
            print(
                f"  Grid import: {ove_spte_breakdown['grid_import_kwh']:.1f} kWh × "
                f"€{ove_spte_breakdown['ove_spte_rate_eur_per_kwh']:.5f}/kWh"
            )
            print(
                f"  Annual OVE-SPTE cost: €{ove_spte_breakdown['annual_ove_spte_cost_eur']:>6.2f}"
            )
        elif ove_spte_breakdown:
            print(
                f"  Block 1 max power: {simulator.max_power_by_block_simulated['block_1']:>6.1f} kW"
            )
            print(
                f"  Block 2 max power: {simulator.max_power_by_block_simulated['block_2']:>6.1f} kW"
            )
            print(
                f"  Weighted power: (4 × {simulator.max_power_by_block_simulated['block_1']:.1f} + 8 × {simulator.max_power_by_block_simulated['block_2']:.1f}) = {ove_spte_breakdown['weighted_power_kw']:.1f} kW"
            )
            #            print(f"  Monthly OVE-SPTE cost: {ove_spte_breakdown['weighted_power_kw']:.1f} kW × €{ove_spte_breakdown['ove_spte_rate_eur_per_kw_per_month']:.5f}/kW/month = €{ove_spte_breakdown['monthly_ove_spte_cost_eur']:>6.2f}/month")
            print(
                f"  Annual OVE-SPTE cost: €{ove_spte_breakdown['annual_ove_spte_cost_eur']:>6.2f}"
            )

        print("\nLevies on grid import:")
        for label, rate, key in (
            ("Excise duty", simulator.excise_fee, "excise_cost"),
            ("Energy efficiency", simulator.energy_efficiency_fee, "energy_efficiency_cost"),
            ("Market operator", simulator.market_operator_fee, "market_operator_cost"),
        ):
            print(f"  {label}: €{rate:.5f}/kWh = €{costs[key]:.2f}/year")
        written = simulator.export_results(output_dir=out_dir)

        print("\nSimulation complete!")
        print("\nGenerated files:")
        for path in written:
            print(f"- {path}")


if __name__ == "__main__":
    main()
