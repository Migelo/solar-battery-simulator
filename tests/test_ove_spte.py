import subprocess
import sys

import pandas as pd
import pytest

from solar_battery_simulator import gui
from solar_battery_simulator.simulator import PowerFlowSimulator


def test_ove_spte_weights_already_cover_the_year():
    sim = PowerFlowSimulator(ove_spte_fee=0.5)
    sim.simulation_results = object()  # only checked for presence

    costs = sim.calculate_ove_spte_cost({"block_1": 10.0, "block_2": 6.0})

    # 4 months x 10 kW + 8 months x 6 kW = 88 kW-months
    assert costs["annual_ove_spte_cost_eur"] == pytest.approx(44.0)
    assert costs["monthly_ove_spte_cost_eur"] == pytest.approx(44.0 / 12)


def test_per_kwh_method_ignores_power():
    sim = PowerFlowSimulator(ove_spte_per_kwh=True)
    sim.simulation_results = pd.DataFrame({"grid_import_kwh": [600.0, 400.0]})

    costs = sim.calculate_ove_spte_cost({"block_1": 10.0, "block_2": 6.0})

    assert costs["annual_ove_spte_cost_eur"] == pytest.approx(3.7)  # 1000 kWh x 0.0037


def _costs(production, consumption, **kwargs):
    sim = PowerFlowSimulator(
        solar_panel_power_kw=10.0,
        inverter_power_kw=10.0,
        production_file=str(production),
        consumption_file=str(consumption),
        **kwargs,
    )
    sim.load_and_align_data()
    sim.scale_solar_generation()
    sim.simulate_power_flows()
    return sim, sim.calculate_costs_and_savings(export_price=0.0)


def test_toggle_is_off_by_default(minimal_production_csv, minimal_consumption_csv):
    sim, costs = _costs(minimal_production_csv, minimal_consumption_csv)
    assert not sim.ove_spte_per_kwh
    powers = sim.max_power_by_block_simulated
    expected = (4 * powers["block_1"] + 8 * powers["block_2"]) * 3.44078
    assert costs["ove_spte_cost"] == pytest.approx(expected)


def test_toggle_on_charges_grid_energy_in_system_and_baseline(
    minimal_production_csv, minimal_consumption_csv
):
    files = (minimal_production_csv, minimal_consumption_csv)
    _, without = _costs(*files, ove_spte_fee=0.0)
    sim, costs = _costs(*files, ove_spte_per_kwh=True, ove_spte_kwh_fee=0.01)

    imported = sim.simulation_results["grid_import_kwh"].sum()
    consumed = sim.df["consumption_kwh"].sum()
    assert costs["ove_spte_cost"] == pytest.approx(0.01 * imported)
    assert costs["solar_battery_cost"] - without["solar_battery_cost"] == pytest.approx(
        0.01 * imported
    )
    assert costs["baseline_cost"] - without["baseline_cost"] == pytest.approx(0.01 * consumed)
    # A per-kWh charge is a variable cost
    assert costs["fixed_cost"] == pytest.approx(costs["power_fee_cost"])
    assert costs["variable_energy_cost"] == pytest.approx(
        without["variable_energy_cost"] + 0.01 * imported
    )


def test_gui_default_is_off():
    assert gui.DEFAULTS["ove_spte_per_kwh"] is False
    assert gui.DEFAULTS["ove_spte_kwh_fee"] == 0.0037


def test_cli_rate_needs_the_toggle():
    result = subprocess.run(
        [sys.executable, "-m", "solar_battery_simulator.simulator", "--ove-spte-kwh-fee", "0.01"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "requires --ove-spte-per-kwh" in result.stderr


async def test_gui_switch_is_off_and_labelled_as_draft(user):
    await user.open("/")
    switches = list(user.find("draft 2027, not adopted").elements)
    assert switches and not any(s.value for s in switches)
