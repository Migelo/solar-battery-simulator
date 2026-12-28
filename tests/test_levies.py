import subprocess
import sys

import pytest

from solar_battery_simulator import gui
from solar_battery_simulator.simulator import MultiScenarioAnalyzer, PowerFlowSimulator

RATES = {"excise_fee": 0.01, "energy_efficiency_fee": 0.002, "market_operator_fee": 0.0003}
NO_LEVIES = dict.fromkeys(RATES, 0.0)
COSTS = {
    "excise_fee": "excise_cost",
    "energy_efficiency_fee": "energy_efficiency_cost",
    "market_operator_fee": "market_operator_cost",
}


def _costs(files, **kwargs):
    production, consumption = files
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


@pytest.fixture
def files(minimal_production_csv, minimal_consumption_csv):
    return minimal_production_csv, minimal_consumption_csv


def test_default_rates():
    sim = PowerFlowSimulator()
    assert sim.excise_fee == gui.DEFAULTS["excise_fee"] == 0.00153
    assert sim.energy_efficiency_fee == gui.DEFAULTS["energy_efficiency_fee"] == 0.0008
    assert sim.market_operator_fee == gui.DEFAULTS["market_operator_fee"] == 0.00013


@pytest.mark.parametrize("fee", RATES)
def test_each_levy_charges_grid_energy_in_system_and_baseline(files, fee):
    _, without = _costs(files, **NO_LEVIES)
    sim, costs = _costs(files, **{**NO_LEVIES, fee: RATES[fee]})

    imported = sim.simulation_results["grid_import_kwh"].sum()
    consumed = sim.df["consumption_kwh"].sum()
    assert 0 < imported < consumed

    def added(key):
        return costs[key] - without[key]

    assert costs[COSTS[fee]] == pytest.approx(RATES[fee] * imported)
    assert added("solar_battery_cost") == pytest.approx(RATES[fee] * imported)
    assert added("variable_energy_cost") == pytest.approx(RATES[fee] * imported)
    assert added("baseline_cost") == pytest.approx(RATES[fee] * consumed)
    assert added("savings_vs_baseline") == pytest.approx(RATES[fee] * (consumed - imported))
    assert added("fixed_cost") == pytest.approx(0)


def test_batch_uses_the_same_levies(files):
    production, consumption = map(str, files)
    analyzer = MultiScenarioAnalyzer(
        solar_range=[10.0],
        inverter_range=[10.0],
        battery_range=[10.0],
        export_price=0.0,
        production_file=production,
        consumption_file=consumption,
        **RATES,
    )
    (result,) = analyzer.run_all_scenarios()
    _, single = _costs(files, **RATES)
    assert result["savings_vs_baseline"] == pytest.approx(single["savings_vs_baseline"])
    assert result["variable_energy_cost"] == pytest.approx(single["variable_energy_cost"])


def test_gui_rates():
    assert gui._levy_fees({**RATES, "excise_fee": 0}) == {**RATES, "excise_fee": 0.0}
    # Settings saved before the levies existed, or a cleared input
    assert gui._levy_fees({"excise_fee": None}) == {k: gui.DEFAULTS[k] for k in RATES}


async def test_gui_inputs_sit_with_ove_spte(user):
    from nicegui import ui

    await user.open("/")
    section = next(
        e
        for e in user.client.layout.descendants()
        if isinstance(e, ui.expansion) and e.text == "Transmission Costs"
    )
    values = {n.props.get("label"): n for n in section.descendants() if isinstance(n, ui.number)}
    assert "OVE-SPTE fee" in values
    for label, key in (
        ("Excise duty", "excise_fee"),
        ("Energy efficiency", "energy_efficiency_fee"),
        ("Market operator", "market_operator_fee"),
    ):
        assert values[label].value == gui.DEFAULTS[key]
        assert "readonly" not in values[label].props


def test_cli_prints_the_levies(files, tmp_path):
    production, consumption = map(str, files)
    result = subprocess.run(
        [sys.executable, "-m", "solar_battery_simulator.simulator"]
        + ["--production-file", production, "--consumption-file", consumption]
        + ["--excise-fee", "0", "--energy-efficiency-fee", "0.0012"]
        + ["--out-dir", str(tmp_path / "out")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Excise duty: €0.00000/kWh = €0.00/year" in result.stdout
    assert "Energy efficiency: €0.00120/kWh" in result.stdout
    assert "Market operator: €0.00013/kWh" in result.stdout
