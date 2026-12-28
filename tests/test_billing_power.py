import pandas as pd
import pytest

from solar_battery_simulator.simulator import PowerFlowSimulator


def _simulator(smoothing):
    """Solar cuts the peak from 40 to 20 kW in block 1 and from 48 to 32 kW in block 2."""
    sim = PowerFlowSimulator(enable_power_smoothing=smoothing, peak_price=0.1, off_peak_price=0.1)
    blocks = [1, 2, 3, 4, 5]
    consumption = [10.0, 12.0, 5.0, 5.0, 5.0]
    grid_import = [5.0, 8.0, 5.0, 5.0, 5.0]
    sim.df = pd.DataFrame(
        {
            "consumption_kwh": consumption,
            "transmission_block": blocks,
            "is_peak_hour": True,
        }
    )
    sim.simulation_results = pd.DataFrame(
        {
            "consumption_kwh": consumption,
            "grid_import_kwh": grid_import,
            "grid_export_kwh": 0.0,
            "power_smoothing_discharge_kwh": 0.0,
            "transmission_block": blocks,
        }
    )
    return sim


@pytest.mark.parametrize(
    ("smoothing", "block1", "block2"), [(False, 40.0, 48.0), (True, 20.0, 32.0)]
)
def test_only_smoothing_lowers_the_billed_power(smoothing, block1, block2):
    sim = _simulator(smoothing)
    costs = sim.calculate_costs_and_savings()

    billed = sim.max_power_by_block_simulated
    assert (billed["block_1"], billed["block_2"]) == (block1, block2)
    assert sim.max_power_by_block_baseline["block_1"] == 40.0
    assert costs["ove_spte_cost"] == pytest.approx((4 * block1 + 8 * block2) * sim.ove_spte_fee)

    # The displayed breakdown adds up to the billed power fees
    breakdown = sim.calculate_transmission_cost_breakdown()
    assert breakdown["block_1"]["billing_power_kw"] == block1
    assert sum(b["annual_power_fee_eur"] for b in breakdown.values()) == pytest.approx(
        costs["power_fee_cost"]
    )


def test_without_smoothing_power_charges_do_not_affect_savings():
    savings = []
    for fee in (0.0, 100.0):
        sim = _simulator(smoothing=False)
        sim.ove_spte_fee = fee
        sim.monthly_power_fees = {f"block{i}": fee for i in range(1, 6)}
        savings.append(sim.calculate_costs_and_savings()["savings_vs_baseline"])
    assert savings[0] == pytest.approx(savings[1])
