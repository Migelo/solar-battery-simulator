import pytest

from solar_battery_simulator.simulator import PowerFlowSimulator


def test_ove_spte_weights_already_cover_the_year():
    sim = PowerFlowSimulator(ove_spte_fee=0.5)
    sim.simulation_results = object()  # only checked for presence

    costs = sim.calculate_ove_spte_cost({"block_1": 10.0, "block_2": 6.0})

    # 4 months x 10 kW + 8 months x 6 kW = 88 kW-months
    assert costs["annual_ove_spte_cost_eur"] == pytest.approx(44.0)
    assert costs["monthly_ove_spte_cost_eur"] == pytest.approx(44.0 / 12)
