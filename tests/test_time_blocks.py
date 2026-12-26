"""2027 network tariff time blocks from timestamps, and the block 1 season-part rates."""

import pandas as pd
import pytest

from solar_battery_simulator.simulator import PowerFlowSimulator
from solar_battery_simulator.time_blocks import transmission_blocks

# One date per day type: (high workday, high work-free, low workday, low work-free)
HIGH_WORKDAY = "2027-01-13"  # Wednesday
HIGH_WORK_FREE = "2027-01-16"  # Saturday
LOW_WORKDAY = "2027-06-16"  # Wednesday
LOW_WORK_FREE = "2027-06-19"  # Saturday

# (first hour, block on each of the four day types)
SCHEDULE = [
    (0, (3, 4, 5, 5)),
    (6, (1, 3, 3, 4)),
    (12, (2, 4, 4, 5)),
    (17, (1, 3, 3, 4)),
    (20, (2, 3, 3, 4)),
    (22, (3, 4, 5, 5)),
]


def blocks_at(*starts: str) -> list[int]:
    """Blocks of the intervals starting at the given local times (labels are 15 min later)."""
    ends = pd.Series(pd.to_datetime(list(starts))) + pd.Timedelta(minutes=15)
    return transmission_blocks(ends).tolist()


@pytest.mark.parametrize(
    "column, day", enumerate([HIGH_WORKDAY, HIGH_WORK_FREE, LOW_WORKDAY, LOW_WORK_FREE])
)
def test_every_hour_boundary(column, day):
    previous = SCHEDULE[-1][1][column]
    for hour, blocks in SCHEDULE:
        if hour:
            assert blocks_at(f"{day} {hour - 1:02d}:45") == [previous], hour
        assert blocks_at(f"{day} {hour:02d}:00") == [blocks[column]], hour
        previous = blocks[column]


def test_label_is_the_interval_end():
    ends = pd.Series(pd.to_datetime([f"{HIGH_WORKDAY} 06:00", f"{HIGH_WORKDAY} 06:15"]))
    assert transmission_blocks(ends).tolist() == [3, 1]


def test_midnight_label_belongs_to_the_previous_day():
    # Ends Saturday 00:00, so it is Friday's last interval (workday night, block 3)
    assert transmission_blocks(pd.Series(pd.to_datetime(["2027-01-16 00:00"]))).tolist() == [3]


@pytest.mark.parametrize(
    "day, block",
    [
        ("2027-10-29", 3),  # Friday in October: low season
        ("2027-11-03", 1),  # Wednesday in November: high season
        ("2027-02-26", 1),  # last high-season Friday
        ("2027-03-01", 3),  # March is low season
    ],
)
def test_high_season_is_november_to_february(day, block):
    assert blocks_at(f"{day} 08:00") == [block]


@pytest.mark.parametrize(
    "day, block",
    [
        ("2027-02-08", 3),  # Prešeren Day, a Monday
        ("2027-03-29", 4),  # Easter Monday
        ("2027-11-01", 3),  # Remembrance Day
        ("2024-01-02", 3),  # second New Year holiday, in another data year
        ("2025-01-13", 1),  # a Monday of another data year
    ],
)
def test_work_free_days(day, block):
    assert blocks_at(f"{day} 08:00") == [block]


@pytest.mark.parametrize(
    "ends",
    [
        # Spring forward, Sunday 28 March 2027: 02:00 -> 03:00
        ["2027-03-28 01:45", "2027-03-28 02:00", "2027-03-28 03:15", "2027-03-28 06:15"],
        # Fall back, Sunday 31 October 2027: the 02:xx labels repeat
        ["2027-10-31 02:15", "2027-10-31 02:45", "2027-10-31 02:15", "2027-10-31 06:15"],
    ],
)
def test_dst_days(ends):
    result = transmission_blocks(pd.Series(pd.to_datetime(ends))).tolist()
    assert result == [5, 5, 5, 4]  # low season, work-free


def test_first_interval_after_spring_change_on_a_workday():
    # Monday after the change: local wall time still decides
    assert blocks_at("2027-03-29 05:45", "2027-03-30 05:45", "2027-03-30 06:00") == [5, 5, 3]


def test_block1_is_billed_at_the_season_part_rates():
    fees = {f"block{i}": 0.0 for i in range(1, 6)}
    fees |= {"block1": 100.0, "block1_jan_feb": 2.0, "block1_nov_dec": 3.0}
    sim = PowerFlowSimulator(monthly_power_fees=fees)
    sim.simulation_results = object()
    powers = {f"block_{i}": 10.0 for i in range(1, 6)}
    # 2 months x 2 EUR + 2 months x 3 EUR, on 10 kW
    assert sim._calculate_monthly_power_fees(powers) == pytest.approx(100.0)

    del fees["block1_jan_feb"], fees["block1_nov_dec"]
    assert sim._calculate_monthly_power_fees(powers) == pytest.approx(4000.0)


def test_months_billed_per_block():
    assert PowerFlowSimulator.MONTHS_BLOCK_ACTIVE == {1: 4, 2: 4, 3: 12, 4: 12, 5: 8}


def test_months_match_the_schedule():
    ends = pd.Series(pd.date_range("2027-01-01 00:15", "2028-01-01 00:00", freq="15min"))
    months = (ends - pd.Timedelta(minutes=15)).dt.month
    table = pd.DataFrame({"month": months, "block": transmission_blocks(ends)})
    counted = table.groupby("block")["month"].nunique().to_dict()
    assert counted == PowerFlowSimulator.MONTHS_BLOCK_ACTIVE
