"""Production is matched to consumption by date and time, not by row position."""

import numpy as np
import pandas as pd
import pytest

from solar_battery_simulator import gui
from solar_battery_simulator.data_readers import production_for_consumption
from solar_battery_simulator.simulator import MultiScenarioAnalyzer, PowerFlowSimulator

# Each profile value is its own row number, so the result shows which slot was used
PROFILE = pd.Series(np.arange(365 * 96, dtype=float))
LEAP_PROFILE = pd.Series(np.arange(366 * 96, dtype=float))


def _slot(timestamp: str) -> int:
    """Row of an interval starting at *timestamp* (CET) in a non-leap profile."""
    return int((pd.Timestamp(timestamp) - pd.Timestamp("2025-01-01")) / pd.Timedelta("15min"))


def _labels(first_start: str, last_start: str) -> pd.Series:
    """Meter labels (local interval ends) for the intervals between two local starts."""
    starts = pd.date_range(first_start, last_start, freq="15min", tz="Europe/Ljubljana")
    ends = (starts.tz_convert("UTC") + pd.Timedelta("15min")).tz_convert("Europe/Ljubljana")
    return pd.Series(ends.tz_localize(None))


def test_september_start_uses_september_production():
    used = production_for_consumption(PROFILE, _labels("2025-09-01 00:00", "2025-09-01 00:45"))
    # 00:00 CEST is 31 August 23:00 CET
    assert used.tolist() == [_slot("2025-08-31 23:00") + i for i in range(4)]


def test_midnight_label_belongs_to_new_years_eve():
    used = production_for_consumption(PROFILE, pd.Series([pd.Timestamp("2026-01-01 00:00")]))
    assert used.tolist() == [len(PROFILE) - 1]


@pytest.mark.parametrize(
    ("day", "intervals", "first"),
    [("2025-03-30", 92, "2025-03-30 00:00"), ("2025-10-26", 100, "2025-10-25 23:00")],
)
def test_clock_change_days_are_continuous(day, intervals, first):
    """In CET the short and the long day have neither a gap nor a repeat."""
    labels = _labels(f"{day} 00:00", f"{day} 23:45")
    used = production_for_consumption(PROFILE, labels)
    assert used.tolist() == [_slot(first) + i for i in range(intervals)]


def test_leap_day_reuses_28_february():
    leap_day = _labels("2024-02-29 12:00", "2024-02-29 12:45")
    assert production_for_consumption(PROFILE, leap_day)[0] == _slot("2025-02-28 12:00")
    march = _labels("2024-03-01 12:00", "2024-03-01 12:00")
    assert production_for_consumption(PROFILE, march)[0] == _slot("2025-03-01 12:00")


def test_leap_year_profile_has_its_own_29_february():
    labels = _labels("2024-02-29 12:00", "2024-02-29 12:00")
    assert production_for_consumption(LEAP_PROFILE, labels)[0] == 59 * 96 + 48
    march = _labels("2025-03-01 12:00", "2025-03-01 12:00")
    assert production_for_consumption(LEAP_PROFILE, march)[0] == 60 * 96 + 48


def test_gaps_and_row_order_do_not_shift_production():
    labels = _labels("2025-10-25 00:00", "2025-10-27 23:45")
    used = pd.Series(production_for_consumption(PROFILE, labels), index=labels.index)
    # Drop a chunk (including one of the repeated hours) and shuffle the rest
    subset = labels.drop(index=range(96 + 8, 96 + 12)).drop(index=range(20, 60))
    subset = subset.sample(frac=1, random_state=1)
    result = production_for_consumption(PROFILE, subset)
    # The repeated hour cannot be told apart once unordered: at most 1 h off there
    repeated = subset.duplicated(keep=False) | subset.dt.strftime("%m-%d %H").eq("10-26 02")
    assert np.array_equal(result[~repeated], used[subset.index][~repeated])
    assert np.abs(result - used[subset.index]).max() <= 4


def test_nonexistent_spring_label_does_not_crash():
    used = production_for_consumption(PROFILE, pd.Series([pd.Timestamp("2025-03-30 02:00")]))
    assert used.tolist() == [_slot("2025-03-30 01:45")]


@pytest.fixture
def short_production_csv(tmp_path):
    path = tmp_path / "short.csv"
    pd.DataFrame({"timestamp_id": range(96), "solar_power_kw": 1.0}).to_csv(path, index=False)
    return path


def test_short_production_is_rejected(short_production_csv, minimal_consumption_csv):
    sim = PowerFlowSimulator(
        production_file=str(short_production_csv), consumption_file=str(minimal_consumption_csv)
    )
    with pytest.raises(ValueError, match="full year"):
        sim.load_and_align_data()


def test_short_production_stops_batch(short_production_csv, minimal_consumption_csv):
    analyzer = MultiScenarioAnalyzer(
        solar_range=[5],
        inverter_range=[5],
        battery_range=[0],
        production_file=str(short_production_csv),
        consumption_file=str(minimal_consumption_csv),
    )
    with pytest.raises(ValueError, match="full year"):
        analyzer.run_all_scenarios()


def test_short_production_stops_cli(
    short_production_csv, minimal_consumption_csv, tmp_path, monkeypatch
):
    from solar_battery_simulator import simulator

    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "solar-sim",
            f"--production-file={short_production_csv}",
            f"--consumption-file={minimal_consumption_csv}",
            f"--out-dir={out}",
        ],
    )
    with pytest.raises(SystemExit, match="Error: Production data must cover a full year"):
        simulator.main()
    assert not out.exists()


@pytest.mark.usefixtures("minimal_consumption_csv")
@pytest.mark.parametrize("tab", ["Single Scenario", "Batch"])
async def test_short_production_is_reported_in_the_gui(
    user, tab, short_production_csv, tmp_path, monkeypatch
):
    (tmp_path / "production.csv").write_bytes(short_production_csv.read_bytes())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gui, "_find_data_file", lambda name: str(tmp_path / name))

    await user.open("/")
    user.find(tab).click()
    user.find("Run Simulation" if tab == "Single Scenario" else "Run Analysis").click()
    await user.should_see("must cover a full year", retries=60)
