import pandas as pd
import pytest

from solar_battery_simulator.data_readers import (
    trim_consumption_to_one_year,
    trim_production_to_one_year,
)
from solar_battery_simulator.simulator import MultiScenarioAnalyzer


def _consumption(start: str, end: str) -> pd.DataFrame:
    """15-min rows labelled by interval end, covering [start, end)."""
    labels = pd.date_range(start, end, freq="15min", inclusive="right")
    return pd.DataFrame({"datetime": labels})


@pytest.mark.parametrize(
    ("start", "end"), [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01")]
)
def test_one_calendar_year_is_kept_whole(start, end):
    df = _consumption(start, end)
    kept, warning = trim_consumption_to_one_year(df)
    assert len(kept) == len(df)
    assert warning is None


def test_longer_consumption_keeps_latest_year():
    kept, warning = trim_consumption_to_one_year(_consumption("2023-09-01", "2025-09-02"))
    assert kept["datetime"].min() == pd.Timestamp("2024-09-02 00:15")
    assert kept["datetime"].max() == pd.Timestamp("2025-09-02 00:00")
    assert "latest 12 months" in warning


def test_longer_production_keeps_first_year():
    df = pd.DataFrame({"solar_power_kw": range(2 * 365 * 96)})
    kept, warning = trim_production_to_one_year(df)
    assert len(kept) == 365 * 96
    assert "first 365 days" in warning
    assert trim_production_to_one_year(df.iloc[: 366 * 96])[1] is None


def test_batch_reports_the_trim(tmp_path, capsys):
    rows = 367 * 96
    labels = pd.date_range("2023-01-01", periods=rows + 1, freq="15min")[1:]
    pd.DataFrame(
        {
            "datetime": labels.strftime("%d. %m. %Y %H:%M:%S"),
            "energy_kwh": 0.5,
            "power_kw": 2.0,
            "transmission_block": 3,
            "extra": "",
        }
    ).to_csv(tmp_path / "consumption.csv", index=False)
    pd.DataFrame({"timestamp_id": range(rows), "solar_power_kw": 1.0}).to_csv(
        tmp_path / "production.csv", index=False
    )
    analyzer = MultiScenarioAnalyzer(
        solar_range=[5],
        inverter_range=[5],
        battery_range=[0],
        production_file=str(tmp_path / "production.csv"),
        consumption_file=str(tmp_path / "consumption.csv"),
    )

    analyzer.run_all_scenarios()

    assert analyzer.results[0]["annual_consumption"] == 365 * 96 * 0.5
    assert len(analyzer.input_warnings) == 2
    assert "only the latest 12 months" in capsys.readouterr().out
