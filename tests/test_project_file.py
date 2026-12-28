"""Standalone project files: settings plus every input file a run reads."""

import asyncio
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import write_full_year_production
from nicegui import ui
from nicegui.elements.upload_files import SmallFileUpload

from solar_battery_simulator import gui
from solar_battery_simulator.data_readers import BUNDLED_TARIFF_FILE, NETWORK_TARIFF_FILE

BUNDLED_RATE = "0;1;3,23942;0,02174"


def _write_inputs(folder, *, solar: float, load: float, price: float, rate: str) -> None:
    """A computer's ``data/`` folder: a full year of PV, four January days of consumption."""
    data = folder / "data"
    (data / "price_cache").mkdir(parents=True)
    hours = np.arange(96) / 4
    write_full_year_production(
        data / "production.csv", solar * np.clip(np.sin((hours - 6) * np.pi / 12), 0, None)
    )
    times = pd.date_range("2024-01-15 00:15", periods=4 * 96, freq="15min")
    pd.DataFrame(
        {
            "datetime": times.strftime("%d. %m. %Y %H:%M:%S"),
            "energy_kwh": load,
            "power_kw": 4 * load,
        }
    ).to_csv(data / "consumption.csv", index=False)
    hourly = pd.date_range("2026-01-01", "2026-01-31 23:00", freq="h")
    pd.DataFrame({"timestamp": hourly, "price_eur_mwh": price + hourly.hour}).to_csv(
        data / "price_cache" / "export_prices.csv", index=False
    )
    text = BUNDLED_TARIFF_FILE.read_text(encoding="utf-8-sig")
    assert BUNDLED_RATE in text
    (data / NETWORK_TARIFF_FILE).write_text(text.replace(BUNDLED_RATE, rate), encoding="utf-8")


@pytest.fixture
def computers(tmp_path):
    """The computer a project is saved on, an empty one, and one with other data."""
    _write_inputs(tmp_path / "home", solar=600, load=5, price=80, rate="0;1;9,5;0,5")
    (tmp_path / "empty").mkdir()
    _write_inputs(tmp_path / "other", solar=300, load=9, price=20, rate="0;1;1,5;0,1")
    shutil.copy(
        tmp_path / "other/data/price_cache/export_prices.csv",
        tmp_path / "other/data/export_prices.csv",
    )
    return tmp_path


def _input(user, label: str):
    return next(
        w
        for w in user.client.layout.descendants()
        if isinstance(w, ui.number | ui.select | ui.upload) and w.props.get("label") == label
    )


def _labels(user) -> dict[int, str]:
    return {w.id: w.text for w in user.client.layout.descendants() if isinstance(w, ui.label)}


def _texts(user) -> list[str]:
    return list(_labels(user).values())


async def _run(user) -> list[str]:
    """Everything the Single Scenario run prints on the page."""
    user.find(kind=ui.tabs).elements.pop().value = gui.SINGLE_TAB
    before = _labels(user)
    user.find("Run Simulation").click()
    spinners = [w for w in user.client.layout.descendants() if isinstance(w, ui.spinner)]
    for _ in range(300):
        await asyncio.sleep(0.05)
        if len(_labels(user)) > len(before) and not any(s.visible for s in spinners):
            break
    results = [text for id_, text in _labels(user).items() if id_ not in before]
    user.find(kind=ui.tabs).elements.pop().value = gui.BATCH_TAB
    return results


async def _save(user) -> bytes:
    user.find("Save to file").click()
    return (await user.download.next(timeout=10)).content


async def _load(user, raw: bytes) -> None:
    await _input(user, "Load file").handle_uploads(
        [SmallFileUpload("p.json", "application/json", raw)]
    )
    for _ in range(100):
        await asyncio.sleep(0.05)
        if any("loaded from file" in m or "Damaged" in m for m in user.notify.messages):
            return
    raise AssertionError(user.notify.messages)


@pytest.mark.parametrize("target", ["empty", "other"])
async def test_project_gives_the_same_results_on_another_computer(
    user, computers, monkeypatch, target
):
    monkeypatch.chdir(computers / "home")
    await user.open("/")
    _input(user, "Network tariff").value = "0"
    _input(user, "Export pricing").value = gui.EXPORT_MODE_MARKET
    expected = await _run(user)
    assert any("€" in text for text in expected), expected
    raw = await _save(user)

    monkeypatch.chdir(computers / target)
    await user.open("/")
    if target == "other":
        assert await _run(user) != expected  # its own data give another result
        await user.open("/")
    await _load(user, raw)
    assert _input(user, "Network tariff").value == "0"
    assert _input(user, "Block 1").value == 0.5
    assert "production: found (production.csv)" in _texts(user)
    assert "consumption: found (consumption.csv)" in _texts(user)
    assert "export_prices: saved market prices from the project file" in _texts(user)
    assert await _run(user) == expected


async def test_saving_without_data_files_warns(user, computers, monkeypatch):
    monkeypatch.chdir(computers / "empty")
    await user.open("/")
    raw = await _save(user)
    assert set(json.loads(raw)["files"]) == {"cenikOmreznin"}
    assert any("Saved without production, consumption" in m for m in user.notify.messages)


async def test_damaged_project_changes_nothing(user, computers, monkeypatch):
    monkeypatch.chdir(computers / "home")
    await user.open("/")
    data = json.loads(await _save(user))
    data["params"]["peak_price"] = 9.0
    data["files"]["production"]["gzip_base64"] = "AAAA"
    await _load(user, json.dumps(data).encode())
    assert _input(user, "Peak price").value == gui.DEFAULTS["peak_price"]
    assert "production: found" in _texts(user)  # still the file in data/


class TestFiles:
    @pytest.fixture(autouse=True)
    def upload_dir(self, tmp_path, monkeypatch):
        folder = tmp_path / "uploads"
        folder.mkdir()
        monkeypatch.setattr(gui, "_upload_dir", folder)
        monkeypatch.setattr(gui, "_upload_names", {})
        monkeypatch.chdir(tmp_path)
        return folder

    def test_uploads_keep_content_name_and_format(self, upload_dir):
        (upload_dir / "consumption.xlsx").write_bytes(b"\x00excel")
        gui._upload_names["consumption"] = "Moj-Elektro.XLSX"
        files, missing = gui.collect_project_files(dict(gui.DEFAULTS))
        assert missing == ["production"]
        _, _, loaded = gui.loads_project(gui.dumps_project(dict(gui.DEFAULTS), "p", files))
        assert loaded == files

        (upload_dir / "consumption.csv").write_text("an earlier upload that would win")
        (upload_dir / "production.csv").write_text("not part of the project")
        gui.install_project_files(loaded)
        found = gui._find_data_file("consumption.csv")
        assert found == str(upload_dir / "consumption.xlsx")
        assert (upload_dir / "consumption.xlsx").read_bytes() == b"\x00excel"
        assert gui._display_name(found) == "Moj-Elektro.XLSX"
        assert not (upload_dir / "production.csv").exists()

    def test_own_price_file_stays_an_own_price_file(self, upload_dir):
        """Own prices match by exact time, cached ones by calendar day."""
        market = {**gui.DEFAULTS, "export_price_mode": gui.EXPORT_MODE_MARKET}
        (upload_dir / "export_prices.csv").write_text("own")
        files, _ = gui.collect_project_files(market)
        assert "export_prices" in files and "market_prices" not in files
        gui.install_project_files(files)
        assert gui._export_prices(market) == (
            str(upload_dir / "export_prices.csv"),
            gui.ALIGN_AUTO,
        )

    def test_settings_only_file_has_no_files(self):
        raw = gui.dumps_batch_preset(dict(gui.DEFAULTS), "old")
        assert gui.loads_project(raw)[2] is None

    @pytest.mark.parametrize(
        "entry", [None, {}, {"name": "a.csv"}, {"name": "../a.exe", "gzip_base64": ""}]
    )
    def test_bad_file_entries_are_rejected(self, entry):
        data = json.loads(gui.dumps_project(dict(gui.DEFAULTS), "p", {}))
        data["files"]["production"] = entry
        with pytest.raises(ValueError, match="production file"):
            gui.loads_project(json.dumps(data))
