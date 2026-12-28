"""Save to file / Load file through the real page: no sidebar input may be lost."""

import asyncio
import json

import pytest
from nicegui import ui
from nicegui.elements.upload_files import SmallFileUpload

from solar_battery_simulator import gui
from solar_battery_simulator.data_readers import BUNDLED_TARIFF_FILE, NETWORK_TARIFF_FILE

NOT_SETTINGS = {"Preset name", "Saved in this browser", "Dark mode"}


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    """Own cwd, so ``data/`` can hold a tariff file of the test's choice."""
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _label(widget) -> str:
    return widget.props.get("label") or getattr(widget, "text", "") or ""


def _widgets(user) -> list:
    """Every setting on the page, found in the page itself, not in the ``inputs`` dict."""
    kinds = (ui.number, ui.input, ui.select, ui.switch)
    return [
        w
        for w in user.client.layout.descendants()
        if isinstance(w, kinds) and _label(w) not in NOT_SETTINGS
    ]


def _values(user) -> list:
    return [(_label(w), w.value) for w in _widgets(user)]


def _without_group(user) -> list:
    return [(label, value) for label, value in _values(user) if label != "Network tariff"]


def _tariff_select(user):
    return next(w for w in _widgets(user) if _label(w) == "Network tariff")


def _change_everything(user) -> None:
    _tariff_select(user).value = gui.TARIFF_MANUAL  # makes the block rates editable
    for i, w in enumerate(_widgets(user)):
        if w is _tariff_select(user):
            continue
        if isinstance(w, ui.switch):
            w.value = not w.value
        elif isinstance(w, ui.select):
            w.value = next(option for option in w.options if option != w.value)
        elif isinstance(w, ui.number):
            w.value = w.value + 1 + i / 1000 if w.precision is None else w.value + 7
        else:
            w.value = f"{i},{i + 1}"


async def _save(user) -> bytes:
    user.find("Save to file").click()
    return (await user.download.next()).content


async def _load(user, raw: bytes) -> None:
    upload = next(u for u in user.find(ui.upload).elements if _label(u) == "Load file")
    await upload.handle_uploads([SmallFileUpload("p.json", "application/json", raw)])
    await asyncio.sleep(0.1)


def _write_tariffs(workdir, old: str, new: str) -> None:
    text = BUNDLED_TARIFF_FILE.read_text(encoding="utf-8-sig")
    assert old in text
    (workdir / "data" / NETWORK_TARIFF_FILE).write_text(text.replace(old, new), encoding="utf-8")


def _settings_only(raw: bytes) -> bytes:
    """The file as saved before projects carried their data files."""
    data = json.loads(raw)
    del data["files"]
    return json.dumps(data).encode()


async def test_every_input_survives_save_and_load(user, workdir):
    # market prices get selected: cached ones, so that nothing is downloaded
    (workdir / "data" / "export_prices.csv").write_text("timestamp,price_eur_mwh\n")
    await user.open("/")
    defaults = _values(user)
    _change_everything(user)
    changed = _values(user)
    unchanged = [a for a, b in zip(defaults, changed, strict=True) if a == b]
    assert not unchanged  # otherwise a lost value would go unnoticed

    raw = await _save(user)
    user.find("Reset defaults").click()
    assert _values(user) == defaults
    await _load(user, raw)
    assert _values(user) == changed


async def test_file_holds_every_setting(user):
    await user.open("/")
    saved = json.loads(await _save(user))["params"]
    assert set(saved) == set(gui.PRESET_KEYS)
    assert None not in saved.values()


async def test_group_with_unchanged_rates_stays_selected(user):
    await user.open("/")
    _tariff_select(user).value = "3"
    before = _values(user)
    raw = await _save(user)
    user.find("Reset defaults").click()
    await _load(user, raw)
    assert _values(user) == before


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("0;1;3,23942;0,02174", "0;1;9,5;0,5", id="other-rates"),
        pytest.param("\n0;", "\n77;", id="group-missing-here"),
    ],
)
async def test_saved_block_rates_win_over_the_tariff_file(user, workdir, old, new):
    """A settings-only file, loaded where other tariffs are installed than it was saved with."""
    await user.open("/")
    _tariff_select(user).value = "0"
    before = _without_group(user)
    raw = _settings_only(await _save(user))

    _write_tariffs(workdir, old, new)
    await user.open("/")
    await _load(user, raw)
    assert _tariff_select(user).value == gui.TARIFF_MANUAL
    assert _without_group(user) == before
    assert any("saved block rates" in message for message in user.notify.messages)


async def test_browser_preset_keeps_saved_block_rates(user, workdir):
    await user.open("/")
    _tariff_select(user).value = "0"
    before = _without_group(user)
    name = next(w for w in user.find(ui.input).elements if _label(w) == "Preset name")
    name.value = "mine"
    user.find(kind=ui.button, content="Save").click()  # the first match: save in the browser

    _write_tariffs(workdir, "0;1;3,23942;0,02174", "0;1;9,5;0,5")
    await user.open("/")
    assert _without_group(user) != before  # the sidebar itself follows the tariff file
    saved = next(w for w in user.find(ui.select).elements if _label(w) == "Saved in this browser")
    saved.value = "mine"
    user.find(kind=ui.button, content="Load").click()
    assert _tariff_select(user).value == gui.TARIFF_MANUAL
    assert _without_group(user) == before


def test_preset_with_some_rates_keeps_them():
    preset, notice = gui.keep_saved_rates({"tariff_group": "0", "pf1": 3.75969})
    assert notice
    assert preset["tariff_group"] == gui.TARIFF_MANUAL
    assert preset["pf1"] == 3.75969
    assert preset["pf2"] == 1.86803  # not in the preset: from the tariff file


def test_preset_with_former_reduced_block1_rates_loads():
    params = {"tariff_group": "0", "pf1": 3.23942, "pf1_jan_feb": 2.26759, "pf1_nov_dec": 2.91547}
    _, preset = gui.parse_batch_preset({"params": params})
    assert preset == {"tariff_group": "0", "pf1": 3.23942}
    assert gui.keep_saved_rates(preset) == (preset, None)


@pytest.mark.parametrize("preset", [{"tariff_group": "0"}, {"tb1": 0.5}, {"peak_price": 0.2}])
def test_preset_without_group_rates_is_unchanged(preset):
    assert gui.keep_saved_rates(preset) == (preset, None)
