# Solar Battery Simulator

A Python tool for simulating and optimizing solar photovoltaic (PV) systems with battery energy storage. Analyzes electricity consumption data to model cost savings, ROI, and system sizing.

## Features

- **Power flow simulation** - 15-minute interval modeling of solar generation, battery charge/discharge, and grid interaction
- **Realistic equipment modeling** - Inverter clipping, battery C-rates, round-trip efficiency losses
- **Multi-scenario batch analysis** - Test hundreds of solar/battery/inverter combinations
- **Economic analysis** - ROI, NPV, payback periods with time-of-use pricing
- **Heating load modeling** - Simulate adding heat pump load to existing consumption
- **Slovenian tariff support** - 5-block network tariffs per user group from `cenikOmreznin.csv` (bundled in the package; a copy in `data/` overrides it) (or entered manually), OVE-SPTE fees, seasonal pricing ([details](#network-charges-2027))

## Windows: download and double-click

1. Download **[SolarBatterySimulator.exe](https://github.com/Migelo/solar-battery-simulator/releases/latest/download/SolarBatterySimulator.exe)**
   and put it in a folder of its own (e.g. `Documents\Solar Simulator`).
2. Double-click it. Windows may say *"Windows protected your PC"* because the app isn't
   code-signed: click **More info → Run anyway** (only needed the first time).
3. Your browser opens the simulator. The first start takes up to a minute; later starts are faster.
   Keep the black window open while you work; close it to stop the simulator.

Nothing needs to be installed. Put your production and consumption files in a `data` folder
next to the exe, or upload them in the browser. The simulator only accepts connections from
the same PC, so no firewall prompt appears and nobody else on your network can open it.

Running from source instead? Double-click `windows\start_windows.bat` (installs [uv](https://docs.astral.sh/uv/)
on first use).

## Installation

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/YOUR_USERNAME/solar-battery-simulator.git
cd solar-battery-simulator
```

## Quick Start

### Web GUI
```bash
uv run solar-gui   # http://localhost:8080
```
Or with Docker: `docker compose up --build` (input files in `data/`).

### Single Scenario
```bash
uv run solar-sim --solar-power 15 --battery-capacity 20
```

### Batch Analysis
```bash
uv run solar-sim --batch-mode \
  --solar-range 10,15,20 \
  --battery-range 0,10,20 \
  --inverter-range 8,10,15
```

### With Heating Load
Model adding a heat pump (e.g., 4000 kWh/season):
```bash
uv run solar-sim --batch-mode \
  --solar-range 10,15,20 \
  --battery-range 10,20 \
  --add-heating-load --heating-kwh 4000
```

## Input Data

Requires two input files. Each may be **CSV, XLSX/XLSM or legacy XLS** (Excel files are read from the first sheet). Pass them to the CLI with `--production-file` / `--consumption-file`, or upload them in the GUI. Both default to `data/production.csv` / `data/consumption.csv` (sample files for the site are committed there).

**Project files.** In the GUI, *Batch Presets → Save to file* writes everything into one file: all settings, the production and consumption data, the network tariffs and the market prices in use. *Load file* restores it on any computer. The file contains your consumption data, so share it accordingly.

**production.csv** - Solar generation data
```csv
timestamp_id,solar_power_kw
1,0.0
2,1.5
3,4.2
```

A full-year profile: one row per 15 minutes starting **1 January 00:00 in CET standard time** (UTC+1, no daylight saving), at least 35040 rows (35136 for a leap year); shorter files are rejected. The first column is not used for alignment. Each consumption interval gets the production of the same month, day and time of day (summer time is converted to CET; 29 February reuses 28 February if the profile has none), so the consumption data may start in any month. Of consumption longer than a year only the latest 12 months are used.

**consumption.csv** - Electricity consumption
```csv
Time,Energy (kWh),Power (kW)
1. 1. 2024 00:15:00,0.45,1.8
1. 1. 2024 00:30:00,0.52,2.1
```

The consumption file can also be the **smart-meter 15-minute export** from the distribution portal, as downloaded (CSV or XLSX). It is detected by its header; `Časovna značka`, `Energija A+` (kWh), and `P+ Prejeta delovna moč` (kW, optional) are used and other columns (including `Blok`) are ignored:
```csv
Merilno mesto,GSRN MM,Časovna značka,Leto,Mesec,Energija A+,Energija A-,...,P+ Prejeta delovna moč,...,Blok,...
7-000000,000000000000000000,2025-01-01T00:15,2025,1,0.1130,0.0000,...,0.4520,...,4,...
```

CSV files may be comma-, semicolon- or tab-separated (semicolon files use decimal commas) and UTF-8 or Windows-1250 encoded. Missing values or unparseable timestamps stop the run with an error naming the column and row.

### Network charges (2027)

The defaults are the Slovenian network charges (omrežnina) for 2027, excluding VAT:
[AGEN-RS tariff sheet](https://www.agen-rs.si/documents/10926/32579/Tarifne+postavke+omre%C5%BEnine+za+leto+2027/ada22691-c550-4c47-9f34-4ea1c1032773),
user group 0 (households) unless `--tariff-group` says otherwise.

**Time blocks** are computed from the timestamps (the local time each 15-minute interval starts),
with the [schedule in force from 1 January 2027](https://www.agen-rs.si/documents/10926/554036/Sprejeti%20akt_20251006),
whatever year the data is from. The high season is November–February; work-free days are
weekends and Slovenian public holidays. A block column in the consumption file is ignored.

| Hours | High season, workday | High season, work-free | Low season, workday | Low season, work-free |
|---|---|---|---|---|
| 06–12, 17–20 | 1 | 3 | 3 | 4 |
| 12–17 | 2 | 4 | 4 | 5 |
| 20–22 | 2 | 3 | 3 | 4 |
| 22–06 | 3 | 4 | 5 | 5 |

**Power charge**: the highest simulated 15-minute power of each block (never lower than that of
the block before it), times the rate, for the months the block occurs: blocks 1 and 2 four
months, 3 and 4 twelve, 5 eight. Block 1 is billed at its reduced 2027 rates (January–February
and November–December). Agreed-power billing, excess-power charges and VAT are not modelled,
and neither is the 2027 rule that drops the 06:00–07:00 peaks of winter 2025/26 from the
block 1 agreed power.

**Tariff file**: `cenikOmreznin.csv` has one row per user group and block. The two
`januar-februar` / `november-december` columns are optional and filled for block 1 only; a file
without them applies the block's one power rate all season. In manual mode,
`--power-fee-block1` covers the whole high season unless `--power-fee-block1-jan-feb` /
`--power-fee-block1-nov-dec` are given.

**OVE-SPTE contribution**: charged per kW by default, as `(4 × block 1 power + 8 × block 2
power) × --ove-spte-fee`. `--ove-spte-per-kwh` (GUI switch, off by default) instead charges
every kWh taken from the grid at `--ove-spte-kwh-fee` (0.0037 €/kWh). This follows a **draft**
2027 decree that has **not been adopted**.

**Levies per kWh taken from the grid** (excluding VAT, rates as of December 2026):

| Levy | Option | Default (€/kWh) |
|---|---|---|
| Excise duty ([trošarina](https://www.fu.gov.si/fileadmin/Internet/Davki_in_druge_dajatve/Podrocja/Trosarine/Opis/Obracunavanje_trosarine_za_elektricno_energijo.docx)) | `--excise-fee` | 0.00153 |
| Energy efficiency ([prispevek URE](https://www.energetika-portal.si/podrocja/energetika/prihranki-energije/prispevek-za-energetsko-ucinkovitost/)) | `--energy-efficiency-fee` | 0.0008 |
| Market operator ([operater trga](https://pisrs.si/pregledPredpisa?id=URED6120)) | `--market-operator-fee` | 0.00013 |

Set the excise duty to 0 if your electricity prices already include it; above 10,000 MWh/year it
is 0.0009. An increase of the energy efficiency contribution to 0.0012 has been
[proposed](https://www.energetika-portal.si/nc/novica/n/javna-obravnava-predloga-spremembe-uredbe-o-zagotavljanju-prihrankov-energije/).
Self-consumed solar and exports pay no levies; excise on production above 2 MW and the net
billing of samooskrba are not modelled.

### Export prices (optional)

Exported energy is paid either a **fixed price** (default, `--export-price` €/kWh) or **market prices** (`--export-pricing market`, or *Export pricing → Market price* in the GUI): the Slovenian day-ahead price of each interval, taken from the rolling cache of the **last 365 days** and matched to the consumption by month/day/time of day — whatever year the consumption data is from.

**Rolling 1-year price cache (default source).** `solar-price-cache` (`price_cache.py`) keeps the last 365 days of SI day-ahead prices in `data/price_cache/` (one CSV per month plus a combined `export_prices.csv`), downloaded from the free [Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE, CC BY 4.0, data: Bundesnetzagentur | SMARD.de) — the same SIPX price HUPX publishes. Finished months are downloaded once and kept, the current month is refreshed (including tomorrow's prices once published), months older than the window are deleted, and a failed download keeps the existing cache.
- GUI: refreshed at startup and every 6 hours; used when *Export pricing → Market price (SI day-ahead, last 365 days)* is selected. An uploaded price file takes precedence.
- CLI: `--export-pricing market` updates the cache and uses it; `uv run solar-price-cache` only updates it.
- Docker: the cache lives in the mounted `data/` directory, so it survives restarts.

**Export fee.** `--export-fee` (GUI: *Export fee*, €/MWh, default 0) is deducted from every exported MWh in both fixed and market pricing — e.g. a supplier's margin on spot prices.

**Own price file.** `--export-price-file` (overrides `--export-price` and the cache), or upload it in the GUI. Own files are matched by exact timestamp when they cover the consumption dates, otherwise by month/day/time.

Accepted price files (CSV/XLSX/XLS):
- the **HUPX Labs download** of *Day-Ahead Market → Aggregated trading data* as-is — 60-min MTU (`Delivery day, Hour, Price, …`, until 30 Sep 2025) or 15-min MTU (`Delivery day, Quarter hour, Price, …`, from 1 Oct 2025), price in €/MWh. The repeated DST hour (`9B`–`12B`) is averaged; a `Region` column, if present, is filtered to SI.
- a generic `timestamp,price` file: timestamp = interval start (local time), 15- or 60-min steps, price in €/MWh unless the header contains `kwh`.

Each interval's export is paid that interval's price (negative prices reduce revenue). If the prices are from another year than the consumption data they are matched by month/day/time of day; up to 1% of intervals (leap day, DST hour) are gap-filled, otherwise the run stops — the file must cover a full year.

`solar-hupx-prices` downloads prices from the public HUPX API (without signing in only about the last two months are served):
```bash
uv run solar-hupx-prices --start 2026-10-01 --end 2026-10-31 --out data/export_prices.csv
```

## Output

All CLI result files go into `--out-dir` (default `outputs/run-YYYYMMDD-HHMMSS`,
local time). The directory is created with parents; if it already holds files the
run stops unless `--overwrite` is given. Every written path is printed at the end.

```bash
uv run solar-sim --solar-power 400 --battery-capacity 250 --out-dir /tmp/smoke-out
```

### Single Mode
- `power_flow_simulation_results.csv` - Detailed 15-minute interval data
- `system_summary.csv` - System configuration and annual totals

### Batch Mode
- `multi_scenario_comparison.csv` - Ranked scenario results
- `multi_scenario_comprehensive_results.csv` - Full dataset
- Heatmap visualizations (savings, ROI, self-sufficiency, NPV)

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--solar-power` | 400 | Solar panel capacity (kW) |
| `--inverter-power` | 300 | Inverter AC output limit (kW) |
| `--battery-capacity` | 250 | Battery storage (kWh) |
| `--battery-c-rate` | 0.5 | Charge/discharge rate |
| `--battery-efficiency` | 0.9 | Round-trip efficiency |
| `--peak-price` | 0.147 | Peak electricity (€/kWh) |
| `--off-peak-price` | 0.107 | Off-peak electricity (€/kWh) |
| `--export-price` | 0.01 | Fixed export price (€/kWh) |
| `--export-price-file` | – | Market export prices (HUPX download or `timestamp,price`) |
| `--export-fee` | 0 | Fee deducted per exported MWh (€/MWh), fixed or market pricing |
| `--export-pricing` | fixed | `fixed` or `market` (last-365-days SI day-ahead cache) |
| `--tariff-group` | 0 | Network tariff user group, or `manual` |
| `--ove-spte-fee` | 3.44078 | OVE-SPTE per kW (€/kW/month) |
| `--ove-spte-per-kwh` | off | Draft (not adopted) per-kWh OVE-SPTE instead |
| `--excise-fee` | 0.00153 | Excise duty (€/kWh from the grid) |
| `--energy-efficiency-fee` | 0.0008 | Energy efficiency contribution (€/kWh from the grid) |
| `--market-operator-fee` | 0.00013 | Market operator contribution (€/kWh from the grid) |

See `uv run solar-sim --help` for all options.

## Architecture

```
src/solar_battery_simulator/
├── gui.py            # NiceGUI web app (solar-gui)
├── simulator.py      # simulation engine + CLI (solar-sim)
├── data_readers.py   # CSV / Excel input parsing, network tariffs
├── time_blocks.py    # tariff time blocks from timestamps, work-free days
├── price_cache.py    # rolling SI day-ahead price cache (solar-price-cache)
├── hupx_prices.py    # HUPX price fetcher (solar-hupx-prices)
└── cenikOmreznin.csv # default network tariffs
data/                 # input files (samples committed; price_cache/ gitignored)
windows/              # exe build (PyInstaller) and start_windows.bat launcher
docs/HOW_TO_USE.md    # CLI examples
tests/

simulator.py
├── PowerFlowSimulator      # Single scenario simulation
│   ├── load_and_align_data()
│   ├── apply_heating_load()
│   ├── scale_solar_generation()
│   ├── simulate_power_flows()
│   └── calculate_costs_and_savings()
│
└── MultiScenarioAnalyzer   # Batch analysis
    ├── generate_scenarios()
    ├── run_all_scenarios()
    ├── create_*_heatmap()
    └── optimize_npv_differential_evolution()
```

## License

MIT

## Contributing

Pull requests welcome. Please add tests for new features.
