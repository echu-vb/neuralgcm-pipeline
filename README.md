# NeuralGCM Extreme Precipitation Pipeline

**An automated weather-risk pipeline that checks how unusual a 6-day rainfall forecast is compared to a city's historical climate—built with Google Research's [NeuralGCM](https://github.com/google-research/neuralgcm) model.**

Instead of only predicting *"it will rain 120 mm,"* this tool answers a more actionable question: **"Is that a typical storm for this city, or a once-in-50-year extreme?"**

---

## How It Works (In Plain English)

1. **Downloads a baseline climate for each city**  
   Using NeuralGCM's own 20-year historical climate simulations (called *AMIP runs*), the pipeline builds a record of each city's worst annual 1-day, 3-day, and 5-day rainstorms.  
   *Why use the model's own history instead of rain gauges?* Every weather model has slight quirks in how it represents rainfall. Comparing NeuralGCM's forecast against NeuralGCM's own historical baseline avoids "apples-to-oranges" bias.

2. **Runs an ensemble of forecasts (multiple possible futures)**  
   Starting from real global weather conditions ([ERA5 reanalysis](https://cds.climate.copernicus.eu/)), the pipeline runs **10 slightly different versions** of a 6-day forecast (`ENSEMBLE_SIZE = 10`). This captures forecast uncertainty and shows both the average expectation and the worst-case spread.

3. **Rates how extreme the forecast is ("1-in-X-year event")**  
   By fitting a statistical extreme-value curve (a *GEV distribution*) to each city's annual storm records, the pipeline converts predicted rainfall totals into a **percentile** and an **implied return period** (for example, a 1-in-14-year or 1-in-83-year storm), then flags how many ensemble members cross the 10-year extreme threshold.

4. **Backtests against real historic floods**  
   To verify the model works on real-world disasters, the pipeline also re-runs forecasts initialized a few days before major documented floods and checks whether the ensemble successfully signaled an extreme event ahead of time.

---

## Default Locations & Historical Backtests

Out of the box, `pipeline.py` evaluates **5 cities** and **3 major historical flood events**:

| Category | Configured Targets |
| :--- | :--- |
| **Forecast Cities (`LOCATIONS`)** | Houston, Tampa, Abbotsford, Raleigh, Baton Rouge |
| **Backtest Events (`BACKTEST_EVENTS`)** | Hurricane Harvey (Houston, init `2017-08-23`), 2016 Louisiana Floods (Baton Rouge, init `2016-08-10`), Nov 2021 Pacific NW Floods (Abbotsford, init `2021-11-12`) |
| **Rainfall Windows** | 1-day, 3-day, and 5-day rolling totals (`[1, 3, 5]`) |

For example, in the included backtest results (`output/backtest_summary.csv`), initializing the model before the **2016 Louisiana Floods** produced an average 5-day return period of **~83 years** in Baton Rouge, with **80% of ensemble members** exceeding the 10-year extreme threshold.

---

## Project Structure

```text
neuralgcm-pipeline/
├── main.py                  # Entry point: loads model, builds climatology, runs forecast + backtests, saves CSVs
├── pipeline.py              # Core logic: ERA5 loading/caching, NeuralGCM rollout, GEV statistics, plotting helpers
├── Dockerfile               # Container definition with Python 3.12 and pinned scientific/GPU dependencies
├── requirements.txt         # Direct Python dependencies (JAX CUDA12, NeuralGCM, xarray, SciPy, etc.)
├── requirements.lock.txt    # Exact frozen package versions for reproducibility
├── output/                  # Sample outputs & cached climatology (.csv and .nc)
└── Write Up.pdf             # Full project write-up covering methodology, limitations, and findings
```

---

## Requirements

* **Hardware:** An **NVIDIA GPU** is strongly recommended (tested on an **NVIDIA GeForce GTX 1660**). Running NeuralGCM on a CPU is orders of magnitude slower and not practical for multi-member ensembles.
* **Software:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) with NVIDIA GPU support.
* **Windows Users:** Ensure **Windows Subsystem for Linux (WSL)** and **Virtual Machine Platform** are enabled:
  1. Open the Start menu and search for **"Turn Windows features on or off"**.
  2. Check both **Windows Subsystem for Linux** and **Virtual Machine Platform**.
  3. Restart your computer if prompted.

---

## Quick Start (Docker)

### 1. Pull and run the pre-built image

```bash
docker pull echuvb/neuralgcm-final
docker run --gpus all -v ${PWD}/output:/app/output echuvb/neuralgcm-final
```

### 2. Or build locally from this repository

If you edit `pipeline.py` (for example, to add your own cities or dates), rebuild the image first:

```bash
docker build -t neuralgcm-pipeline .
docker run --gpus all -v ${PWD}/output:/app/output neuralgcm-pipeline
```

Once finished, two summary spreadsheets will appear in your `output/` folder:
* `output/forecast_summary.csv` — Ensemble forecast results for every city in `LOCATIONS`
* `output/backtest_summary.csv` — Ensemble backtest results for every event in `BACKTEST_EVENTS`

*(The first run also creates `output/climatology_annual_max_cache.nc` so future runs skip re-downloading the 20-year climate archive. Delete that cache file if you change `LOCATIONS` or `ACCUMULATION_WINDOWS_DAYS`.)*

---

## Customizing the Pipeline

All user settings live at the top of `pipeline.py` under `# ============================== CONFIG`:

* `LOCATIONS` — Dictionary of `"CityName": (latitude, longitude)` pairs.
* `BACKTEST_EVENTS` — Historical events to test (`name`, `location`, `init_date`, `forecast_days`). Make sure each event's `location` also exists in `LOCATIONS`.
* `FORECAST_START` & `FORECAST_DAYS` — Target initialization date (`YYYY-MM-DD`) and forecast length (default `6` days). *Note: ERA5 reanalysis data typically lags behind the present by days to weeks; choose a date at least ~1 month in the past if ERA5 returns missing values.*
* `ENSEMBLE_SIZE` — Number of randomized forecast runs per event (default `10`).
* `ACCUMULATION_WINDOWS_DAYS` — Multi-day rainfall totals to evaluate (default `[1, 3, 5]`).

---

## Reading the Output CSVs

| Column | Meaning |
| :--- | :--- |
| `location` | City name from `LOCATIONS` |
| `window_days` | Rainfall accumulation window (`1`, `3`, or `5` days) |
| `forecast_peak_precip_mm_mean` / `_min` / `_max` | Average, lowest, and highest peak rainfall (in mm) across the ensemble members |
| `gev_return_period_years_mean` / `_min` / `_max` | Average, lowest, and highest implied return period in years (higher = rarer storm) |
| `pct_members_above_10yr_return` | Percentage of ensemble members predicting at least a 1-in-10-year storm |

---

## Performance & Runtime Impact

* **Before optimization (baseline):** Running the full pipeline (1 live forecast + 3 historical backtests, 10 ensemble members each = 40 rollouts total) took **2 hr 28 min (`8,880 s`)** on an **NVIDIA GeForce GTX 1660**—an average of **~37 min (`2,220 s`) per 10-member event**—because every ensemble member re-downloaded and regridded the global ERA5 weather slice from scratch.
* **After optimization (ERA5 initial-condition caching):** `pipeline.py` now caches the prepared ERA5 slice and regridder once per initialization date (`prepare_forecast_inputs`), so ensemble members 2–10 reuse the same starting conditions and only run model inference (`encode` + `unroll`).
* **Measured GPU benchmark (same GTX 1660, using the optimized caching architecture):**
  * **Per 10-member event:** **`~2,220 s` → `354.32 s` (`5 min 54 s`)** — an **84.0% reduction in runtime** (**6.27× faster**).
  * **Single-event run vs. original 4-event full run:** **`8,880 s` → `354.32 s`** — a **96.0% reduction in total wall-clock time** (**25.06× faster**), reflecting both the per-event optimization and running 1 event (10 rollouts) instead of 4 (40 rollouts).
  * *(Note: The `354.32 s` benchmark was measured on the companion `alert` GPU container on the same GTX 1660, which pairs ERA5 caching with a persistent XLA GPU compilation cache; this repository applies the ERA5 initial-condition caching directly in `pipeline.py`.)*
* **Data access:** The NeuralGCM model checkpoint (`v1_precip/stochastic_precip_2_8_deg.pkl`), the AMIP climate archive, and ERA5 initial conditions are all streamed automatically from public Google Cloud Storage buckets—no API keys or credentials are required.
