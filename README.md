# EV Energy and Thermal Monitoring

CIS 5450 final project. We use real-world telemetry from 7 electric vehicles (98M sensor readings, 2021–2023) to answer one question: **what drives an EV's energy use, battery temperature and charging, and can we predict them from the car's own data?**

**Everything is in one notebook: [`EV_Energy_and_Thermal_Monitoring.ipynb`](EV_Energy_and_Thermal_Monitoring.ipynb).**

## Research questions and results

| Part | Question | Models | Result (test set) |
| --- | --- | --- | --- |
| 1–2 · Data and EDA | How do we turn 98M raw readings into clean data, and what patterns should the models use? | DuckDB, pandas | 911,145 ten-second rows, 2,389 trips |
| 3 · RQ1 Energy use | After 5 minutes of a trip, how much battery will the rest use? | Mean → Lasso, Random Forest | Lasso MAE 4.84 vs 5.38 SOC %/100 km (10% better, p = 0.0002); outside temperature is the main driver |
| 4 · RQ2 Battery temperature | Can we forecast pack temperature 5 minutes ahead? | Persistence → Ridge, XGBoost, LSTM autoencoder | XGBoost MAE 0.32 vs 0.57 °C (44% better); fast driving heats the pack at the same outside temperature (p = 0.0015) |
| 5 · RQ3 Driving behaviour | What driving styles exist, and do they use different energy? | Speed bins → K-Means, PCA | 4 styles (silhouette 0.27 vs 0.14); energy differs only after removing temperature (p = 0.0002) |
| 6 · RQ4 Charging | When a car parks, will it be charged before its next trip? | Battery rule → Logistic regression, SVM | With planned departure: PR-AUC 0.66 vs 0.64, better in 4 of 5 future windows; parking time adds information (p ≤ 0.001) |

All four hypothesis tests pass the Bonferroni level (0.05 / 4 = 0.0125).

## Repository layout

```
EV-Energy-and-Thermal-Monitoring/
├── EV_Energy_and_Thermal_Monitoring.ipynb   # the project: download, cleaning, EDA, models, hypothesis tests
├── CIS_5450_Project_Difficulty_Topics.ipynb # difficulty topics: how and why each one is used
├── EV_Project_Overview.pdf                  # one-page summary of the story and models
├── figures/                                 # interactive plotly charts (open in a browser)
│   ├── eda_energy_landscape.html            # 3D: energy use vs outside temperature and speed (2.4)
│   └── rq3_energy_by_style.html             # energy vs temperature by driving style (5.4)
├── proposal/                                # project proposal (.pdf and LaTeX source)
├── requirements.txt
├── README.md
└── data/                                    # created by the notebook, never committed
    ├── raw/                                 #   original parquet files from Zenodo (~1.2 GB)
    └── processed/                           #   cleaned data (~30 MB) and saved LSTM results
```

## Running it

```bash
git clone https://github.com/sumit-kolpe/EV-Energy-and-Thermal-Monitoring.git
cd EV-Energy-and-Thermal-Monitoring
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Open `EV_Energy_and_Thermal_Monitoring.ipynb`, pick the `.venv` kernel and run all cells. The first run downloads the raw dataset from Zenodo (about 620 MB), builds `data/processed/` and trains the RQ2 LSTM, which takes a few minutes. Later runs reuse these files. To rebuild them, set `REBUILD_DATA = True` or `RETRAIN_LSTM = True` in section 1.1.

The `data/` folder is in `.gitignore`. To keep the raw download somewhere else (for example outside OneDrive), set `EV_RAW_DIR` before starting Jupyter: `$env:EV_RAW_DIR="C:\ev_raw"` in PowerShell, or `export EV_RAW_DIR=~/ev_raw` on macOS/Linux.

**Windows note:** if an import fails with "An Application Control policy has blocked this file", Windows Smart App Control is blocking a brand-new package build. Install the previous release instead, e.g. `pip install "pandas<3.1"`.

## Team

| Member | Main responsibility |
| --- | --- |
| Sumit Kolpe | Data loading, cleaning, EDA; energy use (RQ1) |
| Dee Xie | Battery temperature forecasting (RQ2); data cleaning, EDA |
| Hari Raman | Hypothesis testing; battery temperature forecasting (RQ2) |
| Aditya Bajoria | Driving styles (RQ3); hypothesis testing |
| Aditya Muppavarapu | Energy use (RQ1); driving styles (RQ3) |

## Data source and licence

TUMFTM Electric Vehicle UDS Dataset ([GitHub](https://github.com/TUMFTM/electric-vehicle-uds-dataset), [Zenodo record 17532823](https://zenodo.org/records/17532823)), licensed CC BY-NC 4.0.

M. Schreiber et al., "Lab-to-Field Gap in Battery Aging Studies: Mismatch of Operating Conditions between Laboratory Environments and Real-world Automotive Applications", *eTransportation* 27 (2026) 100518, [doi:10.1016/j.etran.2025.100518](https://doi.org/10.1016/j.etran.2025.100518).
