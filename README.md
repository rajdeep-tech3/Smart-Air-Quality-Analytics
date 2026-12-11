# Smart Air Quality & Pollution Analytics System Using Python and Machine Learning

An end-to-end data science project: clean air-quality and weather data for Indian cities, explore it, train
machine-learning models to estimate **next-day PM2.5**, and explore everything in an interactive **Streamlit** dashboard.

> **Honesty note:** the bundled sample dataset is **SYNTHETIC DEMO DATA** (random numbers with seasonal patterns).
> It exists only so the project runs offline. All results, charts and metrics shown in this repository come from that
> synthetic data and say **nothing** about real air quality. Use a real dataset (see section 7) for real analysis.

## 1. Project overview

The system loads CSV files, detects their columns automatically, cleans the data, answers eight EDA questions,
builds leakage-free time-series features, compares three ML models against a simple baseline and presents it all
in a six-page dashboard.

## 2. Problem statement

Air pollution (especially PM2.5) is a major public-health concern in India. Understanding how pollution varies by
city, season and weather, and estimating tomorrow's level from recent history, helps students and analysts practise
a realistic data-science workflow.

## 3. Project objectives

- Build a reusable preprocessing pipeline for messy public datasets.
- Answer practical EDA questions with charts and plain-language explanations.
- Predict next-day PM2.5 with chronological validation and no data leakage.
- Deliver an interactive dashboard and a GitHub-ready, tested code base.

## 4. Main features

- Flexible column detection (`PM2.5`, `pm2_5`, `Wind Speed`, `WS`, ...) with clear validation errors.
- Cleaning: duplicates, dates, city names, impossible values, short-gap filling (past values only), outlier **flags** (never deleted).
- Weather + air-quality merge function.
- Features: year, month, day, day of week, season, previous-day PM2.5, 7-day and 30-day averages, weather.
- Models: Linear Regression, Random Forest, Gradient Boosting vs. a persistence baseline; MAE, RMSE, R².
- Dashboard pages: Overview, City Analysis, Weather Analysis, City Comparison, ML Prediction, Data Explorer.
- Four executed notebooks, 32 automated tests, saved model pipeline (Joblib).

## 5. Technology stack

Python (written for 3.10/3.11), Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-learn, Joblib, Streamlit, Jupyter, Git/GitHub, VS Code.

## 6. Architecture

```
CSV file -> data_loader (detect + validate columns) -> data_cleaning -> data/processed/
         -> feature_engineering (lags, rolling means, target = tomorrow) -> model_training (chronological split,
            baseline + 3 models, Joblib) -> prediction.py -> app.py (Streamlit)
         -> eda.py + visualization.py -> reports/figures, notebooks and dashboard
```

## 7. Dataset sources, licensing and limitations

Use free, public data. Download CSVs yourself into `data/raw/` (large raw files are git-ignored):

| Source | Link | Notes |
|---|---|---|
| Hugging Face datasets | https://huggingface.co/datasets/ | Search for "India air quality" / "weather". Each dataset has its own license. |
| Kaggle | https://www.kaggle.com/datasets/ | Search "India air quality". Each dataset has its own license; a free login is needed. |
| CPCB (Government of India) | https://cpcb.nic.in/ | Ground-monitor data. Check the portal's terms of use. |
| OpenAQ | https://openaq.org/ | Aggregates data from many providers; provider licenses can differ. |

**Licensing:** this repository does not redistribute any third-party data. Always read and follow the license shown on
the page of the dataset you download, and credit the source.

**Limitations to keep in mind**

- Datasets rarely contain every column; the code works with a subset (it needs at least a date and PM2.5).
- Ground-monitor **measurements** (e.g. CPCB stations) differ from **model-based estimates** (e.g. reanalysis or
  satellite products). Do not mix them without saying so, and say which one you used.
- CO units and AQI definitions differ between datasets; the code does not convert units.
- Monitors have gaps, calibration issues and station moves.
- The bundled sample is synthetic and has no AQI column on purpose.

## 8. Folder structure

```
Smart-Air-Quality-Analytics/
├── data/            raw/  processed/  sample/ (synthetic demo CSV)
├── notebooks/       01_data_exploration ... 04_machine_learning
├── src/             data_loader, data_cleaning, feature_engineering, eda,
│                    visualization, model_training, prediction
├── models/          best_model.joblib (created by run_pipeline.py)
├── reports/         figures/  model_results/  eda_findings.md
├── tests/           test_data_cleaning, test_features, test_prediction, test_app
├── app.py           Streamlit dashboard
├── run_pipeline.py  one command: clean -> features -> train -> save -> figures
├── requirements.txt  README.md  .gitignore  LICENSE
```

## 9. Installation

```bash
# 1. Open a terminal in the project folder, then create a virtual environment
python -m venv venv

# 2. Activate it
#    Windows (PowerShell):  venv\Scripts\Activate.ps1
#    Windows (cmd):         venv\Scripts\activate.bat
#    macOS / Linux:         source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

**Open in VS Code:** `File > Open Folder...` and select `Smart-Air-Quality-Analytics`; install the *Python* and
*Jupyter* extensions; press `Ctrl+Shift+P` > *Python: Select Interpreter* and choose the `venv` interpreter.

## 10. How to run

```bash
python run_pipeline.py      # cleans data, trains models, saves model, figures and result tables
streamlit run app.py        # opens the dashboard at http://localhost:8501
pytest                      # runs the automated tests
jupyter notebook            # open the notebooks in notebooks/
```

Use your own data: `python run_pipeline.py --input data/raw/your_file.csv`, or choose *Upload my own CSV* in the dashboard sidebar.

## 11. EDA methodology

`src/eda.py` computes the answers from the loaded data (highest-PM2.5/PM10 city, monthly and seasonal patterns,
temperature / humidity / wind relationships with Pearson and Spearman correlation, strongest pollutant pairs) and
`src/visualization.py` draws line, bar, histogram, box plot, heatmap and trend charts. Correlation never proves causation, and
every answer says so. Findings are written to `reports/eda_findings.md`.

## 12. Machine-learning methodology

- **Row = one city on day *t*.** Features use only information known at the end of day *t*: PM2.5 today, yesterday,
  mean of the last 7 and 30 days (including today), weather and calendar of day *t*, city and season.
- **Target = PM2.5 on day *t+1*** (created with a backward shift; never used as an input).
- Every calendar day is present per city, so "yesterday" really is yesterday; tests prove that changing future values does not change earlier features.
- **Chronological split:** the first 80 % of dates train, the last 20 % test (no shuffling).
- **Pipelines:** median imputation + scaling for numbers, one-hot encoding for city/season, then the model. The saved Joblib file contains the whole pipeline.
- **Baseline:** "tomorrow = today". The best of the three ML models is chosen by lowest test RMSE, and the dashboard warns if it does not beat the baseline.
- Fixed random seed (42) for reproducibility. Training is refused if fewer than 300 usable rows exist.

## 13. Model evaluation explained

- **MAE** - average size of the error in µg/m³. Easy to read; lower is better.
- **RMSE** - like MAE but large misses count extra; lower is better.
- **R²** - share of the variation explained: 1 is perfect, 0 means no better than always guessing the average.
- **Actual vs predicted / residual plots** - show where the model over- or under-estimates.
- **Feature importance** - shows what the model *used*, not what *causes* pollution.

## 14. Dashboard screenshots

_No screenshots are included, because none were captured during packaging._ Run `streamlit run app.py`, take your
own screenshots and save them in `reports/figures/`, then add them here, e.g. `![Overview](reports/figures/dashboard_overview.png)`.

## 15. Example outputs (from the SYNTHETIC demo data - not real air quality)

Test-period results produced by `python run_pipeline.py` in the packaging environment (your numbers may differ slightly across library versions):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence baseline | 8.78 | 15.25 | 0.886 |
| Linear Regression | 8.29 | 14.23 | 0.901 |
| Random Forest | 8.15 | 14.05 | 0.903 |
| Gradient Boosting | 8.08 | 14.17 | 0.902 |

These scores reflect how the synthetic data was generated (strong day-to-day persistence) and must not be quoted as
performance on real data. Figures are in `reports/figures/`; EDA answers are in `reports/eda_findings.md`.

## 16. Limitations

- Predictions are estimates from historical patterns, **not official forecasts**, and not for health decisions.
- Only past PM2.5 and same-day weather are used; no weather forecasts, emissions, fires or traffic data.
- One global model for all cities; no hyper-parameter tuning; single chronological split rather than rolling validation.
- Same-day weather is a feature, which is realistic only when it is known at prediction time.

## 17. Future improvements

Hyper-parameter search with time-series cross-validation, tomorrow's weather forecast as an input, more lags,
per-city models, prediction intervals, XGBoost/LightGBM, automatic data download from OpenAQ, Docker/Streamlit Cloud deployment.

## 18. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder (where `app.py` is). |
| `streamlit` is not recognised | Activate the virtual environment, then `pip install -r requirements.txt`. |
| `Required column(s) not found` | Rename your CSV headers to something like `Date`, `PM2.5`, `City`. |
| Model fails to load (version warning) | Re-create it: `python run_pipeline.py`. |
| "Training was skipped" / "No estimate is shown" | The data has too little history; add more days per city. |
| Charts do not appear in a notebook | Select the project's `venv` as the notebook kernel. |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |

## 19. Git and GitHub upload

```bash
git init
git add .
git commit -m "Initial commit: Smart Air Quality Analytics"
git branch -M main
# Create an EMPTY repository on github.com, then:
git remote add origin https://github.com/<your-username>/Smart-Air-Quality-Analytics.git
git push -u origin main
```

`.gitignore` excludes virtual environments, caches, raw datasets, credentials, processed data and the trained model
(re-create them with `python run_pipeline.py`).

## 20. Author
Rajdeep Singh - B.Tech CSE (AI & ML) · https://www.linkedin.com/in/rajdeepsingh123 · rajdeep90416mahi@gmail.com

## 21. License

MIT License - see [LICENSE](LICENSE). Replace `[Your Name]` in the license file with your name.
