# FloodSense Pakistan

A retrospective study of three-day high-flow classification along the Indus. Can upstream information improve predictions beyond two weeks of local history?

[Research brief](FloodSense-Research.pdf) · [Experiment results](results/experiments.csv) · [Sukkur records](results/Sukkur.csv)

Adding upstream inputs improved logistic regression F1 at four of five eligible sites in 2023–2025. At Guddu it fell from 0.681 to 0.650. The target is simulated flow above a historical threshold. This study cannot establish flood-warning accuracy or inundation.

## Try it locally

With Python 3.12 installed, open this extracted folder in VS Code. In Windows PowerShell run each line separately.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8507
```

Open http://localhost:8507 and keep the terminal open. Stop with Ctrl+C. Map tiles and external reports require internet.

1. In Barrage records, compare Sukkur on 31 August and 16 September 2025. Open each government bulletin.
2. In Model experiments, compare 14-day and 14-day + upstream. Across sites shows why results at Sukkur alone are insufficient.
3. In Original dashboard, choose a date and inspect Explain prediction. The six groups use exact subset enumeration against 256 sampled training rows. Correlated features can create unrealistic combinations. These contributions describe the model, without establishing causation.

## Reproduce the analysis

The dashboard fits the original and barrage comparison models locally. The experiments page reads saved counts. Run these commands from this folder after setup.

```powershell
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m pip install xgboost==3.5.0
.\.venv\Scripts\python.exe app.py --rebuild
```

XGBoost is optional for viewing. The reference computation used xgboost-cpu 3.5.0 on Linux. Compare rerun.csv with results/experiments.csv. Platform and library versions can affect outputs. verify.py checks all three dashboard views and 69 exported comparisons.

- analysis_models.py contains feature construction, chronological splits, models and grouped Shapley values.
- data/ contains six daily CSVs from 2015 through 2025. Each has a UTC date, simulated discharge in m³/s, discharge grid coordinates and precipitation in mm. The grids approximate locations. Kotri contains three zero discharge days retained as supplied.
- fetch.py queries the original coordinates and saves updated data separately in refreshed/. API history may change.
- results/experiments.csv stores counts for four annual folds and a pooled 2023–2025 evaluation. TN and TP count correct negative and positive days. FP and FN count false alarms and misses. Threshold is in m³/s. Aug28 is the 28 August 2025 prediction for 31 August, with -1 for earlier folds.
- results/Guddu.csv, results/Sukkur.csv and results/Kotri.csv link to each source PDF. Current levels were transcribed from the bulletin narrative. Inflows use the 06:00 readings. Unstated means no current class was coded. Other means at or below the simulated threshold.

## Sources and limitations

[Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) and [GloFAS via Open-Meteo](https://open-meteo.com/en/docs/flood-api), Copernicus CEMS / ECMWF. Daily series selected and joined under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus information. Sindh Provincial Disaster Management Authority bulletins are separately credited in the results files.

Historical reanalysis may be revised and unavailable at prediction time. The six cells share river events. Separate days are not independent floods. The evaluation years informed later development. New seasons and matched gauge measurements are needed for independent testing.
