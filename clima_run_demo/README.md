# Clima Run AI

Local deployment for Milestones 5 and 6. See the [repository README](../README.md#3-run-the-system) for a clean clone launch. The app starts with synthetic examples if the original model export is absent. The export and historical case results below apply to the original FitRec evaluation. The planner compares a runner's planned pace with one 30 seconds per mile slower. It displays estimated heart rate drift only when both options have at least ten similar historical runs.

For either mode, find a city or postal code and choose a start time in that location's time zone. In one hour sets the start one hour from now. The app shows start and finish weather for runs up to one hour and each intervening forecast hour for longer runs. The planner weights hourly temperature and humidity by the minutes spent in each hour. Use my current location asks permission and rounds coordinates to two decimal places before lookup. The query or coordinates and forecast date range go to Open-Meteo. Pace and experience stay in the local app. The example panel works offline and never fills the live form. Cooler and warmer examples use real training rows at the 25th and 75th temperature percentiles.

New runner mode uses experience, goal, usual easy pace, and comfortable duration to suggest a starting effort. The usual pace is optional. Once the forecast loads, the runner can say whether those conditions are familiar. The weather provider offers hourly forecasts up to 16 days out. Plans beyond the forecast window can still get starter guidance based on duration and experience, with a date to check back. This flow gives qualitative effort guidance. It does not calculate a personal pace adjustment or assess heat safety.

## 1. Export the model from VS Code

Unzip this folder into the project so that `clima_run_demo/`, `playground_clean.ipynb`, and `data/` sit next to each other. Open the clean notebook. If the kernel was restarted, run its core analysis cells. Your last saved outputs showed 277 training runs and 93 validation runs.

In one new cell at the bottom, paste and run:

```python
import runpy
import sys

demo_dir = project / "clima_run_demo"
sys.path.insert(0, str(demo_dir))
try:
    runpy.run_path(
        str(demo_dir / "export_from_notebook.py"),
        run_name="__main__",
        init_globals=dict(
            fitted=fitted, train=train, valid=valid,
            scores=scores, fitrec_path=fitrec_path,
        ),
    )
finally:
    sys.path.remove(str(demo_dir))
```

Expected message: “Exported the fitted Ridge model. All 93 validation predictions matched.” This copies parameters from the already fitted model in memory. The exported prediction formula is checked against the notebook for every validation row. The local model file also contains five numeric features per eligible training run for counting similar plans. Keep `runtime/model.json` local. The container mounts it at startup.

## 2. Launch

Start Docker Desktop. In the VS Code terminal at the project root:

```sh
cd clima_run_demo
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
docker compose up --build
```

Open [http://localhost:7860](http://localhost:7860). For a quick native check you can also use `python3 app.py` from this folder. Use Docker for the deployment evidence. Run only one launcher at a time. If your Iris app still occupies the port, stop it or change the first 7860 in the Compose port mapping to 7861 and use that port in the browser.

The interface is a browser form served by Python. The container uses the Python standard library and system time zone data. The launch is local through Docker Desktop. City lookup and upcoming weather require network access to Open-Meteo.

## Run and race inputs

Type a local date and time, or use Calendar and Pick time. Here and now asks for approximate device location. Now, In 15 minutes and In one hour use the selected place. Hover, focus or tap the information buttons for field examples. Both pace fields accept an exact typed value and a list of common paces.

Find a race searches upcoming RunSignup listings and includes published Boston and Orlando editions. Select the specific event distance. Each distance can have its own start. Confirm your wave on the organizer's listing. Missing times are left blank. The race name goes to RunSignup. For other listings the app looks up the postal code or city with Open-Meteo. The forecast uses the selected location throughout the run. Manual city, date, distance and duration entry also work if the race directory is down.

Estimate duration uses distance in miles multiplied by your entered minutes per mile, rounded to the nearest minute. Adjust the result for the time you expect to spend on course. The starter form uses your usual easy pace for this calculation.

## 3. Test and watch the metrics

Start with a fresh process if you want the counts in this table. Capture your own actual outputs.

| Action | Expected behavior |
|:--|:--|
| Open recorded workouts and click Case 345 | Case 345 displays 16 and 17 matches and a drift estimate for each pace. Compared increases by one. |
| Click Simulated long run | A simulated duration outside the training history gives no pace comparison. Low coverage increases by one. |
| Find Gainesville, Florida and click In one hour | Temperature, humidity and the forecast's local hour appear automatically. |
| Choose a date three months away and submit a starter plan | The weather panel gives a date to check back. The starter result explains that the forecast is unavailable. |
| Open New runner with a forecast loaded, enter a planned duration, and mark the weather as warmer than usual | The app suggests an easier starting effort and gives the reason. Starter plans increases by one. |
| Type `9:75` for pace and submit | The server returns an input error. Invalid inputs increases by one. |
| Visit `/healthz` | Status is ready. Health checks do not count as plan requests. |
| Visit `/metrics` | Prometheus text format shows the request counters by outcome and a latency histogram. |

The browser's System metrics section shows the same live request counters and average server processing time. Counters start at zero on restart. An invalid input and a plan with low coverage are separate outcomes. Average latency is server processing time for the planner request, including validation, and excludes network delivery. The data is in memory. The dashboard is part of the app.

The offline metric is MAE in beats per minute. It measures average absolute prediction error on historical workouts. The live request counters and latency tell you how the service is behaving. They cannot measure prediction error without observed outcomes.

## 4. Record the final evaluation

Once the model and decision rule are frozen, run from this folder:

```sh
python3 evaluate_final.py ../data/processed/expanded/candidates_with_weather_v1.csv
```

Use the same CSV as the notebook. This reads the saved chronological test allocation, excludes rows with pending review or missing matched weather under the existing rules, and records Ridge MAE, RMSE, baseline MAE and coverage of both pace options in `evidence/final_test.json`. The previous 93-run validation MAE was 1.727 bpm vs 1.831 bpm for the training mean. Report your new test values separately. Historical inputs used observed pace, duration and weather, and only the actual pace has a measured outcome. One pending test workout was visually inspected earlier and is excluded here.

## 5. Save evidence and prepare the demo

Use `milestone_evidence.md` to collect your results. For the presentation, open the app, show the historical comparison, then the low coverage response. Point to the live counters. Explain one offline model metric and one live service metric.

Stop with Ctrl+C, then run `docker compose down`. If you have a startup issue, check the optional model export and use `docker compose logs planner`. Keep the previous working code and matching local model export together so you can restore them if a later change breaks the demo.
