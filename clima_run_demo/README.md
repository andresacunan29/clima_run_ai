# Clima Run AI

Local deployment for Milestones 5 and 6. See the [repository README](../README.md#3-run-the-system) for a clean clone launch. The app starts with synthetic examples if the original model export is absent. The planner compares a runner's planned pace with one 30 seconds per mile slower. It shows estimated heart rate for the last 10 minutes only when both options have at least ten past runs within 30 seconds per mile and 15 minutes, and the temperature is inside the range this runner has seen.

For either mode, find a city or postal code and choose a start time in that location's time zone. In one hour sets the start one hour from now. The app shows start and finish weather for runs up to one hour and each intervening forecast hour for longer runs. The planner weights hourly temperature and humidity by the minutes spent in each hour. Use my current location asks permission and rounds coordinates to two decimal places before lookup. The query or coordinates and forecast date range go to Open-Meteo. Pace and experience stay in the local app. The example panel works offline and never fills the live form. Cooler and warmer examples use real training rows at the 25th and 75th temperature percentiles.

New runner mode uses experience, goal, usual easy pace, and comfortable duration to suggest a starting effort. The usual pace is optional. Once the forecast loads, the runner can say whether those conditions are familiar. The weather provider offers hourly forecasts up to 16 days out. Plans beyond the forecast window can still get starter guidance based on duration and experience, with a date to check back. This flow gives qualitative effort guidance. It does not calculate a personal pace adjustment or assess heat safety.

## 1. Export the model

This step needs the private FitRec tables in `data/processed/expanded`. Without them the app runs with synthetic examples. From the project root:

```sh
python3 -m pip install -r model_v2/requirements.txt
python3 -m model_v2.export data/processed/expanded
```

Expected message: "Saved .../clima_run_demo/runtime/model.json." If you have a model file from the first version, this replaces it. Keep `runtime/model.json` local because it contains numbers for each past run. The container mounts it at startup.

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
| Open recorded workouts and click Recorded example | The example shows the similar run counts and a late heart rate estimate with a range for each pace. Compared increases by one. |
| Click Simulated long run | A simulated duration outside the training history gives no pace comparison. Low coverage increases by one. |
| Find Gainesville, Florida and click In one hour | Temperature, humidity and the forecast's local hour appear automatically. |
| Choose a date three months away and submit a starter plan | The weather panel gives a date to check back. The starter result explains that the forecast is unavailable. |
| Open New runner with a forecast loaded, enter a planned duration, and mark the weather as warmer than usual | The app suggests an easier starting effort and gives the reason. Starter plans increases by one. |
| Type `9:75` for pace and submit | The server returns an input error. Invalid inputs increases by one. |
| Visit `/healthz` | Status is ready. Health checks do not count as plan requests. |
| Visit `/metrics` | Prometheus text format shows the request counters by outcome and a latency histogram. |

The browser's System metrics section shows the same live request counters and average server processing time. Counters start at zero on restart. An invalid input and a plan with low coverage are separate outcomes. Average latency is server processing time for the planner request, including validation, and excludes network delivery. The data is in memory. The dashboard is part of the app.

The offline metric is MAE in beats per minute. It measures average absolute prediction error on historical workouts. The live request counters and latency tell you how the service is behaving. They cannot measure prediction error without observed outcomes.

## 4. Evaluation

Results and commands for version 2 are in [model_v2/README.md](../model_v2/README.md). The first version's result stays in `evidence/final_test.json`, and its export and scoring scripts are in the Git history at commit `d6d32b3`.

## 5. Save evidence and prepare the demo

Use `milestone_evidence.md` to collect your results. For the presentation, open the app, show the historical comparison, then the low coverage response. Point to the live counters. Explain one offline model metric and one live service metric.

Stop with Ctrl+C, then run `docker compose down`. If you have a startup issue, check the optional model export and use `docker compose logs planner`. Keep the previous working code and matching local model export together so you can restore them if a later change breaks the demo.
