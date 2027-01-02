# Clima Run AI

## 1. Project overview

Clima Run AI helps recreational runners plan a workout before they leave. Enter a location, start time, intended pace, and duration. The app can look up hourly weather and compare two paces, 30 seconds per mile apart, when both have enough similar workouts. New runners can get a suggested starting effort based on their experience and usual easy runs.

The first version estimated heart rate drift, the change between the two halves of a run. It barely beat a simple average (**1.702 vs 1.736 bpm** error on 93 held-out runs) and could compare paces in only **4 of 93** plans.

Version 2 keeps the same inputs and predicts average heart rate over the last 10 minutes of the run. On the same 93 runs the error is **3.51 bpm**, compared with **4.93 bpm** for the runner's recent average, and both paces have enough history in **81 of 93** plans. See [model_v2/README.md](model_v2/README.md) for how this was tested and what it does not show. Only the pace actually run has a measured outcome, so the slower pace is still an estimate.

A follow-up study trains on hundreds of FitRec runners and predicts people the model has never seen. With only 5 past runs from a new runner, average heart rate error drops from **9.29 to 5.48 bpm**, and more than about 10 runs adds little. See [personalization/README.md](personalization/README.md). The [website](website/) runs a smaller version of this model in the browser. The Python app still uses the one runner model.

## 2. Repository contents

| Path | Contents |
| --- | --- |
| [clima_run_demo/](clima_run_demo/) | Python server, browser UI, pace and support logic, forecast and race lookup, and Docker configuration |
| [clima_run_demo/demo_model.json](clima_run_demo/demo_model.json) | Synthetic coefficients and sample workouts for an offline demo |
| [model_v2/](model_v2/) | Version 2 features, evaluation, model export, tests, and aggregate results |
| [website/](website/) | Newest interface. Heart rate through a run, your own runs, and weather by city, all in the browser |
| [personalization/](personalization/) | Study of 812 runners: how much history a new runner needs, model comparison, weather, and ranges |
| [clima_run_demo/evidence/final_test.json](clima_run_demo/evidence/final_test.json) | Final FitRec test metrics for the first version |
| [playground_clean.ipynb](playground_clean.ipynb) | Notebook that evaluates the original model with authorized data |
| [evidence/](evidence/) | Dataset preparation and experiment summaries |
| [documentation/](documentation/) | Completed project document and original dataset access notes |
| [videos/](videos/) | Narrated demo and reproduction notes |

## 3. Run the system

### Website

```sh
git clone https://github.com/andresacunan29/clima_run_ai.git
cd clima_run_ai/website
python3 -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000). It starts with a model made from invented runners. See [website/README.md](website/README.md) for the real one.

### Local Python

Install Python 3.12 or newer and Git. The app uses the Python standard library and system time zone data. The local launch was tested with Python 3.12.16. If your system lacks IANA time zone data, install it through your OS package manager. The Docker image already includes it.

```sh
git clone https://github.com/andresacunan29/clima_run_ai.git
cd clima_run_ai/clima_run_demo
python3 app.py
```

Open [http://localhost:7860](http://localhost:7860). Open **Explore offline examples**, then click **Sample run** for a comparison or **Simulated long run** to see both estimates withheld. The **New runner** tab works without a forecast and explains how it arrived at its suggested effort. Stop the process with Ctrl+C.

### Docker Compose

Install Docker with Compose and start the Docker engine. From the cloned repository:

```sh
cd clima_run_demo
docker compose up --build
```

Open [http://localhost:7860](http://localhost:7860). Use one launcher at a time. After Ctrl+C, run `docker compose down` from the same folder.

The default demo uses only the checked in synthetic fixture. The interface labels it and shows no FitRec validation score in that mode. To run the original fitted model, use authorized FitRec data and follow the [model export instructions](clima_run_demo/README.md#1-export-the-model). The app loads a compatible local `clima_run_demo/runtime/model.json` when present. Keep this export local because it contains per workout support features. The root [requirements.txt](requirements.txt) covers the dataset access notebook. [requirements_first_model.txt](requirements_first_model.txt) pins the model experiment environment. Neither is required to serve the app.

## 4. Video demonstration

See the [narrated screencast and its commands](videos/README.md). The recording shows the first version, which displayed drift instead of late heart rate. It shows the app starting, a supported input, a comparison with insufficient history, the API and metrics, and a rejected request.

## 5. Deployment strategy

[Dockerfile](clima_run_demo/Dockerfile) uses Python 3.14 slim, installs time zone data, and runs the server as an unprivileged user. [Compose](clima_run_demo/compose.yaml) sets `HOST=0.0.0.0` inside the container and publishes port 7860 on the host loopback only. Locally the server binds to `127.0.0.1` by default. There are no required secrets or environment variables. The optional model directory is mounted read only. The health check uses `/healthz`.

Live location, forecasts, and race lookup depend on Open-Meteo and RunSignup. Start with the offline examples if those services are unavailable. The server validates planner inputs and caps the plan body at 2,048 bytes. Request bodies are excluded from routine access logs. This setup is for a local demo.

## 6. Monitoring and metrics

Run these commands in a second terminal while the app is running:

```sh
curl -fsS http://localhost:7860/healthz
curl -fsS http://localhost:7860/api/status
curl -fsS http://localhost:7860/metrics
```

The app serves Prometheus text at `/metrics`. The browser shows the same counters and mean processing time. Metrics reset on restart. Use the following as manual review triggers for a demo or smoke test. Automatic alerts are outside the current setup.

| Signal | What it tells you | When to act |
| --- | --- | --- |
| Planner requests by outcome | Whether a request compared paces, withheld results, returned a starter plan, or failed | Any unexpected server error in the smoke test prompts a log check and a retry |
| Low coverage | How often the comparison withholds estimates | If the known supported example is withheld, check the loaded model mode and matching inputs |
| Invalid inputs | Whether the validation control rejected a request | The deliberate bad pace should add exactly one invalid request. If it does not, check input validation |
| Planner processing time | Server time for planning and validation | If more than 5% of repeated offline requests take over 100 ms of server time, check the model and host. Measure the separate **5 s** end to end target from input through weather lookup and result display |

Forecast requests are outside the planner counters and timings. Check the forecast panel directly or retry the forecast when the weather provider fails. The project recorded a local browser p95 of **2.69 ms** over 100 repeats after weather was ready. The full five second target was left unverified by that measurement.

## 7. Project documentation

* [Final Working Document, Sections 1 through 9](documentation/Clima_Run_AI_Milestones_5_and_6.docx) covers the proposal, architecture, risks, model selection, and operational evidence from the semester.
* [Dataset access and use restrictions](documentation/dataset_access.md) explains how to obtain the authorized FitRec data.
* [Original demo and model notes](clima_run_demo/README.md) explain the model export and the supported test cases.
* [Deployment evidence notes](clima_run_demo/milestone_evidence.md) describe the system tests and monitoring evidence.

The course report has a separate submission. The project document above is the working dossier.

## 8. Version control practices

The semester history on `main` includes [dataset access](https://github.com/andresacunan29/clima_run_ai/commit/3ea28dad3f5f30e5271fcede68993983f27243c1), [the first model experiments](https://github.com/andresacunan29/clima_run_ai/commit/f02de8ec4fdd3009be02b72b7adfd33fa3ba7f18), [weather and expanded preparation](https://github.com/andresacunan29/clima_run_ai/commit/0afede9b15a9db4d0413b70586ae873c3863b259), and [the deployed demo and final test results](https://github.com/andresacunan29/clima_run_ai/commit/6d3e1e0709e4552a525eec49148cac36734b912b). The repository handoff adds the synthetic demo and checks its browser, API, and metrics flows. ChatGPT and Codex assisted with code, testing, documentation, and demo narration. Course feedback informed the label review, support checks, and reproducibility work.

## 9. Scope and omissions

The small app keeps its server, model logic, UI, and Docker files together in `clima_run_demo/`. It exposes metrics directly, so there are no separate Grafana dashboards, Kubernetes configuration, or CI pipeline. The app collects no feedback records. The Final Working Document describes how feedback could be handled in a later release.

FitRec records and the original local export stay outside Git under the dataset's academic access terms. There is no model download or Git LFS step for the synthetic demo. The [dataset notes](documentation/dataset_access.md) document where to request access for reproduction.
