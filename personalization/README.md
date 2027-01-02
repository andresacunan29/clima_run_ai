# Can one model learn a runner it has never seen?

Clima Run AI started with one runner. This study trains on hundreds of runners and asks two questions:

1. Does learning from other people help someone new?
2. How many of the new runner's own past runs does it need?

## Short answer

Yes, and about five to ten runs get most of the benefit. These are results on **63 locked runners** (4,869 runs) that were never used to build or choose the model. Error is mean absolute error in bpm for the average heart rate of the run. Lower is better.

| Past runs from the new runner | 0 | 5 | 10 | 25 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| **Shared model (attention)** | 9.29 | **5.48** | 5.35 | 5.29 | 5.26 | 5.23 |
| Shared model (XGBoost) | 9.24 | 5.66 | 5.50 | 5.53 | 5.54 | 5.53 |
| Line fit to that runner only | - | 6.56 | 6.32 | 6.54 | 6.53 | 6.76 |
| That runner's recent average | - | 7.50 | 7.33 | 7.30 | 7.28 | 7.28 |
| Average of all runners | 9.78 | 9.78 | 9.78 | 9.78 | 9.78 | 9.78 |

* Five runs cut the error by 41%. The next 95 runs only save another 0.25 bpm.
* With 5 runs, the shared model beats a personal line that has 100 runs.
* With 10 runs, it saves 0.98 bpm compared with the personal line (95% range 0.51 to 1.69) and is better for 86% of the runners.
* With no runs at all, it is only a little better than guessing the average. Pace alone does not tell you someone's heart rate.

## What mattered

| Test on the locked runners | Result |
| --- | --- |
| Type of model, 10 past runs | GRU 5.30, attention 5.35, XGBoost 5.50, random forest 5.51, CatBoost 5.53, plain neural net 5.62, Ridge 5.67. How the past is used matters more than the size of the model |
| Number of runners to learn from (XGBoost, 10 past runs) | 10 runners 7.09, 50 runners 5.68, 200 runners 5.54, all 569 runners 5.50 |
| Extra inputs (XGBoost, 10 past runs) | Plan and past heart rate 5.65, adding training load 5.63, season and hour 5.54, hills 5.49 |
| Recorded weather, all runs | No clear gain (0.02 bpm with 10 past runs) |
| Recorded weather, runs at 20 C or warmer | Saves about 0.2 bpm. The range excludes zero at four of six history sizes. The development runners did not show a clear gain, so treat it as a hint |
| Heart rate through the run, 5 minute steps, 25 past runs | 7.12 bpm vs 8.46 for a flat line |
| Last 10 minutes of the run, 10 past runs | 6.68 bpm vs 7.90 for the personal line and 8.55 for the recent average |
| 80% ranges | About plus or minus 8 bpm with 10 past runs. They held 80% of the time on average, but under 60% of the time for 6% of the runners |
| Answering only the 20% most familiar plans | Error drops from 5.29 to 4.39 bpm |
| Direction of pace | In 97% of 116 locked runners, slower runs had a lower heart rate, after adjusting for length and time of year. The typical gap was 6 bpm per minute per mile |

## My own runs

The model never saw my Apple Watch data. I have 44 usable runs, so only 19 could be scored. With 10 past runs the shared model misses by 6.45 bpm, a line fit only to me by 6.67, and my recent average by 7.15. The ranges overlap a lot, so 19 runs cannot settle it. XGBoost did better on these runs (4.96), but the attention model was already chosen on other runners, so I report that one first. I had also scored these runs with an earlier model.

I also checked if sleep, overnight HRV, resting heart rate, temperature, or humidity explain what the model missed. None of the five was clear with 30 to 34 runs each.

## How it was tested

* The full FitRec file has 843 accounts with usable runs. After removing walks, very short runs, sensor faults, and two likely duplicate accounts, 65,183 runs from 812 runners were left.
* 243 whole runners were locked away. The other 569 were used to build and choose the model, in four groups so no runner was ever in both training and scoring.
* A runner needs more than 100 runs to be scored. That leaves 63 locked runners and 163 development runners. Every history size is judged on the same runs, from run 101 on.
* Each runner counts once, however many runs they have. The 95% ranges come from resampling runners.
* The code was frozen in commit `82f58f6` before the locked runners were scored.
* History only uses runs that ended before the planned run started.

## Limits

* Scored runners logged more than 100 workouts in Endomondo. They may not look like beginners.
* Pace, duration, hills, and weather are what really happened, not what was planned or forecast.
* The model finds patterns. It cannot prove what would happen if one person slowed down on a given day.
* Weather was collected only for the busiest places, which cover about half of the runs.
* This is not medical or heat safety advice. The demo app still uses the one runner model from `model_v2/`. The [website](../website/) uses a smaller model from this study.
* FitRec is for academic use only and cannot be shared. The records, tables, and fitted models stay off GitHub.

## Files

| File | What it does |
| --- | --- |
| `extract_fitrec.py`, `extract_apple.py` | Turn the big raw files into small tables on your own computer |
| `data.py` | Cleaning, locked runners, and history features |
| `models.py`, `deep.py`, `curve.py` | Standard models, GRU and attention, and heart rate through the run |
| `weather.py` | Past weather from Open-Meteo |
| `evaluate.py`, `personal.py` | The tests above |
| `evidence/` | Totals only. `ten_runners.json` is the first small study, made with the code in `b2983f6` |

## Run it

From the project root, with the private FitRec file:

```sh
python3 -m pip install -r personalization/requirements.txt
python3 -m pytest personalization
python3 -m personalization.extract_fitrec endomondoHR.json.gz data/processed/all_runners.csv.gz
python3 -m personalization.evaluate data/processed/all_runners.csv.gz --stage development --part main
python3 -m personalization.evaluate data/processed/all_runners.csv.gz --stage final --part main
```

The other parts are `late`, `curve`, and `weather`. The weather part needs one more table, which takes a few minutes to download:

```sh
python3 -m personalization.weather data/processed/all_runners.csv.gz data/processed/weather.pkl
python3 -m personalization.evaluate data/processed/all_runners.csv.gz --stage final --part weather --weather data/processed/weather.pkl
```

The tests use made up runners.
