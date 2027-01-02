# Version 2 of the model

## What changed

The first version predicted heart rate drift. Three things were wrong with using it to compare paces:

1. It barely beat the training average on held-out runs.
2. The model said slowing down slightly **raises** drift. The other runners do not agree on a direction either. Drift subtracts one half of the run from the other, so most of the pace effect cancels out.
3. The app needed ten past runs that matched on five conditions at once, so it could compare paces in only 4 of 93 plans.

Version 2 predicts average heart rate over the **last 10 minutes** of the run, and asks for ten past runs close in pace and duration. The temperature must also be inside the range the runner has already seen.

## Results on the 93 held-out runs

Error is mean absolute error (MAE) in bpm. Lower is better. The ranges are 95% block bootstrap intervals for the improvement.

| Target | Runner's average | Recent average | v1 inputs, Ridge | Larger blend | Blend vs runner's average |
| --- | --- | --- | --- | --- | --- |
| Heart rate drift | 1.73 | 1.74 | 1.69 | 1.69 | 2.6% better (-5.9% to 9.6%) |
| Late run heart rate | 5.03 | 4.93 | **3.51** | 3.60 | 28.5% better (23.1% to 33.6%) |

* The two targets are different quantities, so compare improvements and not raw errors between rows.
* Drift is still not solved. More features and a stronger model did not clearly help.
* Both paces are supported in 81 of 93 plans, up from 4. For late heart rate, the blend's error is 3.17 bpm on supported plans and 6.49 bpm on the rest, so the rule separates easier plans from harder ones.
* One runner who played no part in the design (151 scored runs, no weather available) shows the same pattern: late heart rate error of 5.29 bpm vs 7.02 bpm for the average, 24.7% better (17.1% to 30.9%).

## Which direction does pace push?

Change in heart rate for each extra minute per mile, comparing runs in the same quarter and adjusting for length. The held-out runs are left out.

| Runner | Runs | Drift | Late run heart rate |
| --- | --- | --- | --- |
| 01 | 89 | -0.2 (-1.3 to 0.8) | -18.2 (-20.4 to -16.1) |
| 02 (main) | 371 | +0.9 (0.2 to 1.6) | -8.7 (-10.3 to -7.0) |
| 05 | 72 | +0.5 (-1.0 to 2.0) | -13.4 (-15.0 to -11.8) |
| 08 | 301 | -1.0 (-1.5 to -0.5) | -7.6 (-9.0 to -6.1) |

## How it was tested

* Features, model settings, and the support rule were chosen on the 370 older runs with rolling validation. They were committed in `3dc8118` before the held-out runs were scored.
* History features use only runs that finished before the planned run started.
* The app uses the simple Ridge with four inputs. The blend was better on development runs (3.89 vs 4.26) and about the same on held-out runs. Ridge was kept because the app can run it with no extra libraries.

## Limits

* The first version was already scored on these 93 runs, so they are not a fully untouched test. Late heart rate had never been scored on them.
* The slower pace has no measured outcome. The estimate is a pattern from past runs, not proof of what happens if this runner slows down.
* Weather adds little here: removing it from the blend changes the late heart rate error from 3.60 to 3.70 bpm.
* Pace, duration, and weather are what actually happened, not what was planned or forecast.
* The app's model covers one runner. This is not medical or heat safety advice.

## Run it

You need the private FitRec tables. From the project root:

```sh
python3 -m pip install -r model_v2/requirements.txt
python3 -m pytest model_v2
python3 -m model_v2.evaluate data/processed/expanded --stage development
python3 -m model_v2.evaluate data/processed/expanded --stage final
python3 -m model_v2.export data/processed/expanded
```

The tests use made up data. The evaluation writes totals to `model_v2/evidence/` and never writes individual runs.
