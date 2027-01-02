# Clima Run AI website

Plan a run and see the heart rate to expect, next to a slower pace. It works on a computer or a phone. Everything runs in the browser, and runs you load stay in that browser.

## Open it

```sh
cd website
python3 -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000). A fresh copy starts in demo mode, with a model made from invented runners.

## What it does

* Shows expected heart rate through a run for two paces, with a likely range
* Suggests a pace that stays under a heart rate limit
* Shows how the range changes with 0, 5, 10, or 25 past runs
* Reads runs from an Apple Health `export.xml`, a Garmin or Strava CSV, or a simple CSV with `date`, `minutes`, `pace`, and `heart_rate`. Garmin, Strava, and Apple files were tested with made up examples
* Guesses each past run from only the runs before it, so you can see how close it gets
* Shows the weather for a city on the day and time you pick, and the best hours to run that day. It uses the live forecast for about two weeks ahead, and what that date is usually like after that

Weather is only for choosing a time. It does not change the heart rate estimate, because it did not clearly improve predictions in testing.

## Use the real model

This needs the private FitRec table described in [personalization/README.md](../personalization/README.md). From the project root:

```sh
python3 -m pip install -r personalization/requirements.txt
python3 -m website.export data/processed/all_runners.csv.gz
```

This writes `website/model.js`, and the page uses it the next time it loads. Git ignores the file. FitRec is for academic use only and not for commercial use, so check its terms before hosting a copy with the real model.

## How close it is

The real website model is a small Ridge model with 11 inputs, made from the plan and past runs. It learned from the 569 development runners. These are average misses in bpm on the 63 locked runners, scored once after the model was fixed. Those runners had already been scored with the larger study models.

| Past runs | 0 | 5 | 10 | 25 |
| --- | --- | --- | --- | --- |
| Website model | 9.50 | 6.00 | 5.82 | 5.85 |
| Best study model | 9.29 | 5.48 | 5.35 | 5.29 |

The 80% ranges held for 78% to 86% of runs, depending on the amount of history. The model finds patterns and cannot prove what would happen if someone slowed down. It is not medical or heat safety advice.

## Files

| File | What it holds |
| --- | --- |
| `index.html` | The whole page, including the model steps in JavaScript |
| `demo_model.js` | Model made from invented runners. Rebuild it with `python3 -m website.export --demo` |
| `export.py` | Fits the model and writes it for the page |
| `cities.js` | 3,231 cities from [GeoNames](https://www.geonames.org/) (CC BY 4.0), with typical hourly weather for 2,896 of them from NOAA stations |
| `tests/` | Checks for the export and the city file |

Live forecasts come from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
