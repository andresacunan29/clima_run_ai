# First model exploration

This folder adds a new experiment to Clima Run AI. Keep the existing playground. The new notebook uses the prepared files from playground sections 10–12.

## What to copy

Put these items inside your existing `Clima_Run_AI_Dataset_Access` folder:

- `training_experiments.ipynb`
- `requirements_first_model.txt`
- `README_FIRST_MODEL.md`
- the `evidence/first_model` folder

Keep your existing `data` folder. No dataset is included in this download. Do not replace your old README, requirements, or playground notebook.

The notebook needs these private local files:

- `data/processed/workout_features.csv`
- `data/current_runner_history.json.gz`

If these are missing, run sections 10–12 of `playground_updated.ipynb` first. Do not turn on the weather batch for this homework. This experiment does not make any external requests.

## Run 

I ran the notebook on my Mac using Python 3.14.6 in my aml environment. The library versions are listed in requirements_first_model.txt.

To repeat the experiment, open the project folder in VS Code, open training_experiments.ipynb, and select a Python environment with those libraries installed. Run all cells and save the notebook with its outputs.

The notebook needs the prepared files from playground sections 10–12. It does not download the dataset again or make weather requests.

## What was actually run

I ran all nine code cells on my Mac without errors. The notebook loaded the prepared table from 136 FitRec workouts and used the 14 runs that passed the automatic screen. It also checked all 14 drift calculations against the raw readings. The saved outputs show my results. Raw records and private model files stay in the local data folder.

This is a small experiment with provisional labels. The questionable HR drop already seen in the playground was not silently removed. No model is approved for user recommendations.

Training uses the oldest 10 candidates. Development validation uses the latest 4. This follows the chronological whole-workout policy from Section 6.5, but replaces the old sample-specific 24/6 audit split. The code saves the new membership privately. All of these runs were part of exploration, so there is no untouched final test set yet.

## How this answers the six steps

| Assignment step | Where it is answered |
|---|---|
| Define AI and candidates | Notebook section 1 |
| Load data, check inputs, explain preparation | Sections 2–4 |
| Run first candidate and record configuration | Sections 4–5 |
| Evaluate on development data | Section 5 |
| Inspect errors and measure a constraint | Sections 5–6 and 8 |
| Make one change and compare fairly | Sections 7–8 |

The first candidate is linear regression with pace and duration as inputs. A mean baseline is included as a reference. The targeted change is Ridge with alpha 1.0. There is no parameter search. Scaling is learned only from training data.

The first run gave MAE of 2.538 bpm for the mean baseline, 3.498 bpm for linear regression, and 3.316 bpm for Ridge. Ridge helped a little compared with linear regression but did not beat the baseline. All four validation outputs were reviewed. Two had durations outside the training range. Errors remained for the two inside the ranges as well.

Runtime measures cover a loaded model making 100 individual predictions. They do not establish the full app's response time. Weather, the interface, concurrent users, and network delays are not included. All models returned finite numbers in this test. No external API calls were made.

## Learn the main code words

- `X_train` contains the input columns for the 10 older runs
- `y_train` contains their calculated drift labels
- `.fit(...)` learns from those training examples
- `.predict(...)` estimates drift for the four development runs
- `StandardScaler` learns the training mean and scale for each input
- `make_pipeline(...)` keeps scaling and the model together
- `MAE` is the average size of the errors, measured in bpm
- `Ridge(alpha=1.0)` adds a penalty that limits large coefficients
- `assert` stops the notebook if an important check fails

The comments in the notebook explain each main action in simple language.

## Files saved by the notebook

Shareable experiment evidence goes into `evidence/first_model`:

- `experiment_results.csv`: one row per completed model run
- `error_review.csv`: four development cases, errors, and coverage flags
- `experiment_config.json`: versions, data fingerprints, parameters, and results
- `first_model_results.png`: comparison chart
- `submission_note.md`: short note and experiment table

Private output stays under `data/experiments/first_model`: exact split membership and fitted model files. Do not commit that folder. Only load joblib model files you trust.

## What remains before submission

1. Run the notebook on your computer and save it with outputs
2. Check that `data/` remains ignored by Git
3. Read the generated `evidence/first_model/submission_note.md`
4. Push the new notebook and experiment evidence
5. Submit the notebook link, actual commit identifier, short note, and experiment table

From the project terminal, check the ignore rule first:

```bash
git check-ignore data/processed/workout_features.csv data/current_runner_history.json.gz
```

Both paths should be printed. If they are not, add `data/` to your existing `.gitignore` before continuing. Check what will be committed with `git status`.

Then use explicit file paths so the private data are not staged:

```bash
git add training_experiments.ipynb requirements_first_model.txt README_FIRST_MODEL.md evidence/first_model
git diff --cached --stat
git commit -m "First model exploration: linear regression and Ridge comparison"
git push
git rev-parse HEAD
```

Copy the last command's output as the commit identifier. It identifies the exact version your professor can inspect. After the push, the expected notebook URL on your `main` branch is:

https://github.com/andresacunan29/clima_run_ai/blob/main/training_experiments.ipynb

This is an expected future link, not confirmation that the file has been uploaded. Open it after pushing and confirm your professor still has access. The repository was not accessible from the assistant connection, so no commit or push was made here.

## Scope and next steps

This homework explores regression first. Weather remains important to the full project, but this experiment does not test heat or humidity effects. Historical actual pace and duration are substitutes for planning inputs, so prospective accuracy is still unknown. The validation scores compare predictions with calculated, unapproved labels, not proven physiological truth.

Before further model tuning: review HR quality, obtain enough usable workouts, join weather where permitted, and reserve separate later data for final evaluation. Keep histories separate unless a multi-runner model is explicitly designed. A range check does not replace the planned support gate. There are no reliable personal recommendations or calibrated confidence intervals from this experiment yet.

This assignment asks for notebook/script links, a commit, a short note, and a small results table. It prepares Section 7 for Milestone 4. It does not require a completed Milestone 4 Word document now.
