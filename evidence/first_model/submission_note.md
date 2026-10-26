I tested the regression stage of Clima Run AI first. It predicts heart rate drift from pace and duration. I used 14 automatically screened workouts from one runner, with the oldest 10 for training and the next 4 for development validation. The labels still need manual review and weather is not included yet.

Linear regression had MAE of 3.50 bpm, compared with 2.54 bpm for the training mean baseline. Two validation runs were outside the training duration range. I tried Ridge with alpha 1.0 to limit large coefficients, keeping the other settings fixed. Its MAE was 3.32 bpm. It helped slightly compared with linear regression but did not beat the baseline. I inspected all four validation outputs. These are early development results, not evidence for personal running recommendations. No final test set has been established yet.

| Configuration | Change | MAE (bpm) | Validation runs | Model p95 (ms) |
|---|---|---:|---:|---:|
| training_mean | comparison baseline | 2.538 | 4 | 0.012 |
| linear_regression | initial candidate | 3.498 | 4 | 0.353 |
| ridge_alpha_1 | add L2 regularization, alpha=1 | 3.316 | 4 | 0.413 |

Runtime is loaded-model prediction only, measured over 100 requests on the machine recorded in experiment_config.json. It does not include weather or the interface. No external API calls were made.

Notebook link: add the link after pushing training_experiments.ipynb
Commit: paste the output of git rev-parse HEAD after pushing
