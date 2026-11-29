# Clima Run AI | Milestones 5 and 6 evidence

Fill this in with your own observations after running the app. Match the final submission format to the Canvas rubric.

| What to capture | Your evidence |
|:--|:--|
| Deployment | Docker Desktop started the service. Attach Docker output or `docker compose ps` and the ready health response. |
| Interface | Screenshot of the historical comparison with both paces, predicted drift and similar workout counts. |
| Low coverage | Screenshot of the planner withholding both estimates and explaining why. |
| Input validation | Record the expected and actual outcomes for an invalid pace. |
| Model performance | Record the final test row count, MAE, RMSE and baseline MAE from `evidence/final_test.json`. |
| Operational metrics | Screenshot of the live counters after testing. Record total requests, low coverage counts, invalid inputs, errors and average latency. |
| Restart check | Stop and relaunch. Confirm that the health check is ready again and that the historical example gives the same comparison. Request counts reset on restart. |

Presentation opening: “Before leaving for a run, I can enter my pace, duration and expected weather. The planner compares that pace with a slower one when the runner has enough similar workouts. Here’s a case where it can compare and one where it needs more data.”

Explain that the demo uses one FitRec runner. The alternate pace is a model estimate. It is not a measured result of running the same workout at a different pace.
