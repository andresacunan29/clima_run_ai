# System demo

[Download the 4 minute 40 second demo](system_demo.mp4?raw=true). The walkthrough uses generated narration over actual browser captures and local API responses from the synthetic demo. It shows the native Python launch. The main README includes the Docker Compose commands.

| Time | What to look for |
| --- | --- |
| 0:00 | Start Python from the demo folder and confirm the health response |
| 0:32 | Open the browser and check the synthetic demo label |
| 1:07 | Compare two paces using the offline sample |
| 1:44 | Withhold both estimates on a plan with low coverage |
| 2:19 | Submit a new runner plan without weather |
| 2:47 | Inspect the JSON returned by the planner API |
| 3:16 | Reject an invalid pace with HTTP 400 |
| 3:42 | Scrape the metrics and check the invalid count |
| 4:08 | Read the same request counts in the dashboard and discuss the historical test |

Use the [root run instructions](../README.md#3-run-the-system), then click **Explore offline examples**. Run the monitoring commands in a second terminal while the application is still running. To reproduce the invalid input from the video:

```sh
curl -sS -w '\nHTTP %{http_code}\n' http://localhost:7860/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"pace":"9:75","duration":45,"temperature":17,"humidity":55,"altitude":35}'
curl -fsS http://localhost:7860/metrics
```

The invalid outcome count should increase by one. A valid request with too few matches increments the low coverage count instead.
