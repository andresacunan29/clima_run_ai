# System demo

[Download Andres Acuna's Clima Run AI demo (.mov)](https://github.com/andresacunan29/clima_run_ai/raw/refs/heads/main/videos/clima_run_ai_demo.mov). Open the downloaded file from your Downloads folder.

Use the [root run instructions](../README.md#3-run-the-system), then click **Explore offline examples**. Run the monitoring commands in a second terminal while the application is still running. To reproduce the invalid input from the video:

```sh
curl -sS -w '\nHTTP %{http_code}\n' http://localhost:7860/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"pace":"9:75","duration":45,"temperature":17,"humidity":55,"altitude":35}'
curl -fsS http://localhost:7860/metrics
```

The invalid outcome count should increase by one. A valid request with too few matches increments the low coverage count instead.
