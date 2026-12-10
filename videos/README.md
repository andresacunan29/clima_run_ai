# System demo

[Download the Clima Run AI demo recording](clima_run_ai_demo.mov?raw=true).

Use the [root run instructions](../README.md#3-run-the-system), then click **Explore offline examples**. Run the monitoring commands in a second terminal while the application is still running. To reproduce the invalid input from the video:

```sh
curl -sS -w '\nHTTP %{http_code}\n' http://localhost:7860/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"pace":"9:75","duration":45,"temperature":17,"humidity":55,"altitude":35}'
curl -fsS http://localhost:7860/metrics
```

The invalid outcome count should increase by one. A valid request with too few matches increments the low coverage count instead.
