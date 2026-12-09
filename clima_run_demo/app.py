"""Serve the planner and process metrics on a private local port."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

from races import search_races
from forecast import WeatherUnavailable, find_places, lookup_forecast, location_zone
from planner import FEATURES, compare, pace_label, plan_options, starter_plan

ROOT = Path(__file__).resolve().parent
BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0)
OUTCOMES = ("compared", "low_support", "starter", "invalid", "error")
counts = Counter(dict.fromkeys(OUTCOMES, 0))
histogram = Counter(dict.fromkeys(BUCKETS, 0))
duration_sum = 0.0
lock = Lock()


def metrics():
    with lock:
        result = dict(counts)
        buckets = dict(histogram)
        seconds = duration_sum
    count = sum(result.values())
    return result, buckets, count, seconds


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/races?"):
            query = parse_qs(urlsplit(self.path).query).get("q", [""])[0]
            try:
                return self.reply(200, search_races(query))
            except ValueError as exc:
                return self.reply(400, {"message": str(exc)})
        if self.path.startswith(("/api/places?", "/api/forecast?", "/api/location-zone?")):
            return self.weather()
        if self.path == "/":
            return self.reply(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/healthz":
            return self.reply(200, {"status": "ready", "model": MODEL_NAME})
        if self.path == "/api/status":
            outcomes, _, total, seconds = metrics()
            return self.reply(200, {
                "model": MODEL_NAME,
                "outcomes": outcomes,
                "total": total,
                "mean_ms": 1000 * seconds / total if total else None,
                "validation_runs": MODEL["validation_runs"],
                "validation_mae": MODEL["validation_mae_bpm"],
                "baseline_mae": MODEL["validation_baseline_mae_bpm"],
            })
        if self.path == "/metrics":
            outcomes, buckets, count, seconds = metrics()
            lines = ["# HELP clima_planner_requests_total Planner evaluations by outcome.",
                     "# TYPE clima_planner_requests_total counter"]
            lines += [f'clima_planner_requests_total{{outcome="{name}"}} {outcomes[name]}'
                      for name in OUTCOMES]
            lines += ["# HELP clima_planner_request_duration_seconds Planner processing time.",
                      "# TYPE clima_planner_request_duration_seconds histogram"]
            lines += [f'clima_planner_request_duration_seconds_bucket{{le="{bound:g}"}} {n}'
                      for bound, n in buckets.items()]
            lines += [f'clima_planner_request_duration_seconds_bucket{{le="+Inf"}} {count}',
                      f"clima_planner_request_duration_seconds_count {count}",
                      f"clima_planner_request_duration_seconds_sum {seconds}"]
            return self.reply(200, ("\n".join(lines) + "\n").encode(), "text/plain; version=0.0.4; charset=utf-8")
        return self.reply(404, {"message": "Page not found."})

    def weather(self):
        try:
            url = urlsplit(self.path)
            if len(url.query) > 800:
                raise ValueError("The weather request is too long.")
            params = {key: values[0] for key, values in parse_qs(url.query).items()}
            if url.path == "/api/places":
                result = {"places": find_places(params.get("q", ""))}
            elif url.path == "/api/location-zone":
                result = location_zone(params)
            else:
                result = lookup_forecast(params)
        except WeatherUnavailable:
            return self.reply(502, {"message": "Weather service unavailable. Try again in a moment."})
        except (KeyError, ValueError, OverflowError, OSError) as exc:
            return self.reply(400, {"message": str(exc) if isinstance(exc, ValueError) else "Check your location and time."})
        return self.reply(200, result)

    def do_POST(self):
        global duration_sum
        if self.path not in ("/api/plan", "/api/starter"):
            return self.reply(404, {"message": "Page not found."})
        start = perf_counter()
        starter = self.path == "/api/starter"
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError("Invalid request size.")
            form = json.loads(self.rfile.read(size))
            if starter:
                body = starter_plan(form)
                result = "starter"
            else:
                sample = form.get("example")
                names = ("duration", "temperature", "humidity", "altitude")
                if sample in ("cool", "warm", "supported", "unsupported"):
                    pace, *values = MODEL["examples"]["case_345"]["values"]
                    if sample in ("cool", "warm"):
                        rows = sorted(MODEL["support_rows"], key=lambda row: row[2])
                        fraction = 0.25 if sample == "cool" else 0.75
                        pace, *values = rows[round((len(rows) - 1) * fraction)]
                    if sample == "unsupported":
                        values[0] = max(row[1] for row in MODEL["support_rows"]) + 30
                    result, options = compare(MODEL, (pace, *values))
                    pace = pace_label(pace)
                else:
                    pace = form["pace"]
                    values = [float(form[name]) for name in names]
                    result, options = plan_options(MODEL, pace, *values)
                context = {"pace": pace, **dict(zip(names, values, strict=True))}
                body = {"result": result, "options": options, "context": context, "model": MODEL_NAME}
            status = 200
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            result, status = "invalid", 400
            body = {"message": (
                "Check your pace (e.g. 9:50) and enter a positive planned duration."
                if starter else
                "Use pace in minutes:seconds (e.g. 9:50), a positive duration, numeric temperature and altitude, and humidity from 0 to 100%."
            )}
        except Exception:
            result, status = "error", 500
            logging.exception("Planner failed")
            body = {"message": "The planner could not complete this comparison."}
        elapsed = perf_counter() - start
        with lock:
            counts[result] += 1
            duration_sum += elapsed
            for cutoff in BUCKETS:
                if elapsed <= cutoff:
                    histogram[cutoff] += 1
        self.reply(status, body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    path = ROOT / "runtime/model.json"
    using_demo = not path.exists()
    MODEL_NAME = "synthetic_demo" if using_demo else "ridge_weather_v1"
    if using_demo:
        path = ROOT / "demo_model.json"
    MODEL = json.loads(path.read_text(encoding="utf-8"))
    if MODEL["version"] != 1 or tuple(MODEL["features"]) != FEATURES or not MODEL["support_rows"]:
        raise SystemExit("Export a compatible frozen model from the notebook.")
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    PAGE = page.replace("{{MODEL_NAME}}", MODEL_NAME).encode("utf-8")
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Clima Run AI ready at http://localhost:7860 ({MODEL_NAME})", flush=True)
    ThreadingHTTPServer((host, 7860), Handler).serve_forever()
