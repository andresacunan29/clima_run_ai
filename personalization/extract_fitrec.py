"""Pull running workouts out of the full FitRec file. Uses only standard Python.

Run from the project root on the computer that has the data:
    python3 personalization/extract_fitrec.py data/endomondoHR.json.gz data/processed/all_runners.csv.gz

The output has one row per run with new runner numbers. It holds summary values
and heart rate and speed in 5 minute steps. Keep it private like the original.
"""
import ast
import csv
import gzip
import json
import sys
from math import asin, cos, radians, sin, sqrt
from multiprocessing import Pool
from threading import BoundedSemaphore

STEP, STEPS = 5, 36
SUMMARY = ["user", "gender", "start_unix", "minutes", "pace_min_mile", "average_hr", "first_half_hr", "second_half_hr",
           "late_hr", "climb_m_per_km", "mean_altitude_m", "speed_cv", "largest_gap_s", "hr_jumps",
           "latitude", "longitude"]
COLUMNS = SUMMARY + [f"hr_{i * STEP}" for i in range(STEPS)] + [f"speed_{i * STEP}" for i in range(STEPS)]


def window(times, values, start, end):
    """Time weighted average, holding each reading until the next one."""
    total = weight = 0.0
    for left, right, value in zip(times, times[1:], values):
        part = min(right, end) - max(left, start)
        if part > 0:
            total += part * value
            weight += part
    return total / weight if weight >= 0.5 * (end - start) else None


def parse(line):
    try:
        return json.loads(line.replace("'", '"'))
    except ValueError:
        try:
            return ast.literal_eval(line)
        except (ValueError, SyntaxError):
            return None


def summarize(line):
    if "'run'" not in line and '"run"' not in line:
        return None
    record = parse(line)
    if not record or record.get("sport") != "run":
        return None
    try:
        stamps, hr, lat, lon, height = (record[k] for k in
                                        ("timestamp", "heart_rate", "latitude", "longitude", "altitude"))
        if len({len(stamps), len(hr), len(lat), len(lon), len(height)}) != 1 or len(stamps) < 50 or min(hr) <= 0:
            return None
        if any(b <= a for a, b in zip(stamps, stamps[1:])):
            return None
        times = [(t - stamps[0]) / 60 for t in stamps]
        end = times[-1]
        if not 20 <= end <= 300:
            return None
        steps = []
        for i in range(len(lat) - 1):
            a, b, c, d = (radians(v) for v in (lat[i], lat[i + 1], lon[i], lon[i + 1]))
            h = sin((b - a) / 2) ** 2 + cos(a) * cos(b) * sin((d - c) / 2) ** 2
            steps.append(12742000 * asin(sqrt(min(1, max(0, h)))))
        gaps = [b - a for a, b in zip(times, times[1:])]
        speeds = [d / g for d, g in zip(steps, gaps)] + [0]
        after = [i for i in range(len(gaps)) if times[i + 1] > 10]
        speed = window(times, speeds, 10, end)
        if not speed:
            return None
        minute = [window(times, speeds, m, m + 1) for m in range(10, int(end))]
        minute = [v for v in minute if v is not None]
        mean = sum(minute) / len(minute)
        # Ignore wiggles under 2 m so GPS noise is not counted as climbing.
        climb, base = 0.0, height[0]
        for value in height:
            if value - base >= 2:
                climb += value - base
                base = value
            elif value < base:
                base = value
        middle = 10 + (end - 10) / 2
        first, second = window(times, hr, 10, middle), window(times, hr, middle, end)
        if first is None or second is None:
            return None
        row = [record["userId"], record.get("gender"), stamps[0], end, 1609.344 / speed, (first + second) / 2,
               first, second, window(times, hr, end - 10, end), 1000 * climb / max(sum(steps), 1),
               window(times, height, 10, end), sqrt(sum((v - mean) ** 2 for v in minute) / len(minute)) / mean,
               60 * max(gaps[i] for i in after),
               sum(abs(hr[i + 1] - hr[i]) >= 30 and gaps[i] * 60 <= 10 for i in after),
               round(lat[0] * 4) / 4, round(lon[0] * 4) / 4]
        for values in (hr, speeds):
            for i in range(STEPS):
                full = (i + 1) * STEP <= end
                row.append(window(times, values, i * STEP, (i + 1) * STEP) if full else None)
        return [round(v, 3) if isinstance(v, float) else v for v in row]
    except (KeyError, TypeError, ZeroDivisionError, OverflowError):
        return None


def main(source, output):
    runners, kept = {}, 0
    waiting = BoundedSemaphore(4000)  # keeps the reader from loading the whole file into memory

    def throttled(lines):
        for line in lines:
            waiting.acquire()
            yield line

    with gzip.open(source, "rt", encoding="utf-8") as lines, gzip.open(output, "wt", newline="") as file, Pool() as pool:
        writer = csv.writer(file)
        writer.writerow(["runner", *COLUMNS[1:]])
        for count, row in enumerate(pool.imap(summarize, throttled(lines), chunksize=100), 1):
            waiting.release()
            if row:
                row[0] = runners.setdefault(row[0], f"r{len(runners) + 1:04d}")
                writer.writerow(row)
                kept += 1
            if count % 10000 == 0:
                print(f"{count} workouts read, {kept} runs kept, {len(runners)} runners", flush=True)
    print(f"Done. {kept} runs from {len(runners)} runners saved to {output}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
