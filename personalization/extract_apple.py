"""Pull runs, heart rate during runs, and recovery data from an Apple Health export.

    python3 personalization/extract_apple.py PATH_TO/export.xml data/processed/apple_v2

Uses only standard Python. Output stays in the private data folder.
"""
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from xml.etree.ElementTree import iterparse

DAILY = {"HKQuantityTypeIdentifierRestingHeartRate": "resting_hr",
         "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv_ms",
         "HKQuantityTypeIdentifierVO2Max": "vo2max",
         "HKCategoryTypeIdentifierSleepAnalysis": "sleep"}
HEART = "HKQuantityTypeIdentifierHeartRate"


def moment(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S %z")


def main(source, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    runs, counts = [], {}
    with open(folder / "daily_records.csv", "w", newline="") as d, open(folder / "heart_rate.csv", "w", newline="") as h:
        daily, heart = csv.writer(d), csv.writer(h)
        daily.writerow(["kind", "source", "start", "end", "value"])
        heart.writerow(["source", "time_unix", "bpm"])
        context = iterparse(source, events=("start", "end"))
        _, root = next(context)
        for event, item in context:
            if event != "end":
                continue
            if item.tag == "Record":
                kind, origin = item.get("type"), item.get("sourceName")
                if kind in DAILY:
                    daily.writerow([DAILY[kind], origin, item.get("startDate"), item.get("endDate"), item.get("value")])
                    counts[(DAILY[kind], origin)] = counts.get((DAILY[kind], origin), 0) + 1
                elif kind == HEART:
                    heart.writerow([origin, int(moment(item.get("startDate")).timestamp()), item.get("value")])
                root.clear()
            elif item.tag == "Workout":
                if item.get("workoutActivityType") == "HKWorkoutActivityTypeRunning":
                    row = {"source": item.get("sourceName"), "start": item.get("startDate"), "end": item.get("endDate"),
                           "minutes": item.get("duration")}
                    for part in item:
                        kind = (part.get("type") or part.get("key") or "")
                        kind = re.sub("HK(Quantity|Category)TypeIdentifier|HK", "", kind)
                        if part.tag == "WorkoutStatistics":
                            for field in ("average", "maximum", "sum"):
                                if part.get(field):
                                    row[f"{kind}_{field}"] = f"{part.get(field)} {part.get('unit')}"
                        elif part.tag == "MetadataEntry" and re.search("Weather|Elevation|Indoor|METs", kind):
                            row[kind] = part.get("value")
                    runs.append(row)
                root.clear()
    names = sorted({name for run in runs for name in run}, key=lambda n: (n not in ("start", "end", "minutes"), n))
    with open(folder / "runs.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, names)
        writer.writeheader()
        writer.writerows(runs)
    print(f"{len(runs)} running workouts")
    for (kind, origin), number in sorted(counts.items()):
        print(kind, "|", origin, "|", number)


if __name__ == "__main__":
    main(*sys.argv[1:3])
