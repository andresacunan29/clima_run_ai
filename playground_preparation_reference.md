# Clima Run AI | Where each piece of the project lives

Andres Acuna · EGN 6216 · Fall 2026

Open `playground_clean.ipynb` for the current experiment. Keep your existing `playground_updated.ipynb` as the executable history and the record of earlier assignments. This companion is for finding an old calculation without running it. It contains no saved notebook outputs or raw workout traces. The code excerpts are historical source: some write files and issue network requests if copied into Python.

## Which file should I use?

| Task | Open or read |
|:--|:--|
| Run the current comparison or prepare for the meeting | `playground_clean.ipynb`, from the project directory |
| Check how the drift label, split or GPS pace was calculated | The relevant section below; each excerpt names its original cell position |
| Revisit the 14 workout pilot | Historical pilot section below; it uses the first runner, not the current 466 workout cohort |
| Change the preparation pipeline | Make a development copy of the original notebook; review its writes first |
| Explore your own averages and distances | Your existing `my_running_summary.ipynb`; personal results are separate from FitRec |

## What the review found

| Finding in the uploaded 74 cell notebook | Treatment in the working copy |
|:--|:--|
| The title described a data download homework and said no model was trained. Most later work was below the optional weather heading. | The first page now describes the actual experiment and shows the last saved results separately from live code. |
| Two consecutive modeling cells had identical source. Both fit the same four models. | Fit them once; reuse the fitted models for weather comparisons and alerts. |
| The variable feeding FitRec modeling was created at the end of a cell that first wrote personal Apple review notes. Several setup and troubleshooting cells belonged to old kernel sessions. | One setup cell and a direct read of the saved FitRec table. Personal review has its own optional section and variable names. |
| The file creation cell raises `FileExistsError` for an existing frozen split. That traceback was saved. | Preserve the protection. The working copy reads the saved allocation, checks identity and chronology, and compares the split fingerprint if available. It never reassigns cases. |
| Earlier weather instructions say the batch is off, but a later cell turns it on. One pilot batch can write a not-requested table even when requests are off. The Apple weather cell rebuilds its output table, so a rerun is not just a status check. Another early cell rewrites `requirements.txt` with the current environment. | No download, weather call, requirements write, XML scan or preparation output write in the default path. Optional evidence goes to a new directory. |
| Older support counts used 278 matched training rows, including a pending case. The final model and later support check both used 277. | Use the same eligibility filter for the model and planner. Both versions happened to give 8 plans with enough matches at both paces, but their populations differ. |
| Review cases were labeled by their sorted position and some were chosen using outcomes before the split. | Compare the saved case/runner/workout IDs to the frozen allocation instead of generating new case numbers. The final allocation was not scored by these models; one later test case had already been inspected. |
| Completed workout pace, duration and historical weather are available after the fact. | Results are described as retrospective. The minute 10 prediction remains future work. |
| The Apple table has one row per workout and HR source. Sensors from different apps can cover the same physical session. | Count distinct workout IDs within coverage criteria. Use the personal cohort for feasibility; do not feed the seven pending cases into FitRec evaluation. |

## Trace a result back to its inputs

**FitRec.** The early source exploration selected the first running user, sampled 30 runs, then expanded that history to 136. Its pilot used 14 automatically screened runs. A later inventory processed the ten largest running histories; the second runner had 1,755 runs, of which 466 passed. These stages use different cohorts.

1. Raw source: `data/endomondoHR.json.gz`. `summarize_run` calculates time weighted HR, GPS distance, pace, altitude and the screen flags. Expanded summaries live in `data/processed/expanded/workout_features.csv`.
2. Three raw traces used in review were cached in `data/processed/expanded/review_raw_runs.json`. The cases are `case_223` (hold), `case_400` and `case_137` (pending). The cache is not a repository of all raw runs.
3. Frozen allocation: `candidate_split_v1.csv` and `split_settings_v1.json` in the expanded folder. Preserve them together. Selection of review cases preceded allocation.
4. Current model input: `data/processed/expanded/candidates_with_weather_v1.csv`. One training hold lacked weather, one training pending row had weather. The resulting model pool has 277 earlier training and 93 later validation workouts. The 94 test rows are not used to evaluate these models.
5. Existing validation evidence: `evidence/fitrec_validation_v1/model_comparison.csv` and `weather_gain_by_run.csv`. Those prior files are not changed by the clean notebook.

**Personal runs.** The Apple branch uses a different duration minimum (30 minutes) and permits separately counted partial coverage. The saved inventory shows 79 running entries, 51 at least 30 minutes, 28 of these with route references. The HR extract has 23,685 readings across sources. The combined table has 85 workout/source pairs for 51 IDs. Twenty IDs have at least 80% HR coverage in both postwarmup halves; only seven of those also have a calculated GPS pace and matched weather. Six meet the 90% version. This is a coverage funnel, not training approval.

The input files are `data/apple_health/export.xml` and its sibling `workout-routes/`. Private derived files in `data/processed/apple/` include `running_inventory.csv`, `heart_rate_during_runs.csv`, `provisional_hr_labels_v1.csv`, `gps_features_v1.csv`, `apple_weather_v1.csv` and `combined_review_v1.csv`. Per-run notes remain in the original project. Do not interpret GPS pace from covered intervals as the recorded pace over an entire workout.

## Rebuild reference

Numbers below are **cell positions counted from the top of the uploaded notebook, starting at 1**. They are not the changeable execution numbers displayed by VS Code. Each section gives a text string you can search. Expand an excerpt to see the original code. Use the original local project for its execution history. These recipes deliberately do not run when you open the reference.

### 01 · Dataset access and the original 30 run exploration

Cells 1 to 18. Uses the raw and metadata gzip files. Searching for `def parse_record` finds the line reader. The early version writer and weather example belong to this historical assignment.

<details>
<summary>Setup and source locations · original cell 4</summary>

```python
# load the tools used below
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from urllib.request import urlopen
from urllib.parse import urlencode
from importlib import metadata as package_metadata
import sys
import ast
import gzip
import hashlib
import json
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# use the project folder as the starting point
PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# download links from the fitrec website
SOURCE_PAGE = "https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html"
FILES = {
    "endomondoHR.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/endomondoHR.json.gz",
    "endomondoMeta.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/endomondoMeta.json.gz",
}

# start with 30 runs from one runner, just to look at the data
SAMPLE_RUNS = 30
# set this to false if i only want to inspect the workout files
FETCH_WEATHER = True
print("Python version:", sys.version.split()[0])
print("Planned sample:", SAMPLE_RUNS, "runs from one runner")
```

</details>

<details>
<summary>Retrieve sources and record hashes · original cell 6</summary>

```python
manifest_path = DATA_DIR / "source_manifest.json"

# keep the download details from an earlier run if they are already saved
if manifest_path.exists():
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
else:
    old_manifest = {}

def sha256_file(path):
    """read a little at a time and make a fingerprint for the file"""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        # read 1 mib at a time so the whole file does not have to fit in memory
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def retrieve_file(filename, url):
    """download the file if needed and save its size, date and fingerprint"""
    target = DATA_DIR / filename
    retrieved_at = None
    status = "existing local file"

    # only download when the complete file is missing
    if not target.exists():
        print("Downloading:", filename)
        # use a temporary name until the download finishes
        partial = target.with_name(filename + ".part")
        try:
            with urlopen(url, timeout=60) as response, partial.open("wb") as output:
                # copy the download in small chunks
                shutil.copyfileobj(response, output, length=1024 * 1024)
            # check that the download looks like a gzip file
            with partial.open("rb") as check:
                if check.read(2) != b"\x1f\x8b":
                    raise ValueError("The server did not return a gzip dataset.")
            partial.replace(target)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        retrieved_at = datetime.now(timezone.utc).isoformat()
        status = "downloaded by this notebook"
    else:
        print("Using existing file:", filename)

    print("Computing file fingerprint:", filename)
    fingerprint = sha256_file(target)
    # reuse the old download date only if the file fingerprint matches
    earlier = old_manifest.get(filename, {})
    if retrieved_at is None and earlier.get("sha256") == fingerprint:
        retrieved_at = earlier.get("retrieved_at_utc")

    return {
        "source_url": url,
        "source_page": SOURCE_PAGE,
        "dataset_variant": "FitRec raw files; no numbered release on source page",
        "local_path": "data/" + filename,
        "size_bytes": target.stat().st_size,
        "sha256": fingerprint,
        "retrieved_at_utc": retrieved_at,
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "terms": "Academic use only; no redistribution; no commercial use",
    }

source_manifest = {}
for filename, url in FILES.items():
    source_manifest[filename] = retrieve_file(filename, url)

# save the file details, without workout data or passwords
manifest_path.write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
# put the file sizes into a small table
file_sizes = pd.DataFrame([
    {
        "file": filename,
        "compressed_GiB": record["size_bytes"] / (1024 ** 3),
        "retrieval_date_recorded": record["retrieved_at_utc"] is not None,
    }
    for filename, record in source_manifest.items()
])
display(file_sizes.round(3))
print("Published full dataset: 253,020 workouts / 1,104 users")
print("That is a source-reported count, not a full count performed here.")
```

</details>

<details>
<summary>Parse source records and sample the first runner · original cell 8</summary>

```python
def parse_record(line):
    """turn one line into a dictionary without running it as code"""
    try:
        record = json.loads(line)
    # some records use python dictionary syntax instead of json
    except json.JSONDecodeError:
        record = ast.literal_eval(line)
    if not isinstance(record, dict):
        raise ValueError("A workout line was not a dictionary.")
    return record

# empty lists to collect the examples and runs
first_records = []
running_records = []
runner_id = None
scanned_lines = 0
parse_errors = 0

with gzip.open(DATA_DIR / "endomondoHR.json.gz", "rt", encoding="utf-8") as source:
    for line in source:
        scanned_lines += 1
        try:
            record = parse_record(line)
        except (ValueError, SyntaxError, TypeError):
            parse_errors += 1
            continue

        # keep the first five workouts to see what the original records look like
        if len(first_records) < 5:
            first_records.append(record)

        # skip other sports when collecting the running sample
        sport = str(record.get("sport", "")).strip().lower()
        if sport != "run" or record.get("userId") is None:
            continue

        # pick the runner from the first running workout we find
        if runner_id is None:
            runner_id = record["userId"]

        # keep runs only when they belong to that same runner
        if record.get("userId") == runner_id:
            running_records.append(record)

        # stop once the sample is big enough
        if len(running_records) >= SAMPLE_RUNS and len(first_records) >= 5:
            break

if not running_records:
    raise ValueError("No running records were found in the dataset.")

print("Lines scanned to obtain this sample:", scanned_lines)
print("Lines that could not be parsed in the scanned portion:", parse_errors)
print("Running workouts in memory:", len(running_records))
print("Different runners in the sample:", len({r["userId"] for r in running_records}))
print("Heart rate readings in the sample:", sum(len(r.get("heart_rate", [])) for r in running_records))
```

</details>

<details>
<summary>Inspect fields and preview summaries · original cell 10</summary>

```python
inspected_records = first_records + running_records
# collect the field names and remove repeated names
all_fields = sorted({field for record in inspected_records for field in record})
field_rows = []
for field in all_fields:
    present_values = [r[field] for r in inspected_records if field in r]
    # check whether each field contains a list, number or text
    value_types = sorted({type(value).__name__ for value in present_values})
    # also check what is inside the lists
    element_types = sorted({
        type(item).__name__
        for value in present_values if isinstance(value, list)
        for item in value
    })
    field_rows.append({
        "field": field,
        "value_types": ", ".join(value_types),
        "list_element_types": ", ".join(element_types) or "not a list",
        "records_missing_field": sum(field not in r for r in inspected_records),
    })

schema_table = pd.DataFrame(field_rows)
print("Distinct fields in the inspected records:", len(all_fields))
print("This is a sample schema, not a schema audit of the entire dataset.")
display(schema_table)

def safe_preview(records):
    """show a summary without ids, locations or individual sensor readings"""
    rows = []
    for index, record in enumerate(records, start=1):
        # show the number of readings instead of the private values
        rows.append({
            "example": index,
            "sport": record.get("sport"),
            "field_count": len(record),
            "time_readings": len(record.get("timestamp", [])),
            "heart_rate_readings": len(record.get("heart_rate", [])),
            "latitude_readings": len(record.get("latitude", [])),
            "longitude_readings": len(record.get("longitude", [])),
            "altitude_readings": len(record.get("altitude", [])),
            "speed_field_present": "speed" in record,
        })
    return pd.DataFrame(rows)

print("First five source records, shown as summaries:")
display(safe_preview(first_records).head(5))
print("First five running records, shown as summaries:")
display(safe_preview(running_records[:5]))
```

</details>

<details>
<summary>Check sensor lengths, times and missing values · original cell 12</summary>

```python
quality_rows = []
measurement_fields = ["timestamp", "heart_rate", "latitude", "longitude", "altitude"]
for index, record in enumerate(running_records, start=1):
    # turn values that are not numbers into missing values so we can count them
    series = {
        field: pd.to_numeric(pd.Series(record.get(field, []), dtype="object"), errors="coerce")
        for field in measurement_fields
    }
    times = series["timestamp"]
    # subtract the previous timestamp to get the gap in seconds
    gaps = times.diff()
    # check whether the sensor lists have the same number of readings
    lengths = [len(series[field]) for field in measurement_fields]
    latitude = series["latitude"]
    longitude = series["longitude"]
    quality_rows.append({
        "sample_run": index,
        "all_sensor_lengths_match": len(set(lengths)) == 1 and lengths[0] > 0,
        "empty_sensor_fields": sum(length == 0 for length in lengths),
        "missing_or_nonnumeric_values": sum(int(values.isna().sum()) for values in series.values()),
        "nonfinite_numeric_values": sum(int((values.notna() & ~np.isfinite(values)).sum()) for values in series.values()),
        "non_increasing_times": int((gaps <= 0).sum()),
        "largest_gap_seconds": gaps.max(),
        "invalid_coordinates": int((~latitude.between(-90, 90)).sum() + (~longitude.between(-180, 180)).sum()),
    })

quality_table = pd.DataFrame(quality_rows)
# flag repeated times or gaps over 60 seconds for a closer look
# this does not automatically mean the run is unusable
timing_review = (
    (quality_table["non_increasing_times"] > 0)
    | (quality_table["largest_gap_seconds"] > 60)
)
# look for repeated workout ids within this sample
keys = [(r.get("userId"), r.get("id")) for r in running_records]
duplicate_keys = len(keys) - len(set(keys))

display(quality_table)
print("Runs inspected:", len(quality_table))
print("Runs needing timing review:", int(timing_review.sum()))
print("Runs without these two timing flags:", int((~timing_review).sum()))
print("Repeated user/workout ID pairs in this sample:", duplicate_keys)
print("Unflagged does not mean ready for model training.")
```

</details>

<details>
<summary>Inspect metadata and one historical weather match · original cell 14</summary>

```python
# use the first run for both the metadata and weather checks
selected_run = running_records[0]
matching_metadata = None
metadata_lines_scanned = 0
metadata_parse_errors = 0

with gzip.open(DATA_DIR / "endomondoMeta.json.gz", "rt", encoding="utf-8") as source:
    for line in source:
        metadata_lines_scanned += 1
        try:
            record = parse_record(line)
        except (ValueError, SyntaxError, TypeError):
            metadata_parse_errors += 1
            continue
        # match both ids so the metadata belongs to the right workout
        if record.get("id") == selected_run.get("id") and record.get("userId") == selected_run.get("userId"):
            matching_metadata = record
            break

print("Matching metadata found:", matching_metadata is not None)
print("Metadata parse failures in the scanned portion:", metadata_parse_errors)
weather_value = matching_metadata.get("weather") if matching_metadata else None
weather_keys = sorted(weather_value) if isinstance(weather_value, dict) else []
print("Keys in this workout's weather field:", weather_keys)
print("Do not assume a weather category provides temperature or humidity.")

weather_table = pd.DataFrame()
weather_status = "not requested"
weather_request = None
weather_response = None
if FETCH_WEATHER:
    try:
        # get the run times locally and keep them out of the displayed results
        start_time = pd.to_datetime(selected_run["timestamp"][0], unit="s", utc=True)
        end_time = pd.to_datetime(selected_run["timestamp"][-1], unit="s", utc=True)
        weather_request = {
            "latitude": round(float(selected_run["latitude"][0]), 2),
            "longitude": round(float(selected_run["longitude"][0]), 2),
            "start_date": start_time.strftime("%Y-%m-%d"),
            "end_date": end_time.strftime("%Y-%m-%d"),
            "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m",
            "timezone": "UTC",
        }
        # turn the weather settings into a request for the api
        query_url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(weather_request)
        with urlopen(query_url, timeout=30) as response:
            weather_response = json.load(response)
        hourly = pd.DataFrame(weather_response["hourly"])
        hourly["time"] = pd.to_datetime(hourly["time"], utc=True)
        # keep the hourly weather entries that overlap this run
        weather_table = hourly.loc[
            (hourly["time"] >= start_time.floor("h"))
            & (hourly["time"] <= end_time.floor("h"))
        ].copy()
        if weather_table.empty:
            raise ValueError("No hourly weather entries overlap the run.")
        weather_status = "retrieved for one workout"
        # show the weather without the location or date
        display(weather_table.drop(columns="time").reset_index(drop=True))
        print("Weather units:", weather_response.get("hourly_units", {}))
        # save the weather request and response locally so i can check them later
        cache = {"request": weather_request, "response": weather_response,
                 "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
        (DATA_DIR / "historical_weather_cache.json").write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        weather_status = "unavailable: weather matching still needs review"
        print("Weather retrieval did not finish. Check access and the selected record locally.")
        print("No replacement weather values were invented.")
print("Weather status:", weather_status)
```

</details>

<details>
<summary>Record package versions and evidence; historical write · original cell 17</summary>

```python
# check which library versions are installed in this environment
packages = ["pandas", "numpy", "matplotlib", "jupyterlab", "ipykernel"]
installed_versions = {}
missing_packages = []
for package in packages:
    try:
        installed_versions[package] = package_metadata.version(package)
    except package_metadata.PackageNotFoundError:
        missing_packages.append(package)

if missing_packages:
    print("Setup packages missing:", ", ".join(missing_packages))
    print("Install requirements.txt and rerun this cell to record the complete setup.")
else:
    # use == to save the exact version of each library
    requirements = "\n".join(f"{name}=={version}" for name, version in installed_versions.items()) + "\n"
    (PROJECT_DIR / "requirements.txt").write_text(requirements, encoding="utf-8")
    print("requirements.txt now records the installed package versions.")

# save the setup and sample results in a separate folder
evidence_dir = PROJECT_DIR / "evidence"
evidence_dir.mkdir(exist_ok=True)
# these are file details and summary counts, without private workout values
evidence = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "python_version": sys.version.split()[0],
    "installed_package_versions": installed_versions,
    "source_files": source_manifest,
    "published_full_count": {"workouts": 253020, "users": 1104, "basis": "official FitRec page"},
    "sample_selection": "First running user encountered, then first 30 runs for that user in file order",
    "sample_runs": len(running_records),
    "sample_runners": len({r["userId"] for r in running_records}),
    "sample_hr_readings": sum(len(r.get("heart_rate", [])) for r in running_records),
    "workout_lines_scanned": scanned_lines,
    "workout_parse_errors_in_scanned_portion": parse_errors,
    "sample_field_names": all_fields,
    "timing_gap_flag_seconds": 60,
    "sample_runs_needing_timing_review": int(timing_review.sum()),
    "sample_runs_without_timing_flags": int((~timing_review).sum()),
    "sample_duplicate_id_pairs": duplicate_keys,
    "weather_status": weather_status,
    "weather_field_keys_for_one_workout": weather_keys,
    "limitations": "Small convenience sample; no final eligibility rules, full quality audit, or model evaluation yet",
}
(evidence_dir / "dataset_access.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
print("Saved evidence/dataset_access.json")
print("Next: save the notebook, inspect its outputs, and commit the code and evidence.")
```

</details>

<details>
<summary>Count running histories across the full file · original cell 18</summary>

```python
# count how many running workouts each person has
runs_per_runner = Counter()
total_records = 0
parse_failures = 0

# read the file one workout at a time
with gzip.open(
    DATA_DIR / "endomondoHR.json.gz",
    "rt",
    encoding="utf-8"
) as source:

    for line in source:
        total_records += 1

        # skip records that cannot be read and count them
        try:
            record = parse_record(line)
        except (ValueError, SyntaxError, TypeError):
            parse_failures += 1
            continue

        # only count running workouts
        if str(record.get("sport", "")).lower() == "run":
            person_id = record.get("userId")

            if person_id is not None:
                runs_per_runner[person_id] += 1

        # show progress while checking the full file
        if total_records % 50000 == 0:
            print("Records checked:", total_records)

# show counts without printing personal ids
print("Total records checked:", total_records)
print("Records that could not be read:", parse_failures)
print("Running workouts:", sum(runs_per_runner.values()))
print("Runners with running workouts:", len(runs_per_runner))
print("Runs for our current runner:", runs_per_runner.get(runner_id, 0))

# show the ten largest running histories
largest_histories = sorted(
    runs_per_runner.values(),
    reverse=True
)[:10]

print("Ten largest running histories:", largest_histories)
```

</details>

### 02 · The 136 run pilot

Cells 19 to 40. Cache the first runner, calculate workout features and pilot results. Both this section and the later expanded study use `summarize_run`. The weather helper below is shared with the personal branch. Search for `def window_mean` or `def weather_for_run`. Standalone diagnostic and environment cells have been left in the original.

<details>
<summary>Load the first runner’s private cache · original cell 21</summary>

```python
# this block can run after restarting the kernel, without rerunning the downloads
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import ast
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
from IPython.display import display

DATA_DIR = Path.cwd() / "data"
RAW_PATH = DATA_DIR / "endomondoHR.json.gz"
if not RAW_PATH.exists():
    raise FileNotFoundError("Open this notebook in the project folder that contains data/endomondoHR.json.gz")

# 136 comes from the completed full-file inventory above
TARGET_RUN_COUNT = 136
FETCH_CANDIDATE_WEATHER = False
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = DATA_DIR / "current_runner_history.json.gz"

# compare file details before reusing a local cache
source_record = {}
manifest_path = DATA_DIR / "source_manifest.json"
if manifest_path.exists():
    source_record = json.loads(manifest_path.read_text()).get(RAW_PATH.name, {})
source_identity = {
    "recorded_sha256": source_record.get("sha256"),
    "size_bytes": RAW_PATH.stat().st_size,
    "modified_ns": RAW_PATH.stat().st_mtime_ns,
    "selection": "first running user in source, first 136 running records",
}

# try json first, then the python literal format used in some fitrec records
def read_workout(line):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        record = ast.literal_eval(line)
    if not isinstance(record, dict):
        raise ValueError("not a workout dictionary")
    return record

cached_history = None
if CACHE_PATH.exists():
    try:
        with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as source:
            cached_history = json.load(source)
    except (OSError, EOFError, ValueError):
        cached_history = None

if (
    cached_history is not None
    and cached_history.get("source_identity") == source_identity
    and len(cached_history.get("runs", [])) == TARGET_RUN_COUNT
):
    all_runner_runs = cached_history["runs"]
    print("Loaded the saved runner history")
else:
    all_runner_runs = []
    selected_runner = None
    history_parse_failures = 0
    # stop after finding the 136 runs already counted, not after reading every user
    with gzip.open(RAW_PATH, "rt", encoding="utf-8") as source:
        for line in source:
            try:
                record = read_workout(line)
            except (ValueError, SyntaxError, TypeError):
                history_parse_failures += 1
                continue
            if str(record.get("sport", "")).lower() != "run":
                continue
            if record.get("userId") is None:
                continue
            if selected_runner is None:
                selected_runner = record["userId"]
            if record["userId"] == selected_runner:
                all_runner_runs.append(record)
            if len(all_runner_runs) == TARGET_RUN_COUNT:
                break
    print("Unreadable records while collecting this history:", history_parse_failures)
    if len(all_runner_runs) != TARGET_RUN_COUNT:
        raise ValueError("The run count differs from the inventory; check the source before continuing")
    # this cache contains private records and stays inside the ignored data folder
    with gzip.open(CACHE_PATH, "wt", encoding="utf-8") as target:
        json.dump({"source_identity": source_identity, "runs": all_runner_runs}, target)

print("Runs loaded:", len(all_runner_runs))
print("Different runners:", len({record["userId"] for record in all_runner_runs}))
print("The original 30-run exploration remains above")
```

</details>

<details>
<summary>Screen rules, HR target and GPS pace · original cell 23</summary>

```python
# these are starting rules for data review, not medical limits
SCREEN_RULES = {
    "warmup_minutes": 10,
    "minimum_duration_minutes": 40,
    "maximum_gap_seconds": 60,
    "maximum_speed_cv": 0.10,
    "maximum_half_speed_change": 0.05,
    "maximum_absolute_grade_percent": 3,
    "minimum_flat_distance_fraction": 0.95,
    "hr_jump_bpm": 30,
    "hr_jump_interval_seconds": 10,
}

# weight an interval only by the time that falls inside the window
def window_mean(times, values, start, end):
    weights = np.maximum(
        0, np.minimum(times[1:], end) - np.maximum(times[:-1], start)
    )
    if weights.sum() <= 0:
        return np.nan
    return float(np.average(values[:-1], weights=weights))

# make one summary row from one workout
def summarize_run(record):
    row = {
        "workout_id": record.get("id"),
        "runner_id": record.get("userId"),
        "duration_minutes": np.nan,
        "start_utc": None,
        "end_utc": None,
        "weather_latitude": np.nan,
        "weather_longitude": np.nan,
        "mean_altitude_m": np.nan,
        "pace_min_mile": np.nan,
        "drift_bpm": np.nan,
        "late_hr_bpm": np.nan,
        "speed_cv": np.nan,
        "half_speed_change": np.nan,
        "flat_distance_fraction": np.nan,
    }
    issues = []
    fields = ["timestamp", "heart_rate", "latitude", "longitude", "altitude"]
    arrays = {}
    for field in fields:
        values = record.get(field, [])
        if not isinstance(values, (list, tuple)):
            issues.append("missing or invalid sensor arrays")
            break
        arrays[field] = pd.to_numeric(
            pd.Series(values, dtype="object"), errors="coerce"
        ).to_numpy(dtype=float)
    if not issues:
        lengths = [len(values) for values in arrays.values()]
        if min(lengths) < 2 or len(set(lengths)) != 1:
            issues.append("missing or unequal sensor arrays")
        elif not all(np.isfinite(values).all() for values in arrays.values()):
            issues.append("missing or invalid sensor values")
    if issues:
        row.update(screen_pass=False, review_reasons="; ".join(issues))
        return row

    timestamps = arrays["timestamp"]
    hr = arrays["heart_rate"]
    lat = arrays["latitude"]
    lon = arrays["longitude"]
    altitude = arrays["altitude"]
    if np.any(np.diff(timestamps) <= 0):
        issues.append("timestamps do not increase")
    if np.any((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)):
        issues.append("invalid coordinates")
    if np.any(hr <= 0):
        issues.append("nonpositive heart rate")
    if issues:
        row.update(screen_pass=False, review_reasons="; ".join(issues))
        return row

    # keep elapsed time in minutes and pace in minutes per mile
    times = (timestamps - timestamps[0]) / 60
    end = float(times[-1])
    warmup = SCREEN_RULES["warmup_minutes"]
    row["duration_minutes"] = end
    row["start_utc"] = pd.to_datetime(timestamps[0], unit="s", utc=True).isoformat()
    row["end_utc"] = pd.to_datetime(timestamps[-1], unit="s", utc=True).isoformat()
    # keep weather coordinates private, without printing them
    row["weather_latitude"] = round(float(lat[0]), 2)
    row["weather_longitude"] = round(float(lon[0]), 2)
    row["mean_altitude_m"] = window_mean(times, altitude, warmup, end)
    if end < SCREEN_RULES["minimum_duration_minutes"]:
        issues.append("shorter than 40 minutes")
    if end <= warmup:
        row.update(screen_pass=False, review_reasons="; ".join(issues))
        return row

    left, right = times[:-1], times[1:]
    gap_minutes = right - left
    analyzed = right > warmup
    row["largest_analysis_gap_seconds"] = float(np.max(gap_minutes[analyzed]) * 60)
    if row["largest_analysis_gap_seconds"] > SCREEN_RULES["maximum_gap_seconds"]:
        issues.append("recording gap over 60 seconds")
    # flag sudden changes for review without replacing any hr values
    jumps = (
        (np.abs(np.diff(hr)) >= SCREEN_RULES["hr_jump_bpm"])
        & (gap_minutes * 60 <= SCREEN_RULES["hr_jump_interval_seconds"])
        & analyzed
    )
    row["hr_jump_flags"] = int(jumps.sum())
    if jumps.any():
        issues.append("sudden heart rate change")

    midpoint = warmup + (end - warmup) / 2
    first_hr = window_mean(times, hr, warmup, midpoint)
    second_hr = window_mean(times, hr, midpoint, end)
    row["first_half_hr_bpm"] = first_hr
    row["second_half_hr_bpm"] = second_hr
    row["drift_bpm"] = second_hr - first_hr
    row["late_hr_bpm"] = window_mean(times, hr, end - 10, end)
    # diagnostic targets stay flagged if sensor or workload checks fail

    # haversine estimates the distance between consecutive gps points
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    a = np.sin(np.diff(lat_r) / 2) ** 2 + (
        np.cos(lat_r[:-1]) * np.cos(lat_r[1:])
        * np.sin(np.diff(lon_r) / 2) ** 2
    )
    step_m = 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    elevation_change = np.diff(altitude)

    # split gps intervals proportionally when a boundary cuts through them
    def distance_between(start, stop):
        overlap = np.maximum(0, np.minimum(right, stop) - np.maximum(left, start))
        return float(np.sum(step_m * overlap / gap_minutes))

    first_speed = distance_between(warmup, midpoint) / (midpoint - warmup)
    second_speed = distance_between(midpoint, end) / (end - midpoint)
    distance_m = distance_between(warmup, end)
    if distance_m <= 0 or first_speed <= 0:
        issues.append("no usable gps distance")
        row.update(screen_pass=False, review_reasons="; ".join(issues))
        return row
    row["estimated_miles_after_warmup"] = distance_m / 1609.344
    row["pace_min_mile"] = (end - warmup) / row["estimated_miles_after_warmup"]
    row["half_speed_change"] = abs(second_speed - first_speed) / first_speed

    # use one-minute bins to avoid judging steadiness from every gps wiggle
    edges = np.append(np.arange(warmup, end, 1.0), end)
    speeds, durations, distances, grades = [], [], [], []
    for start, stop in zip(edges[:-1], edges[1:]):
        overlap = np.maximum(0, np.minimum(right, stop) - np.maximum(left, start))
        fraction = overlap / gap_minutes
        metres = float(np.sum(step_m * fraction))
        climb = float(np.sum(elevation_change * fraction))
        durations.append(stop - start)
        speeds.append(metres / (stop - start))
        distances.append(metres)
        grades.append(100 * climb / metres if metres > 0 else np.nan)
    speeds = np.asarray(speeds)
    mean_speed = np.average(speeds, weights=durations)
    variance = np.average((speeds - mean_speed) ** 2, weights=durations)
    row["speed_cv"] = float(np.sqrt(variance) / mean_speed)
    flat = np.abs(np.asarray(grades)) <= SCREEN_RULES["maximum_absolute_grade_percent"]
    row["flat_distance_fraction"] = float(np.sum(np.asarray(distances)[flat]) / np.sum(distances))
    if row["speed_cv"] > SCREEN_RULES["maximum_speed_cv"]:
        issues.append("pace varies within the run")
    if row["half_speed_change"] > SCREEN_RULES["maximum_half_speed_change"]:
        issues.append("different speeds between halves")
    if row["flat_distance_fraction"] < SCREEN_RULES["minimum_flat_distance_fraction"]:
        issues.append("terrain is not mostly flat or altitude is noisy")
    row.update(screen_pass=not issues, review_reasons="; ".join(issues))
    return row
```

</details>

<details>
<summary>Create screened tables and quality counts · original cell 25</summary>

```python
# summarize each run once instead of copying the plotting code 136 times
summary_rows = []
for record in all_runner_runs:
    summary_rows.append(summarize_run(record))
run_features = pd.DataFrame(summary_rows)
run_features["review_reasons"] = run_features["review_reasons"].fillna("")

# repeated or missing ids cannot quietly become separate training examples
duplicates = run_features.duplicated(["runner_id", "workout_id"], keep=False)
missing_ids = run_features[["runner_id", "workout_id"]].isna().any(axis=1)
for mask, reason in [(duplicates, "duplicate workout key"), (missing_ids, "missing workout key")]:
    run_features.loc[mask, "screen_pass"] = False
    run_features.loc[mask, "review_reasons"] = (
        run_features.loc[mask, "review_reasons"] + "; " + reason
    ).str.strip("; ")

# candidate means passed this automatic screen, still waiting for visual review
candidate_table = run_features.loc[run_features["screen_pass"]].copy()
candidate_table = candidate_table.sort_values("start_utc").reset_index(drop=True)
candidate_table["manual_review_status"] = "pending"

# save detailed tables privately, without uploading fitrec records to github
run_features.to_csv(PROCESSED_DIR / "workout_features.csv", index=False)
candidate_table.to_csv(PROCESSED_DIR / "screened_candidates.csv", index=False)

print("Runs checked:", len(run_features))
print("Passed the initial automatic screen:", len(candidate_table))
print("Need review or do not fit these initial rules:", int((~run_features["screen_pass"]).sum()))
print("Duplicate workout keys:", int(duplicates.sum()))
print("No runs have been manually approved for training yet")

# one run can have more than one issue, so these counts overlap
reasons = Counter()
for value in run_features.loc[~run_features["screen_pass"], "review_reasons"]:
    reasons.update(value.split("; "))
reason_table = pd.DataFrame(reasons.most_common(), columns=["review_reason", "runs"])
display(reason_table)

# show readable summaries without ids, dates or coordinates
preview = run_features[["duration_minutes", "pace_min_mile", "screen_pass", "review_reasons"]].head(10).copy()
preview.insert(0, "example", range(1, len(preview) + 1))
display(preview.round(2))

# shared evidence contains counts and rules, not private records
quality_report = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "source": "FitRec raw endomondoHR.json.gz",
    "source_sha256_from_manifest": source_record.get("sha256"),
    "selection": "136 runs from the first running user, following the full inventory",
    "runs_checked": len(run_features),
    "automatic_screen_passes": len(candidate_table),
    "manual_approvals": 0,
    "rules": SCREEN_RULES,
    "review_reason_counts_overlap": dict(reasons),
    "targets": {
        "drift": "time-weighted second minus first half HR after minute 10, in bpm",
        "late_hr": "time-weighted HR during the final 10 minutes, in bpm",
        "interval_assumption": "left HR value held constant until next timestamp",
    },
    "notes": "provisional screen, no training split or trained model created by this block",
}
EVIDENCE_DIR = Path.cwd() / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)
(EVIDENCE_DIR / "runner_preparation.json").write_text(
    json.dumps(quality_report, indent=2), encoding="utf-8"
)
print("Saved private feature tables and evidence/runner_preparation.json")
```

</details>

<details>
<summary>Weather request, cache and overlap weights · original cell 28</summary>

```python
# store responses locally so rerunning the cell does not repeat the calls
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
import time

WEATHER_DIR = DATA_DIR / "weather_cache"
WEATHER_DIR.mkdir(parents=True, exist_ok=True)
WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FIELDS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m"]

# one request uses rounded coordinates and utc dates, never heart rate
def weather_for_run(row):
    start = pd.Timestamp(row["start_utc"])
    end = pd.Timestamp(row["end_utc"])
    parameters = {
        "latitude": float(row["weather_latitude"]),
        "longitude": float(row["weather_longitude"]),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(WEATHER_FIELDS),
        "timezone": "UTC",
    }
    # identical place/date requests share the same cached response
    key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    path = WEATHER_DIR / f"{key}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        payload = cached["response"]
    else:
        for attempt in range(3):
            try:
                with urlopen(WEATHER_API + "?" + urlencode(parameters), timeout=30) as response:
                    payload = json.load(response)
                if payload.get("error") or "hourly" not in payload:
                    raise ValueError("weather response has no hourly data")
                break
            except HTTPError as error:
                if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2 ** attempt)
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        cached = {
            "requested_at_utc": datetime.now(timezone.utc).isoformat(),
            "api": WEATHER_API,
            "parameters": parameters,
            "weather_model": "provider default best match",
            "response": payload,
        }
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(cached), encoding="utf-8")
        temporary.replace(path)
        time.sleep(0.3)

    hourly = pd.DataFrame(payload["hourly"])
    hour_start = pd.to_datetime(hourly["time"], utc=True)
    # approximate each hourly value as constant until the next hour
    overlap_start = hour_start.where(hour_start > start, start)
    hour_end = hour_start + pd.Timedelta(hours=1)
    overlap_end = hour_end.where(hour_end < end, end)
    weights = (overlap_end - overlap_start).dt.total_seconds().clip(lower=0)
    used = weights > 0
    if not np.isclose(weights.sum(), (end - start).total_seconds()):
        raise ValueError("weather does not cover the full workout")
    expected_units = {
        "temperature_2m": "°C",
        "relative_humidity_2m": "%",
        "dew_point_2m": "°C",
    }
    result = {}
    output_names = ["temperature_c", "humidity_percent", "dew_point_c"]
    for field, name in zip(WEATHER_FIELDS, output_names):
        if payload.get("hourly_units", {}).get(field) != expected_units[field]:
            raise ValueError("unexpected weather units")
        values = pd.to_numeric(hourly.loc[used, field], errors="coerce")
        if not np.isfinite(values).all():
            raise ValueError("missing weather inside the workout")
        if field == "relative_humidity_2m" and not values.between(0, 100).all():
            raise ValueError("invalid humidity")
        result[name] = float(np.average(values, weights=weights[used]))
    result["weather_cache_key"] = key
    result["weather_retrieved_at_utc"] = cached["requested_at_utc"]
    return result
```

</details>

<details>
<summary>Historical pilot weather batch · original cell 31</summary>

```python
# leave this false until the location/date requests to open-meteo are approved
candidate_weather_table = candidate_table.copy()
if not FETCH_CANDIDATE_WEATHER:
    candidate_weather_table["weather_status"] = "not_requested"
    print("Batch weather is off; no new weather requests were sent by this cell")
else:
    weather_rows = []
    for position, (_, row) in enumerate(candidate_table.iterrows(), start=1):
        result = row.to_dict()
        try:
            result.update(weather_for_run(row))
            result["weather_status"] = "matched"
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError) as error:
            # do not print a request url containing location details
            result["weather_status"] = "needs_review_" + type(error).__name__
        weather_rows.append(result)
        print("Weather checked:", position, "of", len(candidate_table), result["weather_status"])
    if weather_rows:
        candidate_weather_table = pd.DataFrame(weather_rows)
    else:
        candidate_weather_table["weather_status"] = pd.Series(dtype=str)

candidate_weather_table.to_csv(PROCESSED_DIR / "candidates_with_weather.csv", index=False)
weather_counts = candidate_weather_table["weather_status"].value_counts().to_dict()
print("Weather status counts:", weather_counts)
(EVIDENCE_DIR / "weather_batch_summary.json").write_text(
    json.dumps({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_count": len(candidate_weather_table),
        "status_counts": {key: int(value) for key, value in weather_counts.items()},
        "attribution": "Weather data by Open-Meteo, CC BY 4.0; joined and time weighted",
        "limitations": "historical area estimates, not forecasts or on-run weather measurements",
    }, indent=2), encoding="utf-8"
)
print("These are candidates, not a validated recommendation model")
```

</details>

<details>
<summary>Plot the passing and terrain review examples · original cell 32</summary>

```python
import matplotlib.pyplot as plt

# choose one passing run and one flagged only for terrain
passing = run_features.loc[run_features["screen_pass"]].head(1)

terrain_only = run_features.loc[
    run_features["review_reasons"].eq(
        "terrain is not mostly flat or altitude is noisy"
    )
].head(1)

examples = [
    ("Passed the initial screen", passing),
    ("Flagged only for terrain", terrain_only),
]

for title, selection in examples:
    if selection.empty:
        print("No example available:", title)
        continue

    # find the original measurements for this summary row
    summary = selection.iloc[0]

    record = next(
        run for run in all_runner_runs
        if run.get("id") == summary["workout_id"]
        and run.get("userId") == summary["runner_id"]
    )

    times = np.asarray(record["timestamp"], dtype=float)
    minutes = (times - times[0]) / 60

    # convert gps coordinates for the distance calculation
    lat = np.radians(record["latitude"])
    lon = np.radians(record["longitude"])

    a = np.sin(np.diff(lat) / 2) ** 2 + (
        np.cos(lat[:-1])
        * np.cos(lat[1:])
        * np.sin(np.diff(lon) / 2) ** 2
    )

    step_m = (
        2 * 6371000
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    gaps = np.diff(minutes)

    # calculate one pace per minute after warmup
    warmup = SCREEN_RULES["warmup_minutes"]

    edges = np.append(
        np.arange(warmup, minutes[-1], 1.0),
        minutes[-1],
    )

    paces = []

    for start, end in zip(edges[:-1], edges[1:]):
        overlap = np.maximum(
            0,
            np.minimum(minutes[1:], end)
            - np.maximum(minutes[:-1], start),
        )

        miles = np.sum(step_m * overlap / gaps) / 1609.344

        paces.append(
            (end - start) / miles if miles > 0 else np.nan
        )

    # show heart rate, pace and altitude on the same time axis
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 8), sharex=True
    )

    fig.suptitle(title)

    axes[0].plot(
        minutes, record["heart_rate"], color="firebrick"
    )
    axes[0].set_ylabel("Heart rate (bpm)")

    axes[1].plot(
        (edges[:-1] + edges[1:]) / 2,
        paces,
        color="steelblue",
    )
    axes[1].set_ylabel("GPS pace\n(min/mile, 1-min bins)")
    axes[1].invert_yaxis()

    axes[2].plot(
        minutes, record["altitude"], color="darkorange"
    )
    axes[2].set_ylabel("Recorded altitude\n(source units, assumed m)")
    axes[2].set_xlabel("Minutes into the run")

    # mark the two boundaries used for our comparison
    midpoint = warmup + (minutes[-1] - warmup) / 2

    for ax in axes:
        ax.axvline(
            warmup, color="gray",
            linestyle=":", label="Warmup ends"
        )
        ax.axvline(
            midpoint, color="purple",
            linestyle="--", label="Halfway after warmup"
        )
        ax.grid(alpha=0.25)

    axes[0].legend()
    plt.tight_layout()
    plt.show()

    print(
        "Speed CV:",
        round(100 * summary["speed_cv"], 1), "%"
    )
    print(
        "Distance on estimated flat segments:",
        round(100 * summary["flat_distance_fraction"], 1), "%"
    )
    print(
        "Diagnostic drift:",
        round(summary["drift_bpm"], 1), "bpm"
    )
```

</details>

<details>
<summary>Check warmup sensitivity for one example · original cell 33</summary>

```python
# select the first passing run again
selected_summary = run_features.loc[
    run_features["screen_pass"]
].iloc[0]

selected_record = next(
    run for run in all_runner_runs
    if run.get("id") == selected_summary["workout_id"]
    and run.get("userId") == selected_summary["runner_id"]
)

times = np.asarray(selected_record["timestamp"], dtype=float)
minutes = (times - times[0]) / 60
heart_rate = np.asarray(
    selected_record["heart_rate"], dtype=float
)

# compare three warmup windows without changing our screening rules
warmup_checks = []

for warmup in [10, 12, 15]:
    end = minutes[-1]
    midpoint = warmup + (end - warmup) / 2

    first_hr = window_mean(
        minutes, heart_rate, warmup, midpoint
    )
    second_hr = window_mean(
        minutes, heart_rate, midpoint, end
    )

    warmup_checks.append({
        "warmup_minutes": warmup,
        "first_half_hr": first_hr,
        "second_half_hr": second_hr,
        "drift_bpm": second_hr - first_hr,
    })

display(pd.DataFrame(warmup_checks).round(2))
```

</details>

<details>
<summary>Compare pilot models: 10 training and 4 validation · original cell 37</summary>

```python
# compare weather inputs using the same workouts and split
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata as metadata

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

project = Path.cwd()
input_path = project / "data/processed/candidates_with_weather.csv"
output_folder = project / "evidence/weather_experiment"
output_folder.mkdir(parents=True, exist_ok=True)

runs = pd.read_csv(input_path)
runs["start_utc"] = pd.to_datetime(runs["start_utc"], utc=True)

basic_features = ["pace_min_mile", "duration_minutes"]
weather_features = basic_features + [
    "temperature_c",
    "humidity_percent",
]
target = "drift_bpm"

# stop rather than silently change the original experiment sample
assert len(runs) == 14
assert runs["runner_id"].nunique() == 1
assert runs["weather_status"].eq("matched").all()
assert not runs.duplicated(["runner_id", "workout_id"]).any()
assert np.isfinite(runs[weather_features + [target]]).all().all()

runs = runs.sort_values("start_utc").reset_index(drop=True)

train = runs.iloc[:10].copy()
validation = runs.iloc[10:].copy()

# keep complete workouts separated in time
train_keys = set(zip(train["runner_id"], train["workout_id"]))
validation_keys = set(
    zip(validation["runner_id"], validation["workout_id"])
)

assert not train_keys.intersection(validation_keys)
assert train["start_utc"].max() < validation["start_utc"].min()

candidates = {
    "training_mean": (
        DummyRegressor(strategy="mean"),
        basic_features,
    ),
    "ridge_without_weather": (
        make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0, solver="svd"),
        ),
        basic_features,
    ),
    "ridge_with_weather": (
        make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0, solver="svd"),
        ),
        weather_features,
    ),
}

results = []
case_errors = pd.DataFrame({
    "case": [
        f"validation_{number + 1}"
        for number in range(len(validation))
    ]
})

for name, (model, features) in candidates.items():
    # each scaler learns only from the training workouts
    model.fit(train[features], train[target])
    predictions = model.predict(validation[features])

    assert np.isfinite(predictions).all()

    results.append({
        "model": name,
        "training_runs": len(train),
        "validation_runs": len(validation),
        "mae_bpm": mean_absolute_error(
            validation[target], predictions
        ),
        "rmse_bpm": np.sqrt(
            mean_squared_error(validation[target], predictions)
        ),
    })

    # save errors without sharing workout ids or locations
    case_errors[name + "_signed_error_bpm"] = (
        predictions - validation[target].to_numpy()
    )

results = pd.DataFrame(results)

baseline_mae = results.loc[
    results["model"].eq("training_mean"), "mae_bpm"
].iloc[0]

results["improvement_vs_mean_percent"] = (
    100 * (baseline_mae - results["mae_bpm"]) / baseline_mae
)

# check weather coverage using training data only
weather_coverage = []

for column in ["temperature_c", "humidity_percent"]:
    outside = (
        (validation[column] < train[column].min())
        | (validation[column] > train[column].max())
    )

    weather_coverage.append({
        "feature": column,
        "training_min": train[column].min(),
        "training_max": train[column].max(),
        "validation_runs_outside_range": int(outside.sum()),
    })

weather_coverage = pd.DataFrame(weather_coverage)

# record the exact input file and settings behind the results
configuration = {
    "input_sha256": hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest(),
    "python": platform.python_version(),
    "packages": {
        name: metadata.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "scipy"]
    },
    "basic_features": basic_features,
    "weather_features": weather_features,
    "target": target,
    "ridge_alpha": 1.0,
    "ridge_solver": "svd",
    "split": "oldest 10 training, latest 4 development validation",
    "scaling": "fitted on training only",
    "parameter_search": False,
    "final_test_runs": 0,
    "limitations": [
        "14 automatic candidates with labels still needing review",
        "4 development validation workouts",
        "historical weather rather than forecasts",
        "actual pace and duration used as planned input proxies",
    ],
}

results.to_csv(output_folder / "results.csv", index=False)
case_errors.to_csv(output_folder / "case_errors.csv", index=False)
weather_coverage.to_csv(
    output_folder / "weather_coverage.csv", index=False
)
(output_folder / "configuration.json").write_text(
    json.dumps(configuration, indent=2),
    encoding="utf-8",
)

print("model comparison:")
print(results.round(3).to_string(index=False))

print("\nweather coverage:")
print(weather_coverage.round(2).to_string(index=False))

print("\nindividual prediction errors:")
print(case_errors.round(3).to_string(index=False))

print("\nsaved evidence in:", output_folder.relative_to(project))
```

</details>

<details>
<summary>Pilot support checks · original cell 38</summary>

```python
# count matching training runs without using validation outcomes
support_rows = []

for number, (_, planned_run) in enumerate(
    validation.iterrows(), start=1
):
    # compare the observed pace and a steady option 30 seconds slower
    pace_options = {
        "observed_pace": planned_run["pace_min_mile"],
        "30_seconds_slower": planned_run["pace_min_mile"] + 0.5,
    }

    for option, planned_pace in pace_options.items():
        similar = (
            (train["pace_min_mile"].sub(planned_pace).abs() <= 0.5)
            & (
                train["duration_minutes"]
                .sub(planned_run["duration_minutes"])
                .abs() <= 10
            )
            & (
                train["temperature_c"]
                .sub(planned_run["temperature_c"])
                .abs() <= 3
            )
            & (
                train["humidity_percent"]
                .sub(planned_run["humidity_percent"])
                .abs() <= 10
            )
            & (
                train["mean_altitude_m"]
                .sub(planned_run["mean_altitude_m"])
                .abs() <= 100
            )
        )

        count = int(similar.sum())

        support_rows.append({
            "case": f"validation_{number}",
            "pace_option": option,
            "matching_training_runs": count,
            "meets_ten_run_count": count >= 10,
        })

support_table = pd.DataFrame(support_rows)

print(support_table.to_string(index=False))

support_table.to_csv(
    output_folder / "support_counts.csv",
    index=False,
)

print("\nthese counts do not establish prediction accuracy")
print("manual label review and other output checks remain unfinished")
```

</details>

<details>
<summary>Diagnose filtering conditions · original cell 39</summary>

```python
# check which conditions limit support for each observed plan
diagnostic_rows = []

for number, (_, plan) in enumerate(validation.iterrows(), start=1):
    checks = {
        "pace": (
            train["pace_min_mile"]
            .sub(plan["pace_min_mile"]).abs() <= 0.5
        ),
        "duration": (
            train["duration_minutes"]
            .sub(plan["duration_minutes"]).abs() <= 10
        ),
        "temperature": (
            train["temperature_c"]
            .sub(plan["temperature_c"]).abs() <= 3
        ),
        "humidity": (
            train["humidity_percent"]
            .sub(plan["humidity_percent"]).abs() <= 10
        ),
        "altitude": (
            train["mean_altitude_m"]
            .sub(plan["mean_altitude_m"]).abs() <= 100
        ),
    }

    row = {"case": f"validation_{number}"}

    # individual counts show whether each condition has any coverage
    for name, matches in checks.items():
        row[name + "_matches"] = int(matches.sum())

    # cumulative counts show where the combined group becomes empty
    combined = pd.Series(True, index=train.index)

    for name, matches in checks.items():
        combined = combined & matches
        row["after_" + name] = int(combined.sum())

    diagnostic_rows.append(row)

support_diagnostics = pd.DataFrame(diagnostic_rows)

print(support_diagnostics.to_string(index=False))

support_diagnostics.to_csv(
    output_folder / "support_diagnostics.csv",
    index=False,
)
```

</details>

### 03 · Expanded FitRec preparation and review

Cells 41 to 51. Requires the full inventory and the workout feature function. Search for `wanted_cases =` to find the original trace loader. The historical split builder refuses to replace an existing split; do not delete the split to bypass that check. The final excerpt below is the older, 278 row support check.

<details>
<summary>Expand to the ten largest histories · original cell 41</summary>

```python
# review larger histories using the same workout rules
from collections import Counter
from pathlib import Path
import ast
import gzip
import json
import pandas as pd

# choose histories by size before looking at model performance
largest_runners = sorted(
    runs_per_runner,
    key=lambda person: (-runs_per_runner[person], str(person))
)[:10]

selected_runners = set(largest_runners)

# use local labels in shared summaries instead of source ids
runner_labels = {
    person: f"runner_{number + 1:02d}"
    for number, person in enumerate(largest_runners)
}

expanded_folder = Path.cwd() / "data/processed/expanded"
expanded_folder.mkdir(parents=True, exist_ok=True)

expanded_rows = []
parse_errors = 0
preparation_errors = Counter()
selected_seen = Counter()

with gzip.open(
    DATA_DIR / "endomondoHR.json.gz",
    "rt",
    encoding="utf-8"
) as source:

    for line_number, line in enumerate(source, start=1):
        try:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = ast.literal_eval(line)

            if not isinstance(record, dict):
                raise ValueError("record is not a dictionary")

        except (ValueError, SyntaxError, TypeError):
            parse_errors += 1
            continue

        person = record.get("userId")

        if (
            str(record.get("sport", "")).lower() == "run"
            and person in selected_runners
        ):
            selected_seen[person] += 1

            try:
                # reuse our existing calculations and quality rules
                summary = summarize_run(record)
                summary["history_label"] = runner_labels[person]
                expanded_rows.append(summary)

            except (
                ValueError, TypeError, KeyError,
                IndexError, ZeroDivisionError, OverflowError
            ) as error:
                preparation_errors[
                    (runner_labels[person], type(error).__name__)
                ] += 1

        if line_number % 50000 == 0:
            print(
                "source records checked:", line_number,
                "| workouts prepared:", len(expanded_rows),
                flush=True
            )

# save the detailed table privately without replacing our original files
expanded_features = pd.DataFrame(expanded_rows)

if expanded_features.empty:
    raise ValueError("no workouts were prepared")

expanded_features.to_csv(
    expanded_folder / "workout_features.csv",
    index=False
)

# report every selected history, including preparation failures
coverage_rows = []

for person in largest_runners:
    label = runner_labels[person]

    person_rows = expanded_features.loc[
        expanded_features["history_label"].eq(label)
    ]

    passes = (
        person_rows["screen_pass"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    coverage_rows.append({
        "history": label,
        "inventory_runs": runs_per_runner[person],
        "source_runs_found": selected_seen[person],
        "prepared_runs": len(person_rows),
        "automatic_passes": int(passes.sum()),
        "flagged_runs": int((~passes).sum()),
        "preparation_failures": sum(
            count
            for (history, error_type), count
            in preparation_errors.items()
            if history == label
        ),
    })

history_coverage = pd.DataFrame(coverage_rows)

# this summary contains counts rather than individual workout records
evidence_folder = Path.cwd() / "evidence/expanded_preparation"
evidence_folder.mkdir(parents=True, exist_ok=True)

history_coverage.to_csv(
    evidence_folder / "history_coverage.csv",
    index=False
)

print("\nhistory coverage:")
print(history_coverage.to_string(index=False))

print("\nsource parse errors:", parse_errors)
print("preparation errors by history and type:")
print(dict(preparation_errors))
print("\nprivate workout table saved in data/processed/expanded")
```

</details>

<details>
<summary>Inspect current runner candidates · original cell 42</summary>

```python
# inspect the larger candidate history without repeating preparation
from pathlib import Path
import pandas as pd
import numpy as np

expanded_path = (
    Path.cwd()
    / "data/processed/expanded/workout_features.csv"
)

expanded = pd.read_csv(expanded_path)

passed = (
    expanded["screen_pass"]
    .astype(str)
    .str.lower()
    .eq("true")
)

larger_candidates = expanded.loc[
    expanded["history_label"].eq("runner_02") & passed
].copy()

required = [
    "pace_min_mile",
    "duration_minutes",
    "drift_bpm",
    "mean_altitude_m",
    "weather_latitude",
    "weather_longitude",
]

print("candidate workouts:", len(larger_candidates))

print("\nmissing numeric values:")
print(larger_candidates[required].isna().sum())

print("\nnonfinite numeric values:")
print((~np.isfinite(larger_candidates[required])).sum())

print("\nduplicate workouts:")
print(
    larger_candidates.duplicated(
        ["runner_id", "workout_id"]
    ).sum()
)

print("\npace duration and target coverage:")
print(
    larger_candidates[
        ["pace_min_mile", "duration_minutes", "drift_bpm"]
    ].agg(["min", "median", "max"]).round(2)
)

starts = pd.to_datetime(
    larger_candidates["start_utc"],
    utc=True,
    errors="coerce",
)

ends = pd.to_datetime(
    larger_candidates["end_utc"],
    utc=True,
    errors="coerce",
)

print("\ninvalid workout times:", int(
    (starts.isna() | ends.isna() | (ends <= starts)).sum()
))
```

</details>

<details>
<summary>Select cases for manual review · original cell 43</summary>

```python
from pathlib import Path
import pandas as pd
import numpy as np

# load the saved table without repeating the long preparation
expanded = pd.read_csv(
    Path.cwd() / "data/processed/expanded/workout_features.csv"
)

passed = (
    expanded["screen_pass"]
    .astype(str)
    .str.lower()
    .eq("true")
)

candidates = expanded.loc[
    expanded["history_label"].eq("runner_02") & passed
].copy()

# keep the runs in time order and give them local review labels
candidates["start_utc"] = pd.to_datetime(
    candidates["start_utc"], utc=True, errors="raise"
)

candidates = candidates.sort_values("start_utc").reset_index(drop=True)

candidates["review_case"] = [
    f"case_{number:03d}"
    for number in range(1, len(candidates) + 1)
]

# start with the eight largest changes in either direction
extreme_indices = (
    candidates["drift_bpm"]
    .abs()
    .nlargest(8)
    .index
)

# also include examples spread across the rest of the drift values
ordered = candidates.sort_values("drift_bpm")

comparison_indices = ordered.iloc[
    np.linspace(0, len(ordered) - 1, 6, dtype=int)
].index

review_indices = extreme_indices.union(comparison_indices)
review = candidates.loc[review_indices].copy()

review["manual_review_status"] = "pending"

# show useful measurements without printing ids or locations
columns = [
    "review_case",
    "duration_minutes",
    "pace_min_mile",
    "first_half_hr_bpm",
    "second_half_hr_bpm",
    "drift_bpm",
    "hr_jump_flags",
    "manual_review_status",
]

print("total candidate workouts:", len(candidates))
print("workouts selected for review:", len(review))

display(
    review[columns]
    .sort_values("drift_bpm")
    .round(2)
)

# keep the detailed review list private for finding the original runs
review_folder = Path.cwd() / "data/processed/expanded"
review.to_csv(
    review_folder / "manual_review_queue.csv",
    index=False,
)

print("no workouts were removed or approved")
```

</details>

<details>
<summary>Retrieve the three raw traces and reconstruct minute pace · original cell 44</summary>

```python
from pathlib import Path
import ast
import gzip
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# load the review list we saved in the previous cell
project = Path.cwd()
review_folder = project / "data/processed/expanded"

review_queue = pd.read_csv(
    review_folder / "manual_review_queue.csv"
)

wanted_cases = ["case_223", "case_400", "case_137"]

selected = review_queue.loc[
    review_queue["review_case"].isin(wanted_cases)
].copy()

if len(selected) != len(wanted_cases):
    raise ValueError("some review cases are missing from the saved list")


# make numeric ids consistent between the csv and original records
def id_key(value):
    return str(int(value))


wanted_keys = {
    (id_key(row["runner_id"]), id_key(row["workout_id"])):
    row["review_case"]
    for _, row in selected.iterrows()
}

# keep the original readings in the private data folder
cache_path = review_folder / "review_raw_runs.json"

if cache_path.exists():
    cached_runs = json.loads(cache_path.read_text())
else:
    cached_runs = {}

missing_cases = set(wanted_cases) - set(cached_runs)

# only scan the source if we do not already have these runs
if missing_cases:
    source_path = project / "data/endomondoHR.json.gz"

    with gzip.open(source_path, "rt", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if line_number % 10000 == 0:
                print(
                    "records checked:", line_number,
                    "| runs still missing:", len(missing_cases),
                    flush=True,
                )
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = ast.literal_eval(line)

            if not isinstance(record, dict):
                continue

            if record.get("userId") is None or record.get("id") is None:
                continue

            key = (
                id_key(record["userId"]),
                id_key(record["id"]),
            )

            case = wanted_keys.get(key)

            if case in missing_cases:
                cached_runs[case] = record
                missing_cases.remove(case)
                print("found:", case)

            if not missing_cases:
                break

    cache_path.write_text(json.dumps(cached_runs))

if missing_cases:
    raise ValueError(f"could not find these cases: {sorted(missing_cases)}")


# plot each run without showing its location or source ids
for case in wanted_cases:
    record = cached_runs[case]

    times = np.asarray(record["timestamp"], dtype=float)
    minutes = (times - times[0]) / 60
    hr = np.asarray(record["heart_rate"], dtype=float)
    altitude = np.asarray(record["altitude"], dtype=float)

    if np.any(np.diff(minutes) <= 0):
        raise ValueError(f"{case} has timestamps that need review")

    # estimate distance between each pair of gps readings
    lat = np.radians(np.asarray(record["latitude"], dtype=float))
    lon = np.radians(np.asarray(record["longitude"], dtype=float))

    a = (
        np.sin(np.diff(lat) / 2) ** 2
        + np.cos(lat[:-1]) * np.cos(lat[1:])
        * np.sin(np.diff(lon) / 2) ** 2
    )

    step_m = 2 * 6371000 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

    # combine gps distances into one minute pace estimates
    edges = np.append(np.arange(0, minutes[-1], 1.0), minutes[-1])
    gaps = np.diff(minutes)
    paces = []

    for start, end in zip(edges[:-1], edges[1:]):
        overlap = np.maximum(
            0,
            np.minimum(minutes[1:], end)
            - np.maximum(minutes[:-1], start),
        )

        miles = np.sum(step_m * overlap / gaps) / 1609.344
        paces.append((end - start) / miles if miles > 0 else np.nan)

    midpoint = 10 + (minutes[-1] - 10) / 2

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(case)

    axes[0].plot(minutes, hr, color="firebrick")
    axes[0].set_ylabel("Heart rate (bpm)")

    axes[1].plot(
        (edges[:-1] + edges[1:]) / 2,
        paces,
        color="steelblue",
    )
    axes[1].set_ylabel("Pace (min/mile)")
    axes[1].invert_yaxis()

    axes[2].plot(minutes, altitude, color="darkorange")
    axes[2].set_ylabel("Recorded altitude")
    axes[2].set_xlabel("Minutes into the run")

    for ax in axes:
        ax.axvline(10, color="gray", linestyle=":", label="Warmup ends")
        ax.axvline(
            midpoint, color="purple",
            linestyle="--", label="Comparison midpoint",
        )
        ax.grid(alpha=0.25)

    axes[0].legend()
    plt.tight_layout()
    plt.show()
```

</details>

<details>
<summary>Independently recalculate labels and save review notes · original cell 45</summary>

```python
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

folder = Path.cwd() / "data/processed/expanded"

raw_runs = json.loads(
    (folder / "review_raw_runs.json").read_text()
)

queue = pd.read_csv(folder / "manual_review_queue.csv")


# calculate the average using how long each reading represents
def check_hr_average(minutes, hr, start, end):
    overlap = np.maximum(
        0,
        np.minimum(minutes[1:], end)
        - np.maximum(minutes[:-1], start),
    )

    if overlap.sum() <= 0:
        raise ValueError("the selected window has no coverage")

    return np.sum(hr[:-1] * overlap) / overlap.sum()


observations = {
    "case_223": (
        "hold",
        "large sustained hr drop near minute 95 while pace stays similar",
    ),
    "case_400": (
        "pending",
        "hr becomes irregular and pace also changes",
    ),
    "case_137": (
        "pending",
        "hr looks steadier but a brief slowdown still needs review",
    ),
}

rows = []

for case, (status, note) in observations.items():
    record = raw_runs[case]

    timestamps = np.asarray(record["timestamp"], dtype=float)
    minutes = (timestamps - timestamps[0]) / 60
    hr = np.asarray(record["heart_rate"], dtype=float)

    if (
        len(minutes) != len(hr)
        or not np.isfinite(minutes).all()
        or not np.isfinite(hr).all()
        or np.any(np.diff(minutes) <= 0)
    ):
        raise ValueError(f"{case} has readings that need checking")

    end = minutes[-1]
    midpoint = 10 + (end - 10) / 2

    first = check_hr_average(minutes, hr, 10, midpoint)
    second = check_hr_average(minutes, hr, midpoint, end)
    recalculated_drift = second - first

    saved = queue.loc[queue["review_case"].eq(case)].iloc[0]

    rows.append({
        "review_case": case,
        "first_half_hr_check": first,
        "second_half_hr_check": second,
        "saved_drift_bpm": saved["drift_bpm"],
        "recalculated_drift_bpm": recalculated_drift,
        "difference_bpm": recalculated_drift - saved["drift_bpm"],
        "review_status": status,
        "review_note": note,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    })

checks = pd.DataFrame(rows)

# save observations separately without changing the original candidates
checks.to_csv(folder / "manual_review_checks.csv", index=False)

display(checks.drop(columns="reviewed_at_utc").round(4))

print("no original workouts were changed")
print("hold means do not use this case for training until resolved")
print("pending means the review is not finished")
```

</details>

<details>
<summary>Original one time split and its fingerprint · original cell 46</summary>

```python
from pathlib import Path
import hashlib
import json
import pandas as pd

folder = Path.cwd() / "data/processed/expanded"
source_path = folder / "workout_features.csv"

# start from the same candidates and chronological order
workouts = pd.read_csv(source_path)

passed = (
    workouts["screen_pass"]
    .astype(str)
    .str.lower()
    .eq("true")
)

candidates = workouts.loc[
    workouts["history_label"].eq("runner_02") & passed
].copy()

candidates["start_utc"] = pd.to_datetime(
    candidates["start_utc"], utc=True, errors="raise"
)

candidates = candidates.sort_values(
    "start_utc"
).reset_index(drop=True)

candidates["review_case"] = [
    f"case_{number:03d}"
    for number in range(1, len(candidates) + 1)
]

# attach our review notes without approving the other runs
review = pd.read_csv(folder / "manual_review_checks.csv")

candidates = candidates.merge(
    review[["review_case", "review_status", "review_note"]],
    on="review_case",
    how="left",
    validate="one_to_one",
)

candidates["review_status"] = (
    candidates["review_status"].fillna("not_reviewed")
)

# assign whole workouts before comparing any new models
train_end = int(len(candidates) * 0.60)
validation_end = int(len(candidates) * 0.80)

candidates["split"] = "test"
candidates.loc[:train_end - 1, "split"] = "training"
candidates.loc[
    train_end:validation_end - 1, "split"
] = "validation"

assert not candidates.duplicated(
    ["runner_id", "workout_id"]
).any()

# stop if a shared start time crosses a split boundary
for boundary in [train_end, validation_end]:
    assert (
        candidates.iloc[boundary - 1]["start_utc"]
        < candidates.iloc[boundary]["start_utc"]
    ), "a shared start time crosses a split boundary"

# keep the first saved allocation instead of replacing it silently
split_path = folder / "candidate_split_v1.csv"

if split_path.exists():
    raise FileExistsError(
        "candidate_split_v1.csv already exists, keep the saved split"
    )

candidates.to_csv(split_path, index=False)

settings = {
    "source_sha256": hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest(),
    "split_sha256": hashlib.sha256(
        split_path.read_bytes()
    ).hexdigest(),
    "method": "chronological whole workouts, approximately 60/20/20",
    "candidate_count": len(candidates),
    "training_approved": False,
    "prior_inspection": [
        "overall candidate statistics were inspected",
        "12 cases were selected using drift values",
        "3 cases were plotted and their labels checked",
    ],
}

(folder / "split_settings_v1.json").write_text(
    json.dumps(settings, indent=2)
)

print("candidate allocation:")
print(candidates["split"].value_counts())

print("\nreview status by group:")
print(pd.crosstab(
    candidates["split"], candidates["review_status"]
))

print("\nthis saves the split, it does not approve runs for training")
```

</details>

<details>
<summary>Join weather to the saved split · original cell 47</summary>

```python
from pathlib import Path
import time
import pandas as pd

if "weather_for_run" not in globals():
    raise RuntimeError(
        "run the cell that defines weather_for_run first"
    )

folder = Path.cwd() / "data/processed/expanded"
split_path = folder / "candidate_split_v1.csv"
output_path = folder / "candidates_with_weather_v1.csv"

original = pd.read_csv(split_path)

# continue the saved batch if it already exists
if output_path.exists():
    batch = pd.read_csv(output_path)

    assert batch["review_case"].tolist() == original["review_case"].tolist()
    assert batch["split"].tolist() == original["split"].tolist()
else:
    batch = original.copy()
    batch["weather_status"] = "not_requested"

    for column in ["temperature_c", "humidity_percent", "dew_point_c"]:
        batch[column] = float("nan")

# keep unresolved hold cases out of this batch
batch.loc[
    batch["review_status"].eq("hold"), "weather_status"
] = "withheld_hold"

consecutive_failures = 0

for index, row in batch.iterrows():
    if row["weather_status"] in ["matched", "withheld_hold"]:
        continue

    try:
        result = weather_for_run(row)

        for column, value in result.items():
            batch.loc[index, column] = value

        batch.loc[index, "weather_status"] = "matched"
        consecutive_failures = 0

    except (OSError, ValueError, KeyError, TypeError) as error:
        batch.loc[index, "weather_status"] = (
            "needs_review_" + type(error).__name__
        )
        consecutive_failures += 1

    # save each result so an interruption loses little progress
    temporary = output_path.with_suffix(".tmp")
    batch.to_csv(temporary, index=False)
    temporary.replace(output_path)

    print(
        "checked:", index + 1, "of", len(batch),
        "| matched:", int(batch["weather_status"].eq("matched").sum()),
        "| latest:", batch.loc[index, "weather_status"],
        flush=True,
    )

    # stop repeated failures instead of sending hundreds more requests
    if consecutive_failures >= 3:
        print("stopping after three consecutive failures")
        break

    time.sleep(1)

batch.to_csv(output_path, index=False)

print("\nweather results by group:")
print(pd.crosstab(batch["split"], batch["weather_status"]))

print("\nweather matching does not approve the heart rate readings")
```

</details>

<details>
<summary>Read saved weather status · original cell 50</summary>

```python
from pathlib import Path
import pandas as pd

# open the saved weather results without making new requests
weather_path = Path(
    "data/processed/expanded/candidates_with_weather_v1.csv"
)

weather = pd.read_csv(weather_path)

print("saved workouts:", len(weather))

print("\nweather status by group:")
print(pd.crosstab(
    weather["split"],
    weather["weather_status"],
))

# check the weather measurements for completed matches
matched = weather.loc[
    weather["weather_status"].eq("matched")
]

columns = ["temperature_c", "humidity_percent", "dew_point_c"]

print("\nmissing weather values among matched workouts:")
print(matched[columns].isna().sum())
```

</details>

<details>
<summary>Historical support counts before excluding pending cases · original cell 51</summary>

```python
import numpy as np
import pandas as pd

# use the saved groups without changing their allocation
training = weather.loc[
    weather["split"].eq("training")
    & weather["weather_status"].eq("matched")
    & ~weather["review_status"].eq("hold")
].copy()

validation = weather.loc[
    weather["split"].eq("validation")
    & weather["weather_status"].eq("matched")
].copy()

features = [
    "pace_min_mile",
    "duration_minutes",
    "temperature_c",
    "humidity_percent",
    "mean_altitude_m",
]

# check the inputs before counting similar workouts
for group in [training, validation]:
    assert np.isfinite(group[features].to_numpy(dtype=float)).all()
    assert group["humidity_percent"].between(0, 100).all()
    assert not group.duplicated(["runner_id", "workout_id"]).any()

support_rows = []

for _, plan in validation.iterrows():
    pace_options = {
        "observed_pace": plan["pace_min_mile"],
        "30_seconds_slower": plan["pace_min_mile"] + 0.5,
    }

    for option, pace in pace_options.items():
        # keep the same similarity rules we defined before
        similar = (
            training["runner_id"].eq(plan["runner_id"])
            & training["pace_min_mile"].sub(pace).abs().le(0.5)
            & training["duration_minutes"]
                .sub(plan["duration_minutes"]).abs().le(10)
            & training["temperature_c"]
                .sub(plan["temperature_c"]).abs().le(3)
            & training["humidity_percent"]
                .sub(plan["humidity_percent"]).abs().le(10)
            & training["mean_altitude_m"]
                .sub(plan["mean_altitude_m"]).abs().le(100)
        )

        count = int(similar.sum())

        support_rows.append({
            "review_case": plan["review_case"],
            "pace_option": option,
            "matching_training_candidates": count,
            "meets_ten_run_count": count >= 10,
        })

support = pd.DataFrame(support_rows)

print("training candidates checked:", len(training))
print("validation workouts checked:", len(validation))

print("\nsupport counts by pace option:")
print(
    support.groupby("pace_option")["matching_training_candidates"]
    .agg(["min", "median", "max"])
)

print("\noptions reaching ten matching candidates:")
print(
    support.groupby("pace_option")["meets_ten_run_count"]
    .agg(["sum", "count"])
)

# save diagnostic counts locally without changing the weather table
support.to_csv(
    "data/processed/expanded/validation_support_v1.csv",
    index=False,
)

print("\nthese are candidate counts, not approved recommendations")
```

</details>

### 04 · Apple Health inventory and time coverage

Cells 52 to 60. Before running the XML reader in the old project, check whether the small CSV outputs already exist. The source labels are local aliases. The count of entries is not the count of independent physical runs across apps.

<details>
<summary>Check input availability · original cell 52</summary>

```python
from pathlib import Path

# check where the notebook is running
print("working folder:", Path.cwd())

# locate the apple export without loading its contents
apple_folder = Path("data/apple_health")
xml_path = apple_folder / "export.xml"
routes_folder = apple_folder / "workout-routes"

print("export.xml found:", xml_path.is_file())
print("routes folder found:", routes_folder.is_dir())

if xml_path.is_file():
    print("xml size in gb:", round(xml_path.stat().st_size / 1_000_000_000, 2))

if routes_folder.is_dir():
    route_count = sum(1 for _ in routes_folder.rglob("*.gpx"))
    print("gpx files found:", route_count)
```

</details>

<details>
<summary>Stream XML and inventory workouts · original cell 53</summary>

```python
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import json
import time
import pandas as pd

apple_folder = Path("data/apple_health")
xml_path = apple_folder / "export.xml"
output_folder = Path("data/processed/apple")
output_folder.mkdir(parents=True, exist_ok=True)

if not xml_path.is_file():
    raise FileNotFoundError("export.xml was not found")

running_workouts = []
activity_counts = Counter()
heart_rate_records = 0
entries_checked = 0
started = time.perf_counter()

print("reading the export, this may take a few minutes", flush=True)

# read one entry at a time instead of loading the whole xml
with xml_path.open("rb") as source:
    parser = ET.iterparse(source, events=("start", "end"))
    _, root = next(parser)
    depth = 1

    for event, element in parser:
        if event == "start":
            depth += 1
            continue

        # process complete entries directly inside HealthData
        if depth == 2:
            entries_checked += 1

            if element.tag == "Record":
                if element.get("type") == "HKQuantityTypeIdentifierHeartRate":
                    heart_rate_records += 1

            elif element.tag == "Workout":
                activity = element.get("workoutActivityType", "")
                activity_counts[activity] += 1

                if activity == "HKWorkoutActivityTypeRunning":
                    route_paths = [
                        reference.get("path")
                        for reference in element.findall(
                            "./WorkoutRoute/FileReference"
                        )
                        if reference.get("path")
                    ]

                    running_workouts.append({
                        "start_date": element.get("startDate"),
                        "end_date": element.get("endDate"),
                        "recorded_duration": element.get("duration"),
                        "duration_unit": element.get("durationUnit"),
                        "source_name": element.get("sourceName"),
                        "route_reference_count": len(route_paths),
                        "route_paths": json.dumps(route_paths),
                    })

            # release each finished entry to keep memory use low
            root.remove(element)
            element.clear()

            if entries_checked % 250_000 == 0:
                print(
                    "entries checked:", f"{entries_checked:,}",
                    "| running workouts:", len(running_workouts),
                    flush=True,
                )

        depth -= 1

# keep the private inventory even if no running workouts are found
columns = [
    "start_date", "end_date", "recorded_duration",
    "duration_unit", "source_name",
    "route_reference_count", "route_paths",
]
apple_runs = pd.DataFrame(running_workouts, columns=columns)

# standardize timestamps while keeping the original values
apple_runs["start_utc"] = pd.to_datetime(
    apple_runs["start_date"], utc=True, errors="coerce"
)
apple_runs["end_utc"] = pd.to_datetime(
    apple_runs["end_date"], utc=True, errors="coerce"
)

apple_runs = apple_runs.sort_values("start_utc").reset_index(drop=True)

# save locally without printing routes or personal details
inventory_path = output_folder / "running_inventory.csv"
apple_runs.to_csv(inventory_path, index=False)

invalid_times = (
    apple_runs["start_utc"].isna()
    | apple_runs["end_utc"].isna()
    | (apple_runs["end_utc"] <= apple_runs["start_utc"])
)

print("\nworkout entries:", sum(activity_counts.values()))
print("running workout entries:", len(apple_runs))
print(
    "running entries with route references:",
    int(apple_runs["route_reference_count"].gt(0).sum()),
)
print("heart rate records across all activities:", heart_rate_records)
print("running entries with invalid times:", int(invalid_times.sum()))
print("elapsed minutes:", round((time.perf_counter() - started) / 60, 2))
print("private inventory saved:", inventory_path)
```

</details>

<details>
<summary>Normalize recorded duration · original cell 54</summary>

```python
from pathlib import Path
import pandas as pd

# open the inventory without reading the full export again
apple_runs = pd.read_csv(
    "data/processed/apple/running_inventory.csv"
)

# convert the recorded duration to minutes using its actual unit
minutes_per_unit = {
    "s": 1 / 60,
    "min": 1,
    "hr": 60,
}

duration = pd.to_numeric(
    apple_runs["recorded_duration"], errors="coerce"
)

apple_runs["duration_minutes"] = (
    duration
    * apple_runs["duration_unit"].map(minutes_per_unit)
)

print("recorded duration units:")
print(apple_runs["duration_unit"].value_counts(dropna=False))

print("\nrunning entries:", len(apple_runs))
print(
    "durations needing review:",
    apple_runs["duration_minutes"].isna().sum(),
)

print("\nduration in minutes:")
print(apple_runs["duration_minutes"].describe().round(2))

print(
    "\nentries lasting at least 30 minutes:",
    apple_runs["duration_minutes"].ge(30).sum(),
)

print(
    "entries lasting at least 30 minutes with route references:",
    (
        apple_runs["duration_minutes"].ge(30)
        & apple_runs["route_reference_count"].gt(0)
    ).sum(),
)

print(
    "possible duplicate entries:",
    apple_runs.duplicated(
        ["start_utc", "end_utc", "source_name"]
    ).sum(),
)
```

</details>

<details>
<summary>Extract HR once for overlapping workout windows · original cell 55</summary>

```python
from pathlib import Path
from datetime import datetime
from bisect import bisect_right
import xml.etree.ElementTree as ET
import pandas as pd
import time

MIN_DURATION_MINUTES = 30

# select runs by duration without approving them for training
selected_runs = apple_runs.loc[
    apple_runs["duration_minutes"].ge(MIN_DURATION_MINUTES)
].copy()

if selected_runs.empty:
    raise ValueError("no runs meet the duration minimum")

starts = pd.to_datetime(selected_runs["start_utc"], utc=True)
ends = pd.to_datetime(selected_runs["end_utc"], utc=True)

if starts.isna().any() or ends.isna().any() or (ends <= starts).any():
    raise ValueError("review invalid workout times first")

# combine overlapping windows so each heart rate record is saved once
windows = sorted(zip(
    starts.map(lambda value: value.timestamp()),
    ends.map(lambda value: value.timestamp()),
))

merged_windows = []

for start, end in windows:
    if merged_windows and start <= merged_windows[-1][1]:
        merged_windows[-1][1] = max(merged_windows[-1][1], end)
    else:
        merged_windows.append([start, end])

window_starts = [window[0] for window in merged_windows]
heart_rate_rows = []
invalid_hr_times = 0
entries_checked = 0
started = time.perf_counter()

xml_path = Path("data/apple_health/export.xml")
print("extracting heart rate records during selected runs", flush=True)

# scan the export while keeping memory use low
with xml_path.open("rb") as source:
    parser = ET.iterparse(source, events=("start", "end"))
    _, root = next(parser)
    depth = 1

    for event, element in parser:
        if event == "start":
            depth += 1
            continue

        if depth == 2:
            entries_checked += 1

            if (
                element.tag == "Record"
                and element.get("type")
                == "HKQuantityTypeIdentifierHeartRate"
            ):
                try:
                    timestamp = datetime.fromisoformat(
                        element.get("startDate", "")
                    )

                    if timestamp.utcoffset() is None:
                        raise ValueError("timestamp has no timezone")

                    seconds = timestamp.timestamp()

                except (ValueError, TypeError):
                    invalid_hr_times += 1

                else:
                    position = bisect_right(window_starts, seconds) - 1

                    if (
                        position >= 0
                        and seconds < merged_windows[position][1]
                    ):
                        heart_rate_rows.append({
                            "start_date": element.get("startDate"),
                            "end_date": element.get("endDate"),
                            "hr_value": element.get("value"),
                            "unit": element.get("unit"),
                            "source_name": element.get("sourceName"),
                            "device": element.get("device"),
                        })

            root.remove(element)
            element.clear()

            if entries_checked % 500_000 == 0:
                print(
                    "entries checked:", f"{entries_checked:,}",
                    "| selected hr records:", len(heart_rate_rows),
                    flush=True,
                )

        depth -= 1

columns = [
    "start_date", "end_date", "hr_value",
    "unit", "source_name", "device",
]
apple_hr = pd.DataFrame(heart_rate_rows, columns=columns)

apple_hr["timestamp_utc"] = pd.to_datetime(
    apple_hr["start_date"], utc=True, errors="coerce"
)

apple_hr = apple_hr.sort_values("timestamp_utc").reset_index(drop=True)

# keep individual readings private and separate from public evidence
output_folder = Path("data/processed/apple")
output_folder.mkdir(parents=True, exist_ok=True)

apple_hr.to_csv(
    output_folder / "heart_rate_during_runs.csv",
    index=False,
)

print("\nselected running entries:", len(selected_runs))
print("heart rate records saved:", len(apple_hr))
print("distinct source names:", apple_hr["source_name"].nunique())
print("heart rate units:")
print(apple_hr["unit"].value_counts(dropna=False))
print("hr records with invalid times across the export:", invalid_hr_times)
print("elapsed minutes:", round((time.perf_counter() - started) / 60, 2))
```

</details>

<details>
<summary>Summarize HR sources · original cell 56</summary>

```python
from pathlib import Path
import pandas as pd

# open the saved readings without scanning the xml again
apple_hr = pd.read_csv(
    "data/processed/apple/heart_rate_during_runs.csv"
)

apple_hr["timestamp_utc"] = pd.to_datetime(
    apple_hr["timestamp_utc"], utc=True, errors="raise"
)

# use simple labels so personal source names stay out of the output
source_names = apple_hr["source_name"].fillna("unknown")
source_labels = {
    name: f"source_{number:02d}"
    for number, name in enumerate(source_names.unique(), start=1)
}
apple_hr["source_label"] = source_names.map(source_labels)

# inspect each source separately without combining its measurements
source_rows = []

for label, readings in apple_hr.groupby("source_label"):
    runs_with_readings = 0

    for _, run in selected_runs.iterrows():
        start = pd.to_datetime(run["start_utc"], utc=True)
        end = pd.to_datetime(run["end_utc"], utc=True)

        if (
            readings["timestamp_utc"].ge(start)
            & readings["timestamp_utc"].lt(end)
        ).any():
            runs_with_readings += 1

    device_text = readings["device"].fillna("").str.lower()

    source_rows.append({
        "source": label,
        "records": len(readings),
        "runs_with_any_readings": runs_with_readings,
        "records_with_apple_watch_device": int(
            device_text.str.contains(
                "apple watch", regex=False
            ).sum()
        ),
        "duplicate_rows": int(
            readings.duplicated([
                "start_date", "end_date", "hr_value",
                "unit", "source_name", "device",
            ]).sum()
        ),
    })

source_summary = pd.DataFrame(source_rows)
display(source_summary)

# save the diagnostic summary locally
source_summary.to_csv(
    Path("data/processed/apple/hr_source_summary.csv"),
    index=False,
)
```

</details>

<details>
<summary>Check coverage in elapsed seconds · original cell 57</summary>

```python
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

WARMUP_MINUTES = 10
MAX_GAP_SECONDS = 60

runs = selected_runs.copy()
runs["start_utc"] = pd.to_datetime(runs["start_utc"], utc=True)
runs["end_utc"] = pd.to_datetime(runs["end_utc"], utc=True)

coverage_rows = []

for _, run in runs.iterrows():
    # create a repeatable id without printing dates or personal names
    identity = (
        f"{run['source_name']}|{run['start_utc']}|{run['end_utc']}"
    )
    run_id = "apple_" + hashlib.sha256(
        identity.encode()
    ).hexdigest()[:16]

    start = run["start_utc"]
    end = run["end_utc"]
    analysis_start = start + pd.Timedelta(minutes=WARMUP_MINUTES)
    midpoint = analysis_start + (end - analysis_start) / 2

    during_run = apple_hr.loc[
        apple_hr["timestamp_utc"].ge(start)
        & apple_hr["timestamp_utc"].lt(end)
    ]

    # inspect each source separately
    for source_label, readings in during_run.groupby("source_label"):
        readings = readings.drop_duplicates([
            "start_date", "end_date", "hr_value",
            "unit", "source_name", "device",
        ]).copy()

        readings = readings.loc[
            readings["timestamp_utc"].ge(analysis_start)
        ].copy()

        hr = pd.to_numeric(readings["hr_value"], errors="coerce")
        valid = np.isfinite(hr) & hr.gt(0)
        invalid_values = int((~valid).sum())

        clean = readings.loc[valid].copy()
        clean["hr_numeric"] = hr.loc[valid]

        # flag different hr values recorded at the same time
        conflicts = int(
            clean.groupby("timestamp_utc")["hr_numeric"]
            .nunique().gt(1).sum()
        )

        times = clean["timestamp_utc"].drop_duplicates().sort_values()

        first_count = int(times.lt(midpoint).sum())
        second_count = int(times.ge(midpoint).sum())

        # include missing coverage at the start and end of the window
        boundaries = pd.DatetimeIndex(
            [analysis_start, *times.tolist(), end]
        )
        # calculate seconds without assuming the timestamp storage unit
        largest_gap = float(
            boundaries.to_series()
            .diff()
            .dt.total_seconds()
            .max()
         )

        device_count = int(clean["device"].nunique())

        timing_screen_pass = (
            first_count >= 2
            and second_count >= 2
            and largest_gap <= MAX_GAP_SECONDS
            and invalid_values == 0
            and conflicts == 0
        )

        coverage_rows.append({
            "run_id": run_id,
            "source": source_label,
            "recorded_duration_minutes": run["duration_minutes"],
            "elapsed_minutes": (end - start).total_seconds() / 60,
            "first_half_readings": first_count,
            "second_half_readings": second_count,
            "largest_gap_seconds": largest_gap,
            "invalid_hr_values": invalid_values,
            "conflicting_timestamps": conflicts,
            "device_count": device_count,
            "timing_screen_pass": timing_screen_pass,
        })

coverage = pd.DataFrame(coverage_rows)

if coverage.empty:
    raise ValueError("no heart rate sources were found during these runs")

summary = coverage.groupby("source").agg(
    runs_checked=("run_id", "nunique"),
    timing_passes=("timing_screen_pass", "sum"),
    median_largest_gap_seconds=("largest_gap_seconds", "median"),
    runs_with_conflicting_values=(
        "conflicting_timestamps",
        lambda values: int(values.gt(0).sum()),
    ),
)

display(summary.round(2))

print("selected running entries:", len(runs))
print("entries with any hr source:", coverage["run_id"].nunique())
print(
    "entries with at least one source passing the timing screen:",
    coverage.loc[coverage["timing_screen_pass"], "run_id"].nunique(),
)

coverage.to_csv(
    Path("data/processed/apple/hr_coverage_by_run.csv"),
    index=False,
)

print("timing checks only, not final approval for training")
```

</details>

<details>
<summary>Diagnose start, internal and end gaps · original cell 58</summary>

```python
gap_rows = []

for _, run in runs.iterrows():
    identity = (
        f"{run['source_name']}|{run['start_utc']}|{run['end_utc']}"
    )
    run_id = "apple_" + hashlib.sha256(
        identity.encode()
    ).hexdigest()[:16]

    analysis_start = (
        run["start_utc"] + pd.Timedelta(minutes=WARMUP_MINUTES)
    )
    end = run["end_utc"]

    readings = apple_hr.loc[
        apple_hr["timestamp_utc"].ge(analysis_start)
        & apple_hr["timestamp_utc"].lt(end)
    ]

    # separate missing coverage at the edges from gaps in the middle
    for label, group in readings.groupby("source_label"):
        values = pd.to_numeric(group["hr_value"], errors="coerce")
        valid = np.isfinite(values) & values.gt(0)

        times = (
            group.loc[valid, "timestamp_utc"]
            .drop_duplicates()
            .sort_values()
        )

        if times.empty:
            continue

        internal_gaps = times.diff().dt.total_seconds()

        gap_rows.append({
            "run_id": run_id,
            "source": label,
            "start_gap_seconds": (
                times.iloc[0] - analysis_start
            ).total_seconds(),
            "end_gap_seconds": (
                end - times.iloc[-1]
            ).total_seconds(),
            "largest_internal_gap_seconds": (
                internal_gaps.max() if len(times) > 1 else np.nan
            ),
            "elapsed_minus_recorded_minutes": (
                (end - run["start_utc"]).total_seconds() / 60
                - run["duration_minutes"]
            ),
        })

gap_details = pd.DataFrame(gap_rows)

gap_summary = gap_details.groupby("source").agg(
    runs_checked=("run_id", "nunique"),
    start_gap_over_60s=(
        "start_gap_seconds",
        lambda values: int(values.gt(60).sum()),
    ),
    internal_gap_over_60s=(
        "largest_internal_gap_seconds",
        lambda values: int(values.gt(60).sum()),
    ),
    end_gap_over_60s=(
        "end_gap_seconds",
        lambda values: int(values.gt(60).sum()),
    ),
    median_elapsed_minus_recorded_minutes=(
        "elapsed_minus_recorded_minutes", "median",
    ),
)

display(gap_summary.round(2))

gap_details.to_csv(
    Path("data/processed/apple/hr_gap_details.csv"),
    index=False,
)
```

</details>

<details>
<summary>Identify source hints and link route references · original cell 59</summary>

```python
def source_hint(name):
    # recognize app names without printing personal source names
    text = " ".join(str(name).casefold().split())

    known_names = {
        "apple watch": "Apple Watch",
        "whoop": "WHOOP",
        "oura": "Oura",
        "strava": "Strava",
        "garmin": "Garmin",
        "polar": "Polar",
        "coros": "COROS",
        "zepp": "Zepp",
        "pacer": "Pacer",
        "nike": "Nike",
        "runkeeper": "Runkeeper",
        "adidas": "Adidas",
        "health": "Health",
    }

    for keyword, label in known_names.items():
        if keyword in text:
            return label

    return "not identified from name"


# identify the names behind our heart rate source labels
source_identity = (
    apple_hr[["source_label", "source_name"]]
    .drop_duplicates()
    .copy()
)

source_identity["name_hint"] = (
    source_identity["source_name"].map(source_hint)
)

print("heart rate sources:")
display(source_identity[["source_label", "name_hint"]])

# check which apps recorded the selected running workouts
run_profiles = runs.copy()
run_profiles["workout_source_hint"] = (
    run_profiles["source_name"].map(source_hint)
)

print("\napps that recorded the selected running entries:")
print(run_profiles["workout_source_hint"].value_counts())

# connect the timing results to the route references
run_profiles["run_id"] = run_profiles.apply(
    lambda row: "apple_" + hashlib.sha256(
        (
            f"{row['source_name']}|"
            f"{row['start_utc']}|{row['end_utc']}"
        ).encode()
    ).hexdigest()[:16],
    axis=1,
)

timing_pass_ids = set(
    coverage.loc[coverage["timing_screen_pass"], "run_id"]
)

has_timing = run_profiles["run_id"].isin(timing_pass_ids)
has_route = run_profiles["route_reference_count"].gt(0)

print("\nentries passing timing:", int(has_timing.sum()))
print(
    "entries passing timing with route references:",
    int((has_timing & has_route).sum()),
)
```

</details>

<details>
<summary>Compute provisional HR labels by source · original cell 60</summary>

```python
def covered_hr_stats(times, hr, start, end):
    # count only intervals no longer than 60 seconds
    gaps = np.diff(times)

    overlap = np.maximum(
        0,
        np.minimum(times[1:], end)
        - np.maximum(times[:-1], start),
    )

    supported = (gaps > 0) & (gaps <= 60)
    weights = overlap * supported
    covered_seconds = weights.sum()

    if covered_seconds == 0:
        return np.nan, 0.0

    mean_hr = float(
        np.dot(hr[:-1], weights) / covered_seconds
    )
    coverage_fraction = float(
        covered_seconds / (end - start)
    )

    return mean_hr, coverage_fraction


label_rows = []

for _, run in run_profiles.iterrows():
    start = run["start_utc"]
    end = run["end_utc"]
    end_seconds = (end - start).total_seconds()
    midpoint = 600 + (end_seconds - 600) / 2

    during = apple_hr.loc[
        apple_hr["timestamp_utc"].ge(start)
        & apple_hr["timestamp_utc"].lt(end)
    ]

    for source, group in during.groupby("source_label"):
        group = group.copy()
        group["hr_numeric"] = pd.to_numeric(
            group["hr_value"], errors="coerce"
        )

        valid = (
            np.isfinite(group["hr_numeric"])
            & group["hr_numeric"].gt(0)
            & group["unit"].eq("count/min")
        )
        invalid_count = int((~valid).sum())
        clean = group.loc[valid].copy()

        # flag conflicting values instead of averaging them together
        values_per_time = (
            clean.groupby("timestamp_utc")["hr_numeric"].nunique()
        )
        conflict_times = values_per_time[
            values_per_time.gt(1)
        ].index

        clean = (
            clean.loc[
                ~clean["timestamp_utc"].isin(conflict_times)
            ]
            .drop_duplicates("timestamp_utc")
            .sort_values("timestamp_utc")
        )

        times = (
            clean["timestamp_utc"] - start
        ).dt.total_seconds().to_numpy()

        hr = clean["hr_numeric"].to_numpy(dtype=float)

        first_hr, first_coverage = covered_hr_stats(
            times, hr, 600, midpoint
        )
        second_hr, second_coverage = covered_hr_stats(
            times, hr, midpoint, end_seconds
        )

        gaps = np.diff(times)
        jumps = (
            (np.abs(np.diff(hr)) >= 30)
            & (gaps > 0)
            & (gaps <= 10)
            & (times[1:] > 600)
        )

        minimum_coverage = min(
            first_coverage, second_coverage
        )

        label_rows.append({
            "run_id": run["run_id"],
            "source": source,
            "first_half_coverage": first_coverage,
            "second_half_coverage": second_coverage,
            "coverage_90": minimum_coverage >= 0.90,
            "coverage_80": minimum_coverage >= 0.80,
            "first_half_hr_bpm": first_hr,
            "second_half_hr_bpm": second_hr,
            "provisional_drift_bpm": (
                second_hr - first_hr
                if minimum_coverage >= 0.80
                else np.nan
            ),
            "conflicting_timestamps": len(conflict_times),
            "invalid_records": invalid_count,
            "hr_jump_flags": int(jumps.sum()),
            "manual_review_status": "pending",
        })

apple_labels = pd.DataFrame(label_rows)

display(
    apple_labels.groupby("source").agg(
        entries_checked=("run_id", "nunique"),
        coverage_90=("coverage_90", "sum"),
        coverage_80=("coverage_80", "sum"),
    )
)

route_ids = set(
    run_profiles.loc[
        run_profiles["route_reference_count"].gt(0),
        "run_id",
    ]
)

for threshold in [90, 80]:
    ids = set(
        apple_labels.loc[
            apple_labels[f"coverage_{threshold}"], "run_id"
        ]
    )

    print(
        f"{threshold}% coverage in both halves:",
        len(ids),
        "| with route references:",
        len(ids & route_ids),
    )

apple_labels.to_csv(
    Path("data/processed/apple/provisional_hr_labels_v1.csv"),
    index=False,
)

print("provisional labels saved, sensor and route review still pending")
```

</details>

### 05 · Apple routes, weather and pending review

Cells 61 to 68. The original GPX, weather and combined-table cells depend on helpers from previous stages. The weather lookup reuses the FitRec helper in section 02. Search for `# apple weather batch from saved files`. The last cell of the original branch contains case-specific personal notes and the FitRec table load; its personal notes are not copied here.

<details>
<summary>Match GPX files to workout windows · original cell 61</summary>

```python
# index the available routes by filename
routes_folder = Path("data/apple_health/workout-routes")
gpx_index = {}

for path in routes_folder.rglob("*.gpx"):
    gpx_index.setdefault(path.name, []).append(path)

route_points = {}
route_rows = []

for _, run in run_profiles.iterrows():
    references = json.loads(run["route_paths"])
    point_rows = []
    missing_files = 0
    ambiguous_files = 0
    unreadable_files = 0

    # use explicit xml references rather than guessing from dates
    for reference in sorted(set(references)):
        matches = gpx_index.get(Path(reference).name, [])

        if not matches:
            missing_files += 1
            continue

        if len(matches) > 1:
            ambiguous_files += 1
            continue

        try:
            root = ET.parse(matches[0]).getroot()

            # preserve segments so we do not join separate route sections
            for segment_number, segment in enumerate(
                root.findall(".//{*}trkseg")
            ):
                for point in segment.findall("{*}trkpt"):
                    point_rows.append({
                        "timestamp": point.findtext("{*}time"),
                        "latitude": point.get("lat"),
                        "longitude": point.get("lon"),
                        "altitude_m": point.findtext("{*}ele"),
                        "segment_id": (
                            f"{matches[0].name}:{segment_number}"
                        ),
                    })

        except (ET.ParseError, OSError):
            unreadable_files += 1

    points = pd.DataFrame(point_rows, columns=[
        "timestamp", "latitude", "longitude",
        "altitude_m", "segment_id",
    ])

    points["timestamp_utc"] = pd.to_datetime(
        points["timestamp"],
        utc=True,
        errors="coerce",
        format="ISO8601",
    )

    for column in ["latitude", "longitude", "altitude_m"]:
        points[column] = pd.to_numeric(
            points[column], errors="coerce"
        )

    valid = (
        points["timestamp_utc"].notna()
        & points["latitude"].between(-90, 90)
        & points["longitude"].between(-180, 180)
    )

    inside = (
        valid
        & points["timestamp_utc"].ge(run["start_utc"])
        & points["timestamp_utc"].lt(run["end_utc"])
    )

    # keep all decoded points locally for the next preparation step
    route_points[run["run_id"]] = points

    route_rows.append({
        "run_id": run["run_id"],
        "route_references": len(references),
        "missing_files": missing_files,
        "ambiguous_files": ambiguous_files,
        "unreadable_files": unreadable_files,
        "total_route_points": len(points),
        "invalid_time_or_coordinates": int((~valid).sum()),
        "points_inside_workout": int(inside.sum()),
        "distinct_times_inside_workout": int(
            points.loc[inside, "timestamp_utc"].nunique()
        ),
    })

route_audit = pd.DataFrame(route_rows)

hr_coverage = (
    apple_labels.groupby("run_id")[["coverage_90", "coverage_80"]]
    .max()
    .reset_index()
)

route_audit = route_audit.merge(
    hr_coverage,
    on="run_id",
    how="left",
    validate="one_to_one",
)

has_points = route_audit["distinct_times_inside_workout"].ge(2)

print("running entries checked:", len(route_audit))
print(
    "entries with route references:",
    int(route_audit["route_references"].gt(0).sum()),
)
print("missing referenced files:", route_audit["missing_files"].sum())
print("ambiguous filenames:", route_audit["ambiguous_files"].sum())
print("unreadable files:", route_audit["unreadable_files"].sum())
print("entries with at least two route timestamps inside:", int(has_points.sum()))

for threshold in [90, 80]:
    print(
        f"{threshold}% hr coverage and at least two route timestamps:",
        int((route_audit[f"coverage_{threshold}"] & has_points).sum()),
    )

print("\nroute points inside workouts with at least two timestamps:")
display(
    route_audit.loc[has_points, "points_inside_workout"]
    .describe()
    .round(1)
)

route_audit.to_csv(
    Path("data/processed/apple/route_audit_v1.csv"),
    index=False,
)
```

</details>

<details>
<summary>Estimate GPS coverage and pace by workout half · original cell 62</summary>

```python
GPS_MAX_GAP_SECONDS = 60
GPS_MAX_SPEED_MPS = 12  # provisional flag for possible gps jumps

gps_rows = []

for _, run in run_profiles.iterrows():
    points = route_points[run["run_id"]].copy()

    valid = (
        points["timestamp_utc"].notna()
        & points["latitude"].between(-90, 90)
        & points["longitude"].between(-180, 180)
    )
    points = points.loc[valid]

    if len(points) < 2:
        continue

    intervals = []

    # calculate movement within each segment, never between segments
    for _, segment in points.groupby("segment_id"):
        segment = (
            segment.sort_values("timestamp_utc")
            .drop_duplicates("timestamp_utc")
        )

        if len(segment) < 2:
            continue

        seconds = (
            segment["timestamp_utc"] - run["start_utc"]
        ).dt.total_seconds().to_numpy()

        lat = np.radians(segment["latitude"].to_numpy())
        lon = np.radians(segment["longitude"].to_numpy())

        # haversine estimates distance between consecutive gps positions
        a = (
            np.sin(np.diff(lat) / 2) ** 2
            + np.cos(lat[:-1]) * np.cos(lat[1:])
            * np.sin(np.diff(lon) / 2) ** 2
        )
        distance_m = (
            2 * 6_371_000
            * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        )

        intervals.append(pd.DataFrame({
            "left": seconds[:-1],
            "right": seconds[1:],
            "distance_m": distance_m,
        }))

    if not intervals:
        continue

    movement = pd.concat(intervals, ignore_index=True)
    movement = movement.sort_values(["left", "right"])

    # flag overlapping sections before adding their distances
    overlap = (
        movement["left"]
        < movement["right"].cummax().shift()
    ).any()

    if overlap:
        gps_rows.append({
            "run_id": run["run_id"],
            "gps_status": "overlapping segments need review",
        })
        continue

    gaps = movement["right"] - movement["left"]
    speed = movement["distance_m"] / gaps

    usable = (
        gaps.gt(0)
        & gaps.le(GPS_MAX_GAP_SECONDS)
        & speed.between(0, GPS_MAX_SPEED_MPS)
    )

    end_seconds = (
        run["end_utc"] - run["start_utc"]
    ).total_seconds()
    midpoint = 600 + (end_seconds - 600) / 2

    def movement_in_window(start, end):
        # use only the part of each interval inside this window
        seconds = np.maximum(
            0,
            np.minimum(movement["right"], end)
            - np.maximum(movement["left"], start),
        )

        weights = np.asarray(seconds) * usable.to_numpy()

        metres = float(np.sum(
            movement["distance_m"].to_numpy()
            * weights / gaps.to_numpy()
        ))
        covered_seconds = float(weights.sum())

        return metres, covered_seconds

    first_m, first_seconds = movement_in_window(600, midpoint)
    second_m, second_seconds = movement_in_window(
        midpoint, end_seconds
    )

    total_m = first_m + second_m
    covered_seconds = first_seconds + second_seconds

    gps_rows.append({
        "run_id": run["run_id"],
        "gps_status": "calculated, review pending",
        "gps_coverage_first": first_seconds / (midpoint - 600),
        "gps_coverage_second": (
            second_seconds / (end_seconds - midpoint)
        ),
        "covered_distance_miles": total_m / 1609.344,
        "observed_pace_min_mile": (
            (covered_seconds / 60) / (total_m / 1609.344)
            if total_m > 0 else np.nan
        ),
        "first_half_pace_min_mile": (
            (first_seconds / 60) / (first_m / 1609.344)
            if first_m > 0 else np.nan
        ),
        "second_half_pace_min_mile": (
            (second_seconds / 60) / (second_m / 1609.344)
            if second_m > 0 else np.nan
        ),
        "possible_gps_jump_intervals": int(
            speed.gt(GPS_MAX_SPEED_MPS).sum()
        ),
    })

apple_gps_features = pd.DataFrame(gps_rows)

apple_gps_features.to_csv(
    Path("data/processed/apple/gps_features_v1.csv"),
    index=False,
)

print("entries with gps results or review flags:", len(apple_gps_features))
print("\ngps status:")
print(apple_gps_features["gps_status"].value_counts())

display(
    apple_gps_features[[
        "gps_coverage_first",
        "gps_coverage_second",
        "observed_pace_min_mile",
        "first_half_pace_min_mile",
        "second_half_pace_min_mile",
    ]].describe().round(2)
)
```

</details>

<details>
<summary>Inspect slow or partial-coverage GPS results · original cell 63</summary>

```python
# connect route results with the recorded workout duration
pace_review = apple_gps_features.merge(
    run_profiles[["run_id", "duration_minutes"]],
    on="run_id",
    how="left",
    validate="one_to_one",
)

# show coverage for the less complete half
pace_review["minimum_gps_coverage_percent"] = (
    pace_review[[
        "gps_coverage_first",
        "gps_coverage_second",
    ]].min(axis=1) * 100
)

columns = [
    "run_id",
    "duration_minutes",
    "covered_distance_miles",
    "observed_pace_min_mile",
    "first_half_pace_min_mile",
    "second_half_pace_min_mile",
    "minimum_gps_coverage_percent",
    "possible_gps_jump_intervals",
]

# inspect the five slowest calculated paces
display(
    pace_review.nlargest(5, "observed_pace_min_mile")
    [columns].round(2)
)
```

</details>

<details>
<summary>Join Apple routes with historical weather · original cell 65</summary>

```python
# apple weather batch from saved files
import xml.etree.ElementTree as ET

if not callable(globals().get("weather_for_run")):
    raise RuntimeError("run the weather_for_run definition cell first")

# load the small saved tables
apple_inventory = pd.read_csv(
    "data/processed/apple/running_inventory.csv"
)
apple_gps = pd.read_csv(
    "data/processed/apple/gps_features_v1.csv"
)

for column in ["start_utc", "end_utc"]:
    apple_inventory[column] = pd.to_datetime(
        apple_inventory[column], utc=True, errors="raise"
    )

# recreate the same workout ids
apple_inventory["run_id"] = apple_inventory.apply(
    lambda row: "apple_" + hashlib.sha256(
        (
            f"{row['source_name']}|"
            f"{row['start_utc']}|{row['end_utc']}"
        ).encode()
    ).hexdigest()[:16],
    axis=1,
)

apple_weather_batch = apple_gps[["run_id"]].merge(
    apple_inventory,
    on="run_id",
    how="left",
    validate="one_to_one",
)

if apple_weather_batch.empty:
    raise ValueError("no gps workouts were found")

if apple_weather_batch["start_utc"].isna().any():
    raise ValueError("some workout ids did not match the inventory")

# locate the gpx files
route_index = {}

for path in Path("data/apple_health/workout-routes").rglob("*.gpx"):
    route_index.setdefault(path.name, []).append(path)

for column in [
    "weather_latitude", "weather_longitude",
    "temperature_c", "humidity_percent", "dew_point_c",
]:
    apple_weather_batch[column] = np.nan

for column in [
    "weather_error_type",
    "weather_cache_key",
    "weather_retrieved_at_utc",
]:
    apple_weather_batch[column] = ""

apple_weather_batch["weather_status"] = "not_requested"

output_path = Path("data/processed/apple/apple_weather_v1.csv")
consecutive_failures = 0

for index, row in apple_weather_batch.iterrows():
    try:
        point_rows = []

        for reference in set(json.loads(row["route_paths"])):
            matches = route_index.get(Path(reference).name, [])

            if len(matches) != 1:
                raise ValueError("route file missing or ambiguous")

            root = ET.parse(matches[0]).getroot()

            for point in root.findall(".//{*}trkpt"):
                point_rows.append({
                    "time": point.findtext("{*}time"),
                    "latitude": point.get("lat"),
                    "longitude": point.get("lon"),
                })

        points = pd.DataFrame(
            point_rows,
            columns=["time", "latitude", "longitude"],
        )
        points["time"] = pd.to_datetime(
            points["time"],
            utc=True,
            errors="coerce",
            format="ISO8601",
        )

        for column in ["latitude", "longitude"]:
            points[column] = pd.to_numeric(
                points[column], errors="coerce"
            )

        valid = (
            points["time"].ge(row["start_utc"])
            & points["time"].lt(row["end_utc"])
            & points["latitude"].between(-90, 90)
            & points["longitude"].between(-180, 180)
        )
        locations = points.loc[valid]

        if locations.empty:
            raise ValueError("no valid locations inside workout")

        # use approximate coordinates without printing them
        row = row.copy()
        row["weather_latitude"] = round(
            float(locations["latitude"].median()), 2
        )
        row["weather_longitude"] = round(
            float(locations["longitude"].median()), 2
        )

        result = weather_for_run(row)

        for name in ["weather_latitude", "weather_longitude"]:
            apple_weather_batch.loc[index, name] = row[name]

        for name, value in result.items():
            apple_weather_batch.loc[index, name] = value

        apple_weather_batch.loc[index, "weather_status"] = "matched"
        consecutive_failures = 0

    except (
        HTTPError, URLError, TimeoutError,
        ValueError, KeyError, TypeError,
        ET.ParseError, OSError,
    ) as error:
        apple_weather_batch.loc[index, "weather_status"] = "failed"
        apple_weather_batch.loc[index, "weather_error_type"] = (
            type(error).__name__
        )
        consecutive_failures += 1

    # save progress after each attempt
    temporary = output_path.with_suffix(".part")
    apple_weather_batch.to_csv(temporary, index=False)
    temporary.replace(output_path)

    print(
        "checked:", index + 1,
        "of", len(apple_weather_batch),
        "|", apple_weather_batch.loc[index, "weather_status"],
        flush=True,
    )

    if consecutive_failures >= 3:
        print("paused after three consecutive failures")
        break

print("\nweather status:")
print(apple_weather_batch["weather_status"].value_counts())

matched = apple_weather_batch.loc[
    apple_weather_batch["weather_status"].eq("matched")
]

display(
    matched[[
        "temperature_c",
        "humidity_percent",
        "dew_point_c",
    ]].describe().round(2)
)

print("saved:", output_path)
```

</details>

<details>
<summary>Combine HR, GPS and weather on run ID · original cell 66</summary>

```python
# combine saved heart rate, gps and weather results
apple_labels = pd.read_csv(
    "data/processed/apple/provisional_hr_labels_v1.csv"
)

apple_gps = pd.read_csv(
    "data/processed/apple/gps_features_v1.csv"
)

apple_weather = pd.read_csv(
    "data/processed/apple/apple_weather_v1.csv"
)

weather_columns = [
    "run_id",
    "start_utc",
    "end_utc",
    "weather_status",
    "temperature_c",
    "humidity_percent",
    "dew_point_c",
]

# keep every heart rate source, even when gps is unavailable
apple_combined = apple_labels.merge(
    apple_gps,
    on="run_id",
    how="left",
    validate="many_to_one",
).merge(
    apple_weather[weather_columns],
    on="run_id",
    how="left",
    validate="many_to_one",
)

print("heart rate source rows:", len(apple_combined))
print("distinct running entries:", apple_combined["run_id"].nunique())

has_gps = apple_combined["observed_pace_min_mile"].notna()
has_weather = apple_combined["weather_status"].eq("matched")

for threshold in [90, 80]:
    # calculate from numeric coverage to avoid CSV boolean ambiguity
    has_hr = (
        apple_combined["first_half_coverage"].ge(threshold / 100)
        & apple_combined["second_half_coverage"].ge(threshold / 100)
    )

    available = has_hr & has_gps & has_weather

    print(
        f"{threshold}% hr coverage with gps and weather:",
        apple_combined.loc[available, "run_id"].nunique(),
    )

apple_combined.to_csv(
    "data/processed/apple/combined_review_v1.csv",
    index=False,
)

print("\nsaved combined review table")
print("sensor selection and workout review are still pending")
```

</details>

<details>
<summary>Filter to pending personal review cases · original cell 67</summary>

```python
# inspect personal runs before choosing one heart rate source
import pandas as pd

apple_combined = pd.read_csv(
    "data/processed/apple/combined_review_v1.csv"
)

has_hr_80 = (
    apple_combined["first_half_coverage"].ge(0.80)
    & apple_combined["second_half_coverage"].ge(0.80)
)

has_gps = apple_combined["observed_pace_min_mile"].notna()
has_weather = apple_combined["weather_status"].eq("matched")

apple_review = apple_combined.loc[
    has_hr_80 & has_gps & has_weather
].copy()

# show coverage as percentages for easier reading
apple_review["hr_first_percent"] = (
    100 * apple_review["first_half_coverage"]
)
apple_review["hr_second_percent"] = (
    100 * apple_review["second_half_coverage"]
)

columns = [
    "run_id",
    "source",
    "start_utc",
    "hr_first_percent",
    "hr_second_percent",
    "first_half_hr_bpm",
    "second_half_hr_bpm",
    "provisional_drift_bpm",
    "observed_pace_min_mile",
    "first_half_pace_min_mile",
    "second_half_pace_min_mile",
    "gps_coverage_first",
    "gps_coverage_second",
    "conflicting_timestamps",
    "hr_jump_flags",
]

with pd.option_context(
    "display.max_columns", None,
    "display.max_colwidth", 30,
):
    display(
        apple_review[columns]
        .sort_values(["start_utc", "source"])
        .round(2)
    )

print("running entries:", apple_review["run_id"].nunique())
print("heart rate source rows:", len(apple_review))
```

</details>

### 06 · Current validation work

Original cell positions 69 and 70 are identical model fits. Positions 71 to 73 compare errors, count support and evaluate alerts; 74 is empty. The working notebook incorporates those substantive cells and adds integrity checks and a confusion table. No existing numerical decision rules were tuned during cleanup.

### Before using the model in a live demo

Use only sensor samples available on or before minute ten to construct warmup inputs. Do not select a minute ten example by looking for a model win, or evaluate on the three handpicked problem cases as though they were random. Compare the start and warmup versions on exactly the same eligible later workouts. Report missed alerts and false alerts as well as average errors. Keep personal HR sources and incomplete GPX cases in review until you decide how to handle them.
