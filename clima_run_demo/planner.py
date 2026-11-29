"""Frozen Ridge inference and historical support for one FitRec runner."""
from math import isfinite

FEATURES = ("pace_min_mile", "duration_minutes", "temperature_c", "humidity_percent")
FIELDS = FEATURES + ("mean_altitude_m",)
TOLERANCES = (0.5, 10, 3, 10, 100)
MIN_MATCHES = 10


def estimate(bundle, values):
    return bundle["intercept"] + sum(
        weight * ((values[key] - mean) / scale)
        for key, weight, mean, scale in zip(
            FEATURES, bundle["coefficients"], bundle["means"], bundle["scales"], strict=True
        )
    )


def pace_label(pace):
    minutes, seconds = divmod(round(pace * 60), 60)
    return f"{minutes}:{seconds:02d}"


def parse_pace(pace):
    parts = pace.strip().split(":")
    if len(parts) != 2 or not all(part.isascii() and part.isdecimal() for part in parts):
        raise ValueError("Enter pace as minutes:seconds, for example 9:50.")
    minutes, seconds = map(int, parts)
    if not 1 <= minutes <= 60 or not 0 <= seconds < 60:
        raise ValueError("Enter a valid pace in minutes per mile.")
    return minutes + seconds / 60


def plan_options(bundle, pace, duration, temperature, humidity, altitude):
    pace = parse_pace(pace)
    if not all(map(isfinite, (duration, temperature, humidity, altitude))):
        raise ValueError("Enter a number for duration, temperature, humidity and elevation.")
    if duration <= 0 or not 0 <= humidity <= 100:
        raise ValueError("Duration must be positive and humidity must be between 0% and 100%.")
    return compare(bundle, (pace, duration, temperature, humidity, altitude))


def starter_plan(form):
    """Use a runner's own reference points for a qualitative plan."""
    pace = form.get("usual_pace", "").strip()
    reference = pace_label(parse_pace(pace)) if pace else None
    duration = float(form["duration"])
    if not isfinite(duration) or duration <= 0:
        raise ValueError("Enter a positive planned duration.")
    usual_duration = form.get("usual_duration", "")
    if usual_duration != "":
        usual_duration = float(usual_duration)
        if not isfinite(usual_duration) or usual_duration <= 0:
            raise ValueError("Enter a positive usual duration or leave it blank.")

    experience = form["experience"]
    goal = form["goal"]
    if experience not in ("new", "returning", "occasional", "regular", "experienced") or goal not in ("easy", "progression"):
        raise ValueError("Choose a running experience and a goal.")

    reasons = []
    familiarity = form.get("weather_familiarity", "unknown")
    if familiarity not in ("similar", "warmer", "unknown"):
        raise ValueError("Choose how the forecast compares with your usual weather.")
    if form.get("temperature") is None or form.get("humidity") is None:
        reasons.append("Forecast unavailable for this plan. Base the starting effort on your running experience and duration.")
    else:
        temperature, humidity = float(form["temperature"]), float(form["humidity"])
        if not isfinite(temperature) or not 0 <= humidity <= 100:
            raise ValueError("Check the forecast values.")
        if familiarity == "warmer":
            reasons.append("You marked the forecast as warmer or more humid than you're used to.")
        elif familiarity == "unknown":
            reasons.append("Treat unfamiliar weather as a reason to keep the starting effort easy.")
    if usual_duration == "":
        reasons.append("Start with a short outing if you don't know your comfortable duration yet.")
    elif duration > usual_duration:
        reasons.append("You planned more time than you usually run comfortably.")
    if experience == "returning":
        reasons.append("You are returning after a break. Use a recent easy run as your reference.")
    if experience == "new":
        reasons.append("You're getting started, so focus on an easy effort.")

    if reasons:
        return {"title": "Start at an easier effort", "reference": reference, "reasons": reasons}
    if goal == "progression":
        return {
            "title": "Start easy, then reassess",
            "reference": reference,
            "reasons": ["You selected a progression run. Start at your easy effort and consider a gradual pickup only if that effort still feels comfortable."],
        }
    return {
        "title": "Use your usual easy pace as a starting point" if reference else "Start at an easy effort",
        "reference": reference,
        "reasons": ["The planned duration is within your usual range, and you marked the forecast as familiar."],
    }


def compare(bundle, values):
    pace, *fixed = values
    options = []
    for name, candidate in (("Planned pace", pace), ("30 sec/mi slower", pace + 0.5)):
        proposed = (candidate, *fixed)
        matches = sum(
            all(abs(value - past) <= tolerance
                for value, past, tolerance in zip(proposed, row, TOLERANCES, strict=True))
            for row in bundle["support_rows"]
        )
        options.append({
            "option": name,
            "pace": pace_label(candidate),
            "matches": matches,
            "drift": estimate(bundle, dict(zip(FIELDS, proposed, strict=True))),
        })
    available = all(option["matches"] >= MIN_MATCHES for option in options)
    if not available:
        for option in options:
            option["drift"] = None
    return ("compared" if available else "low_support"), options
