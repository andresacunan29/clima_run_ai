import json
from pathlib import Path

from website.export import INPUTS, LENGTHS, export, made_up_runs

FOLDER = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))


def test_export_has_what_the_page_reads():
    model = export(made_up_runs(runners=32, each=110))
    assert model["inputs"] == INPUTS
    assert len(model["coef"]) == len(model["center"]) == len(model["scale"]) == len(INPUTS)
    assert len(model["shape"]) == len(LENGTHS)
    assert model["bands"][-1]["upto"] is None
    assert all(band["half"] > 0 for band in model["bands"])


def test_checked_in_model_is_the_demo():
    assert read("demo_model.js")["demo"] is True


def test_every_city_points_to_a_full_year_of_weather():
    text = (FOLDER / "cities.js").read_text(encoding="utf-8")
    data = json.loads(text[text.index("window.CITIES=") + 14:text.index(";\nwindow.addCities")])
    assert all(len(year) == 12 * 28 for year in data["w"])
    assert all(-1 <= city[3] < len(data["w"]) for city in data["c"])
