> Archived dataset access notes. Commands assume the repository root.

# Clima Run AI: Dataset Access

This is my playground for the Dataset Access & Playground Notebook homework.
It loads real FitRec records and checks what information I can use.

## What to submit

This homework asks for the GitHub repository URL, the direct URL to
`playground.ipynb`, and a short note naming the dataset, storage, and one finding.
The notebook evidence will support Sections 6.1, 6.2, 6.4, and 6.6 later.
Update any affected infrastructure choice now if it changed.

## Source and storage

Source: https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html

Citation: Jianmo Ni, Larry Muhlstein, and Julian McAuley. Modeling heart rate
and activity data for personalized fitness recommendation. WWW, 2019.

Variant: raw `endomondoHR.json.gz` and `endomondoMeta.json.gz`.
The authors report 253020 workouts from 1104 users, including several sports.
No numbered raw release is shown on the source page. The notebook records file
hashes and retrieval dates for downloads it performs. For existing files with no
earlier manifest, the original download date remains unknown.

The authors allow academic use only and ask that the dataset not be redistributed
or used commercially. Raw data stays out of the repository, including a private
repository. The notebook downloads from the authors' hosted files and keeps local
copies in the ignored `data/` folder. There is no reupload to Drive or S3.
This is a response to the source restrictions in Step 1. The notebook
is reproducible from the source rather than depending only on my own laptop file.
If a separate institutional upload is required, permission must be clarified first.

Use a private course repo and give the instructor access. Saved outputs show
field names, types, array lengths, and quality summaries. They omit runner IDs,
workout IDs, source profile URLs, coordinates, and individual heart rate readings.

## Files

* `playground.ipynb`: downloads, sampling, schema, previews, quality checks, weather match.
* `requirements.txt`: initial libraries; the final cell records installed versions.
* `.gitignore`: keeps raw data, caches, and environment files out of Git.
* `evidence/dataset_access.json`: created after execution, with fingerprints and findings.
* `data/`: created locally, not committed.

## Run on my Mac

1. Copy these files into the root of the Clima Run AI repo. If a README,
   requirements file, or `.gitignore` already exists, merge the relevant entries
   instead of replacing unrelated work.
2. Open the repo folder in VS Code. Select the existing Python `aml` environment
   as the notebook kernel. The uploaded notebook reports Python 3.14.6;
   this notebook records the actual version when it runs.
3. In the VS Code terminal, with that environment active, install dependencies:

```bash
python -m pip install -r requirements.txt
```

`python -m pip` runs pip with that Python environment. `install` installs libraries.
`-r requirements.txt` reads the list from that file. Installing packages and selecting
the same environment as the notebook kernel are both needed.

4. If the two datasets are already on the Mac, keep them in `data/` inside this
   repo. The downloader reuses them. A fresh download is about 3 GB compressed.
   Hashing existing files also takes time, but it does not load them all into RAM.
5. Open `playground.ipynb`, restart its kernel, and choose Run All. Save it when
   finished. Check that the download, previews, and quality cells succeeded.
6. Read the findings. Weather retrieval can fail independently; if it does,
   report that gap rather than claiming a successful new match.
7. Confirm the final cell generated pinned `requirements.txt` and
   `evidence/dataset_access.json`. It also records the actual Python version.

The notebook code has comments and short syntax explanations before each section.
No credentials are needed for the public dataset links or this weather request.

## Known findings from the earlier uploaded exploration

The earlier notebook inspected 30 runs from one runner with 15,000 heart rate
readings. Twelve runs triggered timing review, and 18 did not trigger those two
flags. This is not a final usable-training count. One matching weather entry had
only a weather category, so numerical temperature and humidity were obtained
separately through Open-Meteo. The original plots also showed unusual heart rate,
pace, and altitude behavior that needs review.

The new playground starts with empty outputs. These earlier findings are not
presented as evidence that the new retrieval notebook has already been executed.
After running it, use its actual outputs in the submission.

## What still needs work for Milestone 3

* Check more workouts and weather coverage.
* Set final quality rules before making drift labels.
* Document raw versus processed data and transformations.
* Separate whole runs in time order for training, validation, and final testing.
* Connect the source hashes, code version, and settings to each experiment.
* Update the data-related risk and trustworthiness rows using actual evidence.

This homework does not train a model. Prompt tuning, RAG retrieval, and document
chunking do not apply to this regression project.

## Infrastructure note

Local CPU development and local working data still match the prototype plan.
The dataset is larger than the exploratory 30-run sample, so the notebook streams
records and keeps only a small sample in memory. Public hosting is not required.
The new assignment says final deployment will use Docker. If Section 2.4 of the
earlier plan excludes Docker, revise that statement to say the final package will
use Docker. A Dockerfile is not needed for this particular submission yet.

## Commit and push

Run these commands in the actual project repo after the notebook succeeds.
If files were already tracked before adding `.gitignore`, ignoring them does not
remove them from old commits. Review `git status` before committing.

```bash
git status
git add .gitignore README.md requirements.txt
git commit -m "Document FitRec source and notebook setup"
git add playground.ipynb evidence/dataset_access.json
git commit -m "Add dataset retrieval and quality exploration"
git push
```

`status` shows changes. `add` selects files for the next commit. `commit` saves
a version locally; `-m` provides its message. `push` sends those commits to GitHub.
If this is a new repo with no remote, connect it to GitHub before `push`.

Do not add `explore_data.ipynb` as uploaded without reviewing its saved outputs.
It includes actual identifiers and location information. The supplied `.gitignore`
keeps these exploratory notebooks out of new commits.

After pushing, open `playground.ipynb` on GitHub and check that the outputs are
visible. For a private repo, invite the instructor using the correct GitHub account.
Submit the repo link and the direct notebook link, not the ZIP file.

## Evidence links

FitRec dataset and terms: https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html

Open-Meteo historical weather documentation: https://open-meteo.com/en/docs/historical-weather-api

Weather attribution: Open-Meteo, historical reanalysis data. API data is provided
under CC BY 4.0, and the free service permits noncommercial use. This notebook
makes one weather call per execution. Record the same permission and attribution
in the full Milestone 3 source record: https://open-meteo.com/en/terms
