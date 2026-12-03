# Earitation

Coursework repository for **ECM3440 Software Engineering 2, CW1**: an engineering
report and proof of concept for Earitation, a sound-recognition system that
classifies environmental audio (using YAMNet, pretrained on AudioSet, and
evaluated on ESC-50) and applies a rule-based decision engine to it.

Deadline: 10 December 2026 (moved from 3 December).

## Layout

```
app.py              the Streamlit app
src/earitation/     application package (ML wrapper, decision engine, live listener)
tests/              pytest test suite
docs/               requirements, user stories, design artefacts, report drafts
data/               local datasets (ESC-50 etc.) - not committed
.github/workflows/  CI (pytest on every push and pull request)
```

## Setup

Requires Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

## Running the proof of concept

YAMNet is downloaded the first time it is used.

```bash
streamlit run app.py --server.address localhost
```

The flag keeps the app private to your computer; without it, the committed
config binds to all network addresses so that hosting works.

Each recommendation links to a Spotify playlist and lists a few simple things
you can do, such as taking a short break. To use your own playlists, change
`PLAYLISTS` in `src/earitation/config.py`; only
`https://open.spotify.com/playlist/...` links are accepted. The actions are
each intervention's `actions` in the same file. If a later
recording needs a stronger intervention than the one before it, the app says
so and offers the stronger playlist.

To get results while you are still recording, choose "Listen live" and press
Start listening. The app shows a new result every 10 seconds while it keeps
listening, until you press Stop listening. Your browser will ask for
microphone permission; this works locally on `localhost`. With "Open
Spotify automatically for the first recommendation" on (the default), the
first recommended playlist appears in a Spotify player on the page, and on a
computer the app also tries to open it in the Spotify app.

To print the top five classes for one file:

```bash
python scripts/yamnet_top5.py path/to/audio.wav
```

## Evaluating on ESC-50

Download [ESC-50](https://github.com/karolpiczak/ESC-50) and put its `audio/`
and `meta/` folders in `data/ESC-50/`, then run:

```bash
python scripts/evaluate_esc50.py
```

It compares YAMNet's mapped labels with a classifier trained on YAMNet
embeddings, using ESC-50's five folds, and writes
`docs/evaluation/results.json`. The write-up is in `docs/evaluation.md`.

```bash
python scripts/evaluate_app_task.py
```

It evaluates the app's own task: detecting five target sounds among all 50
classes with the app's frame rule, for YAMNet labels and for trained frame
detectors. It writes `docs/evaluation/app-task-results.json`.

To draw the report's charts into `docs/figures/` from the same results, run
`python scripts/make_figures.py`. It stops if its recomputed figures differ
from the published ones.

To rebuild the optional trained detector shipped in `models/` (see
`models/README.md`), run `python scripts/train_frame_detector.py` after the
evaluation above.

To test the app on your own recordings, put them in `data/recordings/` and run
`python scripts/analyse_recordings.py`.

## Documentation

- `docs/requirements.md`: user stories and numbered requirements
- `docs/design/`: architecture diagram, wireframes and design notes
- `docs/decisions.md`: design decisions with the options considered
- `docs/traceability.md`: which tests check each requirement
- `docs/evaluation.md`: ESC-50 results and what they mean for the app
- `docs/business-research.md`: sourced notes for the business analysis
- `docs/devlog.md`: dated log of what was done, why, and where AI helped

## Hosting

The app can be hosted on Streamlit Community Cloud with `app.py` as the entry
point and Python 3.11 selected under Advanced settings. Hosting means audio is
processed on the host's servers, as the in-app notice explains. Keep the app
restricted to invited viewers.

## Running the tests

```bash
pytest
```

CI runs `pytest -m "not model"`, which leaves out the tests that need the real
YAMNet model.

`tests/test_system.py` drives the whole app through Streamlit's test harness
with a stand-in model; `tests/test_system_model.py` repeats the key journeys
with the real model.

## Workflow

- Commit small and often; one GitHub issue per milestone.
- Work on feature branches and merge into `main` through pull requests.
- Requirements and user stories are committed before the interface and decision
  engine code, so the design visibly precedes the build.

## Licence note

ESC-50 (Piczak, 2015) is licensed CC BY-NC 3.0, non-commercial use only. The
optional trained detector in `models/` is derived from it, so while it ships
the app is for non-commercial use. The default YAMNet-label mode does not use
ESC-50 at run time.
