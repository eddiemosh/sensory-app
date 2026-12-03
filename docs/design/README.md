# System design

Design artefacts for report section 4. Requirements are in
[`../requirements.md`](../requirements.md), decisions in
[`../decisions.md`](../decisions.md), and the requirement-to-test table in
[`../traceability.md`](../traceability.md).

## Architecture

![Architecture and data flow](architecture.svg)

The app is a pipeline of four modules, each with one job, plus a configuration
module. Data flows left to right and the decision comes back to the interface.

| Module | Responsibility | Depends on | Requirements |
| --- | --- | --- | --- |
| `app.py` | Streamlit interface: notice, consent gate, settings, input (upload, recording or live listening), results, playlist link, switch prompt | Streamlit and the modules below | FR1, FR4, FR5, FR14, FR15, FR16, NFR4, NFR6 |
| `audio.py` | Decode an upload or recording, convert to 16 kHz mono, reject bad input; measure each frame's loudness | soundfile, SciPy | FR1, FR2, FR12 |
| `model.py` | Run YAMNet: per-frame scores for 521 labels, and embeddings | TensorFlow, TensorFlow Hub | FR3, NFR3 |
| `predictions.py` | Hold the frames × labels score table; rank the top labels | NumPy | FR4 |
| `decision.py` | Apply the rules; produce intervention, explanation, evidence | NumPy only | FR6–FR12, NFR2, NFR5 |
| `config.py` | Default categories, labels, interventions and thresholds; the Spotify playlist for each intervention, and their order of strength | `decision.py` | FR5, FR14, FR15 |
| `detector.py` | Optional trained frame detector: loads `models/frame_detector.npz`, adds its probabilities to the frame scores, switches four categories to them | NumPy (scikit-learn only to train) | FR13 |
| `visuals.py` | Shape the data for the sound and session charts, and build the charts; no Streamlit | pandas, Altair, `decision.py` | FR18, FR19 |
| `live.py` | Check each piece of live audio: decode it, enforce the size limit, give each period its own id | Standard library only | FR16 |
| `live_component.py` + `live_listener/index.html` | The browser recorder as a Streamlit component | Streamlit | FR16 |
| `evaluation.py` | Offline ESC-50 comparison (not used by the app) | scikit-learn | ML investigation |

### Design principles

- **The rule engine knows nothing about the interface or the model** (NFR2).
  `decision.py` takes a table of scores and a configuration and returns a
  `Decision`. It can be unit tested with hand-made score tables, which is how
  all of its tests work, and it would work unchanged with a different
  classifier.
- **TensorFlow is loaded only when needed.** `model.py` imports it inside the
  class, so tests and modules that do not need the model start quickly.
- **Immutable data between stages.** Configuration, predictions and decisions
  are frozen dataclasses, so one stage cannot change another's data.
- **Invalid configuration fails early.** `EngineConfig` checks its own values
  when created: a threshold must be above 0 and at most 1, the minimum frame
  count at least 1, and every category's intervention must exist.
- **Audio never touches disk** (NFR1, decision D2). Uploads and recordings are
  read from memory and discarded when the page reruns.

### Data passed between stages

| From → to | Data |
| --- | --- |
| Browser → `app.py` | Audio bytes from an upload or the microphone; sidebar settings |
| Browser (live listener) → `app.py` | A base64 WAV of the latest 10 seconds, with the listening session's id and the period number |
| `app.py` → `audio.py` | The bytes, wrapped as an in-memory file |
| `audio.py` → `model.py` | Float32 waveform, 16 kHz mono, values in [-1, 1], at most 5 minutes |
| `model.py` → `decision.py` | `FramePredictions`: label names and a frames × 521 score table (one frame per 0.48 s) |
| `audio.py` → `decision.py` (via `app.py`) | Loudness of each frame in dBFS, attached to the predictions |
| `config.py` + sidebar → `decision.py` | `EngineConfig`: categories, labels, threshold, minimum frames, interventions |
| `decision.py` → `app.py` | `Decision`: intervention or none, explanation, per-category evidence, warnings |

### Inside the sound classifier

![How YAMNet turns audio into scores](model-pipeline.svg)

YAMNet (Google) is used as published: it turns the waveform into a 64-band
log-mel spectrogram, cuts it into 0.96 s frames every 0.48 s, and runs each
frame through a MobileNet v1 convolutional network, giving a 1,024-value
embedding and, from its output layer, scores for 521 AudioSet classes. The
default mode maps those class scores to the app's categories. The optional
trained mode is transfer learning: YAMNet's network is reused unchanged as a
feature extractor, and only a small logistic-regression head is trained on
its embeddings of ESC-50 frames. Both modes feed the same rule engine.

### The decision rule

For each category, in each frame, the category's score is its best label's
score. A frame counts if that score is at least the threshold (default 0.2).
The category triggers if at least the minimum number of frames count
(default 4, about 2 seconds). Then:

| Categories triggered | Recommendation |
| --- | --- |
| None | No intervention (FR9) |
| One | That category's intervention (FR7) |
| Two or more | General focus audio (FR8) |

A category can set its own score threshold and a minimum loudness (FR12).
Only **Loud speech** does: a frame counts only if a speech label scores at
least 0.6 *and* the frame is at least -20 dBFS loud. Loudness is the RMS
level of the same 0.96 s window YAMNet scored, measured relative to the
loudest value a recording can hold, so it depends on the microphone's gain;
the sidebar lets the user adjust it (decision D4).

**Trained detector mode (FR13, decision D3).** The sidebar's "Detection
method" switches clicking, typing, banging and alarms to a detector trained
on YAMNet embeddings. Its per-frame probabilities are added to the score
table under labels such as `Trained detector: clicking`, and those four
categories use those labels with a threshold of 0.5. The rule engine is
unchanged: it sees more columns, not a different algorithm. Chewing and loud
speech keep YAMNet's labels, and the top-five table always shows YAMNet's.
The detector file is a plain NumPy archive (no pickled code) and is checked
against scikit-learn's own predictions when it is written.

Labels that YAMNet does not have are reported as warnings and ignored (FR11).
The defaults are provisional; see the evaluation's limitations.

### Comparing recordings (FR15, decision D6)

The app remembers each recording's recommended intervention, never its audio,
until the page is closed or reloaded. When a recording needs a stronger
intervention than the one before it, the results say so and the playlist
button becomes "Switch to ... in Spotify". Strength runs from gentle
instrumental to stronger masking to general focus (`ESCALATION_ORDER` in
`config.py`). A settings change that re-analyses the same recording replaces
its result rather than adding one, so a recording is never compared with
itself. Browsers do not let a page open a playlist or start audio without a
click, so the switch stays one click (D6).

![The prompt after a typing clip and then a door-knock clip](../figures/app-switch-prompt.png)

### Listening live (FR16, decision D7)

Streamlit's own recorder hands audio to the app only after the user presses
stop, so live listening uses a small custom component with no build step
(`live_listener/index.html`). After the user presses Start listening, it
records raw sound, with the browser's echo cancellation, noise suppression
and automatic gain turned off. Every 10 seconds (`LIVE_SECONDS` in `live.py`)
it sends what it heard as a 16-bit mono WAV. `live.py` checks the piece and
gives it an id made of the listening session and the period number, so each
period is compared with the one before it (FR15) and a settings change does
not compare a period with itself. The piece then goes through the same
pipeline as a recording and is discarded; a malformed or oversized piece
shows an error instead of results.


### Opening Spotify for the first live recommendation (FR17, decision D8)

On by default in live mode. Nothing opens when listening starts, so the
microphone permission comes first. When the first recommendation of a
listening session comes up, `app.py` records it in the session and reruns.
A Spotify player for that playlist then appears just under the recorder, in
a fixed place so that later results do not reload it, and on a computer the
recorder tries once to open the playlist in the Spotify app (`spotify:`
link). No tab is opened. Later recommendations only prompt (FR15). In live
mode YAMNet is loaded as soon as the option is chosen, so the first
10 seconds are not lost to a model load on a fresh server.

### Sound and session charts (FR18, FR19, decision D9)

Two collapsed sections follow each result. "Sound over time" charts each
selected category's score per frame, using the same labels and thresholds
as the rule engine, with a dot on every frame that counted, and a separate
chart of loudness per frame against the loud-speech level. "Your session"
counts the recordings and live periods analysed, charts the strength of
each recommendation in order, and counts recommendations and the sounds that
met the rule. It uses only small derived values kept per recording
(`RecordingSummary`), never audio, until the page is closed or reloaded.

### Simple actions with each recommendation (FR20, decision D10)

Each intervention in `config.py` also lists two or three everyday actions,
shown under the recommendation as "Things you can do", before the playlist
link: headphones or earplugs, a short break, or moving somewhere quieter.
The rule engine does not use them. Alarms lead to stronger masking, or to
general focus when other sounds also meet the rule, so both lists start with
a check that an alarm is not a warning before the user blocks it out. The
actions are suggestions, not medical advice (NFR4).

## Sequence: analysing one clip

![Sequence diagram for analysing one clip](sequence.svg)

The sequence diagram shows the calls made for one clip, in order. Audio that
cannot be read stops the run with an error in place of results (FR2); the
trained detector is called only when it is selected (FR13). Streamlit reruns
the page on every change, so moving a slider repeats steps 4 to 14 on the same
clip, while YAMNet and the detector are loaded once per server and cached.

## Wireframes

![Annotated wireframes of the three screen states](wireframes.svg)

The interface is a single page that reveals itself in three states:

1. **Before consent.** Title, a caption saying this is not medical advice and
   that sounds are assessed only within the clip (NFR4, NFR5), the audio
   handling notice, and the consent checkbox (NFR6). Nothing else appears
   until the box is ticked.
2. **Choose or record audio.** Upload a file or record one clip with the
   microphone (FR1). Problems with the audio are shown here as an error in
   place of results (FR2).
3. **Results.** The recording can be played back, then come the
   recommendation (FR7–FR9) with simple actions (FR20) and a link to its
   Spotify playlist (FR14), the explanation and a per-category evidence table
   (FR10), any warnings (FR11), and YAMNet's top five sounds (FR4). When a
   recording needs a stronger intervention
   than the one before it, a prompt to switch playlist appears above the link
   (FR15); the wireframes show a first recording, so they do not include it.

The settings sidebar is visible in every state, and changing a setting re-runs
the analysis immediately (FR5).

These wireframes were drawn on 2026-11-16, after the first build, to document
the layout; the requirements they implement were written first (commit
`4be7598`). On 2026-11-25 they were updated with the controls added since (the
detection method and the speech loudness slider) and annotated: the numbered
parts are explained in the key under them. On 2026-11-29 the playlist link
(FR14) was added under the recommendation. On 2026-12-03 the actions (FR20)
were added, and the recommendation was moved above the top five sounds, where
the app has shown it since 29 November. The "Listen live" option (FR16)
is not drawn. Example values are illustrative.

PNG copies of all four diagrams, for the report, are in `../figures/`. They
were exported from these SVG files with a web browser.

## Deployment

| Mode | Where audio is processed | How to run |
| --- | --- | --- |
| Local | The user's own computer | `streamlit run app.py --server.address localhost` |
| Hosted | Streamlit Community Cloud | Deploy `app.py` from `main`, Python 3.11, invited viewers only |

In both modes the only outbound request the app makes is the one-time YAMNet
download from TensorFlow Hub. A playlist link is opened by the user's browser
when they click it; the app itself sends nothing to Spotify. In live mode
the browser sends a piece of audio every 10 seconds to the server running
the app, and still to no other service.
