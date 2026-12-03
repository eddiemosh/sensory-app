# Development log

A dated record of what was built, why, the decisions taken and the problems
hit. It is written as the work happens and feeds the report's implementation,
testing and AI declaration sections. Each entry notes where AI assistance
(Claude, via Claude Code) was used.

Entries are newest last.

---

## 2026-11-09: Repository set-up

**Done**
- Created the repository layout (`src/sensoryaware/`, `tests/`, `docs/`,
  `data/` ignored), pinned dependencies, `pytest.ini`, and a GitHub Actions
  workflow that runs pytest on every push and pull request (commit `8b3d974`).
- Pushed to GitHub (`eddiemosh/sensory-app`).

**Why**
- The plan flags repository evidence as something that cannot be added at the
  end: CI and small, frequent commits from day one.

**AI assistance**: Claude generated the layout, config files and workflow from
the coursework plan.

---

## 2026-11-10: Requirements, audio loading, YAMNet, decision engine, interface

**Done**
- Committed the first draft of requirements and user stories
  (`docs/requirements.md`, `4be7598`) *before* the interface and decision-engine
  code, so the design visibly precedes the build.
- Audio loading (`audio.py`): any supported file to 16 kHz mono, with clear
  errors for corrupt, empty, non-finite or over-long (more than 5 minutes) audio
  (FR1, FR2).
- YAMNet wrapper (`model.py`) and a script printing the top five classes for one
  file (`scripts/yamnet_top5.py`) (FR3, FR4) (`9cbc5f1`).
- Rule-based decision engine (`decision.py`, `config.py`), written test-first
  (`4cab486`). Rule: a category triggers when any of its labels scores at least
  0.2 in at least 4 frames; two or more triggered categories lead to the general
  focus profile; every decision carries an explanation and per-category
  evidence (FR5 to FR11).
- Streamlit interface (`app.py`, `4b2d618`) with file upload and microphone
  recording, sidebar settings, a privacy notice and a consent checkbox.

**Decisions**
- *Recurrence within a clip.* YAMNet scores a frame every 0.48 s, so "detected
  in N of M frames" is an honest, testable measure of recurrence. The interface
  and requirements say it is recurrence within the clip only (NFR5).
- *Thresholds are provisional.* 0.2 and 4 frames were chosen by reasoning, not
  measurement; tuning is left for the evaluation.
- *Microphone input* was added because no test recordings were available.
- *Privacy.* Locally, audio never leaves the computer: a check during model
  loading and analysis showed no network requests apart from the one-time
  YAMNet download. Audio is never written to disk, audio file types are
  git-ignored, and Streamlit's usage statistics are turned off. NFR1 and NFR6
  were rewritten when hosting was added (below).

**Testing**
- 40 tests: 36 unit tests that run in CI, and 4 marked `model` that need the
  real YAMNet and are run locally.
- Manual check with synthetic audio: repeated beeps trigger "Stronger masking
  audio"; a single beep, silence and low noise trigger nothing. Synthetic clicks
  scored low on YAMNet's `Tick` label (mean 0.075), so real clicks and typing
  still need testing.

**AI assistance**: Claude drafted the requirements, wrote the code and tests,
and ran the checks above. I chose the features and reviewed the output.

---

## 2026-11-10: Hosting on Streamlit Community Cloud

**Done**
- Deployed the full app, with a rewritten in-app notice saying that audio is
  sent to the server running the app (a third-party service when hosted), is
  analysed there and is not saved or passed on.
- Merged a dev container configuration added on GitHub (`390a31c`, `7a9a6dc`).

**Problems**
- *App stuck loading.* The committed config bound the server to `localhost`,
  which the host's proxy cannot reach. Fixed by binding to `0.0.0.0` in
  `.streamlit/config.toml` and running locally with
  `--server.address localhost` (`e08bbe1`). The hosted fix is not yet confirmed.
- Community Cloud cannot change an app's branch or entry point in place; the
  app has to be deleted and redeployed.

**Decisions**
- The hosted app should stay restricted to invited viewers.

**AI assistance**: Claude diagnosed the binding problem and wrote the notice.

---

## 2026-11-11: Name

**Done**
- Renamed the app (not the package or the report) to **Earitation** (`68a2775`).

**AI assistance**: Claude suggested names; I chose this one.

---

## 2026-11-11: Development log started

**Done**
- Started this log at my request to document the project as it goes, and
  backfilled the entries above from the commit history.

---

## 2026-11-11: ESC-50 evaluation, first run

**Done**
- Downloaded ESC-50 from its GitHub repository into the git-ignored `data/`
  folder: 2,000 five-second clips, 50 classes, 5 predefined folds. Only the
  audio and the metadata CSV were extracted.
- Added `YamnetClassifier.analyse()`, returning per-frame embeddings as well as
  scores.
- Wrote `src/sensoryaware/evaluation.py` test-first (`tests/test_evaluation.py`
  failed before the module existed): metadata loading, the ESC-50 to YAMNet
  label mapping, Arm A prediction, fold-based cross-validation and summary
  metrics. A test checks that cross-validation never trains on the fold it
  tests. Two model tests check that every mapped label exists in YAMNet and
  that embeddings have 1,024 values per frame. Test count: 51.
- Wrote `scripts/evaluate_esc50.py`, which extracts features once (cached in
  `data/`), runs both arms and writes `docs/evaluation/results.json`.
- Wrote up the results in `docs/evaluation.md`.

**Results**
- Arm A (mapped labels): accuracy 0.654. Arm B (embeddings + logistic
  regression): 0.853; SVM 0.787; 5-NN 0.684.
- Clicking is the weakest app-relevant class: F1 0.087 with mapped labels,
  0.58 with the best trained head.

**Decisions**
- Used ESC-50's predefined folds, not a random split, to avoid leakage between
  clips cut from the same recording.
- Wrote the label mapping before running the evaluation and did not change it
  afterwards, even where it clearly failed (rooster mapped to hen), so Arm A
  is not tuned on its own test data.
- No label is mapped to two classes, so a prediction is never decided by tie
  order.
- Classifier settings were fixed in advance rather than tuned.

**Open question**
- Whether the app should keep using YAMNet's labels or switch to a trained
  head for the categories it cares about. See "Implications for the app" in
  `docs/evaluation.md`.

**AI assistance**: Claude wrote the label mapping, the evaluation code and
tests, ran the evaluation and drafted the write-up. The interpretation needs my
own review before it goes into the report.

---

## 2026-11-16: Decision on labels versus a trained classifier

**Done**
- Decided to keep YAMNet's labels in the app rather than switch to the trained
  classifier from the evaluation. Recorded as D3 in the new
  `docs/decisions.md`, along with two earlier decisions written up from this
  log (D1 recurrence within a clip, D2 audio handling).
- Considered and rejected tuning the clicking category's labels on ESC-50: it
  would be fitting by hand and could not fix the missing mouse-click label.
- Checked `Clickety-clack` against Google's published AudioSet ontology
  (`ontology.json` on GitHub). I had assumed it meant train wheels only; its
  definition also covers typewriter keystrokes, so it stays in the clicking
  category. Noted the overlap with typing.

**Why**
- The classifier's 0.853 accuracy was measured on whole clips from a closed
  set of 50 classes; the app scores single frames of recordings that are
  mostly speech, silence and other sounds outside that set. Details in D3.

**AI assistance**: Claude explained the trade-offs and drafted the decision
record. I made the decision after questioning whether tuning labels was
worthwhile.

---

## 2026-11-16: Architecture diagram and wireframes

**Done**
- `docs/design/architecture.svg`: modules, data passed between them, the
  boundary of the server that processes audio, the one-time model download,
  and the offline evaluation path. Requirement numbers are marked on the
  components that implement them.
- `docs/design/wireframes.svg`: low-fidelity layouts of the three screen
  states (before consent, choosing audio, results), annotated with the
  requirements each shows.
- `docs/design/README.md`: module responsibilities and dependencies, design
  principles, the data passed between stages, the decision rule, and the two
  deployment modes.

**Decisions**
- Drew the diagrams as SVG so they render on GitHub and can be inserted into
  the report without losing quality.
- The wireframes are labelled as drawn after the first build. The plan wanted
  design to visibly precede the build; the requirements did (commit
  `4be7598`), but the wireframes did not, and the report should not imply
  otherwise.

**Checks**
- Rendered both SVGs in a browser and fixed overlapping labels.
- Checked the design notes against the code, which corrected two claims: the
  rule engine depends on NumPy (not only the standard library) and has 20
  tests, not 18.

**AI assistance**: Claude drew the diagrams and drafted the design notes.

---

## 2026-11-16: System tests

**Done**
- `tests/test_system.py` (14 tests, run in CI): drives the real `app.py`
  through Streamlit's `AppTest` harness: ticking consent, choosing upload or
  microphone, uploading a file, recording a clip, changing settings, and
  uploading a corrupt file. YAMNet is replaced by a stand-in whose scores each
  test sets, so the tests check the whole path from input to displayed
  recommendation without the 2 GB TensorFlow dependency in CI.
- `tests/test_system_model.py` (4 tests, `model` marker): the same journeys
  with the real YAMNet on synthetic audio. Repeated beeps get stronger
  masking, silence and a single beep get nothing, and analysis makes no
  outside network connections and writes no files.
- Total tests: 69 (59 in CI).

**Checking the tests can fail (mutation checks)**
Each was a temporary edit to `app.py`, reverted afterwards:

| Deliberate fault | Caught by |
| --- | --- |
| Consent gate removed | `test_no_audio_input_is_offered_before_consent` |
| Upload saved to `leak.wav` | `test_analysis_writes_no_files` |
| Sidebar settings ignored | both settings tests |
| Connection opened to an outside address | `test_analysis_makes_no_network_requests_or_file_writes` |

**Problem**
- The no-network test first failed on a connection to `127.0.0.1`. That is
  loopback traffic inside the computer: on Windows, Python's asyncio event
  loop, which Streamlit uses, signals itself through a loopback socket. The
  test now fails on any connection that is not loopback. This matches NFR1,
  which is about audio reaching other services.

**Limits**
- The stand-in model means CI tests do not cover YAMNet itself; the
  model-marked tests do, but only locally.
- The file-write check sees writes made through Python. A write made inside
  TensorFlow's C++ code would not be seen; none is expected during analysis.
- Synthetic beeps show the pipeline works; they say nothing about accuracy on
  real recordings.

**AI assistance**: Claude wrote the tests and ran the mutation checks.

---

## 2026-11-16: Traceability table, and the gaps it found

**Done**
- `docs/traceability.md` maps all 11 functional and 6 non-functional
  requirements to the unit, integration and system tests that check them,
  with notes on partial coverage.
- Building it showed three requirements without a direct test. Added:
  - `tests/test_architecture.py` (NFR2): imports the rule engine and default
    rules in a fresh interpreter and checks that neither Streamlit nor
    TensorFlow is loaded; also checks `model.py` defers loading TensorFlow.
  - `test_raising_the_score_threshold_changes_the_decision` (FR5).
  - `test_label_missing_from_the_model_is_shown_as_a_warning` (FR11).
- Mutation checks on the new tests: adding `import streamlit` to the rule
  engine, and hiding warnings in the interface, were both caught.
- Checked by script that every test named in the table exists.
- Total tests: 74 (64 in CI).

**Remaining partial coverage**
- Unsupported file types are filtered by Streamlit's upload widget, which the
  test harness does not enforce.
- NFR4 (no medical claims) needs a manual review of the interface wording.
- Hosted processing is covered by the in-app notice, not a test.

**AI assistance**: Claude built the table, wrote the gap-filling tests and
ran the checks.

---

## 2026-11-16: Business research notes

**Done**
- `docs/business-research.md`: sourced notes on who has the problem, possible
  stakeholders, existing products, law and regulation, costs and funding. Each
  finding is marked as a primary or secondary source, and a list of what to
  check before writing the analysis is included.
- Confirmed from the ESC-50 repository that human listeners scored 81.3%
  (Piczak, 2015), and that the dataset is CC BY-NC 3.0 (ESC-10 is CC BY).
  Updated `evaluation.md` with the full citation.
- Confirmed Streamlit Community Cloud's limits from its documentation: up to
  2.7 GB of memory, 2 cores, and sleep after 12 hours without traffic.

**Decisions**
- These are notes, not the analysis. The plan requires the report's analysis
  and conclusions to be my own, so the notes state findings neutrally and
  list open questions rather than arguing a position.

**Problems**
- Checking the first draft against the search results found two errors,
  both fixed before committing: an office-noise citation that did not come
  from any result, and a prevalence figure attributed to the wrong paper. Every figure in the
  notes should still be checked against its source before it is used.
- The full text of the misophonia prevalence paper could not be read (the
  site blocked automated access), so its figures come from the abstract and
  the university's press release.

**Points raised for the report**
- Speech is the biggest distractor in office research, but it is not one of
  the app's categories.
- No product found both listens for distracting sounds and responds with
  audio, but the search was not exhaustive.

**AI assistance**: Claude ran the web searches, read the primary pages it
could reach, and compiled the notes.

---

## 2026-11-16: Loud speech category, and Spotify research

**Done**
- Added a **Loud speech** category at my request (decision D4). A frame
  counts only when a speech label scores at least 0.6 and the frame is at
  least -20 dBFS loud; it recommends stronger masking audio.
- Generalised the rule engine: any category can set its own score threshold
  and minimum loudness (new requirement FR12, user story US6). The other five
  categories are unchanged.
- `audio.py` measures each frame's loudness (RMS in dBFS over the same
  0.96 s window YAMNet scores); `app.py` attaches it to the predictions.
- Sidebar: a loudness slider for loud speech, and help text on the global
  threshold saying which categories use their own.
- Written test-first: 14 new unit tests failed before the code existed, then
  4 new system tests. Total tests: 92 (82 in CI).
- Mutation check: disabling the loudness gate made 4 tests fail.
- Updated requirements, design notes, traceability, the wireframe's category
  list and the business research notes.
- Researched Spotify playback for future development (decision D5).

**Problem**
- Two system tests failed at first: "Speech" became a configured label, so
  the stand-in model's label list contained it twice and the test scored the
  wrong copy. Fixed in the test helper.

**Decisions and open points**
- Loudness is relative to the microphone (dBFS), not a measured room level,
  so the user can adjust it.
- The office research says intelligibility, not loudness, predicts
  distraction; counting only loud speech is a trade-off to discuss in the
  report.
- Neither default has been checked on real speech. A real recording test is
  needed.
- Spotify: automatic playback needs Premium and is limited to 5 users in
  development mode, and since May 2025 wider access needs an organisation with
  250k monthly users. Opening playlist links needs none of that.

**AI assistance**: Claude implemented the change from my specification
("speech with a high threshold, only loud speech"), wrote the tests and docs,
and researched Spotify's API terms.

**Update (same day).** I accepted Spotify's limits for automatic playback
(Premium, 5 allow-listed users, no wider release without meeting the
extended-quota criteria). D5 now records automatic playback as the chosen
future route, with playlist links as the fallback. Nothing is built yet.

---

## 2026-11-16: Pull requests merged and branches tidied

**Done**
- Raised the five stacked feature branches as pull requests #1 to #5 and
  merged them into `main` in order, each with a merge commit after its CI run
  passed.
- Deleted the merged branches and `repo-setup`, and switched the GitHub
  default branch from `repo-setup` to `main`.
- Kept `feature/poc`: it holds one dev-container commit not in `main`, and the
  hosted app may still deploy from it.

**AI assistance**: Claude raised and merged the pull requests in the browser
and cleaned up the branches at my request.

---

## 2026-11-23: Full report draft written by AI

**Done**
- At my request, Claude wrote a complete first draft of the report, all eight
  sections plus a draft AI declaration, as a Claude Docs document:
  https://claude.ai/artifact/KDqYbenrfGD1kd4DAUiNog
- The draft uses figures from this repository (evaluation results, test
  counts, decisions D1 to D5) and the sources in `business-research.md`.
- About 3,100 to 3,200 words across sections 1 to 7 by estimate; section 2 is
  about 70 words over its budget.

**Decisions**
- My plan said the report's analysis and conclusions should be my own work,
  with AI limited to planning, structure and code. I chose to have AI draft
  every section anyway, as a starting point to rewrite. This must be stated in
  the AI declaration, and the draft rewritten in my own words before
  submission.

**Still to do in the draft**
- Items marked [verify]: several reference details (Venetjoki et al., Gong et
  al., Poulsen et al., Roelofsen, ICO guidance status, Access to Work).
- Items marked [add]: real-recording results, two figures, a results
  screenshot, the transcript reference, the final commit count.

**AI assistance**: Claude wrote the whole draft. My own rewrite and checks are
to be recorded here when done.

---

## 2026-11-23: Real-recording test set up, and a model-cache fix

**Done**
- `scripts/analyse_recordings.py` runs the app's full pipeline, with default
  settings, on a folder of my own recordings (`data/recordings/`, git-ignored)
  and writes a results table to `docs/evaluation/real-recordings.md`: the
  recommendation, the top YAMNet labels, frames detected per category, and the
  loudness of confident-speech frames, to judge the -20 dBFS default.
- Checked it on synthetic clips: 10 s of repeated beeps gave stronger masking
  (Alarms and beeps in 20 of 20 frames), and silence gave nothing.

**Problem found**
- YAMNet would not load: Windows had part-cleaned TensorFlow Hub's cache in
  the system temp folder, and the loader fails on a broken cache instead of
  downloading again. The app would have failed the same way. The cache now
  lives in the project's git-ignored `tfhub_cache/` folder. All 92 tests pass.

**AI assistance**: Claude wrote the script, found and fixed the cache problem.

---

## 2026-11-24: Evaluating the app's own task

**Why**
- A critical review of the ML investigation found two weaknesses: the app's
  decisions had never been evaluated, only clip classification on a closed
  set, and decision D3 rested on arguments that had not been measured.

**Done**
- `scripts/evaluate_app_task.py` scores detection of five ESC-50 target
  classes among all 50 with the app's frame rule, for four arms: labels with
  default thresholds, labels with thresholds tuned on four folds, a frame
  detector trained on targets only, and one with an added "other" class.
- Helpers in `evaluation.py` written test-first (`tests/test_app_task.py`,
  6 tests), including one that checks the evaluation's rule against the app's
  `decide()`. The script repeats that check on all 2,000 clips; all agree.
- Results in `evaluation.md` and `app-task-results.json`; D3 updated.

**Results**
- Shipped app: 56% of targets detected, 4.7% false alarms; clicking 20%.
- Target-only detector: 99.2% false alarms (confirms the closed-set concern).
- Detector with "other" class: 80% detected, 3.2% false alarms; clicking 88%,
  knocking 45%.
- Tuned label thresholds (score 0.1, 2 frames in every fold): 83% detected
  but 13.5% false alarms, and 2 frames breaks the one-off-sound rule, so the
  defaults stay.

**Open decision**
- Whether to add the trained detector to the app or present it as validated
  future work. Its "other" class has never heard talking or music.

**AI assistance**: Claude proposed the evaluation after I asked for a
critical review, wrote and ran it, and wrote up the results.

---

## 2026-11-24: Trained detector added as an optional mode

**Decision (mine)**
- After the app-task evaluation, I chose to add the trained detector to the
  app as an optional "Detection method", keeping YAMNet labels as the default
  (D3 resolved, new requirement FR13, user story US7).

**Done**
- `src/sensoryaware/detector.py`: shared training code, a NumPy-only
  `FrameDetector` saved as a plain `.npz` (no pickled code), and the glue that
  adds its probabilities to the frame scores and switches clicking, typing,
  banging and alarms to them (threshold 0.5). Chewing and loud speech keep
  YAMNet's labels; the top-five table stays YAMNet's.
- The evaluation now uses this exact code and rule. Re-run under the shipped
  rule: 80% detection, 3.0% false alarms (target-only detector 98.1% false
  alarms). These replace the earlier argmax figures above (99.2%, 3.2%).
- `scripts/train_frame_detector.py` trains once on all 2,000 clips and checks
  the exported model against scikit-learn's predictions before saving
  `models/frame_detector.npz` (36 KB) with a model card in `models/README.md`.
  Training frames: clicking 713, typing 391, banging 196, alarms 367, other
  18,000; the few knocking frames explain its weaker knocking result.
- App: sidebar switch, a caption in trained mode, and the licence noted in the
  help text. Architecture diagram, design notes, requirements and
  traceability updated.
- Tests: 8 detector unit tests (test-first), 5 new system tests with a
  stand-in detector, and 1 real-model system test. System tests now find radio
  buttons by label, since the sidebar added a second radio.
- Mutation check: making the app ignore the switch was caught.

**Limits**
- The detector has not heard talking or music, so labels stay the default.
- Using it puts a model derived from ESC-50 (non-commercial) in the product.

**AI assistance**: Claude built and tested the detector mode at my request.

---

## 2026-11-24: Report draft updated for the new evaluation and detector

**Done**
- At my request, Claude updated the AI-written report draft
  (https://claude.ai/artifact/KDqYbenrfGD1kd4DAUiNog): the central finding
  (section 1); section 3 rewritten as two experiments (clip classification,
  then the app's own task) and the decision to add the detector; FR13, the
  detector module and trained-mode rule in section 4; the processing steps and
  the model-cache problem in section 5; 112 tests, eight caught faults and the
  new limits in section 6; future work in section 7; and the AI declaration.
- Fixed a contradiction in section 2: ESC-50 is now in the product through the
  optional detector, so the product is non-commercial while that mode ships.

**Still open in the draft**
- About 3,250 to 3,350 words by estimate, close to the 3,300 limit;
  sections 3 to 6 run over their budgets. Count it properly in Word.
- The [verify] references and [add] items (real recordings, figures,
  screenshot, transcript) are unchanged.

**AI assistance**: Claude edited the draft. It still needs rewriting in my
own words.

---

## 2026-11-25: Report improvements from a marked example

**Why**
- I compared the report draft with a marked example from last year's version of
  the module (83/100) and its marking sheet. Marks there were won for
  illustrations, a sequence diagram, prioritised requirements, evidence of the
  development method and code in the report, and lost for missing references,
  thin costs (hosting, break-even), an unexplained model and transfer learning,
  and unannotated wireframes. Our draft had no figures at all, never mentioned
  transfer learning, and had one sentence on costs. The example is used only
  for these lessons; none of its content is reused.

**Done**
- Figures: `scripts/make_figures.py` draws four charts into `docs/figures/`
  from the app-task evaluation: detection and false alarms by approach,
  detection by category, what the app recommends for each kind of clip, and
  the decision rule on one ESC-50 typing clip (1-53501-A-32.wav). It recomputes
  the results and stops unless they match `app-task-results.json` exactly.
  matplotlib is added to the development requirements for it.
- Diagrams in `docs/design/`: a sequence diagram for analysing one clip
  (`sequence.svg`), and a model pipeline (`model-pipeline.svg`) showing how
  YAMNet turns audio into scores and where transfer learning comes in. The
  YAMNet details (25 ms windows, 64 mel bands from 125 to 7,500 Hz, 0.96 s
  patches, MobileNet v1, 3.7M weights, 1,024-value embedding) were checked
  against the model's README and parameters file in the TensorFlow models
  repository.
- Wireframes updated with the controls added since they were drawn
  (detection method, speech loudness) and annotated with eleven numbered
  parts and a key, since the marker asked for annotation of parts that are
  not obvious. PNG copies of all four diagrams are in `docs/figures/`.
- Screenshots of the running app in `docs/figures/`: the consent screen, the
  results for an ESC-50 typing clip, and one mouse-click clip
  (1-118206-A-31.wav) in both detection modes: labels find nothing, the
  detector finds clicking. The clip was unseen by the detector in the
  cross-validated test and found there too, but the shipped detector was
  trained on all of ESC-50, so the screenshot illustrates the interface and
  is not evidence of accuracy. Taken with Microsoft Edge driven by
  Playwright from a scratch script (not part of the project).
- Requirements: a section on how they were gathered (the project plan, desk
  research, decisions D3 and D4) that says plainly no users were surveyed,
  and a MoSCoW priority for every requirement: 10 Must, 7 Should, 2 Could.
  Claude proposed the priorities after the build; I need to confirm them.
- Costs (`business-research.md` section 5): sourced prices for a small
  product's server (Hetzner CX23, €5.99 a month), card fees (Stripe, 1.5% +
  20p) and the value of time (ONS median hourly pay, £20.81, April 2026),
  all checked on 2026-11-25; a measured 0.040 s to analyse a 10-second clip;
  and a worked break-even: about £88 a month to run, mostly maintenance
  time, so 33 subscribers at an example £2.99. The price, the maintenance
  hours and my development hours are mine to confirm. Also corrected two
  stale statements that ESC-50 is used only for evaluation.
- Evidence of the development method: screenshots of the public
  repository's pull requests (five merged, one open, each checked by CI)
  and its CI runs (25, all passing) in `docs/figures/`. There are no GitHub
  issues: the plan's one issue per milestone was not followed, so the
  report must not claim an issue board. The five PRs of 16 November were
  merged within three minutes and nobody else reviewed them, since I
  worked alone; the report should say so rather than imply code review.
- Report draft updated (https://claude.ai/artifact/KDqYbenrfGD1kd4DAUiNog):
  13 figures and 3 short code listings, all captioned; a costs table and
  break-even (section 2); how YAMNet works and why approach B is transfer
  learning (3.1, citing Pan and Yang 2010 and the YAMNet README); the
  requirements with priorities (4.1); a process view (4.2); where the data
  and models come from (5.2); the development method and its weaknesses
  (5.4); CI evidence (6.1); talking to users and a reflection placeholder
  (7); five references; and a row in the AI declaration. Exported to
  `report/Earitation-report-draft-v2.docx` (not committed).

**Still open**
- Word count: the additions took the prose in sections 1 to 7 to about
  3,510 words, so at my request Claude trimmed it to 2,943 (about 3,040 with
  my reflection), keeping every number, citation and [verify] or [confirm]
  marker. Tables hold another 676 words, captions 329 and code 104: check
  what the template counts.
- Mine to confirm: the requirement priorities, my development hours, the
  example price and the maintenance hours ([confirm] in the draft), and the
  reflection (7.1), which only I can write.

**AI assistance**: Claude made the comparison, drew the charts and diagrams,
annotated the wireframes, took the screenshots, researched the costs, proposed
the priorities and added all of it to the report draft at my request.

---

## 2026-11-25: First real recordings deleted unused

**What happened**
- I recorded two clips in my office on a quiet day while I worked (about 4
  minutes and 39 seconds). I used a screen recorder, so the audio was taken
  out of the videos and saved as WAV in `data/recordings/`.
- They picked up colleagues talking nearby, who had not agreed to be
  recorded. The app's own consent box asks users not to record other people
  without consent, so the test has to follow the same rule.
- Claude ran the clips through both detection modes once, before the problem
  was noticed. The results are not kept here or used in the report, and the
  WAV copies were deleted the same day.

**Lessons for the re-recording**
- Record when nobody nearby is talking, or tell people first.
- Sound Recorder on this laptop is only a Microsoft Store placeholder, so it
  has to be installed before first use. Its default M4A format cannot be
  read by the app, so it must be set to WAV.
- The clips were very quiet (the loudest frame was -41 dBFS, against the
  -20 dBFS loud-speech level). Raise the microphone input volume and keep it
  the same for every clip.
- The app's own recorder is not suitable for the test set. It saves nothing,
  and Streamlit asks the browser for the microphone with default settings,
  which in Chrome and Edge include noise suppression and automatic volume.

**Still open**
- Re-record the core set on my own (quiet room, typing, clicking, quiet and
  loud speech, knocking, an alarm) and run `scripts/analyse_recordings.py`.
- Delete the two original videos.

**AI assistance**: Claude converted and analysed the clips, raised the consent
problem, deleted the copies at my request and checked the recorder set-up.

---

## 2026-11-29: Test on my own recordings

**Done**
- Recorded five clips on my laptop, one sound each: typing, mouse clicks
  about twice a second, knocking on the desk, quiet talking and medium-loud
  talking (about two minutes in all). Their audio was converted from MP4 to
  WAV and kept in `data/recordings/` (git-ignored).
- `scripts/analyse_recordings.py` now runs both detection modes, as the app
  does, and writes both to `docs/evaluation/real-recordings.md`.
- Wrote up the results in `evaluation.md` ("Test on my own recordings") and
  added an update to D3 in `decisions.md`.
- Added the results to the report draft: a paragraph and a table in 6.4, an
  updated limitation in 6.5, the decision in 3.4, future work in 7 and a row
  in the AI declaration. Exported to `report/Earitation-report-draft-v3.docx`
  (not committed; v2 was open in Word). The prose in sections 1 to 7 is now
  about 3,020 words, about 3,130 with my reflection.

**Findings**
- Labels gave the intended recommendation for all three sound clips,
  although they heard the mouse clicks as typing. The trained detector found
  more frames of the right sound, but on two of the clips it also triggered a
  wrong second category, so it recommended general focus audio.
- Neither mode raised a false alarm on talking. Talking measured -49 dBFS
  (quiet) and -43 dBFS (medium), well under the -20 dBFS loud-speech level.
- This supports keeping labels as the default and the detector as an option.

**Still open**
- No loud-speech clip, so the -20 dBFS level is still untested on this
  microphone.

**AI assistance**: Claude converted the clips, extended the script to run
both modes, ran the analysis, drafted the write-up and added the results to
the report draft at my request.

---

## 2026-11-29: Spotify playlist links (FR14)

**Done**
- Each recommendation now has an "Open ... in Spotify" button for a
  suggested playlist: Peaceful Piano for gentle instrumental audio, Brown
  Noise for stronger masking and Deep Focus for general focus. All three are
  Spotify's own playlists; each link was checked on 2026-11-29. They are set
  in `config.py` (`PLAYLISTS`), which accepts only
  `https://open.spotify.com/playlist/` links. The app only shows the link:
  it sends nothing to Spotify, and the browser opens it when I click. This
  is route 1 of decision D5; automatic playback (route 2) stays future work.
- FR14 (Could) added to `requirements.md`, `traceability.md`, the design
  notes and the README; D5 updated.
- Tests: six unit tests (`tests/test_playlists.py`) and four system tests.
  All 111 fast tests pass.
- Mutation checks: never showing the link made 3 tests fail, and removing
  the check that a link is a Spotify playlist made 5 fail. `traceability.md`
  now lists all ten caught faults; it had said six, missing the loudness
  gate (16 November) and the detection-method switch (24 November).
- Checked in the running app with Edge: the button links to the right
  playlist, opens a new tab, and the page logs no errors. Retook the results
  screenshots (`app-results.png`, `app-mode-comparison.png`) and added the
  button to the wireframes.

**Found while checking**
- A web page cannot open a playlist or start sound by itself: browsers block
  new tabs and audio that the user did not click for. Spotify's in-page
  player plays full tracks only when the listener is signed in to Spotify in
  that browser and the page grants a permission Streamlit does not set;
  otherwise it plays 30-second previews. Starting playback automatically
  needs route 2 (Spotify's Web API).

**Still open**
- Update the report draft (4.1, 4.4, 6, 7, Figures 8 to 10 and the AI
  declaration).

**AI assistance**: Claude chose and checked the playlists, wrote the code and
tests, ran the checks and updated the docs and figures at my request.

---

## 2026-11-29: Prompt to switch when things get more disruptive (FR15)

**Done**
- I asked for the playlist to open by itself once the threshold is breached,
  and for a prompt when later sound gets more disruptive. Browsers block
  pages from opening tabs or starting audio without a click (see the previous
  entry), so I chose the prompt version now and automatic playback later
  (decision D6).
- The app now remembers each recording's recommended intervention, never its
  audio, until the page is closed or reloaded. When a recording needs a
  stronger intervention than the one before it (gentle instrumental, then
  stronger masking, then general focus), the results say "More disruptive
  than your last recording" and the button becomes "Switch to ... in
  Spotify". A settings change on the same recording does not count as a new
  recording. The privacy notice now says what is remembered.
- US8 and FR15 (Could) added; D6 recorded in `decisions.md`, whose D3
  updates were also moved back under D3 (they had ended up under D5).
- Tests: eight unit tests and four system tests; all 123 fast tests pass.
  Mutation checks: hiding the prompt, and comparing a re-analysed recording
  with itself, were both caught (twelve caught faults in all).
- Checked in the running app with Edge: a typing clip then a door-knock clip
  (ESC-50 1-26188-A-30) shows the prompt and the Brown Noise link, with no
  errors (`docs/figures/app-switch-prompt.png`). Updated the sequence diagram
  and retook the consent and results screenshots, which show the notice.
- The detector's help text and caption no longer say it is untested on
  talking: it has been tried on a few real recordings, never on music.

**Still open**
- Update the report draft for FR14 and FR15 once app changes are finished.
  The new images are uploaded to the doc but not yet placed.

**AI assistance**: Claude explained the browser limits, wrote the code, tests
and docs, ran the checks and retook the screenshots at my request.

---

## 2026-11-29: Listening live (FR16)

**Done**
- I wanted the recommendation after about 10 seconds while the recording
  is still going. Streamlit's own recorder only hands audio over when it
  stops, so a small custom component (`src/sensoryaware/live_listener/`,
  plain HTML and JavaScript, no build step) records in the browser and sends
  each 10 seconds of audio as a WAV while it keeps listening. It asks for
  raw sound, without the browser's call clean-up. A third audio source,
  "Listen live", analyses each piece like a short recording and compares it
  with the previous 10 seconds (FR15's prompt). Pieces are not saved.
- `live.py` checks each piece (form, size, decoding) and gives it an id per
  period; `live_component.py` declares the component.
- US9, FR16 and decision D7 added; the notice says live audio is sent every
  10 seconds. D6 corrected: Streamlit's component frames do grant the
  encrypted-media permission (Streamlit 1.67), though a page still cannot
  start audio without a click. A subagent drafted the documentation updates,
  which I reviewed.
- Tests: seven unit tests (`tests/test_live.py`) and four system tests with
  a stand-in listener; all 134 fast tests pass. Mutation checks: treating
  every period as the same recording, and ignoring the live pieces, were
  both caught (fourteen caught faults in all).
- End to end in Edge with a fake microphone playing typing then knocking:
  period 1 gave gentle instrumental audio, period 2 gave stronger masking
  with "More disruptive than the previous 10 seconds", while the recorder
  kept listening; no browser errors. Edge's built-in test tone was also
  heard (YAMNet: sound effect, ping).

**Problem**
- The first end-to-end run heard only silence. The recorder was fine (the
  test tone came through); Edge ignores a fake-microphone file given with a
  `%noloop` suffix. Without it, the file played.

**Still open**
- Update the report draft for FR14 to FR16 once app changes are finished.

**AI assistance**: Claude designed and wrote the live listener, its tests and
the end-to-end check, and a Claude subagent drafted the documentation, at my
request.

---

## 2026-11-29: Open Spotify for the first live recommendation (FR17)

**Done**
- A toggle in live mode, "Open Spotify automatically for the first
  recommendation", off by default. Browsers allow a new tab only straight
  after a click, so Start listening opens a waiting tab; when the first
  recommendation of that listening session comes up, the app passes its
  playlist to the recorder, which sends the tab there. Later recommendations
  only prompt (FR15). Stop listening closes the tab if nothing was
  recommended. Spotify still needs me to press play.
- US10, FR17 and decision D8 added, with the docs and README.
- Tests: four system tests (the stand-in listener now records what the app
  passes it); all 138 fast tests pass. Mutation checks: never sending the
  first recommendation, and re-opening Spotify for every new one, were both
  caught (sixteen in all).
- End to end in Edge with the fake microphone (typing then knocking) and
  Spotify's pages intercepted: the waiting tab opened on Start listening,
  went to Peaceful Piano after the first period and stayed there when the
  knocking period brought the switch prompt; no browser errors.

**Problem**
- On a fresh server the first run went to Brown Noise instead. YAMNet takes
  about 9 seconds to load, and the second period arrived while the first
  was still loading; Streamlit abandons a run when new input arrives, so
  period 1 was lost. Live mode now loads YAMNet as soon as it is chosen.

**AI assistance**: Claude designed and wrote the toggle, the waiting-tab
approach, its tests and docs, and ran the browser check, at my request.

---

## 2026-11-29: Charts of the sound and a session summary (FR18, FR19)

**Done**
- At my request a Claude subagent built two features on its own branch
  (`feature/sound-visuals`, in a separate git worktree) while the auto-open
  toggle was built here; I merged it. The only conflict was the end of
  `app.py`: the charts now come before the auto-open step, which must stay
  last because it reruns the page.
- "Sound over time": each selected category's score per frame against its
  threshold, with a dot on frames that counted, and a separate loudness
  chart against the loud-speech level. "Your session": recordings analysed,
  the strength of each recommendation in order, and counts of
  recommendations and of sounds that met the rule. Data shaping is in the
  new `visuals.py`, which loads no Streamlit.
- Per recording the app now also keeps the sounds that met the rule and the
  median loudness (never audio); the privacy notice was updated to say so.
- US11, FR18, FR19 and decision D9 added.
- Tests: 25 unit tests (`tests/test_visuals.py`) and 7 system tests; all 170
  fast tests pass. Mutation checks: ignoring the loudness check in the
  chart, and adding a session entry for every settings change, were both
  caught (eighteen in all).
- Checked by eye in Edge, light and dark themes, after a typing clip and a
  door-knock clip.

**Problem**
- The charts first looked squashed: Streamlit fits the legend and axes
  inside the given height. They were made taller (380, 230 and 260 px).

**Still open**
- Three category colours are below 3:1 contrast on the light theme;
  tooltips and the evidence table carry the same numbers.

**AI assistance**: a Claude subagent wrote `visuals.py`, the charts and their
tests; Claude merged them, fixed the notice and chart heights, checked them
in the browser and wrote the docs, at my request.

---

## 2026-11-29: Spotify in the page, on by default, and phone layout (FR17 revised)

**Done**
- At my request: auto-open is on by default; the waiting tab is gone,
  because it took me away from the app and opened before the microphone
  permission. Now the first recommendation shows its playlist in Spotify's
  player inside the page, and on a computer the recorder also tries the
  Spotify app (`spotify:` link). Phones skip the app launch (blocked without
  a tap, and it would stop the microphone). Decision D8 revised.
- Phone layout: the recorder's button is full width with a 44 px touch
  target, its status wraps and the frame resizes to fit; playlist buttons are
  full width; the recommendation now comes before the top-sounds table on
  every screen. The recorder explains a blocked microphone on a page that is
  not secure, and resumes audio that phones start suspended.
- Tests: the auto-open tests were rewritten (five system tests) and two unit
  tests added for the app and player links; tests now find tables by column
  rather than position. All 177 fast tests pass. Mutation checks: auto-open
  off by default (4 tests failed) and no player (2 failed).
- In Edge, desktop and an emulated Pixel 7, fake microphone, Spotify
  stubbed: no tab opened, the player loaded once and survived the next
  period, the switch prompt appeared, and the phone layout fitted.

**Not tested**
- Opening the real Spotify app (it would launch on my computer), and real
  phones: the phone check was emulation only.

**AI assistance**: Claude redesigned the Spotify behaviour within browser
limits, made the layout work on phones, updated the tests and docs, and ran
the browser checks, at my request.

---

## 2026-12-01: App frozen, and the report updated once

**Done**
- On 30 November, with the deadline moved to 10 December, I froze the app:
  no more features. `main` at `bf6014b` passes CI (33 runs, all passing), all
  177 fast tests and all 11 real-model tests (run locally on 30 November).
- The report draft was updated once for everything since 25 November: FR14
  to FR19 (Spotify links and player, the switch prompt, live listening, the
  charts and the session summary), 25 requirements (10 Must, 7 Should, 8
  Could), 188 tests, twenty caught faults, and a correction to 5.4: pull
  requests until 29 November, then pushes straight to `main`. A new Figure
  11 shows live listening and a sound chart, so the later figures are now
  12 to 14.
- Figures redone: the architecture diagram now shows the live listener,
  Spotify (reached only by the browser) and the charts module; the app
  screenshots show the current layout and notice; the GitHub screenshots
  show all seven pull requests merged and 33 CI runs.
- My point that workplaces often forbid recording, which made testing at
  work impossible, is now in the report's risks (section 2) and limitations
  (6.5), in the evaluation write-up, and as a workplace pilot in future work.
- Trimmed to stay under the limit: prose in sections 1 to 7 is 3,166 words
  (whitespace-separated words, excluding headings, tables 844, captions 345
  and code 87), about 3,266 with my reflection. The roadmap paragraph in
  section 1, a sentence on clinicians, two older test-harness problems in
  5.5 and some repetition went. Exported to
  `report/Earitation-report-draft-v4.docx` (14 images, 10 tables; not
  committed).

**Still open (mine)**
- Checks: that the hosted app deploys from `main`, a phone, the Spotify
  app, a loud-speech clip and a real live session; then update 6.5's
  "[update after my own checks]".
- The rewrite in my own words, the reflection, the [confirm] values, the
  [verify] references and "[N] commits".
- Sections 5 and 6 run over their heading budgets (746 and 556 words against
  650 and 450); sections 1 and 7 are under.

**AI assistance**: Claude updated the architecture diagram, retook the
screenshots, updated and trimmed the report draft and exported it, at my
request.

---

## 2026-12-02: Package renamed to `earitation`

- The code now uses the app's name. The package moved from
  `src/sensoryaware/` to `src/earitation/`, and the imports in the app,
  scripts and tests moved with it. Earlier entries in this log keep the old
  paths, as they were at the time.
- The report no longer mentions SensoryAware: its only mention was in the
  old introduction, which I rewrote.
- README: the note about the two names went, it now says YAMNet is
  pretrained on AudioSet and evaluated on ESC-50 (it said "trained on
  ESC-50"), and the deadline is 10 December.
- The dev container opened and ran `src/sensoryaware/__init__.py`, which
  shows an empty page. It now runs `app.py`, as the README says.
- Checked: all 188 tests pass (177 fast and 11 with the real model), and the
  app runs locally, with the live listener loading from the new package.
  The GitHub repository is still called `sensory-app`, so its links and the
  hosted app's address do not change.

**Still open (mine)**
- When checking the hosted app, make sure Streamlit Community Cloud's main
  file path is `app.py`.

**AI assistance**: Claude did the rename and the checks at my request.

---

## 2026-12-03: Simple actions with each recommendation (FR20)

**Done**
- I reopened the frozen app for one change. While writing the introduction
  I wanted the recommendations not to be limited to audio, but every one was
  a playlist. Each recommendation now also lists two or three simple actions
  under "Things you can do": headphones or earplugs, a short break, or moving
  somewhere quieter (US12, FR20, decision D10). They are kept with the
  playlists in `config.py`.
- Alarms lead to stronger masking, or to general focus with other sounds, so
  both lists start with a check that an alarm is not a warning before
  blocking it out.
- Tests: 11 new, 7 in `test_actions.py` (including a check that no action
  uses medical words, for NFR4) and 4 in `test_system.py`. All 188 fast
  tests and all 11 real-model tests pass, 199 in all. Mutation checks: never
  showing the actions (3 tests failed) and dropping the alarm check from
  general focus (2 failed), so twenty-two caught faults in all.
- Checked in Edge on the local app: a typing clip, a mouse-click clip in both
  modes, typing then a door knock (the switch prompt), and live listening
  with a fake microphone. The actions appear under each recommendation,
  above the playlist link, with no console errors.
- Figures retaken: the results screen, the mode comparison, live listening
  and the switch prompt. The results wireframe now shows the actions, and
  the recommendation above the top five sounds, where the app has shown it
  since 29 November.
- Requirements: 26 (10 Must, 7 Should, 9 Could).

**Not tested**
- Whether the actions help anyone: they are a judgement, and no user has
  tried them.

**Still open (mine)**
- Read the actions' wording and change anything I would not say.

**AI assistance**: Claude drafted the actions' wording, added them to the
app, wrote the tests, retook the screenshots and updated the docs, at my
request.

## 2026-12-03: Report references and hosting costs

**Done**
- The report's references now follow the template's numbered style: [n] in
  order of first citation, with the list in the same order. They were
  author-date before. Sources not cited yet (AbilityNet, Edelstein et al.,
  Google, GOV.UK Access to Work) wait under the list until section 2 cites
  them.
- I decided the report should price hosting with the three large cloud
  providers rather than a budget host. Each server has 2 vCPUs and 4 GB, runs
  in London, on demand, on Linux, compute only: AWS t3.medium about £26.19 a
  month, Google Cloud e2-medium about £23.95 and Azure B2ls v2 about £26.28.
  Dollars are converted at HMRC's December 2026 rate. The running cost
  becomes about £107 to £110 a month, so 40 subscribers at £2.99 (it was 33
  with Hetzner at about £5). Details are in `business-research.md`, section 5.
- Read the GOV.UK Access to Work page. Grants can pay for "specialist
  equipment and assistive software" but not reasonable adjustments, which
  employers must legally make. It names no headphones, so the report should
  not claim that it funds them.
- The section 2 risks are now a table with likelihood and impact, which I
  will rate myself.
- Checked the ICO's biometric guidance: the 2023 draft became final guidance
  ("Biometric data guidance: Biometric recognition", 2024), now under review
  after the Data (Use and Access) Act. Voice data is biometric only if it is
  processed with specific technology and can uniquely identify someone. The
  app scores types of sound and never analyses a voice to recognise who is
  speaking, so the report cites the final guidance for that.

**Not checked**
- Disk, IP address and data transfer prices, so 40 subscribers is a lower
  bound.

**AI assistance**: Claude looked up the three providers' prices and the
exchange rate, converted the references, updated the report's cost table
and this documentation, at my request.
