# Design decisions

Each entry records a decision, the options considered and why one was chosen,
so the report can show the reasoning behind the design. Newest last. The
development log (`devlog.md`) says when each was made.

---

## D1: Measure recurrence within the analysed clip (2026-11-10)

**Context.** The plan's rule is that a one-off sound is ignored and a recurring
one triggers an intervention (US3, US4). The app analyses one recording at a
time and keeps nothing between recordings.

**Options.** (a) Track sounds over real time across recordings; (b) count how
many of YAMNet's frames (one every 0.48 s) in the clip contain the sound.

**Decision.** (b). A category triggers when its score reaches the threshold in
at least a minimum number of frames (FR6). The interface describes this as
recurrence within the clip only (NFR5).

**Why.** (a) needs continuous listening and stored history, which conflicts
with the privacy requirements (NFR1) and is beyond a proof of concept. (b) is
honest about what is measured and makes the rule unit-testable.

---

## D2: Process audio on the server running the app and keep nothing (2026-11-10)

**Context.** Recordings can capture other people's voices.

**Decision.** Audio is analysed in memory by the server running the app, never
written to disk or sent to another service (NFR1). When hosted, that server is
a third-party platform, which the in-app notice says before any audio is
accepted, behind a consent checkbox (NFR6). Usage statistics are off.

**Why.** Running locally gives the strongest privacy; hosting was wanted for
access, so the notice was rewritten to be accurate for both cases rather than
promising local-only processing.

---

## D3: Detect sounds with YAMNet's own labels, not a trained classifier (2026-11-16)

**Context.** The ESC-50 evaluation (`evaluation.md`) found that a logistic
regression trained on YAMNet embeddings (Arm B, accuracy 0.853) beats YAMNet's
labels mapped to ESC-50 classes (Arm A, 0.654), including on every class
closest to the app's purpose. Clicking is the weakest: F1 0.087 with labels,
0.579 with the trained classifier.

**Options.**
1. Keep YAMNet's labels: each app category is a list of label names, and a
   category's score in a frame is its best label's score.
2. Replace them with a classifier trained on ESC-50 embeddings, feeding its
   probabilities into the same rule engine.
3. A mix: the classifier where ESC-50 has a matching class, labels elsewhere.

**Decision.** Option 1. The comparison is reported as part of the ML
investigation, the clicking weakness is reported in the evaluation, and
option 2 is described as future development.

**Why the higher-scoring option was not adopted.** The 0.853 was measured in
conditions the app does not have:

- *Closed set.* Every ESC-50 clip belongs to one of its 50 classes, so the
  classifier always picks one. Real recordings are mostly speech, music,
  silence and room noise, which it would force into a class such as typing.
  YAMNet's 521 labels include those sounds, so they have somewhere harmless to
  go. Fixing this needs an "other" class and training data ESC-50 lacks.
- *Clip versus frame.* The classifier was trained on whole-clip averages, but
  the rule engine needs a score for every frame to count recurrence (D1).
  Single frames differ from averages, and training on frames would label
  ESC-50's silent padding as the clip's sound. The 0.853 would no longer apply.
- *Coverage.* ESC-50 has no chewing class, so option 2 becomes option 3, with
  two detection methods to explain and test.
- *Recording conditions.* ESC-50's clips are mostly clean single sounds.
  YAMNet was trained on about 2 million varied YouTube clips and is likely to
  degrade less on laptop recordings of shared rooms.
- *Explanations.* Labels give explanations such as "`Typing` scored at least
  0.2 in 7 of 12 frames" (FR10, US5). A classifier's score is harder to
  explain.
- *Thresholds.* The score threshold and frame count would have to be re-set
  for the classifier's probabilities.
- *Licence.* Shipping a model trained on ESC-50 brings its (believed)
  non-commercial licence into the product; with labels, ESC-50 is only used
  for testing.
- *Time.* An estimated 2 to 4 days of the 11 left before the target date.

**Rejected follow-up.** Tuning the clicking category's label list against
ESC-50's click clips was considered and rejected. It would fit the app to
data by hand, contaminate the evaluation if the same clips were reused, and
could not fix the underlying gap: YAMNet has no mouse-click label.

**Consequences.**
- The app keeps its current, transparent detection and explanations.
- Clicking detection is known to be weak and is reported as such.
- The label `Clickety-clack` was checked against the published AudioSet
  ontology: it means "fast and rhythmic clicking of machinery, such as
  keystrokes on a typewriter or steel wheels running on tracks" and sits under
  `Clicking`. It stays in the clicking category. Because it includes
  typewriter keystrokes, fast typing may trigger both clicking and typing, and
  so the general focus profile.

**Update (2026-11-24): evidence for and against D3.** A second evaluation
measured the app's own task on ESC-50 (`evaluation.md`, "The app's own
task"):

- *Closed set* was **confirmed**: a frame detector trained only on the target
  sounds fired on 98.1% of non-target clips.
- *Clip versus frame* was **resolved**: a detector trained on frames, with an
  "other" class, found 80% of target clips against 56% for the shipped labels,
  with fewer false alarms (3.0% vs 4.7%).
- Still standing: that detector has never heard talking or music, the
  commonest room sounds; ESC-50 has no chewing or speech, so labels would still
  be needed for those; its output is harder to explain; and it would put a
  model trained on non-commercial data into the product.

The case for keeping labels is therefore weaker than first argued. The
decision is under review (my call): keep labels and present the trained
detector as validated future work, or add it as an optional mode for the four
categories it covers.

**Resolved (2026-11-24, my decision): add the trained detector as an optional
mode.** The sidebar offers "Detection method": YAMNet labels (the default) or
the trained detector (experimental). In trained mode the detector judges
clicking, typing, banging and alarms (a frame counts at probability 0.5 or
more, in at least 4 frames); chewing and loud speech keep YAMNet's labels,
because ESC-50 has no data for them. Labels stay the default because the
detector has not been tested on talking or music. The app ships the exact
model and rule that were cross-validated (80% detection, 3.0% false alarms),
trained once on all 2,000 clips. The model is derived from ESC-50 (CC BY-NC
3.0), so the product is non-commercial while it ships; the interface says so.

**Update (2026-11-29): first test on my own recordings.** Five clips, each
of one sound, recorded on my laptop (`evaluation.md`, "Test on my own
recordings"). The detector did not fire on two clips of me talking, which had
been the main unknown. But on two of the three sound clips it also triggered
a wrong second category (clicking during knocking, typing during mouse
clicks), so it recommended general focus audio. Labels gave the intended
recommendation for all three, though they heard the mouse clicks as typing.
This supports keeping labels as the default and the detector as an option.
Five clips are too few to change the decision either way.

---

## D4: Count speech only when it is confident and loud (2026-11-16)

**Context.** Research on open-plan offices names speech as the biggest
distractor (`business-research.md`), but the first build had no speech
category. Speech is present in almost every real recording and is hard to
mitigate, so a speech category with the normal rule (score 0.2 in 4 frames)
would recommend masking almost all the time.

**Decision (mine).** Add a **Loud speech** category that counts a frame only
when a speech label scores at least **0.6** *and* the frame is at least
**-20 dBFS** loud. It recommends stronger masking audio. To support this, any
category can now set its own score threshold and minimum loudness (FR12); the
other categories are unchanged.

**How loudness is measured.** The RMS level of the same 0.96 s window YAMNet
scored, in dB relative to full scale. 0 dBFS is the loudest a recording can
hold.

**Labels.** `Speech`, `Child speech, kid speaking`, `Conversation`, `Shout`,
`Yell`, `Children shouting`, `Hubbub, speech noise, speech babble`.

**Limitations.**
- dBFS depends on microphone gain and distance, so -20 dBFS is not a fixed
  real-world loudness. The sidebar has a slider so the user can set it for
  their microphone. Both defaults are provisional and were not measured on
  real speech recordings.
- The office research says *intelligibility*, not loudness, predicts how
  distracting speech is. Counting only loud speech misses quiet but clear
  nearby conversation. This was a deliberate trade-off against constant
  triggering, and is a point for the report.
- YAMNet scores speech in a frame even when other sounds are present, so loud
  non-speech noise during quiet talk could still count. Not yet tested on real
  recordings.

---

## D5: Spotify playback as future development (2026-11-16)

**Context.** I want the app to eventually play a chosen Spotify playlist for
each intervention, instead of only naming the intervention.

**Findings** (Spotify's developer documentation, checked 2026-11-16):
- Playback can be started through the Web API's Start/Resume Playback
  endpoint (`PUT /me/player/play`) with a playlist as the `context_uri`. It
  needs the user's permission (OAuth scope `user-modify-playback-state`), a
  Spotify app open on one of their devices, and **Spotify Premium**.
- Apps in development mode work for **up to 5 allow-listed users**, and the
  app owner must have Premium.
- Extended quota (more users) is, since 15 May 2025, only for registered
  organisations with at least 250,000 monthly active users, among other
  criteria. A student or small new product cannot get it.

**Decision.** Out of scope for the proof of concept; recorded as future
development. Two possible routes:
1. *Links (no API).* Each intervention opens a configured playlist link
   (`https://open.spotify.com/playlist/...`) in the user's Spotify. Works for
   any user, needs no account linking, but the user presses play.
2. *Automatic playback (API).* Needs account linking, Premium, an open
   Spotify device, and the developer quota limits above. Feasible as a
   personal tool or demonstration for up to 5 people.

**Chosen route (2026-11-16).** Automatic playback (route 2). I accept its
limits: Premium for each user and the app owner, at most 5 allow-listed users,
and no path to wider release without an organisation that meets Spotify's
extended-quota criteria. That suits a personal tool or a demonstration.
Route 1 remains the fallback for anyone without Premium.

**Consequences for the business analysis.** Relying on Spotify ties the
product to another company's API terms and quota policy, which is a
dependency risk.

**Update (2026-11-29): route 1 built first (FR14).** Each recommendation now
has a link to a Spotify playlist: Peaceful Piano for gentle instrumental
audio, Brown Noise for stronger masking and Deep Focus for general focus.
All three are Spotify's own playlists, set in `config.py`. The app only
shows the link, so it sends nothing to Spotify, needs no account linking and
works without Premium; the user presses play. Automatic playback (route 2)
remains future work, because it needs a registered Spotify app, sign-in and
Premium and would take time away from the report before the deadline.

---

## D6: Compare each recording with the one before it (2026-11-29)

**Context.** I want the app to open the recommended playlist by itself once a
recording breaches the threshold, and later, when the sound gets more
disruptive, to ask whether to switch to the stronger recommendation.

**Findings.**
- A web page cannot open a new tab or start audio without a click: browsers
  block both. Spotify's in-page player plays full tracks only when the
  listener is signed in to Spotify in that browser, and it needs the
  encrypted-media permission, which Streamlit's component frames do grant;
  otherwise it plays 30-second previews. Only Spotify's Web API (D5, route 2)
  can start playback without a click. (Corrected on 2026-11-29: this first
  said Streamlit's components do not set the permission, but Streamlit
  1.67's front end grants its component frames encrypted-media and
  autoplay.)
- Listening continuously would need a live audio stream to the server, a
  large change that would also record everyone nearby the whole time (compare
  the consent problem with my first recordings on 25 November).

**Decision (mine).** Recordings stay started and stopped by the user. For each
recording, the app keeps only its id and recommended intervention in the
browser session's memory, never its audio, until the page is closed or
reloaded. When a recording needs a stronger intervention than the recording
before it, the results say so and the playlist button becomes "Switch to ...
in Spotify". Strength runs from gentle instrumental to stronger masking to
general focus (several sounds at once); a recording with no intervention is
weakest. There is no prompt for the first recording, after a recording with
no intervention (the normal recommendation already offers its playlist), for
an equal or weaker one, or when a settings change re-analyses the same
recording.

**Alternatives.**
- Starting and switching playback automatically through Spotify's Web API
  (D5, route 2): what I asked for, but it needs a registered Spotify app,
  sign-in and Premium. Future work.
- Judging "more disruptive" by loudness or frame counts: more sensitive, but
  it could prompt a switch to the same playlist. The order of interventions is
  simpler to explain.

**Consequences.** D1 still holds: recurrence is counted within each clip, and
this only compares the recommendations of whole recordings. NFR1 still holds
because no audio is kept; the notice now says that recommendations are
remembered until the page is closed or reloaded. The order of strength is a
judgement, not a measurement.

---

## D7: Listen live with a small custom recorder (2026-11-29)

**Context.** I want the recommendation to appear after about 10 seconds
while the recording is still going, rather than only after I press stop.

**Findings.**
- Streamlit's own recorder (`st.audio_input`) hands the audio to the app only
  after the user presses stop, so it cannot give results while recording.
- A Streamlit component can be plain HTML and JavaScript with no build step.
  It can record in the browser and send the app a value at any time.
- Browsers clean up microphone sound for calls (echo cancellation, noise
  suppression and automatic gain). That can soften clicks and knocks, and a
  page can ask for raw sound instead.

**Decision (mine).** Add a third audio source, "Listen live", beside "Upload
a file" and "Record with microphone". The user presses Start listening in a
small custom component (`live_listener/index.html`). While it keeps
listening, every 10 seconds the browser sends what it heard as a 16-bit mono
WAV, base64-encoded. The app analyses each piece like a short recording,
shows its recommendation, and compares it with the previous 10 seconds
(FR15): the prompt says "More disruptive than the previous 10 seconds".
Pieces are analysed in memory and discarded, never saved. The recorder asks
for raw sound, unlike Streamlit's own recorder. Stop listening ends it. A
malformed piece, or one over 8 MB, shows an error, not results (FR16).

**Alternatives.**
- `streamlit-webrtc`, which streams live audio to the server over WebRTC:
  rejected for now. It adds dependencies (`aiortc`, `av`), needs STUN servers
  when hosted, which means outbound connections, and is harder to test.

**Consequences.** D1 still holds: recurrence is counted within each 10-second
period (about 20 frames; the default rule needs 4). NFR1 still holds: the
app saves no audio and sends it to no other service. Listening is started
and stopped by the user, and the notice now says that in live mode each 10
seconds of audio is sent and handled the same way while it keeps listening.
Recording other people still needs their consent. The browser recorder
cannot run in Streamlit's test harness, so the system tests use a stand-in
and the recorder was checked by hand (`traceability.md`, note 7).

---

## D8: Open Spotify for the first live recommendation (2026-11-29)

**Context.** I want a setting that opens Spotify by itself for the first
recommendation, without a click.

**Findings.**
- Browsers open a new tab only straight after a click (pop-up blocking). The
  first live recommendation comes at least 10 seconds after Start listening,
  too late to count as part of that click.
- A tab opened during the click can be sent to another address later.
- On a fresh server YAMNet takes about 9 seconds to load. A new live period
  interrupts a run that is still loading it, so the first period could be
  lost.

**Decision (mine).** A toggle, "Open Spotify automatically for the first
recommendation", off by default and only in live mode. With it on, Start
listening opens a waiting tab; when the first recommendation of that
listening session comes up, the app passes its playlist to the recorder,
which sends the waiting tab there. Later recommendations only prompt (FR15).
If nothing was recommended, Stop listening closes the tab. Spotify still
needs the user to press play. In live mode the app loads YAMNet as soon as the
option is chosen, so the first period is not lost.

**Alternatives.**
- Opening the tab when the recommendation arrives: blocked by pop-up blockers.
- Starting playback through Spotify's Web API (D5, route 2): would also press
  play, but needs a registered Spotify app, sign-in and Premium. Future work.
- Uploads and "Record with microphone": the click that starts them happens in
  Streamlit's own widgets, so the app cannot open a tab during it. Not
  offered there.

**Consequences.** The app still sends nothing to Spotify; the user's browser
opens the playlist. The tab opens at the start even if nothing is ever
recommended, and is closed again at Stop listening in that case.

---

## D9: Charts of the sound, and a summary of my own session (2026-11-29)

**Context.** I want to see the sound itself, and some analytics about how I
use the app.

**Decision (mine).** Two collapsed sections under each result. "Sound over
time" charts each selected category's score in every frame against its
threshold, with a dot on each frame that counted, and a separate chart of
each frame's loudness against the loud-speech level (never one chart with
two scales). "Your session" summarises this browser session: how many
recordings or live periods were analysed, a chart of each recommendation's
strength in order, how often each recommendation came up and which sounds
met the rule. The data shaping is in `visuals.py`, which has no Streamlit
code, so it is unit tested like the rule engine.

**Alternatives.**
- Analytics across sessions or users (stored history, usage tracking): would
  need storing data about people and a privacy case for it. Rejected; usage
  statistics stay off (D2).

**Consequences.** Per recording the app now also keeps the names of the
sounds that met the rule and the median loudness, as well as its
recommendation; still never audio, nothing is written or sent anywhere, and
it is cleared when the page is closed or reloaded. The privacy notice says
so. The charts explain a decision (US5) but add nothing the evidence table
does not already state in numbers.

**Revised (2026-11-29, my decision): no tab; a player in the page.** The
waiting tab took me away from the app, and opened before the microphone
permission. Now nothing opens when listening starts, so the permission
prompt comes first. The toggle is on by default. When the first
recommendation of a listening session comes up, the app shows that playlist
in Spotify's player inside the page (the web route), placed under the
recorder so that later results do not reload it. On a computer the recorder
also tries once to open the playlist in the Spotify app through a
`spotify:` link in a hidden frame; the browser may ask first, and if no app
is installed nothing happens and the player is there. Phones skip the app:
they block opening an app without a tap, and leaving the browser would stop
the microphone. Browsers cannot tell a page whether an app is installed, so
"app if installed, otherwise web" means trying the app and always offering
the in-page player. The player plays full tracks only when the user is
signed in to Spotify in that browser, otherwise 30-second previews. The
"Open ... in Spotify" buttons use Spotify's web links, which phones open in
the Spotify app when it is installed. Playlist IDs must be letters and
digits only, since they are put into the app link and the player address.

---

## D10: Suggest simple actions as well as audio (2026-12-03)

**Context.** While writing the report's introduction I wanted the app's
recommendations not to be limited to audio, but every recommendation was a
playlist. The app had been frozen since 30 November; I reopened it for this
one change.

**Decision (mine).** Each intervention also suggests two or three simple,
everyday actions, shown under the recommendation as "Things you can do":
headphones or earplugs, a short break, or moving somewhere quieter. They are
kept in `config.py` with the playlists, so they can be changed in one place,
and the rule engine does not use them. Alarms lead to stronger masking, or to
general focus when other sounds also meet the rule, so both of those lists
start with a check that an alarm is not a warning before the user blocks it
out.

**Alternatives.**
- Actions per sound category rather than per intervention: more precise (the
  alarm check would appear only for alarms), but twice the configuration.
  Rejected for now; the conditional wording ("If it is an alarm, ...")
  covers the safety point.
- Choosing actions with a model, or from the user's history: there is no
  data to learn from, and it would mean storing data about people (D2).
  Rejected.
- Breathing or relaxation exercises: helpful for some people, but closer to
  health advice, so left out to stay clear of NFR4.

**Consequences.** The app now recommends music and simple actions, which
matches how I describe it. The actions are a judgement, not measured, and no
user has tried them. A test checks that no action uses medical words (part of
NFR4), and another that the alarm check comes first. The report's
screenshots of a recommendation had to be retaken.
