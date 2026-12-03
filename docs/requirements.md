# Earitation requirements

SC numbers refer to the success criteria in the original project plan.

## How the requirements were gathered

- **The project plan.** The first draft (committed 2026-11-10, before the
  interface and rule-engine code) turned the plan's objectives and success
  criteria (SC1 to SC5) into user stories and numbered requirements.
- **Desk research** (`business-research.md`). Studies of misophonia and of
  speech in open-plan offices informed the sound categories (common
  misophonia triggers such as chewing and typing) and US6; the review
  of existing products showed that none both listens for chosen sounds and
  responds with audio (US1, US4); privacy law and medical-device rules gave
  NFR1, NFR4 and NFR6.
- **Decisions during the build** (`decisions.md`). My decision that only loud
  speech should count added US6 and FR12 (D4); the app-task evaluation added
  US7 and FR13 (D3); the first step of the Spotify plan added FR14 (D5); my
  wish to be prompted when things get worse added US8 and FR15 (D6); and my
  wish for results while still recording added US9 and FR16 (D7); and my
  wish for Spotify to open by itself added US10 and FR17 (D8); and my wish to
  see the sound and my own usage added US11, FR18 and FR19 (D9); and my wish
  for help beyond audio added US12 and FR20 (D10).
- **Not done:** no survey or interviews with people who find sounds
  distracting. The stories rest on research rather than on users' own words;
  this is a limitation, and talking to users is the first step of future work.

## Priorities

Each requirement has a MoSCoW priority for the proof of concept's aim: to
analyse a recording, detect recurring distracting sounds and recommend an
intervention that the user can understand. **Must**: without it the proof of
concept fails its aim. **Should**: important, but the aim is still met without
it. **Could**: useful extra. The priorities were assigned on 2026-11-25, after
the build, so they record how essential each requirement is rather than the
order of work. All 26 are implemented; `traceability.md` shows how each is
checked (NFR4 only partly: a test plus a review of the interface wording).

## User stories

| ID | Story |
| --- | --- |
| US1 | As someone who finds certain sounds distracting, I want to analyse a recording of my environment so that I can see which sounds it contains. |
| US2 | As a user, I want to choose which sound categories count as distracting for me, because this varies between people. |
| US3 | As a user, I want a one-off sound to be ignored so that I am not interrupted unnecessarily. |
| US4 | As a user, I want a suitable audio recommendation when a distracting sound recurs. |
| US5 | As a user, I want to know why a recommendation was or was not made so that I can trust and tune it. |
| US6 | As a user, I want loud speech near me to count as a distraction, but not ordinary background talk, because talk is everywhere and hard to mask. |
| US7 | As a user, I want the option of a detector trained for the sounds this app cares about, so that sounds such as mouse clicks are found more reliably. |
| US8 | As a user, I want to be told when a new recording is more disruptive than my last one, so that I can switch to stronger audio. |
| US9 | As a user, I want recommendations while I am still recording, so that I do not have to stop to see them. |
| US10 | As a user, I want Spotify to open by itself for the first recommendation, in the Spotify app if I have it, without being taken away from the app. |
| US11 | As a user, I want to see how the sounds changed during a recording and how my session has gone, so that I can understand and trust the recommendations. |
| US12 | As a user, I want simple things I can do as well as audio, such as taking a short break or moving somewhere quieter, so that I have other ways to cope. |

## Functional requirements

| ID | Requirement | Source | Priority |
| --- | --- | --- | --- |
| FR1 | The system shall load a user-selected audio file, or a single clip the user records in the interface, and convert it to 16 kHz mono. | US1, SC1 | Must |
| FR2 | The system shall report a useful error for corrupt, unsupported, empty or over-long audio. | SC1 | Should |
| FR3 | The system shall run YAMNet and produce per-frame scores for its 521 classes. | US1, SC2 | Must |
| FR4 | The system shall display the five highest-scoring classes with their scores. | US1, SC3 | Should |
| FR5 | The user shall be able to configure the distracting categories, score threshold, minimum frame count and the loudness level for loud speech. | US2, SC4 | Must |
| FR6 | A category shall trigger only when its score reaches the threshold in at least the minimum number of frames. | US3, SC4 | Must |
| FR7 | Each triggered category shall lead to its configured intervention. | US4, SC5 | Must |
| FR8 | When two or more categories trigger, the system shall recommend the general focus profile. | US4, SC5 | Should |
| FR9 | When no category triggers, the system shall recommend no intervention. | US3, SC5 | Must |
| FR10 | Every decision shall include a plain-language explanation and per-category evidence. | US5, SC5 | Must |
| FR11 | Configured labels that YAMNet does not have shall be reported and ignored, not cause a failure. | SC4 | Could |
| FR12 | A category may set its own score threshold and a minimum loudness per frame. The speech category shall count only frames that are both confidently speech (default score 0.6) and loud (default -20 dBFS). | US6 | Should |
| FR13 | The user shall be able to switch clicking, typing, banging and alarms to a detector trained on YAMNet embeddings, which counts a frame at probability 0.5 or more; chewing and loud speech shall keep YAMNet's labels. YAMNet labels remain the default. | US7 | Could |
| FR14 | Each recommended intervention shall offer a link to a configured Spotify playlist. The app shall not start playback or send anything to Spotify. | US4, D5 | Could |
| FR15 | When a recording needs a stronger intervention than the previous recording in the same session, the system shall say so and offer the stronger intervention's playlist. It shall keep only each recording's recommendation, never its audio, and only until the page is closed or reloaded. | US8, D6 | Could |
| FR16 | While the user is listening live, the system shall analyse each 10 seconds of audio as it arrives, show its recommendation and compare it with the previous 10 seconds (FR15). It shall not save the pieces of audio. | US9, D7 | Could |
| FR17 | In live mode, unless the user turns it off, the first recommendation of a listening session shall show its Spotify playlist in a player on the page and, on a computer, try to open it in the Spotify app if installed. No tab shall be opened, and nothing shall open before the microphone permission. Later recommendations shall only prompt (FR15). | US10, D8 | Could |
| FR18 | For each recording or live period, the system shall chart each selected category's score per frame against its threshold, marking the frames that counted, and chart each frame's loudness against the loud-speech level. | US11, US5 | Could |
| FR19 | The system shall summarise the browser session: how many recordings or live periods were analysed, the strength of each recommendation in order, how often each recommendation came up and which sounds met the rule. It shall keep only those derived values, never audio, and only until the page is closed or reloaded. | US11, D9 | Could |
| FR20 | Each recommended intervention shall also suggest two or three simple actions, such as headphones, a short break or a quieter place. They shall be everyday suggestions, not medical advice (NFR4), and any intervention that alarms can lead to shall first say to check that an alarm is not a warning before blocking it out. | US12, D10 | Could |

US6 and FR12 were added on 2026-11-16, after the first build (decision D4).
US7 and FR13 were added on 2026-11-24 after the app-task evaluation (decision D3).
FR14 was added on 2026-11-29 as the first route of decision D5.
US8 and FR15 were added on 2026-11-29 (decision D6).
US9 and FR16 were added on 2026-11-29 (decision D7).
US10 and FR17 were added on 2026-11-29 (decision D8).
US11, FR18 and FR19 were added on 2026-11-29 (decision D9).
US12 and FR20 were added on 2026-12-03 (decision D10).

## Non-functional requirements

| ID | Requirement | Priority |
| --- | --- | --- |
| NFR1 | Audio shall be processed only by the server running the application, and shall not be written to disk or sent to any other service by the application. | Must |
| NFR2 | The decision engine shall be independent of the interface and the ML framework, so it can be unit tested without either. | Should |
| NFR3 | The same model and input shall produce the same result. | Should |
| NFR4 | The interface shall present interventions as recommendations, and shall not claim to diagnose, treat or measure distraction or distress. | Must |
| NFR5 | Recurrence shall be described as recurrence within the analysed clip, not over real-world time. | Should |
| NFR6 | The interface shall explain how audio is handled and obtain the user's agreement before accepting audio. | Must |
