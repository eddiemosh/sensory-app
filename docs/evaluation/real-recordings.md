# Real-recording test

Run on 2026-11-29 with the default settings: score threshold 0.2, 4 frames; loud speech at score 0.6 and -20 dBFS. The trained detector mode switches clicking, typing, banging and alarms to the detector (probability 0.5), as the app's sidebar option does; chewing and loud speech keep YAMNet's labels. Produced by `scripts/analyse_recordings.py`; the recordings are not committed.

## Recommendation per recording

| Recording | Length (s) | YAMNet labels (default) | Trained detector | Top 3 YAMNet labels (mean score) |
| --- | --- | --- | --- | --- |
| knocking-on-desk.wav | 24.1 | Stronger masking audio | General focus audio | Knock 0.20, Inside, small room 0.18, Door 0.16 |
| medium-loudness-talking.wav | 22.1 | None | None | Speech 0.73, Silence 0.14, Inside, small room 0.01 |
| mouse-twice-second.wav | 20.9 | Gentle instrumental audio | General focus audio | Typing 0.47, Computer keyboard 0.42, Silence 0.41 |
| quiet-talking.wav | 22.0 | None | None | Speech 0.82, Silence 0.06, Inside, small room 0.02 |
| typing.wav | 36.7 | Gentle instrumental audio | Gentle instrumental audio | Typing 0.70, Computer keyboard 0.64, Silence 0.21 |

## Frames detected per category: YAMNet labels (default)

Frames that met the category's rule, out of the total. A category triggers at 4 or more. * = triggered.

| Recording | Clicking and ticking | Typing | Chewing | Banging and knocking | Alarms and beeps | Loud speech |
| --- | --- | --- | --- | --- | --- | --- |
| knocking-on-desk.wav | 0/50 | 0/50 | 0/50 | 20/50 * | 0/50 | 0/50 |
| medium-loudness-talking.wav | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| mouse-twice-second.wav | 0/43 | 25/43 * | 0/43 | 0/43 | 0/43 | 0/43 |
| quiet-talking.wav | 1/45 | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| typing.wav | 0/76 | 59/76 * | 1/76 | 0/76 | 0/76 | 0/76 |

## Frames detected per category: trained detector

Frames that met the category's rule, out of the total. A category triggers at 4 or more. * = triggered.

| Recording | Clicking and ticking | Typing | Chewing | Banging and knocking | Alarms and beeps | Loud speech |
| --- | --- | --- | --- | --- | --- | --- |
| knocking-on-desk.wav | 5/50 * | 0/50 | 0/50 | 35/50 * | 0/50 | 0/50 |
| medium-loudness-talking.wav | 1/45 | 1/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| mouse-twice-second.wav | 8/43 * | 21/43 * | 0/43 | 0/43 | 0/43 | 0/43 |
| quiet-talking.wav | 2/45 | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| typing.wav | 0/76 | 68/76 * | 1/76 | 0/76 | 0/76 | 0/76 |

## Loudness (dBFS)

Median and loudest frame of each recording, and the median loudness of frames where speech scored 0.6 or more. Use these to judge whether -20 dBFS separates normal from loud speech on this microphone.

| Recording | Median frame | Loudest frame | Confident speech frames | Their median |
| --- | --- | --- | --- | --- |
| knocking-on-desk.wav | -42 | -34 | 1 | -46 |
| medium-loudness-talking.wav | -45 | -29 | 33 | -43 |
| mouse-twice-second.wav | -55 | -49 | 0 | - |
| quiet-talking.wav | -50 | -42 | 38 | -49 |
| typing.wav | -54 | -50 | 0 | - |
