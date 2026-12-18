# SnitchAI

SnitchAI is a learning project for recognizing deliberate, open-air hand gestures from video. Stage 1 converts a gesture clip into a timestamped landmark trace. Stage 2 extracts fingertip positions and joint angles. Stages 3 and 4 find and classify open-air finger curls. Stage 5 ranks whole gesture sequences. Stage 6 measures accuracy on labeled clips, with results broken down by recording session.

## Run a clip

After [one-time setup](#stage-1-setup), put a constant-frame-rate video of one hand in `data/gesture.mp4`. Record an index-only curl or an index-and-middle curl. Leave at least half a second between movements and at the end. From the repository root, run:

```powershell
uv run --locked -m snitchai data/gesture.mp4
```

The command runs Stages 1–5, prints up to three guesses in order, and saves them to `runs/gesture-sequences.json`. It uses the [five recorded training examples](experiments/dexter1-training.json) by default. Use `--examples` for your own training file, `--top-k` to change the length of the shortlist, or `--output` to choose a different report path. An empty result means Stage 3 found zero complete curls. For accuracy measurements on labeled clips, use the [Stage 6 evaluator](#stage-6--record-and-evaluate-gesture-clips).

## Stage 1 setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands from the repository root in PowerShell. The project selects Python 3.12 and `uv.lock` pins the dependency versions.

```powershell
uv sync --locked
New-Item -ItemType Directory -Force data, models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile models/hand_landmarker.task
Get-FileHash -Algorithm SHA256 models/hand_landmarker.task
```

The model bundle is MediaPipe Hand Landmarker float16 version 1. Its SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

Save a short, constant-frame-rate clip (such as 30 fps) as `data/gesture.mp4`. Film one hand going from an open palm to pointing in the air, with a few frames of empty background at the beginning and end. Then run the extractor.

```powershell
uv run --locked -m snitchai.landmarks data/gesture.mp4 --output runs/gesture.jsonl
Get-Content runs/gesture.jsonl -TotalCount 3
```

## How it works

OpenCV decodes each frame and converts its BGR channel order to RGB. MediaPipe uses a palm detector to locate the hand, then a regression model to predict 21 landmarks from the crop. Video mode can reuse the previous frame's landmarks to track the hand crop between detections. [MediaPipe Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

The output is JSON Lines, with one JSON object per decoded frame in order. `frame_index` starts at zero, and `timestamp_ms` is derived by rounding `1000 × frame_index / fps`. `width_px` and `height_px` let you convert the normalized x and y values back to image coordinates. `landmarks` is a list of 21 `[x, y, z]` triplets in MediaPipe's fixed order, or `null` when no hand was detected. The z coordinate estimates depth relative to the wrist. Keeping missing detections in the trace preserves elapsed time across gaps.

For example, at 30 fps, frame 15 has timestamp 500 ms. In a 1280 × 720 frame, landmark 0 (wrist) at `(0.40, 0.65)` maps to `(512, 468)` px. Landmark 8 (index fingertip) at `(0.45, 0.50)` maps to `(576, 360)` px. The wrist-relative fingertip vector is `(64, -108)` px. The extractor stores the model output so the feature stage can compute this vector later.

## Repository layout

- `snitchai/landmarks.py` contains the Stage 1 command and its reusable extraction function. A later processing stage can read the trace without loading MediaPipe again.
- `snitchai/features.py` contains the Stage 2 command and its geometry functions. It reads the Stage 1 JSONL trace without reopening the video or loading MediaPipe.
- `snitchai/segmentation.py` finds complete curl movements. `snitchai/classify.py` reads the trace, runs segmentation, trains the gesture averages, and writes one prediction per segment.
- `snitchai/decode.py` reuses the distances for all gesture labels in the Stage 4 predictions and ranks complete sequences.
- `snitchai/pipeline.py` runs those stages for a single video. The one-command runner and the evaluator share it.
- `snitchai/evaluate.py` scores saved rankings or runs the pipeline on a manifest of held-out videos.
- `pyproject.toml`, `.python-version`, and `uv.lock` record the runtime and dependencies.
- `data/`, `models/`, and `runs/` hold local inputs, model downloads, and generated traces. Git ignores all three.

## Stage 1 verification

The Windows smoke run used a 24-frame, 640 × 480 MJPEG clip at 30 fps. To recreate it, resize the MediaPipe pointing image to fit within 400 × 320 pixels while preserving its aspect ratio. Place it on a black background in frames 6 through 17, at top-left position `(120 + 4 × (frame_index − 6), 60)`. Use black frames for the first and last six frames. [MediaPipe pointing image](https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg)

The run yielded 24 chronological records, 21 landmarks in all 12 hand frames, and `null` in all 12 blank frames. Mean normalized fingertip x increased from `0.5485` over the first three hand frames to `0.6059` over the last three. The CLI also rejected a missing input without replacing an existing trace and refused an output path that pointed to the input video. This clip checks extraction and timing under controlled image translation. Evaluation on natural hand motion remains a later milestone.

## Stage 2 features

Run `uv run --locked -m snitchai.features runs/gesture.jsonl --output runs/gesture-features.jsonl` from the repository root. The same command works with the Stage 1 smoke trace as input.

The extractor converts x and y to pixels before computing Euclidean geometry. It subtracts the wrist from each fingertip, then divides by the distance from the wrist to the base of the middle finger. This gives coordinates in palm lengths and cancels translation and uniform image scaling. It also computes the image-plane interior angle at each finger's middle joint (PIP), using the vectors from that joint to the neighboring knuckles. A straight finger gives an angle near 180 degrees.

Each output row retains `frame_index` and `timestamp_ms`. Under `features`, `fingertip_xy` contains XY pairs in palm lengths, and `pip_deg` contains angles in degrees. Both use the finger names `index`, `middle`, `ring`, and `pinky`. A missing hand or zero-length palm produces `features: null`. If either segment of an angle collapses to zero length, only that angle is `null`.

At frame 6 of the smoke trace (200 ms), the index tip's wrist-relative displacement is `(-28.72, -81.28)` pixels. The palm length is `40.21` pixels, giving `(-0.7143, -2.0217)` in palm lengths and a PIP angle of `177.06°`. At frame 17, the fingertip's image x has moved from `345.50` to `391.74` pixels, while its palm-normalized x changed from `-0.7143` to `-0.6947`. The landmark estimates vary slightly even when the source photo is translated digitally.

Fingertip coordinates retain in-plane orientation. The joint angles are 2D projections and can change when a hand rotates out of plane. This baseline uses the four fingers with PIP joints and the x/y values already stored in the Stage 1 trace.

## Stages 3 and 4 · Segment and classify finger curls

The segmenter looks for decreases in the index or middle PIP angle. By default, a decline of 80° per second counts as motion. For samples 100 ms apart, that is a drop of 8°. It records the start of the first moving interval and the end of the last, and requires at least 15° of net bend in one finger. A curl ends after 200 ms of quiet or when one of the curled fingers opens at least halfway back toward its starting angle (and by at least 15°) for two consecutive frames. If the quiet timer ends a curl while the finger is still bent, Stage 3 waits for that same evidence of reopening before counting another curl.

A candidate curl also needs a change in the wrist-to-tip distance of at least 0.2 palm lengths in the same finger that meets the angle threshold. For example, a fingertip moving from 1.9 to 1.4 palm lengths from the wrist passes this check. If the distance moves from 1.4 to 1.5 while the estimated angle changes sharply, Stage 3 rejects that candidate. Using the magnitude of the distance change accommodates curls where the hand's orientation makes the projected distance increase. This second measurement helps reject unreliable joint angle estimates during a held pose. It can also reject genuine curls that barely change the projected distance.

Stage 3 also checks the index and middle fingertip distances individually for inward contractions that the angle detector misses. Each candidate needs an opening pose supported by nearby observations within 0.15 palm lengths, an initial PIP angle of at least 90°, and a contraction of at least 0.2 palm lengths. At least two frames must be partly contracted (0.1 palm lengths or more). The finger still needs to meet the motion-speed threshold and show some angle change: two-thirds of `--min-drop-deg`, or 10° by default. This helps when the projection makes a real bend look small. The distance must recover halfway back toward the opening (by at least 0.1 palm lengths) for two frames before another contraction can start. Overlapping angle and distance candidates produce one event. If multiple additional distance candidates overlap, the largest contraction supplies the event.

Missing detections and frame gaps delimit continuous tracking runs. A confirmed distance contraction can be counted when a run ends if at least one observation follows its deepest contraction. This retains observed curls when the hand disappears during a hold. A short angle-based event immediately after tracking resumes requires a second nearby observation of its opening pose, which helps reject distorted measurements when a hand enters the image. Earlier angle-only feature traces still use the angle criteria. The classifier CLI exposes `--min-speed-deg-s`, `--quiet-ms`, and `--min-drop-deg`. A minimum drop of `0` reproduces the original speed-only rule.

The classifier takes the net angle drop from the start to the end of the segment, in degrees, for the index and middle fingers. For each label, it learns the mean of each feature from the supplied examples. It adds the absolute differences from each label's means and picks the smallest total. Exact ties go to the first label in alphabetical order. Output distances are in degrees.

To reproduce the worked classifier, save these illustrative training examples as `data/curl-examples.json`.

```json
[
  {"label": "index-only curl", "index_drop_deg": 50, "middle_drop_deg": 4},
  {"label": "index-only curl", "index_drop_deg": 58, "middle_drop_deg": 6},
  {"label": "index-and-middle curl", "index_drop_deg": 52, "middle_drop_deg": 48},
  {"label": "index-and-middle curl", "index_drop_deg": 60, "middle_drop_deg": 56}
]
```

Run `uv run --locked -m snitchai.classify runs/gesture-features.jsonl --examples data/curl-examples.json --output runs/gesture-predictions.jsonl`. For the walkthrough, use a Stage 2 JSONL trace with frames numbered 0 through 7 at 100 ms intervals. In the `features.pip_deg` object, set `index` to `175, 174, 160, 139, 137, 119, 118, 117` across the eight frames and `middle` to `170, 168, 167, 165, 164, 161, 160, 160`.

The worked trace yields one segment from 100 to 500 ms. Its angle drops are `(55°, 7°)`, compared with learned averages `(54°, 5°)` and `(56°, 52°)`. The distances are 3° and 46°, so the prediction is `index-only curl`. These examples verify the end-to-end behavior. Accuracy on new recordings requires labeled curls from actual gesture clips.

## Stage 5 · Rank gesture sequences

Run `uv run --locked -m snitchai.decode runs/gesture-predictions.jsonl --output runs/gesture-sequences.json --top-k 3`. The decoder uses the Stage 4 distance for each possible gesture in each segment. A sequence's cost is the sum of those distances and any penalties for adjacent gesture pairs. Lower costs rank higher. An empty prediction trace returns an empty list.

For a routine where repeating an index-only curl is unusual, save `{"index-only curl": {"index-only curl": 7}}` in `data/gesture-transitions.json` and add `--transition-penalties data/gesture-transitions.json` to the command. Unlisted pairs add zero. This example uses a hand-chosen penalty on the same scale as the classifier distances.

At each segment, the decoder keeps the cheapest `k` partial sequences **for each possible final gesture**. Two partial sequences with the same ending gesture face the same future costs. Keeping the best `k` for each ending preserves the candidates needed to find the best `k` complete sequences. Equal costs are ordered alphabetically by the full sequence of gesture labels.

### Reproduce the three-gesture walkthrough

Make one Stage 2 trace by joining the three eight-frame bouts below in order. Number frames from 0 to 23 and assign timestamps 0 to 2300 ms at 100 ms intervals. Each row's angle values go in `features.pip_deg.index` and `features.pip_deg.middle`. Run Stage 4 on the resulting trace with the same training examples as above, then run Stage 5.

| Bout | Index PIP readings (degrees) | Middle PIP readings (degrees) |
|---|---|---|
| 1 | 175, 174, 160, 139, 137, 119, 118, 117 | 170, 168, 167, 165, 164, 161, 160, 160 |
| 2 | 175, 174, 160, 139, 137, 119, 118, 117 | 170, 168, 161, 154, 153, 141, 140, 140 |
| 3 | 175, 174, 160, 139, 137, 118, 117, 116 | 170, 168, 151, 131, 130, 118, 117, 117 |

Use `A` for index-only and `B` for index-and-middle. Stage 4 produces distances `(A=3, B=46)`, `(A=23, B=26)`, and `(A=47, B=2)`. With no penalties, `A → A → B` ranks first at `3 + 23 + 2 = 28`. When `A → A` adds 7, that sequence costs 35 and `A → B → B` ranks first at `3 + 26 + 2 = 31`. This trace verifies the ranking behavior on controlled input. The costs are scores for ordering candidates, with accuracy on real gesture routines still to be measured.

## Stage 6 · Record and evaluate gesture clips

1. Record from a fixed camera at a constant frame rate, such as 30 fps. Keep one hand in frame with the middle joints of the fingers visible. For a routine such as index-only, then index-and-middle, curl in the air and open the hand again between movements. Pause for about half a second between curls and at the end. Label the gestures you actually performed in order, and keep the clip under `data/`.
2. Use separate recording sessions for training, tuning, and testing. A small first study could use 10 single-curl clips per class in session 1 for training, six mixed-routine clips in session 2 for tuning, and six each in sessions 3 and 4 for testing. For a camera-angle comparison, use your usual angle in session 3 and change only that angle in session 4. Keep the same mix of routines in both. Record the session, camera setup, hand, and intended routine in your collection notes.
3. Build `data/training-curls.json` from the training session using the Stage 4 examples format. For each clean single-curl training clip, run Stages 1–4 with the walkthrough examples to obtain `index_drop_deg` and `middle_drop_deg`. Pair those two measurements with the label in your recording notes. Use the tuning session to settle on a configuration before evaluating the test sessions. Keep missed detections and difficult but valid clips in the test denominator.

Create a JSON array in `data/held-out.json` with one entry per test clip. File paths are relative to that manifest. For example, a test clip stored at `data/clips/c01.mp4` could have this entry.

```json
[
  {
    "id": "c01",
    "session": "held-out-usual-angle",
    "video": "clips/c01.mp4",
    "expected": ["index-only curl", "index-and-middle curl"]
  }
]
```

Run the full pipeline and score the rankings in one command.

```powershell
uv run --locked -m snitchai.evaluate data/held-out.json --examples data/training-curls.json --model models/hand_landmarker.task --top-k 1 3 --output runs/held-out-report.json
```

Video mode uses the Stage 4 defaults for motion segmentation and accepts the same optional `--transition-penalties` file as Stage 5. To score existing Stage 5 results, give each entry a `ranked` path in place of `video` and omit `--examples` and `--model`. Ask Stage 5 for at least as many candidates as the largest k you plan to report, when enough candidates exist. An empty ranking counts as a miss. A missing file stops evaluation so you can fix the manifest or generate the ranking.

Top-k accuracy asks whether the **entire** true sequence appears anywhere in the first k candidates, in the correct order. For five example clips with correct ranks `1, 2, 1, 3, absent`, top-1 is `2/5 = 40%` and top-3 is `4/5 = 80%`. These are example results. The report gives counts overall and by session, plus the true rank for each clip. It also reports the top-1 gesture error rate, which divides the number of gesture insertions, deletions, and substitutions by the number of labeled gestures. This shows how much of a routine was recovered when exact matching fails.

### Public-video pilot

This pilot used the lower-left RGB view from the Dexter 1 previews at 25 fps. The five training excerpts came from `fingercount` and `fingerwave`. The four test excerpts came from the separate `pinch` and `random` recordings. All recordings show the same actor. Pinches serve as examples of index-dominant curls, and the `random` excerpt shows the index and middle fingers curling as part of a larger movement. The labels were assigned from the footage before scoring. [Dexter 1 dataset and citation](https://handtracker.mpi-inf.mpg.de/projects/handtracker_iccv2013/dexter1.htm)

The training excerpts used zero-based, inclusive frame ranges. For index-only, use `fingercount` 90–114 and 194–215, and `fingerwave` 119–148. The index-and-middle examples were `fingerwave` 158–190 and 226–256. Each produced one complete curl. The original test used those five examples, the speed and quiet thresholds, and no transition penalties or minimum net bend.

| Test excerpt | Frames | Expected | First guess | Correct rank |
|---|---:|---|---|---:|
| `pinch-1` | 114–178 | A → A | A → B → A → A | Absent |
| `pinch-2` | 180–250 | A → A → A | A → A → A → A → A | Absent |
| `pinch-3` | 251–312 | A → A | A → A | 1 |
| `random-1` | 93–108 | B | A | 2 |

Here, A means index-only curl and B means index-and-middle curl. Three extra segments had net bends of at most 7°. A fourth occurred during reopening and had almost no net bend. Every candidate for either overcounted clip had the wrong length because the decoder assigns one label per detected segment.

After adding the 15° minimum, the same four videos and fixed training examples produced these results.

| Metric | Original | With 15° minimum |
|---|---:|---:|
| Top-1 | 1/4 (25%) | 2/4 (50%) |
| Top-3 | 2/4 (50%) | 4/4 (100%) |

The curl counts in `pinch-1` and `pinch-2` dropped from four to two and from five to three, matching their labels. Their correct sequences ranked third and first, respectively. The other two clips kept their original ranks. These same four clips informed the fix, so the rerun verifies the correction on the pilot.

### Test on new performers

I labeled four new excerpts before scoring. The test used the same five Dexter 1 training examples, MediaPipe model, 80°/s speed threshold, 200 ms quiet interval, and 15° minimum net bend. No transition penalties were used. The new footage includes two signers and a hand-exercise demonstrator. The signing sequences use the visible finger curls as gesture labels. The exercise clips show supported index bends.

| Test excerpt | Source frames | Expected sequence | Expected curls | Detected curls |
|---|---:|---|---:|---:|
| Come Here | 0–48 | A → A | 2 | 1 |
| Rabbit Ears | 0–64 | B → B → B | 3 | 2 |
| Joint Blocking 1 | 0–365 | A → A | 2 | 3 |
| Joint Blocking 2 | 366–550 | A | 1 | 2 |

Frame ranges are zero-based and inclusive. The videos were encoded at their source frame rates. Rabbit Ears was cropped to the hand on the left of the image, with x from 196 to 318 and y from 0 to 266 in the original 656 × 370 frame, excluding the upper crop bounds. The other clips used their original framing. Joint Blocking 1 and 2 were consecutive excerpts of `PIP-Joint-Blocking-1080p.mp4`.

With the 15° minimum and the original quiet timer, **top-1 was 0/4 (0%) and top-3 was 0/4 (0%)**. Every candidate had the wrong sequence length. In Come Here, the finger reopened and curled again before the quiet timer separated the two movements. In Rabbit Ears, tracking was lost after the last reopening before the quiet timer could confirm the final curl. In the two exercise clips, Stage 3 accepted angle changes during a long hold as new curls. One held angle briefly jumped from about 29° to 165° and back to 26° across three frames.

The reopening rule corrected the count in all four clips, from `1, 2, 3, 2` to `2, 3, 2, 1`. Come Here ranked third and the other three clips ranked first. The same five training examples, MediaPipe model, thresholds, and candidate ranking were used for both runs.

| Batch | Top-1 before → after | Top-3 before → after |
|---|---:|---:|
| Original four clips | 2/4 (50%) → 2/4 (50%) | 4/4 (100%) → 4/4 (100%) |
| Four clips from new performers | 0/4 (0%) → 3/4 (75%) | 0/4 (0%) → 4/4 (100%) |

The eight clips were used to diagnose and verify the correction. The scores measure those batches. Testing generalization requires another set of clips.

Signing footage is from Hochgesang, J. A., Crasborn, O., and Lillo-Martin, D. (2026), *ASL Signbank*. [Citation](https://doi.org/10.6084/m9.figshare.9741788) · [Come Here](https://aslsignbank.com/dictionary/gloss/1907/) · [Rabbit Ears](https://aslsignbank.com/dictionary/gloss/234/) · [Reuse terms](https://aslsignbank.haskins.yale.edu/about/conditions/)

The joint-blocking demonstration is from [Chirurgische Gemeinschaftspraxis Warendorf](https://chirurgie-warendorf.de/handchirurgie-warendorf/).

### Frozen test on five additional performers

Six clips were labeled from the footage before scoring. Four ASL Signbank clips show four different signers. Two thumb-opposition excerpts show the right and left hands of participant P4 in Gionfrida et al. The pipeline used commit `f053729` and the [original five Dexter 1 measurements](experiments/dexter1-training.json), with no retraining or threshold changes. [ASL Signbank](https://doi.org/10.6084/m9.figshare.9741788) · [Gionfrida et al.](https://doi.org/10.1371/journal.pone.0276799)

| Clip | Source frames | Expected | Detected curls | Correct rank |
|---|---:|---|---:|---:|
| [Ask](https://aslsignbank.com/dictionary/gloss/23/) | 0–55 | A | 2 | Absent |
| [Sorta](https://aslsignbank.com/dictionary/gloss/3998/) | 0–84 | B | 1 | 1 |
| [Title](https://aslsignbank.com/dictionary/gloss/1243/) | 0–60 | B | 1 | 1 |
| [Rabbit](https://aslsignbank.com/dictionary/gloss/59/) | 0–71 | B → B | 2 | 2 |
| Opposition, right | 7330–7418 | A | 1 | 1 |
| Opposition, left | 7092–7197 | A | 5 | Absent |

**Top-1 was 50% (3/6). Top-3 was 66.7% (4/6).** In both misses, extra detected curls gave every candidate the wrong length. Five of the six clips contain a single gesture. With two labels available, top-3 on those clips mainly tests whether Stage 3 found the right count. The six clips form a small test with different filming conditions from the training footage. [Full evaluation report](experiments/fresh-gesture-report.json)

To reproduce the batch, keep the source frame rates and use the inclusive, zero-based frame ranges above. Ask and Sorta use their original files. The `(left, top, right, bottom)` crops are `(152, 32, 312, 300)` for Title, `(920, 200, 1350, 820)` for Rabbit, `(150, 92, 354, 362)` for right opposition, and `(278, 92, 490, 362)` for left opposition. Right and bottom are exclusive. Rabbit has partially overlapping hands. The opposition excerpts retain the overlays in the published videos `output_RC_P4.mp4` and `output_LC_P4.mp4`. Save the clips to the local paths listed in the [evaluation manifest](experiments/fresh-gesture-manifest.json). [Published research videos](https://github.com/letiziagionfrida/finger_kinematics/tree/main/Output_example/example_output_videos) · [ASL Signbank reuse terms](https://aslsignbank.com/about/conditions/)

```powershell
uv run --locked -m snitchai.evaluate experiments/fresh-gesture-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/fresh-gesture-report.json
```

### Confirming curls with fingertip movement

The Ask clip's extra curl had a 30.3° middle-finger angle drop, while its middle fingertip moved just 0.012 palm lengths closer to the wrist. In left-hand opposition, the first candidate changed the index fingertip distance by 0.435 palm lengths. The four extra candidates during the held or reopening pose changed that distance by only 0.091, 0.141, 0.051, and 0.125 palm lengths. The angle trace alone was sensitive to fluctuating landmark estimates and image-plane projection.

Based on these measurements, Stage 3 now requires a wrist-to-tip distance change of at least 0.2 palm lengths in the same finger that satisfies the angle threshold. The five training examples, existing angle and timing thresholds, videos, labels, and ranking method were kept fixed.

| Clip | Expected curls | Before | After | Correct rank after |
|---|---:|---:|---:|---:|
| Ask | 1 | 2 | 1 | 1 |
| Sorta | 1 | 1 | 1 | 1 |
| Title | 1 | 1 | 1 | 1 |
| Rabbit | 2 | 2 | 2 | 2 |
| Opposition, right | 1 | 1 | 1 | 1 |
| Opposition, left | 1 | 5 | 1 | 1 |

| Batch | Top-1 before → after | Top-3 before → after |
|---|---:|---:|
| Six-clip benchmark | 3/6 (50%) → 5/6 (83.3%) | 4/6 (66.7%) → 6/6 (100%) |
| Original four clips | 2/4 (50%) → 2/4 (50%) | 4/4 (100%) → 4/4 (100%) |
| Four subsequent clips | 3/4 (75%) → 3/4 (75%) | 4/4 (100%) → 4/4 (100%) |

All 14 clips were rerun from video. The six diagnostic clips were used to choose the new distance threshold, so their scores are regression results. Further independent footage is needed to assess whether the extra check generalizes across grips and camera angles. [Before report](experiments/fresh-gesture-report.json) · [After report](experiments/fresh-gesture-tip-evidence-report.json)

```powershell
uv run --locked -m snitchai.evaluate experiments/fresh-gesture-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/fresh-gesture-tip-evidence-report.json
```

### Independent test after fingertip confirmation

Six new ASL Signbank recordings were selected for visible index-only or index-and-middle curls. Each video shows a visibly different performer from the other five and from the previous Signbank test clips. Session names in the manifest are local labels for these recordings. The source videos were used in full at their original resolution and frame rate. The expected sequences and approximate movement frames were recorded by visual inspection before any predictions were generated. The [manifest](experiments/independent-gesture-manifest.json) includes source links, annotations, frame counts, and SHA-256 hashes for the downloaded clips.

The pipeline ran at commit `92d8e24`, with the same 80°/s motion threshold, 200 ms quiet interval, 15° angle drop, and 0.2-palm-length fingertip distance check. It used the original [five Dexter 1 training examples](experiments/dexter1-training.json), the hand landmarker model, and unweighted sequence ranking. No settings were changed while collecting or scoring this batch.

| Clip | Expected | Detected curls | First guess | Correct rank |
|---|---|---:|---|---:|
| [Bird](https://aslsignbank.com/dictionary/gloss/361/) | A → A | 1 | A | Absent |
| [Duck](https://aslsignbank.com/dictionary/gloss/446/) | B → B | 2 | B → B | 1 |
| [Who](https://aslsignbank.com/dictionary/gloss/2283/) | A → A → A | 0 | Empty | Absent |
| [Cat](https://aslsignbank.com/dictionary/gloss/347/) | A | 0 | Empty | Absent |
| [Take](https://aslsignbank.com/dictionary/gloss/1159/) | B | 1 | B | 1 |
| [Consume](https://aslsignbank.com/dictionary/gloss/1133/) | B | 1 | B | 1 |

**Top-1 was 3/6 (50%). Top-3 was 3/6 (50%).** All three misses had too few detected curls. The correct sequence could therefore never appear in their ranked candidate lists. The top-1 gesture error rate was 5/10 (50%). This is a small, manually selected sample of new signing footage from a shared recording setup. The scores show that the current segmentation still misses some single-finger gestures on unseen clips. [Full independent evaluation report](experiments/independent-gesture-report.json)

To reproduce the run, save each linked Signbank video to the filename given in the manifest. Check its SHA-256 against the manifest and keep the original frame rate. The training file's SHA-256 is `70212548b42a9c9c19e0906473ed52c1d39d285e7d6efa1390f0458fc5eb68d0`, and the local MediaPipe model's SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

```powershell
uv run --locked -m snitchai.evaluate experiments/independent-gesture-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/independent-gesture-report.json
```

Video source is Hochgesang, J. A., Crasborn, O., & Lillo-Martin, D. (2026), *ASL Signbank*. [Dataset citation](https://doi.org/10.6084/m9.figshare.9741788) · [CC BY-NC-SA 4.0 reuse terms](https://aslsignbank.com/about/conditions/).

### Recovering missed single-finger contractions

In Bird and Cat, tracking disappeared before the angle detector observed enough quiet or a complete reopening. Bird's second contraction shortened the wrist-to-index distance by about 0.83 palm lengths. Cat's index contraction shortened it by about 0.71 palm lengths and stayed contracted for several frames. Both motions were visible before tracking was lost. In Who, the middle-finger angle fluctuated while the index performed three separate curls. The second index curl reduced the wrist-to-tip distance by 0.26 palm lengths, while its projected joint angle changed by only about 10°, below the original 15° threshold.

Stage 3 adds the independent fingertip-distance check described above to recover these events. It also rejects a brief unsupported angle transient at tracking acquisition. For example, in Title, strong angle fluctuations at frames 15–17 came from the hand entering the image; the visible curl happened later. The updated detector reports the later movement. The training averages and sequence ranking were kept fixed.

| Clip | Expected | Before | After | Correct rank after |
|---|---:|---:|---:|---:|
| Bird | 2 | 1 | 2 | 1 |
| Who | 3 | 0 | 3 | 1 |
| Cat | 1 | 0 | 1 | 1 |

| Batch | Top-1 before → after | Top-3 before → after | Full report |
|---|---:|---:|---|
| Original Dexter 1 pilot | 2/4 (50%) → 2/4 (50%) | 4/4 (100%) → 4/4 (100%) | [Report](experiments/online-pilot-radius-recovery-report.json) |
| Cross-person pilot | 3/4 (75%) → 3/4 (75%) | 4/4 (100%) → 4/4 (100%) | [Report](experiments/cross-person-radius-recovery-report.json) |
| Previous six clips | 5/6 (83.3%) → 5/6 (83.3%) | 6/6 (100%) → 6/6 (100%) | [Report](experiments/fresh-gesture-radius-recovery-report.json) |
| Independent six clips | 3/6 (50%) → 6/6 (100%) | 3/6 (50%) → 6/6 (100%) | [Report](experiments/independent-gesture-radius-recovery-report.json) |
| **All 20 clips** | **13/20 (65%) → 16/20 (80%)** | **17/20 (85%) → 20/20 (100%)** | |

All four batches were rerun from the original videos. The latest six clips informed the fix, and all earlier clips were used to check for regressions. The combined scores measure these diagnostic batches; a new sample is required to measure generalization. The Stage 3 tests cover confirmed contractions ending at a tracking gap, consecutive weak-angle curls, unstable tracking acquisition, and the earlier overcounting cases.

Reproduce the four evaluation runs with the [Dexter 1](experiments/online-pilot-manifest.json), [cross-person](experiments/cross-person-manifest.json), [six-clip](experiments/fresh-gesture-manifest.json), and [independent](experiments/independent-gesture-manifest.json) manifests, the source excerpts described above, and the fixed training and model files.

```powershell
uv run --locked -m snitchai.evaluate experiments/online-pilot-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/online-pilot-radius-recovery-report.json
uv run --locked -m snitchai.evaluate experiments/cross-person-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/cross-person-radius-recovery-report.json
uv run --locked -m snitchai.evaluate experiments/fresh-gesture-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/fresh-gesture-radius-recovery-report.json
uv run --locked -m snitchai.evaluate experiments/independent-gesture-manifest.json --examples experiments/dexter1-training.json --model models/hand_landmarker.task --top-k 1 3 --output runs/independent-gesture-radius-recovery-report.json
```

## Scope and limitations

Stage 1 assumes one participant, one hand in view, and a constant frame rate. Dropped detections can occur during occlusion, blur, or rapid motion. Frame-index timestamps assume uniform frame spacing. Camera stability and differences across sessions still need to be measured on actual gesture clips.

Use clips that participants have agreed to record for open-air gesture recognition. Keep recordings and generated landmark traces local unless the participants have agreed to release them.
