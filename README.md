# SnitchAI

SnitchAI is a learning project for recognizing deliberate, open-air hand gestures from video. Stage 1 converts a gesture clip into a timestamped landmark trace. Stage 2 extracts fingertip positions and joint angles. Stages 3 and 4 find and classify open-air finger curls. Evaluation across recording sessions remains a later milestone.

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

The segmenter looks for decreases in the index or middle PIP angle. By default, a decline of 80° per second counts as motion. For samples 100 ms apart, that is a drop of 8°. It records the start of the first moving interval and the end of the last. After 200 ms of quiet, it emits the segment. Missing detections or gaps in frame indices reset the segment, and the trace must contain enough quiet time to confirm the ending. Both defaults are configurable with `--min-speed-deg-s` and `--quiet-ms`.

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

## Scope and limitations

Stage 1 assumes one participant, one hand in view, and a constant frame rate. Dropped detections can occur during occlusion, blur, or rapid motion. Frame-index timestamps assume uniform frame spacing. Camera stability and differences across sessions still need to be measured on actual gesture clips.

Use clips that participants have agreed to record for open-air gesture recognition. Keep recordings and generated landmark traces local unless the participants have agreed to release them.
