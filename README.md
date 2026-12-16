# SnitchAI

SnitchAI is a learning project for recognizing deliberate, open-air hand gestures from video. The first milestone converts a gesture clip into a timestamped landmark trace. Later milestones will turn these points into geometric features, segment gesture events, and evaluate classification across recording sessions.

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
- `pyproject.toml`, `.python-version`, and `uv.lock` record the runtime and dependencies.
- `data/`, `models/`, and `runs/` hold local inputs, model downloads, and generated traces. Git ignores all three.

## Stage 1 verification

The Windows smoke run used a 24-frame, 640 × 480 MJPEG clip at 30 fps. To recreate it, resize the MediaPipe pointing image to fit within 400 × 320 pixels while preserving its aspect ratio. Place it on a black background in frames 6 through 17, at top-left position `(120 + 4 × (frame_index − 6), 60)`. Use black frames for the first and last six frames. [MediaPipe pointing image](https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg)

The run yielded 24 chronological records, 21 landmarks in all 12 hand frames, and `null` in all 12 blank frames. Mean normalized fingertip x increased from `0.5485` over the first three hand frames to `0.6059` over the last three. The CLI also rejected a missing input without replacing an existing trace and refused an output path that pointed to the input video. This clip checks extraction and timing under controlled image translation. Evaluation on natural hand motion remains a later milestone.

## Scope and limitations

Stage 1 assumes one participant, one hand in view, and a constant frame rate. Dropped detections can occur during occlusion, blur, or rapid motion. Frame-index timestamps assume uniform frame spacing. Camera stability and differences across sessions still need to be measured on actual gesture clips.

Use clips that participants have agreed to record for open-air gesture recognition. Keep recordings and generated landmark traces local unless the participants have agreed to release them.
