# Exercise Pose Alignment

*Image Processing term project, Eskişehir Osmangazi University (ESOGÜ).*
*Mervenur Çakmakoğlu (152120221128), Rümeysa Çelik (152120211125)*
Aligning and overlaying a reference exercise movement and a user movement.

This application places a reference exercise movement over a user performing the
same movement. Both **temporal alignment** (Dynamic Time Warping) and **spatial
alignment** (pelvis centering + torso-length scaling) are implemented, and the
differences between the two movements are shown on the user video with
colour-coded limbs.

## Files

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point (pose → alignment → rendering → outputs) |
| `pose.py` | MediaPipe Pose Landmarker extraction, low-confidence handling, smoothing, cache |
| `align.py` | Spatial alignment, DTW temporal alignment, limb difference measure |
| `render.py` | Overlay drawing (reference skeleton, coloured user skeleton, ghost, labels) |
| `sunucu.py`, `web/` | Web interface: introduction page + app with sidebar (video, live, history, settings) |
| `app.py` | Gradio interface, used in Google Colab |
| `Yoga_Alignment_Colab.ipynb` | Google Colab notebook that runs everything step by step |
| `kurulum.bat` / `baslat.bat` | Windows: one-time setup / start the web interface |
| `canli.py` / `baslat_canli.bat` | Optional live (real-time) webcam mode |
| `requirements.txt` | Python packages |

## Setup

**Google Colab (recommended):** open `Yoga_Alignment_Colab.ipynb` and run the cells in order.

**Local machine (Python 3.10–3.12):**

```bash
pip install -r requirements.txt
mkdir models
# download the pose model (about 9 MB)
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

`ffmpeg` is used to convert the output to H.264 so it plays in browsers. If no system `ffmpeg` is found, the copy bundled with the `imageio-ffmpeg` package is used.

**Windows shortcut:** double-click `kurulum.bat` once (creates `.venv`, installs packages, downloads the model), then `baslat.bat` to open the web interface.

## Run

```bash
# aligned result (temporal + spatial alignment)
python main.py --ref videos/reference.mp4 --user videos/user.mp4 --out output/aligned.mp4

# unaligned baseline for comparison (equal frame index, raw coordinates)
python main.py --ref videos/reference.mp4 --user videos/user.mp4 --out output/unaligned.mp4 --no-align
```

Any pair of videos can be used, provided that both show the **same movements in
the same order**, filmed from a **similar (front) camera viewpoint** with the whole
body visible.

### Outputs (next to `--out`)

- `*.mp4`: overlay video
- `*_dtw.png`: DTW path compared with the equal-speed diagonal and the equal-frame-index line
- `*_matches.csv`: matched reference frame and match score for every user frame
- `*_example_frame.jpg`: example frame showing a frame correspondence (for example "User frame 57 ↔ Ref frame 42")

The console summary also reports the mean limb angle difference, the share of limbs below the green threshold and the three limbs that differ most.

### Main parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--model` | `models/pose_landmarker_full.task` | MediaPipe model file |
| `--mirror` | `auto` | Mirror the reference if the user followed the video like a mirror. `auto` chooses by DTW cost |
| `--vis-threshold` | `0.5` | Landmarks with visibility below this are treated as low confidence |
| `--smooth` | `5` | Temporal moving-average window (frames) for landmarks |
| `--good-deg` / `--bad-deg` | `15` / `30` | Limb direction difference thresholds for green / yellow / red |
| `--alpha` | `0.35` | Transparency of the reference "ghost" silhouette |
| `--no-ghost` | off | Draw skeletons only |
| `--no-align` | off | Unaligned baseline |

### Web interface (optional)

```bash
pip install flask
python sunucu.py         # local: http://127.0.0.1:5050 (opens the browser)
```

`sunucu.py` (Flask) serves the interface in `web/`: a scrolling introduction page
(what the tool does, how it works, colour meaning, test cases) and, behind the
**Uygulamayı aç** button, the application with a left menu:

* **Video ile karşılaştır** – pick a reference (or upload one), upload a user video or
  record it with the webcam in the browser, then compare. Shows the aligned and
  unaligned videos, DTW plot, example frame, scores and the bones that differ most.
* **Canlı mod** – starts `canli.py` (full-screen window on this computer) and shows the
  results when it ends.
* **Geçmiş sonuçlar** – earlier runs from `output/runs/` and `output/canli/`.
* **Ayarlar** – ghost silhouette, thresholds, mirror mode, camera number, tempo
  tolerance (saved to `ayarlar.json`).

Every input is converted to H.264 / 30 fps first and `main.py` runs in the background,
so the results are identical to the command-line results. `app.py` (Gradio) is kept
for Google Colab, where a Flask page cannot be opened directly.

### Live webcam mode (optional)

```bash
python canli.py --ref videos/durus_referans_1dk.mp4          # webcam 0, full screen
python canli.py --ref videos/durus_referans_1dk.mp4 --cam 1  # another camera
```

The webcam image (mirrored) fills the screen with the reference skeleton and the
colour-coded user skeleton drawn on it; the reference video, the live match score and
the timing offset are shown on the right. DTW needs the whole movement, so during
the live phase each webcam frame is matched to the most similar reference frame in a
sliding window around the current reference time (1.5 s back, 0.5 s ahead, with a small
penalty for distance from the current time), a simplified form of online DTW. When the
reference video ends, the webcam recording is saved and `main.py` runs the full
analysis (slope-constrained DTW + spatial alignment) on it automatically. The same mode
can be started from the **Canlı mod** page of the web interface (`sunucu.py`), which also
shows the results when the run ends (local computer only, not in Colab). Outputs go to
`output/canli/<timestamp>/` (`kullanici_kaydi.mp4`, `canli_ekran.mp4` screen
recording, `aligned.mp4`, DTW plot and example frame).

## Method

1. **Pose estimation:** MediaPipe Pose Landmarker (full model, VIDEO mode), 33 landmarks per frame.
   Landmarks with visibility < 0.5, or frames with no detected person, are marked
   *low confidence*. Their coordinates are filled by linear interpolation over time
   and smoothed with a 5-frame moving average. Limbs that touch a low-confidence
   landmark are drawn grey and excluded from the score.
2. **Spatial alignment:** each pose is centred at the pelvis (midpoint of the hips)
   and scaled by the median torso length (shoulder midpoint to hip midpoint) over the
   video. The reference skeleton is moved into the user image with one whole-body
   transform `p' = (p − c_ref)·(s_user / s_ref) + c_user`. Limbs are never moved
   individually, so real differences remain visible. No rotation is applied,
   because both videos are filmed from the front with an upright camera.
3. **Temporal alignment:** per-frame feature = 12 normalised joint coordinates
   (shoulders, elbows, wrists, hips, knees, ankles) + 8 joint angles. The two
   feature sequences are aligned with a **slope-constrained DTW** (symmetric step
   pattern with steps (1,1), (2,1), (1,2), so the local speed ratio is between 0.5x
   and 2x), implemented in `align.py` with numba. Unconstrained DTW can "absorb" a
   movement that the user did not perform by squeezing those reference frames into a
   single user frame, which hides the difference. The slope constraint prevents this.
   If the length ratio of the videos is outside this range, `tslearn.metrics.dtw_path`
   (Sakoe–Chiba band) is used as a fallback. For every user frame, the median of its
   matched reference frames is displayed, so playback follows the user's own speed.
4. **Mirror handling:** people often copy a video like a mirror. With `--mirror auto`
   the reference is also mirrored (x flipped, left/right landmarks swapped), and the
   version with the lower DTW cost is used.
5. **Difference display:** for each limb segment, the angle between the reference and
   user direction vectors is computed: below 15° green, 15–30° yellow, above 30° red.
   The match score is the mean of `1 − diff/60°`, clipped to 0–100 %.

## Tested versions

Windows 11, Python 3.12.10, mediapipe 1.3.0 (`pose_landmarker_full.task`, float16),
opencv-python 5.1.0, numpy 2.5.5, numba 0.68.1, tslearn 0.10.0, scipy 1.18.1,
matplotlib 3.11.2, imageio-ffmpeg 0.8.2, Flask 3.1.3, Gradio 6.33.0 (Colab only).

Key parameters: visibility threshold 0.5, smoothing 5 frames, DTW speed ratio 0.5x–2x,
green < 15°, yellow 15–30°, red > 30°, silhouette alpha 0.35.

## Test videos

| Test case | Reference | User video | Result |
|---|---|---|---|
| Different speed | `videos/sabah_sporu_ilk3.mp4` (first 3 moves, 30 s) | `videos/test_kayitlari/1_yavas_ve_bilerek_hata.mp4` (53 s) | User frame 265 ↔ reference 133, 1149 ↔ 671. Aligned 68.1 %, unaligned 64.8 % |
| Deliberate difference | same | same | Arm held sideways instead of up stays red after alignment (60–68°) |
| Different position / scale | `videos/referans_video_kisa.mp4` (8 moves, 80 s), live mode | `videos/test_kayitlari/2_yakin_canli_mod.mp4` and `3_uzak_canli_mod.mp4` | Scale 1.29 (near) and 1.12 (far); the overlay stays on the body |
| Difficult sequence | same, live mode | `videos/test_kayitlari/2_yakin_canli_mod.mp4` | Motion blur in fast moves, 6.6 % low-confidence landmarks |

The user videos are our own webcam recordings (front view, fixed camera). To reproduce a test:

```bash
python main.py --ref videos/sabah_sporu_ilk3.mp4 --user videos/test_kayitlari/1_yavas_ve_bilerek_hata.mp4 --out output/aligned.mp4
python main.py --ref videos/sabah_sporu_ilk3.mp4 --user videos/test_kayitlari/1_yavas_ve_bilerek_hata.mp4 --out output/unaligned.mp4 --no-align
```

A short output video with all test cases is in `docs/cikti_videosu.mp4`, and the one page report in `docs/Rapor.docx`.

## Our work and existing code

- **Existing tools used:** the pretrained MediaPipe Pose Landmarker model, OpenCV
  (video reading/writing, drawing, warping), `tslearn.metrics.dtw_path` (only as a
  fallback), ffmpeg (video conversion), Flask/Gradio (interfaces). No code was copied
  from other repositories.
- **Implemented in this project:** pose cleaning (interpolation, smoothing,
  low-confidence marking), features, the slope-constrained DTW, mirror detection,
  spatial alignment, limb difference measure and colouring, silhouette overlay,
  output files, live mode and the web interface.

## Use of generative AI

We used Claude (Anthropic) as an assistant during development: to discuss the method,
to help write and debug parts of the code, and to help with the README and report text.
We chose the movement and videos, recorded and ran the tests, checked the outputs and
decided on the final parameters and design.

## Limitations

- 2D alignment cannot correct large camera viewpoint differences. Both videos should be filmed from the front.
- Fast movements cause motion blur, and the model may miss wrists or ankles in those frames.
- DTW assumes that both videos contain the same movements in the same order, and the slope constraint assumes that the user is at most about 2x faster or slower than the reference.
- Body parts outside the frame (for example the legs when the user stands too close to the camera) are guessed by the model and produce wrong limb directions.

## Sources

- Google, MediaPipe Pose Landmarker (Python guide): https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python
- tslearn, `dtw_path`: https://tslearn.readthedocs.io/en/stable/gen_modules/metrics/tslearn.metrics.dtw_path.html
- OpenCV, image blending: https://docs.opencv.org/4.x/d0/d86/tutorial_py_image_arithmetics.html
- Reference video: "evde fit", *Güne ENERJİK Başla | En Etkili SABAH SPORU RUTİNİ | Ekipmansız*, YouTube, https://www.youtube.com/watch?v=xOvqafL4QW0 (8 exercises, 10 s of each, cut and concatenated; overlays and audio removed)
