# Browser-based recognition: migration report

Signify's Translate page now recognises signs **in the visitor's browser**. Python, a local server and
`ws://localhost:8765` are no longer needed. The Python implementation (`water_backend/`,
`Blake_frontend/server/ws_bridge.py`) is unchanged. It is still the reference, and it can still be used
as an optional "laptop bridge" from the page's Settings.

Everything below was measured on an Apple M2 (macOS 14) with Chromium 1254 (Playwright) unless noted.
Each number can be reproduced with the command next to it.

## 1. Architecture

```
page (translate/ and how/, unchanged template runtime)
  │  same messages as ws_bridge.py: hello / state / error, cmd / debug
  ▼
LocalBridge (src/engine/local-bridge.ts) ── getUserMedia ─► <video> preview (mirrored, never uploaded)
  │ ImageBitmap per frame, latest-only (a busy graph drops frames, like the Python queues)
  ├─► vision worker "holistic"  MediaPipe HolisticLandmarker (tasks-vision 1.2.3), raw frame, ≤ 640 px
  │        → 543×3 Kaggle layout, NaN when missing ─────────────┐ MessagePort
  ├─► vision worker "hand"      MediaPipe HandLandmarker, MIRRORED frame, 1 hand   │ (letters build only)
  │        → 21 points in pixels of the original frame ───────────┤
  ▼                                                                ▼
recognition worker (src/engine/recognition.worker.ts): onnxruntime-web 1.31.1 (WASM; WebGPU opt-in)
  RecognitionEngine = UnifiedSession + ws_bridge loop, ported 1:1:
    word   LiveRecognizer: 2 s windows every 0.5 s → features (460-d) → GestureSign ONNX → calibrated softmax → smoother
    letter AlphabetStream: 1-euro → J/Z motion → 96×96 skeleton (cv2-exact) → CNN → 8-frame mean → SpellingBuffer
    router.decide → auto_commit → TextBuffer (+ smart spacing, auto space) → `state` @ 20 Hz
```

| Python (reference) | Browser port |
|---|---|
| `app/gesturesign/{landmarks,resample,features}.py` | `src/engine/word/{landmarks,resample,features}.ts` |
| `app/preprocessing.py` (`landmarks_to_features`) | `word/preprocessing.ts` |
| `app/model.py` | `word/model.ts` + `word/ort-session.ts` |
| `app/live.py` | `word/live.ts` |
| `app/asl_alphabet/{preprocessing,smoothing,motion,spelling}.py` | `alphabet/{preprocessing,smoothing,motion,spelling}.ts` |
| `cv2.line` / `cv2.circle` (LINE_AA) / `cv2.resize` (INTER_AREA) | `alphabet/cv-raster.ts` (port of OpenCV 4.11 `drawing.cpp`) |
| `app/models/alphabet_recognizer.py` | `alphabet/model.ts` |
| `app/services/{recognition_router,text_buffer,smart_spacing}.py` | `session/{router,text-buffer,smart-spacing}.ts` |
| `app/services/unified_session.py` + `ws_bridge.py` loop/commands/payload | `session/engine.ts` |
| OpenCV `VideoCapture` | `camera.ts` (`getUserMedia`, `requestVideoFrameCallback`) |
| MediaPipe Python 0.10.21 (legacy Holistic, Hands) | `vision.worker.ts` (tasks-vision Holistic + Hand landmarkers) |

Unchanged behaviour:
- **Word model:** 2.0 s window every 0.5 s, resampled on the capture timestamps, T ≤ 64, 460 features, softmax over the shipped signs at T = 0.8827, "not sure" below 0.2903, 3-window smoothing, 2 stable windows, 1.5 s cooldown, top 3, partial-view rule.
- **Letter model:** 1-euro filter (0.8 / 0.02 / 1.0), 8-frame average, commit at ≥ 0.75 after 10 still frames, no automatic repeats, J/Z rules, 96×96 RGB skeleton.
- **Router:** AUTO / WORD / SPELL, AMBIGUOUS, staleness limits.
- **Text and session:** manual 2 s capture, confirm, W / L / R, backspace, clear, smart spacing, 1 s auto-space, sticky privacy pause.

## 2. Models

| | Word (GestureSign) | Letter (A–Z CNN) |
|---|---|---|
| File | `water_backend/models/model.onnx`, 5.6 MB, sha256 `2fc9038c…` | `water_backend/models/alphabet/asl_cnn_model.onnx`, 1.2 MB, `c3843cab…` |
| Input → output | `frames` f32 [1, T, 460], 8 ≤ T ≤ 64 → `logits` [1, 250] (+ `embedding`, unused) | `input_image` f32 [1, 96, 96, 3] RGB 0–255 → `logits` [1, 26] (+ 2 taps, unused) |
| Runtime | onnxruntime-web, WASM, single thread | same |
| Public site | **shipped** | **not shipped**: built only with `VITE_ENABLE_LETTERS=1` (licence review, §8) |

MediaPipe models (downloaded at build time from Google's model storage, pinned with SHA-256 checks in
`scripts/prepare-assets.mjs`, Apache-2.0):
- `holistic_landmarker.task` float16/1, 13.7 MB
- `hand_landmarker.task` float16/1, 7.8 MB (letters build only)

The build copies the models straight from `water_backend/models/`, so the repository has no second copy.
`scripts/check-dist.mjs` fails the build if a shipped model differs from `water_backend/models/`, or if a
public build contains letter-model files.

## 3. Parity with the Python reference

The goldens come from `water_backend/scripts/export_reference_fixtures.py`, a new script that only
imports the existing modules. Its output is in `water_backend/tests/data/reference/`. It replays the
scheduler deterministically on video time, so the same landmark stream has to produce the same decisions
in both implementations. Run the comparison with `npm test`.

| Check | Result |
|---|---|
| GestureSign feature fixture (upstream train/serve fixture, 11 cases) | 11/11 within 1e-4 |
| Word logits, ORT Web vs Python onnxruntime, 6 held-out clips | < 1e-4; identical top 3; confidences within 1e-5 (top-1 5/6, top-3 5/6, same as Python) |
| Sliding-window replay of 4 recorded clips (all windows: state, label, confidence, stable, emission) | identical (a test that changes `smoothingWindows` fails, as it should) |
| `normalize_landmarks` (float32, NumPy 1.26 casting) | bit-identical |
| 96×96 skeletons (23 reference hands + 69 augmented) | **92/92 byte-identical to cv2** (a 1-LSB colour change fails the test) |
| Letter logits vs upstream (23 reference hands) | max diff 7.6e-6 (tolerance 2e-3); 21/23 top-1, as in Python |
| Letter logits, ORT Web vs ORT CPU (92 images) | max diff 6.7e-6 |
| AlphabetStream replay (522 frames from 4 clips: J/Z, moving, stable, progress, commits) | identical; max confidence diff 6.6e-7 |
| Router, text buffer, smart spacing (ports of `test_router.py`, `test_smart_spacing.py`), vocabulary equal to Python's | pass |
| Engine on recorded landmarks (word-only build, dual-model WORD and SPELL modes, commands, pause) | `THANK YOU PLEASE` / `F`; state JSON has the `ws_bridge` schema |

Python's own suite still passes: `cd water_backend && .venv/bin/python -m pytest` reports 102 passed.

## 4. Browser MediaPipe vs Python MediaPipe (identical frames)

The two landmarkers are different software. Python 0.10.21 runs the legacy Holistic graph that produced
the training data; the browser runs tasks-vision Holistic. This is the one stage that cannot be ported
exactly, so it was measured. `tests/e2e/validate.spec.ts` decodes each clip **at the timestamps Python
used**, runs the browser graphs (CPU delegate), compares the landmarks, then puts both landmark streams
through the same recogniser. The report is in `docs/validation/summary.json`. To reproduce:

```bash
VITE_VALIDATE=1 npm run build:letters && npx playwright test --project=chromium-hello tests/e2e/validate.spec.ts
```

| Clip | Frames | Hand presence agreement (L / R) | Median error, hands / lips / upper pose (image units) | Letter hand, median error (hand widths) | Words: Python landmarks → browser landmarks | Letters |
|---|---|---|---|---|---|---|
| hello (PopSign, phone) | 72 | 0.99 / 1.00 | 0.006 / 0.005 / 0.038 | 0.002 | hello → hello | – |
| thank_you (PopSign, phone) | 62 | 1.00 / 1.00 | 0.003 / 0.005 / 0.031 | 0.003 | thank you → thank you | – |
| Movie 2.00 PM (laptop webcam) | 272 | 0.85 / 0.88 | 0.005 (R) / 0.004 / 0.055 | 0.004 | thank you, please → thank you, **bad**, please | F → F |
| Movie 2.01 PM (laptop webcam) | 116 | 0.91 / 0.91 | 0.019 (R) / 0.004 / 0.040 | 0.007 | thank you → **bad**, thank you | F → **none** |

Findings:
- **Left/right convention:** tasks-vision `leftHandLandmarks` maps onto the Kaggle left-hand slot directly. Swapping makes the agreement worse, so `swapHands` stays off.
- **Hands and lips** agree to within about 0.5% of the image. **Upper-body pose** differs by 3–5% (a different pose model). The features normalise by shoulder width, so this mostly cancels.
- **The discrepancy:** on the two laptop-webcam clips, tasks-vision Holistic reports partly off-frame hands that legacy Holistic doesn't (39 extra left-hand frames on Movie 2.00, with wrists at y ≈ 1.04–1.2). Those frames push the word model from "thank you" to "bad" for one or two windows. The two signs are near-identical (flat hand moving down from the chin). The real words are still emitted.
- **Raising the hand threshold doesn't help.** Holistic `minHandLandmarksConfidence` was swept over 0.5 / 0.7 / 0.85 (`docs/validation/sweep.json`). Higher values miss real hands (35–45 right-hand frames) and lose "thank you" on Movie 2.00. The default stays 0.5, which matches the Python defaults.
- An off-frame filter would *diverge* from Python, which also reports hands with their wrist below the frame (y up to 1.38). It was not added.
- **Letters:** on Movie 2.01, F is committed from the Python landmarks but not from the browser ones. Hand agreement is 0.95 and the error 0.007 hand widths, so the reading stays just under the commit bar.

### Live comparison (real time, same looping clip, WORD mode, 40 s)

| Engine | Committed text |
|---|---|
| Python bridge (`ws_bridge.py --source "Movie … 2.00 PM.mov"`, ~31 fps loop) | BAD THERE PLEASE THANK YOU BAD PLEASE CAN THANK YOU PLEASE CAN PLEASE CAN |
| Browser (headless Chromium, CPU delegate, Holistic 9.5 fps) | BAD PLEASE CAN NAPKIN BAD PLEASE CAN BAD PLEASE CAN BAD PLEASE CAN THANK YOU |

Both engines produce look-alikes on this continuous clip. The clip strings signs together with no pause
and loops back to its start, and the model recognises isolated signs. The browser had a third of the
Python frame rate in this run, and got "thank you" less often. With a GPU, Holistic runs at about
15 fps on this machine (§5).

## 5. Performance

Run `npm run bench`. Add `HEADED=1 … --headed` to use the real GPU, and set `BENCH_QUERY` to compare
`?delegate=CPU|GPU` and `?ep=wasm|webgpu`. The camera is the fake 640×480 `hello` clip.

Numbers from the saved files in `docs/validation/` (one session, 30 s each, 640×480 fake camera):

| Configuration (Chromium 1254, M2) | Page ready | Models loaded | Holistic / frame | Hands / frame | Word inference p50 / p95 | Letter (render + CNN) p50 | Capture → decision p50 |
|---|---|---|---|---|---|---|---|
| Headed, GPU delegate, WASM (public default) | 1.5 s | 0.7 s | 48.0 ms (14.4 fps) | – | 4.4 / 10.4 ms | – | 110 ms |
| Headed, CPU delegate, WASM | 1.5 s | 0.7 s | 40.1 ms (16.6 fps) | – | 2.9 / 6.4 ms | – | 87 ms |
| Headed, GPU delegate, **WebGPU EP** | 2.0 s | 1.2 s | 49.2 ms | – | 18.2 / 35.1 ms | – | 109 ms |
| Headed, letters build, GPU (both graphs) | 1.7 s | 0.7 s | 58.8 ms (12.6 fps) | 21.9 ms (25 fps) | 4.5 / 7.1 ms | 18.9 ms | 132 ms |
| Headed, letters build, CPU (both graphs) | 1.7 s | 0.7 s | 40.6 ms (16.8 fps) | 21.3 ms (24 fps) | 2.9 / 6.9 ms | 18.5 ms | 85 ms |
| Headless (software GL detected → CPU delegate) | 1.4 s | 0.7 s | 39.0 ms (16.4 fps) | – | 2.9 / 6.7 ms | – | 81 ms |

Every run committed `HELLO`. "Page ready" means camera open, models warmed up and both graphs ready, with
assets already in the HTTP cache.

- **Run-to-run variance is real:** an earlier session on the same machine measured Holistic at 50.8 ms (GPU) and 65.2 ms (CPU).
- **GPU vs CPU delegate:** in the session above, MediaPipe's CPU delegate was *faster* than its GPU delegate on this M2. GPU stays the default because it usually helps weaker CPUs and phones, but this has not been measured on those devices. `?delegate=CPU` switches.
- Python's Holistic, for comparison, takes about 50 ms per frame on an M2 CPU (`app/live.py` docstring).
- **WebGPU** is slower for these small models (dispatch overhead), so it is opt-in (Settings → Accelerator, or `?ep=webgpu`) and falls back to WASM when WebGPU is missing.
- **Software WebGL** (headless browsers, some VMs) is detected in the worker, and MediaPipe then uses its CPU delegate. Before this fix the GPU delegate on SwiftShader needed 35 s for its first frame. GPU frames that stay above 400 ms also trigger a switch to the CPU delegate.
- **Memory:** the page's JS heap is 3–11 MB (`performance.memory`, Chromium only). Worker and WASM memory isn't exposed without cross-origin isolation, which GitHub Pages can't provide, so `heap_mb` reads `null` on Pages.
- **First visit download:** about 49 MB uncompressed for the public build (Holistic 13.7 MB, MediaPipe wasm 14.7 MB, ORT wasm 14.8 MB, word model 5.6 MB, scripts 0.7 MB). GitHub Pages gzips responses (checked on the live site: `model.onnx` arrives as 5.2 MB gzip), and gzip -9 brings the two wasm files to 3.8 and 4.2 MB and Holistic to 10.8 MB, so the expected transfer is **about 24 MB**. Whether Pages compresses `application/wasm` must be confirmed after the first deploy. Repeat visits use the HTTP cache (Pages sends `max-age=600`, then revalidates by ETag, which costs a 304 rather than a re-download). Only the Translate page (and How, after "start camera") loads any of it. The WebGPU runtime (28.7 MB) is downloaded only if you choose it. The deploy is 91 MB on disk.
- **Live metrics:** every `state` message carries `metrics`: load times, per-graph ms and fps, word inference and lag p50/p95, dropped frames, heap.

## 6. Browser support

| | Chrome / Edge | Safari | Firefox |
|---|---|---|---|
| Verified here | Chromium 1254, headless and headed: all e2e pass | **not verified on this machine**: Playwright's WebKit build crashes on launch on macOS 14 ("Bus error"). CI runs the WebKit probe on Linux; please check real Safari by hand | not targeted |
| Expected | ✓ | Safari 16.4+ (module workers, OffscreenCanvas). GPU delegate in workers on 17+, otherwise CPU automatically | likely works (no WebGPU) |

`window.SignifyEngine.unsupportedReason()` names the missing feature (WebAssembly, Worker,
OffscreenCanvas, createImageBitmap), and the page shows it instead of failing silently. The camera needs
HTTPS, which Pages provides, or localhost.

## 7. Privacy and security

- Camera frames go from `<video>` to `ImageBitmap` to the workers on the same page. Landmarks, features, scores and text stay in memory. The e2e test checks that the page makes **no non-GET requests and no requests to hosts other than its own and Google Fonts** while it recognises.
- The camera starts when you open the Translate page (as before), and on the How page only after a click. Pause stops the tracks, so the camera light goes off.
- **No API keys in frontend code.** ElevenLabs stays in the laptop bridge (`water_backend/.env`). Without the bridge the page uses the browser voice; that fallback already existed. `check-dist.mjs` scans the build for key-like strings.
- Recognition doesn't depend on any AI or LLM service. Text-to-speech and speech-to-text are separate, optional browser features.

## 8. Deployment

```bash
npm ci
npm run build                 # public build: word model only (VITE_ENABLE_LETTERS unset)
node scripts/check-dist.mjs   # guard: models identical, no letter files, no validation clips, no keys
npm run preview               # http://localhost:4173/translate/
```

- The site is served at **https://usesignify.com/** (custom domain, set in Settings → Pages). Vite builds `joa_frontend/` with `base: /`, one folder per page: `/translate/`, `/how/`, `/why/`, `/team/`.
- Old addresses keep working: `erm-huh.github.io/Signify/<path>` is redirected by GitHub to `usesignify.com/<path>`, and the build writes redirect pages at the old `joa_frontend/*.html` paths (query string and `#hash` kept).
- The classic page scripts (`assets/view.js`, inline `Component`s) are copied unbundled. The engine joins them through one module entry, `src/engine/index.ts`, which sets `window.SignifyEngine`.
- `.github/workflows/pages.yml` builds, runs the guard and publishes `dist/` plus `Blake_frontend/` (unchanged path). The old root prototype (`index.html`, `app.js` in the repo root) stays in the repo but is no longer served; `/` is the Signify home page.
- Pages builds from GitHub Actions (Settings → Pages → Source). The custom domain is set in the same settings page (not with a `CNAME` file, which Actions deploys ignore). DNS for usesignify.com is in Cloudflare: apex A/AAAA records to GitHub Pages and `www` CNAME to `erm-huh.github.io`, all **DNS only** (not proxied) so GitHub can issue the HTTPS certificate.
- `water_backend/`, `asl_recognition/` and the Python sources would no longer be served as files on Pages. Nothing on the site links to them.

**Licences of what the public site serves:** GestureSign model (MIT, data asl-signs CC BY 4.0), MediaPipe
models and runtime (Apache-2.0), onnxruntime-web (MIT). The **letter model is not served** until the
GPL-2.0 training-data question in `water_backend/models/alphabet/ATTRIBUTION.md` is reviewed. See
`joa_frontend/THIRD_PARTY_NOTICES.md`.

Excluding the model from the build doesn't stop it being distributed. As of 2026-11-29, the same file
(git blob `dd3bca1b`, added in `358bc0e`) is publicly reachable from:
- the **current Pages site**, which serves the repository root:
  `https://erm-huh.github.io/Signify/water_backend/models/alphabet/asl_cnn_model.onnx` (HTTP 200)
- **every branch and tag on GitHub**: `main`, `JOA-UI`, `blake/live-bridge`,
  `feature/combined-asl-recognition`, `savepoint/2026-11-15`, `savepoint/pre-smart-sentence`,
  and the tags `savepoint-2026-11-15`, `savepoint-pre-smart-sentence`, `ui-best-2026-11-15`
- GitHub's **pull-request refs** (`refs/pull/*`, 7 refs), which only GitHub Support can purge
- raw, blob, archive (zip/tarball) and commit-SHA URLs for any of those
- every existing clone, and any third-party archive that has crawled the repository

There are no forks and no releases. The upstream repository (the original author's) also publishes the file.

## 9. Running and testing locally

| | |
|---|---|
| `npm run dev` / `npm run dev:letters` | dev server (letters only in the second) |
| `npm test` | Vitest: all parity and unit tests (needs `water_backend/.venv` for the vocabulary check) |
| `tests/e2e/make-fake-cameras.sh` then `npm run build && npx playwright test --project=chromium-hello --project=chromium-movie tests/e2e/translate.spec.ts` | browser e2e with a fake camera |
| `npx playwright test --project=chromium-hello` | also runs `ui-regression.spec.ts`: navigation, top-3, sentence, Undo / Start over / typing, Say it (speech), Tap to say, history across stops, Fix name |
| `npm run fixtures:python` | regenerate the Python goldens (Python 3.11 venv: `uv venv --python 3.11 water_backend/.venv && uv pip install --python water_backend/.venv/bin/python -r water_backend/requirements.txt`) |

## 10. Known limits and open items

- **The landmarker gap (§4):** on laptop-webcam footage, about one extra look-alike word per clip compared with the Python landmarks. Closing it would need landmarks closer to legacy Holistic, for example retraining the word model on tasks-vision landmarks. That is out of scope here.
- **Letter timing:** the letter constants count frames (8 / 10 / 45), as upstream does. At 28 fps the browser commits a held letter in about 0.36 s; the Python bridge, at about 20 fps, takes about 0.5 s.
- **Safari** still needs a manual check on a real device.
- **Mobile:** not measured. Expect lower frame rates; the word model's timestamp resampling handles that by design.
