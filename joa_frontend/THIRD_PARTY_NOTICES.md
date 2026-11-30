# Third-party components served by the Signify website

| Component | Files on the site | Licence | Source |
|---|---|---|---|
| GestureSign word model (Shashank Yadav) | `generated/models/model.onnx`, `model-meta.json`, `labels.json` | MIT ([licence](../water_backend/app/gesturesign/LICENSE)) | https://github.com/shashank11yadav/GestureSign @ `ffc0578e` |
| Google Isolated Sign Language Recognition (asl-signs, PopSign) | training data of the word model; not shipped | CC BY 4.0 | https://www.kaggle.com/competitions/asl-signs |
| MediaPipe Holistic / Hand landmarker models | `generated/mediapipe/*.task` | Apache-2.0 | https://ai.google.dev/edge/mediapipe |
| MediaPipe Tasks Vision runtime | `generated/mediapipe/wasm/*`, bundled `vision.worker-*.js` | Apache-2.0 | https://www.npmjs.com/package/@mediapipe/tasks-vision |
| ONNX Runtime Web | `generated/ort/*`, bundled `ort.*.js` | MIT | https://github.com/microsoft/onnxruntime |
| OpenCV (drawing routines ported to `src/engine/alphabet/cv-raster.ts`) | bundled `recognition.worker-*.js` | Apache-2.0 | https://github.com/opencv/opencv @ 4.11.0 `modules/imgproc/src/drawing.cpp` |
| MediaPipe-ASL-sign-language-recognition (Nicolás Florentín), code ported to `src/engine/alphabet/` | bundled `recognition.worker-*.js` | MIT ([licence](../water_backend/app/asl_alphabet/LICENSE)) | https://github.com/punpuniacitizen/MediaPipe-ASL-sign-language-recognition @ `45ff2c0e` |
| A–Z letter model weights | **not served by the public build** (only with `VITE_ENABLE_LETTERS=1`) | trained partly on GPL-2.0 data; unresolved, see [ATTRIBUTION.md](../water_backend/models/alphabet/ATTRIBUTION.md) | as above |
| DM Sans font | loaded from Google Fonts | OFL-1.1 | https://fonts.google.com/specimen/DM+Sans |
