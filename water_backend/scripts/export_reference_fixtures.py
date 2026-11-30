"""Export golden fixtures from the Python reference implementation for the browser port.

Nothing in ``app/`` is modified; this script only imports it. Output goes to
``tests/data/reference/`` and is checked by ``tests/unit/*.test.ts`` (Vitest, repo root):

* ``word_heldout.json``      logits + top-3 of the six held-out clips (``heldout_clips.json``)
* ``word_live_<clip>.json``  Holistic landmarks of an example video (live settings) and the
                             per-window trace of the sliding-window recogniser + smoother
* ``alphabet_skeletons.json`` normalised points -> 96x96 skeleton (uint8, base64) -> logits
* ``alphabet_live_<clip>.json`` MediaPipe Hands pixel landmarks (mirrored frames) and the
                             per-frame AlphabetStream trace (scores, J/Z, commits)

The scheduler is replayed deterministically on video time (one job per 0.5 s, run at once),
so the browser port can replay the identical landmark stream and must reproduce every
decision. Run from water_backend/:  .venv/bin/python scripts/export_reference_fixtures.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.asl_alphabet import preprocessing as pp  # noqa: E402
from app.config import settings  # noqa: E402
from app.gesturesign import landmarks as lm  # noqa: E402
from app.gesturesign.features import sequence_features  # noqa: E402
from app.gesturesign.resample import fit_length, resample  # noqa: E402
from app.live import LandmarkBuffer, LiveConfig, LiveRecognizer, SignSmoother  # noqa: E402
from app.model import SignRecognizer  # noqa: E402
from app.models.alphabet_recognizer import AlphabetModel, AlphabetStream, HandDetector  # noqa: E402
from app.preprocessing import frame_to_landmarks, make_holistic  # noqa: E402

OUT = ROOT / "tests" / "data" / "reference"
DATA = ROOT / "tests" / "data"
EXAMPLES = ROOT / "examples"
VIDEOS = {
    "hello": EXAMPLES / "hello.mp4",
    "thank_you": EXAMPLES / "thank_you.mp4",
    "movie_200pm": EXAMPLES / "Movie on 11-14-26 at 2.00 PM.mov",
    "movie_201pm": EXAMPLES / "Movie on 11-14-26 at 2.01 PM.mov",
}


def f32(x: float) -> float | None:
    """Shortest decimal that round-trips this float32 (None for NaN)."""
    v = np.float32(x)
    return None if not np.isfinite(v) else float(np.format_float_positional(v, unique=True, trim="-"))


def f64(x: float) -> float:
    return float(x)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def frames_of(path: Path):
    """(t_seconds, BGR) at <= ~30 fps, strided like the backend does for high-fps sources."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    stride = max(1, round(fps / 30.0)) if fps > 45 else 1
    i = 0
    while cap.grab():
        i += 1
        if (i - 1) % stride:
            continue
        ok, frame = cap.retrieve()
        if ok and frame is not None:
            yield float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0, frame
    cap.release()


def top(probs: np.ndarray, labels: list[str], k: int = 3) -> list[list]:
    order = np.argsort(-probs, kind="stable")[:k]
    return [[labels[i], f64(probs[i])] for i in order]


# --------------------------------------------------------------------------- word


def export_word_heldout(rec: SignRecognizer) -> None:
    replay = json.loads((DATA / "heldout_clips.json").read_text())
    points = replay["points"]
    clips = []
    for clip in replay["clips"]:
        T = len(clip["frames"])
        frames = np.full((T, lm.N_POINTS, 3), np.nan, dtype=np.float32)
        arr = np.array([[np.nan if v is None else v for v in f] for f in clip["frames"]], dtype=np.float32)
        frames[:, points, :2] = arr.reshape(T, len(points), 2)
        feats = sequence_features(fit_length(resample(frames, clip["fps"], rec.fps), rec.max_frames), rec.feature_set)
        logits = rec._logits(feats)
        probs = rec.probabilities(logits)
        clips.append({
            "id": clip["id"], "sign": clip["sign"], "T": int(feats.shape[0]),
            "logits": [f32(v) for v in logits],
            "top3": top(probs, [s["label"] for s in rec.signs]),
        })
    (OUT / "word_heldout.json").write_text(json.dumps({"clips": clips}))
    print("word_heldout.json", [c["top3"][0] for c in clips])


def export_word_live(rec: SignRecognizer, name: str, path: Path, points: list[int]) -> None:
    cfg = LiveConfig()
    holistic = make_holistic(settings, cfg.holistic_complexity)
    stream: list[tuple[float, np.ndarray]] = []
    try:
        for t, bgr in frames_of(path):
            stream.append((t, frame_to_landmarks(holistic, bgr, cfg.max_frame_side)))
    finally:
        holistic.close()

    # Deterministic replay of LiveRecognizer: buffer append, tick, job runs at once.
    fake = SimpleNamespace(cfg=cfg, rec=rec)
    buffer = LandmarkBuffer(cfg.buffer_s)
    labels = [s["label"] for s in rec.signs]
    smoother = SignSmoother(labels, rec.not_sure_below, cfg)
    last_sched, last_t_end = -np.inf, None
    windows = []
    for t, frame in stream:
        buffer.append(t, frame)
        if len(buffer) == 0 or t - last_sched < cfg.interval_s:
            continue
        last_sched = t
        times, frames = buffer.snapshot(cfg.window_s)
        if len(times) and last_t_end is not None and times[-1] <= last_t_end:
            windows.append({"t": f64(t), "stale": True})
            continue
        if len(times):
            last_t_end = float(times[-1])
        r = LiveRecognizer.classify_window(fake, times, frames)
        d = smoother.update(r)
        windows.append({
            "t": f64(t), "stale": False, "t_end": f64(r.t_end), "n_frames": int(len(times)),
            "reason": r.reason, "partial": bool(r.partial_view),
            "probs_top3": top(r.probs, labels) if r.probs is not None else None,
            "state": d.state, "label": d.label, "confidence": f64(d.confidence),
            "stable": bool(d.stable), "just_emitted": d.just_emitted, "emitted": list(d.emitted),
        })
    landmarks = [[f32(v) for v in fr[points, :2].reshape(-1)] for _, fr in stream]
    out = {
        "video": path.name, "points": points, "times": [f64(t) for t, _ in stream],
        "frames": landmarks, "config": {"window_s": cfg.window_s, "interval_s": cfg.interval_s},
        "windows": windows,
    }
    (OUT / f"word_live_{name}.json").write_text(json.dumps(out))
    emitted = windows[-1]["emitted"] if windows and not windows[-1].get("stale") else None
    print(f"word_live_{name}.json: {len(stream)} frames, {len(windows)} windows, emitted {emitted}")


# --------------------------------------------------------------------------- alphabet


def export_alphabet_skeletons(model: AlphabetModel) -> None:
    ref = json.loads((DATA / "alphabet_reference_landmarks.json").read_text())
    rng = np.random.default_rng(1234)
    cases = []
    for letter, row in ref.items():
        norm = pp.normalize_landmarks(np.array(row["points_px"], dtype=np.float32))
        variants = [("ref", norm)] + [(f"aug{k}", pp.augment_landmarks(norm, rng)) for k in range(3)]
        for tag, pts in variants:
            img = pp.render_skeleton(pts, size=model.size)
            cases.append({
                "name": f"{letter}-{tag}",
                "points_px": [[f32(x), f32(y)] for x, y in row["points_px"]] if tag == "ref" else None,
                "norm": [[f32(x), f32(y)] for x, y in pts],
                "skeleton_b64": b64(img),
                "logits": [f32(v) for v in model.logits(img)],
            })
    (OUT / "alphabet_skeletons.json").write_text(json.dumps({"size": model.size, "cases": cases}))
    print(f"alphabet_skeletons.json: {len(cases)} skeletons")


def export_alphabet_live(model: AlphabetModel, name: str, path: Path) -> None:
    detector = HandDetector(still_image=False)
    stream = AlphabetStream(model)
    frames, trace = [], []
    try:
        for t, bgr in frames_of(path):
            points, w, h = detector.detect(cv2.flip(bgr, 1), 640)  # live app: mirrored, <= 640 px
            frames.append({"t": f64(t), "w": w, "h": h,
                           "points_px": None if points is None else [[f32(x), f32(y)] for x, y in points]})
            r = stream.update(points, t)
            trace.append({
                "hand": r.hand_detected, "best": r.best, "confidence": f64(r.confidence),
                "static_best": r.static_best, "motion_override": r.motion_override,
                "moving": bool(r.moving), "passes": bool(r.passes_threshold), "stable": bool(r.stable),
                "progress": f64(r.progress), "committed": r.committed,
                "top": [[g.label, f64(g.confidence)] for g in r.top],
            })
    finally:
        detector.close()
    (OUT / f"alphabet_live_{name}.json").write_text(json.dumps({"video": path.name, "frames": frames, "trace": trace}))
    commits = [x["committed"] for x in trace if x["committed"]]
    print(f"alphabet_live_{name}.json: {len(frames)} frames, commits {commits}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = SignRecognizer(settings.model_dir)
    alpha = AlphabetModel(settings.model_dir / "alphabet")
    points = json.loads((DATA / "heldout_clips.json").read_text())["points"]
    export_word_heldout(rec)
    export_alphabet_skeletons(alpha)
    for name, path in VIDEOS.items():
        export_word_live(rec, name, path, points)
        export_alphabet_live(alpha, name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
