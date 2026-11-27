"""Per-face features from images or video, in the same columns as our system.

Face detection: RetinaFace (uniface, weights from GitHub releases).
Gaze: L2CS-Net architecture, ResNet-50 trained on Gaze360 (yakhyo/gaze-estimation ONNX weights, MIT),
      used because the original L2CS-Net weights are on Google Drive, which this setup cannot reach.
Head pose: solvePnP on the 5 RetinaFace landmarks with a generic 3D face.

Run on the MPIIFaceGaze evaluation subset (resumable, appends to results/extracted/mpii_l2cs.csv):
    python -m src.extract_features mpii [--limit N]
Run on a folder of videos (one row per sampled frame and face), 1 frame per second by default:
    python -m src.extract_features video <folder> <out.csv> [--fps 1] [--width 1092]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import config

GAZE_MODEL = config.ROOT / "models" / "resnet50_gaze.onnx"
OUT_DIR = config.RESULTS / "extracted"
FIELDS = ["source", "frame", "face_id", "face_present", "face_conf", "n_faces",
          "x1", "y1", "x2", "y2", "face_w_rel", "pred_gaze_yaw", "pred_gaze_pitch",
          "head_yaw", "head_pitch", "head_roll"]

# generic 3D positions (mm) of eyes, nose tip, mouth corners
FACE_3D = np.array([[-32.0, 35.0, -30.0], [32.0, 35.0, -30.0], [0.0, 0.0, 0.0],
                    [-26.0, -32.0, -25.0], [26.0, -32.0, -25.0]], dtype=np.float64)


class GazeModel:
    def __init__(self, path=GAZE_MODEL):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.idx = np.arange(90, dtype=np.float32)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, face_bgr):
        x = cv2.resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), (448, 448)).astype(np.float32) / 255.0
        x = ((x - self.mean) / self.std).transpose(2, 0, 1)[None]
        yaw_l, pitch_l = self.sess.run(self.outs, {self.inp: x})
        soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        yaw = float((soft(yaw_l[0]) * self.idx).sum() * 4 - 180)
        pitch = float((soft(pitch_l[0]) * self.idx).sum() * 4 - 180)
        return yaw, pitch            # degrees, Gaze360 convention


def head_pose(landmarks, w, h):
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(FACE_3D, np.asarray(landmarks, np.float64), cam, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return np.nan, np.nan, np.nan
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    pitch = (pitch + 180) % 360 - 180
    pitch = pitch - 180 if pitch > 90 else (pitch + 180 if pitch < -90 else pitch)
    return yaw, pitch, roll


class FeatureExtractor:
    def __init__(self, min_conf=0.5, max_faces=None):
        from uniface import RetinaFace
        self.det = RetinaFace()
        self.gaze = GazeModel()
        self.min_conf, self.max_faces = min_conf, max_faces

    def faces(self, img, source="", frame=0):
        h, w = img.shape[:2]
        found = [f for f in self.det.detect(img) if f.confidence >= self.min_conf]
        found.sort(key=lambda f: (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1]), reverse=True)
        if self.max_faces:
            found = found[: self.max_faces]
        if not found:
            return [dict(source=source, frame=frame, face_id=-1, face_present=0, n_faces=0)]
        rows = []
        for i, f in enumerate(found):
            x1, y1, x2, y2 = [int(round(v)) for v in f.bbox_xyxy]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            gy, gp = self.gaze(img[y1:y2, x1:x2])
            hy, hp, hr = head_pose(f.landmarks, w, h)
            rows.append(dict(source=source, frame=frame, face_id=i, face_present=1, face_conf=round(float(f.confidence), 4),
                             n_faces=len(found), x1=x1, y1=y1, x2=x2, y2=y2, face_w_rel=round((x2 - x1) / w, 4),
                             pred_gaze_yaw=round(gy, 3), pred_gaze_pitch=round(gp, 3),
                             head_yaw=round(hy, 3), head_pitch=round(hp, 3), head_roll=round(hr, 3)))
        return rows or [dict(source=source, frame=frame, face_id=-1, face_present=0, n_faces=0)]


def _append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})


def run_mpii(limit=None):
    import pandas as pd
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "mpii_l2cs.csv"
    sub = pd.read_csv(config.RESULTS / "refined" / "mpii_eval_subset.csv")
    done = set(pd.read_csv(out)["source"]) if out.exists() else set()
    todo = [f for f in sub["file"] if f not in done][:limit]
    fx = FeatureExtractor(max_faces=1)
    for i, f in enumerate(todo, 1):
        img = cv2.imread(str(config.DATA / "mpii_eval_images" / f))
        _append(out, fx.faces(img, source=f))
        if i % 50 == 0:
            print(f"{len(done) + i}/{len(sub)}", flush=True)
    print(f"done {len(done) + len(todo)}/{len(sub)}")


def run_video(folder, out, fps=1.0, width=None, limit=None, max_faces=None,
              exts=(".mp4", ".avi", ".mov", ".mkv", ".webm")):
    """width: resize every frame to this width first, so resolution cannot leak into the features."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        import pandas as pd
        done = set(pd.read_csv(out, usecols=["source"])["source"].unique())
    fx = FeatureExtractor(max_faces=max_faces)
    vids = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)
    todo = [v for v in vids if str(v.relative_to(folder)) not in done][:limit]
    for v in todo:
        rel = str(v.relative_to(folder))
        cap = cv2.VideoCapture(str(v))
        native = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(native / fps)))
        rows, k = [], 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if k % step == 0:
                if width and img.shape[1] != width:
                    img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))))
                rows += fx.faces(img, source=rel, frame=k)
            k += 1
        cap.release()
        _append(out, rows)
        print(rel, k, "frames", flush=True)
    print(f"videos done {len(done) + len(todo)}/{len(vids)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mpii", "video"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fps", type=float, default=1.0)   # 1 frame per second for all video datasets
    ap.add_argument("--width", type=int)
    ap.add_argument("--max-faces", type=int)
    a = ap.parse_args()
    if a.mode == "mpii":
        run_mpii(a.limit)
    else:
        run_video(a.args[0], a.args[1], a.fps, a.width, a.limit, a.max_faces)
