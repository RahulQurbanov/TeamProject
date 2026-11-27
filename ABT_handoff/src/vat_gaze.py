"""Gaze model on VideoAttentionTarget head boxes -> results/extracted/vat_headcrop_gaze.csv (resumable).

Reads data/videoattentiontarget/ (unzipped) if present, otherwise straight from data/videoattentiontarget.zip. Layout:
  images/<show>/<clip>/<frame>.jpg
  annotations/{train,test}/<show>/<clip>/<sXX>.txt
  each line: frame_file,xmin,ymin,xmax,ymax,gazex,gazey   (gazex = gazey = -1 when the target is out of frame)
Every frame is annotated (consecutive frame numbers); the source frame rate is not stated, 30 fps is assumed.

Sampling: 1 frame per second. Frames are stored as images, so the step is source_fps / fps
(default 30 / 1 = every 30th annotated frame). Check the real frame rate from the frame numbers once downloaded.

Run: python -m src.vat_gaze [--fps 1] [--source-fps 30] [--split test] [--limit-tracks N]
"""
import argparse
import csv
import zipfile

import cv2
import numpy as np
import pandas as pd

from . import config
from .extract_features import GazeModel

DIR = config.DATA / "videoattentiontarget"
ZIP = config.DATA / "videoattentiontarget.zip"


class Source:
    """Same paths whether the data is unzipped or still in the zip."""
    def __init__(self):
        self.dir = DIR if (DIR / "annotations").exists() else None
        if self.dir is None:
            self.z = zipfile.ZipFile(ZIP)
            self.names = set(self.z.namelist())

    def list_tracks(self, splits):
        if self.dir:
            return sorted(p.relative_to(self.dir).as_posix() for s in splits for p in (self.dir / "annotations" / s).glob("*/*/*.txt"))
        return sorted(n for n in self.names if n.endswith(".txt") and n.split("/")[0] == "annotations" and n.split("/")[1] in splits)

    def open(self, rel):
        return open(self.dir / rel, "rb") if self.dir else self.z.open(rel)

    def image(self, rel):
        if self.dir:
            return cv2.imread(str(self.dir / rel))
        if rel not in self.names:
            return None
        return cv2.imdecode(np.frombuffer(self.z.read(rel), np.uint8), cv2.IMREAD_COLOR)
OUT = config.RESULTS / "extracted" / "vat_headcrop_gaze.csv"
FIELDS = ["image", "split", "show", "clip", "track", "head_cx_rel", "head_cy_rel", "head_w_rel", "head_h_rel",
          "gaze_x", "gaze_y", "gaze_x_rel", "gaze_y_rel", "pred_gaze_yaw", "pred_gaze_pitch"]


def main(fps=1.0, source_fps=30.0, splits=("train", "test"), limit_tracks=None):
    every = max(1, int(round(source_fps / fps)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(OUT, usecols=["track"]).track) if OUT.exists() else set()
    src = Source()
    tracks = src.list_tracks(splits)
    todo = [t for t in tracks if t not in done][:limit_tracks]
    model = GazeModel()
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for t in todo:
            split, show, clip = t.split("/")[-4:-1]
            ann = pd.read_csv(src.open(t), header=None, names=["frame", "xmin", "ymin", "xmax", "ymax", "gazex", "gazey"])
            for r in ann.iloc[::every].itertuples():
                img = src.image(f"images/{show}/{clip}/{r.frame}")
                if img is None:
                    continue
                h, w = img.shape[:2]
                x1, y1, x2, y2 = max(0, int(r.xmin)), max(0, int(r.ymin)), min(w, int(r.xmax)), min(h, int(r.ymax))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                yaw, pitch = model(img[y1:y2, x1:x2])
                wr.writerow(dict(image=f"{show}/{clip}/{r.frame}", split=split, show=show, clip=clip,
                                 track=t, head_cx_rel=(x1 + x2) / 2 / w, head_cy_rel=(y1 + y2) / 2 / h,
                                 head_w_rel=(x2 - x1) / w, head_h_rel=(y2 - y1) / h, gaze_x=r.gazex, gaze_y=r.gazey,
                                 gaze_x_rel=r.gazex / w if r.gazex >= 0 else -1, gaze_y_rel=r.gazey / h if r.gazey >= 0 else -1,
                                 pred_gaze_yaw=round(yaw, 3), pred_gaze_pitch=round(pitch, 3)))
            fh.flush()
    print(f"tracks done {len(set(tracks) & done) + len(todo)}/{len(tracks)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--source-fps", type=float, default=30.0)
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--limit-tracks", type=int)
    a = ap.parse_args()
    main(a.fps, a.source_fps, ("train", "test") if a.split == "both" else (a.split,), a.limit_tracks)
