"""Run the gaze model on GESCAM head boxes (annotated, so no face detector is needed) and compare the
predicted image-plane direction with the annotated line of sight.

The face detector finds only 1-2 of 13 people per frame in this classroom view (heads small and turned down),
so this tests the gaze model alone, as if heads were tracked.

Run: python -m src.gescam_gaze [--step 10] [--limit-frames N]   (resumable)
     -> results/extracted/gescam_headcrop_gaze.csv
"""
import argparse
import csv
import zipfile

import cv2
import numpy as np
import pandas as pd

from . import config, loaders as L
from .extract_features import GazeModel

OUT = config.RESULTS / "extracted" / "gescam_headcrop_gaze.csv"
FIELDS = ["frame", "looker", "xtl", "ytl", "xbr", "ybr", "pred_gaze_yaw", "pred_gaze_pitch"]


def main(step=10, limit_frames=None, pad=0.15):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    boxes, _ = L.load_gescam()
    people = boxes[boxes.label.str.startswith("person")]
    frames = sorted(people.frame.unique())[::step]
    done = set(pd.read_csv(OUT).frame) if OUT.exists() else set()
    todo = [f for f in frames if f not in done][:limit_frames]
    model = GazeModel()
    z = zipfile.ZipFile(config.GESCAM_ZIP)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for fr in todo:
            img = cv2.imdecode(np.frombuffer(z.read(f"task_classroom_11_video-01_final/images/frame_{fr:06d}.PNG"), np.uint8),
                               cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            for b in people[people.frame == fr].itertuples():
                bw, bh = b.xbr - b.xtl, b.ybr - b.ytl
                x1, y1 = int(max(0, b.xtl - pad * bw)), int(max(0, b.ytl - pad * bh))
                x2, y2 = int(min(w, b.xbr + pad * bw)), int(min(h, b.ybr + pad * bh))
                yaw, pitch = model(img[y1:y2, x1:x2])
                wr.writerow(dict(frame=fr, looker=b.label, xtl=b.xtl, ytl=b.ytl, xbr=b.xbr, ybr=b.ybr,
                                 pred_gaze_yaw=round(yaw, 3), pred_gaze_pitch=round(pitch, 3)))
            fh.flush()
    print(f"frames done {len(done) + len(todo)}/{len(frames)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--limit-frames", type=int)
    a = ap.parse_args()
    main(a.step, a.limit_frames)
