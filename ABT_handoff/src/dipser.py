"""DIPSER: one desk-camera image per second per student, our features + per-second attention labels.

Input:  data/dipser/<group>/<experiment>/subject_XX.zip  (as downloaded from ScienceDB, doi:10.57760/sciencedb.11541)
        zip: images/HH_MM_SS_micro.png (~9 fps), labels/labeler_01..04.json (experts) + self_labeling.json,
        metadata/*.json (dataset's own face box and head pose; age, gender and race estimates are NOT used)
Labels record only changes, so each annotator's last value is carried forward to every second.
Output: results/extracted/dipser_frames.csv (resumable per subject zip)

Run: python -m src.dipser [--limit N]
"""
import argparse
import csv
import json
import zipfile

import cv2
import numpy as np
import pandas as pd

from . import config
from .extract_features import FeatureExtractor

IN = config.DATA / "dipser"
OUT = config.RESULTS / "extracted" / "dipser_frames.csv"
EXPERTS = ["labeler_01", "labeler_02", "labeler_03", "labeler_04"]
FIELDS = (["subject_id", "group", "experiment", "subject", "second", "image", "face_present", "face_conf",
           "face_w_rel", "face_cx_rel", "face_cy_rel", "pred_gaze_yaw", "pred_gaze_pitch",
           "head_yaw", "head_pitch", "head_roll", "ds_head_yaw", "ds_head_pitch", "ds_head_roll"]
          + [f"att_{e}" for e in EXPERTS] + ["att_self"])


def t_seconds(stamp):
    """'10_56_17_027710' or '10:56:17:027710' -> seconds since midnight (float)."""
    h, m, s, micro = stamp.replace(":", "_").split("_")[:4]
    return int(h) * 3600 + int(m) * 60 + int(s) + int(micro) / 10 ** len(micro)


def label_series(z, name):
    """Attention change events -> (times, values), or None if the file is missing."""
    path = f"labels/{name}.json"
    if path not in z.namelist():
        return None
    ev = [(t_seconds(e["datetime"]), int(e["attention"])) for e in json.loads(z.read(path)) if "attention" in e]
    ev.sort()
    return np.array([t for t, _ in ev]), np.array([v for _, v in ev])


def value_at(series, t):
    if series is None or len(series[0]) == 0:
        return np.nan
    i = np.searchsorted(series[0], t, side="right") - 1
    return series[1][i] if i >= 0 else np.nan


def process(zpath, fx):
    rel = zpath.relative_to(IN).as_posix()
    group, experiment, subject = rel.split("/")[0], rel.split("/")[1], zpath.stem
    z = zipfile.ZipFile(zpath)
    imgs = sorted(n for n in z.namelist() if n.startswith("images/") and n.endswith(".png"))
    per_second = {}
    for n in imgs:                                     # first image of each second = 1 FPS
        stamp = n.split("/")[-1][:-4]
        sec = stamp.rsplit("_", 1)[0]
        per_second.setdefault(sec, (n, stamp))
    labels = {e: label_series(z, e) for e in EXPERTS + ["self_labeling"]}
    rows = []
    for sec, (n, stamp) in sorted(per_second.items()):
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        f = fx.faces(img)[0]
        r = dict(subject_id=f"{group}/{experiment}/{subject}", group=group, experiment=experiment, subject=subject,
                 second=sec, image=n, face_present=f.get("face_present", 0), face_conf=f.get("face_conf"),
                 face_w_rel=f.get("face_w_rel"), pred_gaze_yaw=f.get("pred_gaze_yaw"),
                 pred_gaze_pitch=f.get("pred_gaze_pitch"), head_yaw=f.get("head_yaw"),
                 head_pitch=f.get("head_pitch"), head_roll=f.get("head_roll"))
        if f.get("face_present"):
            r["face_cx_rel"] = round((f["x1"] + f["x2"]) / 2 / w, 4)
            r["face_cy_rel"] = round((f["y1"] + f["y2"]) / 2 / h, 4)
        meta = f"metadata/{stamp}.json"
        if meta in z.namelist():                       # dataset's own head pose, for comparison only
            try:
                pose = json.loads(z.read(meta))["person"]["face"]["headpose"]["pose"] or {}
                r.update(ds_head_yaw=pose.get("yaw"), ds_head_pitch=pose.get("pitch"), ds_head_roll=pose.get("roll"))
            except (KeyError, TypeError, ValueError, AttributeError):
                pass
        t = t_seconds(stamp)
        for e in EXPERTS:
            r[f"att_{e}"] = value_at(labels[e], t)
        r["att_self"] = value_at(labels["self_labeling"], t)
        rows.append(r)
    return rows


def main(limit=None):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(OUT, usecols=["subject_id"]).subject_id) if OUT.exists() else set()
    zips = sorted(IN.glob("*/*/subject_*.zip"))
    key = lambda p: p.relative_to(IN).parent.as_posix() + "/" + p.stem
    todo = [p for p in zips if key(p) not in done][:limit]
    fx = FeatureExtractor(max_faces=1)
    for p in todo:
        rows = process(p, fx)
        new = not OUT.exists()
        with open(OUT, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                wr.writeheader()
            for r in rows:
                wr.writerow({k: r.get(k, "") for k in FIELDS})
        print(key(p), len(rows), "seconds", flush=True)
    print(f"subjects done {len(done & set(map(key, zips))) + len(todo)}/{len(zips)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    main(ap.parse_args().limit)
