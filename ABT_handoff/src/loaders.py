"""Load the three datasets into tidy pandas tables."""
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from . import config

# ---------------------------------------------------------------------------
# Mendeley Students Attention Detection (v3)
# ---------------------------------------------------------------------------
MENDELEY_GROUPS = {
    "face": ["face_present", "no_of_face", "face_x", "face_y", "face_w", "face_h", "face_conf"],
    "landmarks": ["left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y",
                  "nose_tip_x", "nose_tip_y", "mouth_x", "mouth_y"],
    "hands": ["hand_count", "left_hand_x", "left_hand_y", "right_hand_x", "right_hand_y",
              "hand_obj_interaction"],
    "head_pose": ["head_pose", "head_pitch", "head_yaw", "head_roll"],
    "phone": ["phone_present", "phone_loc_x", "phone_loc_y", "phone_conf"],
    "gaze": ["gaze_on_screen", "gaze_direction", "gazePoint_x", "gazePoint_y",
             "pupil_left_x", "pupil_left_y", "pupil_right_x", "pupil_right_y"],
}
MENDELEY_CATEGORICAL = ["head_pose", "gaze_direction"]


def load_mendeley():
    """Raw v3 table. Row order is kept (it looks like video frame order)."""
    df = pd.read_csv(config.MENDELEY_CSV)
    # the file writes failed detections as the string "None"; pandas would read them as NaN
    for c in MENDELEY_CATEGORICAL:
        df[c] = df[c].fillna("None")
    df["row_order"] = np.arange(len(df))
    return df


def mendeley_features(df, groups=None):
    """One-hot encoded feature matrix for the chosen feature groups."""
    groups = groups or list(MENDELEY_GROUPS)
    cols = [c for g in groups for c in MENDELEY_GROUPS[g]]
    X = df[cols].copy()
    cats = [c for c in MENDELEY_CATEGORICAL if c in X]
    return pd.get_dummies(X, columns=cats, dtype=float)


# ---------------------------------------------------------------------------
# MPIIFaceGaze
# ---------------------------------------------------------------------------
MPII_COLS = (["image", "screen_x", "screen_y"]
             + [f"lm{i}_{a}" for i in range(6) for a in "xy"]
             + ["hr_x", "hr_y", "hr_z", "ht_x", "ht_y", "ht_z",
                "fc_x", "fc_y", "fc_z", "gt_x", "gt_y", "gt_z", "eval_eye"])


def _vector_to_pitch_yaw(v):
    """Camera-coordinate direction -> (pitch, yaw) in degrees, MPIIGaze convention."""
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    pitch = np.degrees(np.arcsin(-v[:, 1]))
    yaw = np.degrees(np.arctan2(-v[:, 0], -v[:, 2]))
    return pitch, yaw


def load_mpii():
    """All participants, one row per image, with gaze and head angles in degrees."""
    frames = []
    for f in sorted(config.MPII_ANNOT.glob("p*/p*.txt")):
        d = pd.read_csv(f, sep=" ", header=None, names=MPII_COLS)
        d.insert(0, "participant", f.stem)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = df["image"].str.split("/").str[0]

    # Gaze direction: gaze target minus face centre (readme, dims 22-27)
    g = df[["gt_x", "gt_y", "gt_z"]].to_numpy() - df[["fc_x", "fc_y", "fc_z"]].to_numpy()
    df["gaze_pitch"], df["gaze_yaw"] = _vector_to_pitch_yaw(g)

    # Head direction: z axis of the head rotation (Rodrigues vector, dims 16-18)
    R = Rotation.from_rotvec(df[["hr_x", "hr_y", "hr_z"]].to_numpy()).as_matrix()
    h = R[:, :, 2]
    df["head_pitch"], df["head_yaw"] = _vector_to_pitch_yaw(-h)   # face model z points away from the camera
    gn = g / np.linalg.norm(g, axis=1, keepdims=True)
    hn = -h / np.linalg.norm(h, axis=1, keepdims=True)
    df["head_gaze_angle"] = np.degrees(np.arccos(np.clip((gn * hn).sum(1), -1, 1)))
    df["distance_mm"] = np.linalg.norm(df[["fc_x", "fc_y", "fc_z"]].to_numpy(), axis=1)
    return df


# ---------------------------------------------------------------------------
# GESCAM (CVAT XML)
# ---------------------------------------------------------------------------
def load_gescam():
    """Returns (boxes, gaze_lines): one row per box and one row per line of sight per frame."""
    root = ET.parse(config.GESCAM_XML).getroot()
    boxes, lines = [], []
    for img in root.iter("image"):
        frame = int(img.get("id"))
        for b in img.findall("box"):
            boxes.append({"frame": frame, "label": b.get("label"),
                          "xtl": float(b.get("xtl")), "ytl": float(b.get("ytl")),
                          "xbr": float(b.get("xbr")), "ybr": float(b.get("ybr")),
                          "occluded": int(b.get("occluded", 0))})
        for p in img.findall("polyline"):
            if p.get("label") != "line of sight":
                continue
            pts = [tuple(map(float, xy.split(","))) for xy in p.get("points").split(";")]
            (x0, y0), (x1, y1) = pts[0], pts[-1]
            lines.append({"frame": frame, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "n_points": len(pts)})
    return pd.DataFrame(boxes), pd.DataFrame(lines)


def _inside(px, py, b, pad=0.0):
    return (b.xtl - pad <= px <= b.xbr + pad) and (b.ytl - pad <= py <= b.ybr + pad)


def _centre_dist(px, py, b):
    return np.hypot(px - (b.xtl + b.xbr) / 2, py - (b.ytl + b.ybr) / 2)


def gescam_gaze_table(boxes, lines, pad=10.0):
    """Assign each line of sight to its looker (box containing the start point) and its target
    (smallest box containing the end point, padded a little). Either end may be missing."""
    by_frame = {f: g for f, g in boxes.groupby("frame")}
    rows = []
    for ln in lines.itertuples():
        fb = by_frame.get(ln.frame)
        looker, target = None, None
        if fb is not None:
            people = fb[fb.label.str.startswith("person")]
            # orientation: the end that sits in a person box is the start (the looker)
            s_in = [b for b in people.itertuples() if _inside(ln.x0, ln.y0, b)]
            e_in = [b for b in people.itertuples() if _inside(ln.x1, ln.y1, b)]
            x0, y0, x1, y1 = ln.x0, ln.y0, ln.x1, ln.y1
            if not s_in and e_in:
                x0, y0, x1, y1 = x1, y1, x0, y0
                s_in = e_in
            if s_in:
                looker = min(s_in, key=lambda b: _centre_dist(x0, y0, b)).label
            cands = [b for b in fb.itertuples() if b.label != looker and _inside(x1, y1, b, pad)]
            if cands:
                target = min(cands, key=lambda b: (b.xbr - b.xtl) * (b.ybr - b.ytl)).label
            length = np.hypot(x1 - x0, y1 - y0)
        rows.append({"frame": ln.frame, "looker": looker, "target": target,
                     "x0": x0 if fb is not None else np.nan, "y0": y0 if fb is not None else np.nan,
                     "x1": x1 if fb is not None else np.nan, "y1": y1 if fb is not None else np.nan,
                     "length_px": length if fb is not None else np.nan})
    return pd.DataFrame(rows)


# GESCAM object -> our zone. person1 is the large figure at the front (the teacher).
GESCAM_TO_ZONE = {
    "person1": "teacher",
    "computer": "slides",
    "drawing paper": "notebook", "book": "notebook", "pen": "notebook", "scale": "notebook",
    "mobile phone": "phone",
}


def gescam_zone(target):
    if target is None or (isinstance(target, float) and np.isnan(target)):
        return "other"
    if target in GESCAM_TO_ZONE:
        return GESCAM_TO_ZONE[target]
    return "other"   # other students, mug, lamp, clock, food
