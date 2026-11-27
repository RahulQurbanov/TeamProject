"""
Rahul - decision layer for the live system (step 9: integration).

It takes numbers produced by the others and returns decisions:
    gaze yaw/pitch (degrees)  <- L2CS-style gaze model of the pipeline (src/extract_features.py in Armaan's folder)
    head yaw/pitch/roll       <- Raphael's head-pose CSV (optional, only used if the rule is switched to gaze+head)
    -> attentive / less attentive, zone (notebook/other/phone/teacher), seconds per zone, attention score

Use as a library (frame by frame):
    dec = AttentionDecider()                       # loads models/*.joblib
    dec.calibrate_attention(first_10s_gaze)        # list of (yaw, pitch) while student looks at the lesson
    dec.calibrate_zones({"notebook":[(..),..], "phone":[...], ...})   # optional, few seconds per zone
    dec.attentive(yaw, pitch)  ;  dec.zone(yaw, pitch)

Use from the command line (one student's session file):
    python attention_runtime.py --gaze session.csv --head head_pose.csv --calib_seconds 10
session.csv needs columns: timestamp (seconds), pred_gaze_yaw, pred_gaze_pitch
Writes session_decisions.csv and session_summary.csv.
"""
import argparse, os
import numpy as np, pandas as pd, joblib

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
if not os.path.isdir(MODELS):
    MODELS = "models"


def to_seconds(col):
    """Accept numeric seconds, or text like 00:01:12 / 10_56_17 / 1:12 (hh:mm:ss or mm:ss)."""
    if pd.api.types.is_numeric_dtype(col):
        return col.astype(float)
    def conv(v):
        parts = [float(x) for x in str(v).replace("_", ":").split(":")]
        sec = 0.0
        for x in parts:
            sec = sec * 60 + x
        return sec
    return col.map(conv)


def load_head_pose_csv(path):
    """Read Raphael's CSV (frame, timestamp, yaw, pitch, roll, reprojection error).
    Column names are matched by keyword because the exact names are not fixed yet."""
    d = pd.read_csv(path); low = {c: c.lower() for c in d.columns}
    def find(*keys):
        for c, l in low.items():
            if any(k in l for k in keys):
                return c
        return None
    cols = {"timestamp": find("timestamp", "time"), "head_yaw": find("yaw"), "head_pitch": find("pitch"),
            "head_roll": find("roll"), "reproj_error": find("reproj", "error")}
    missing = [k for k in ("timestamp", "head_yaw", "head_pitch") if cols[k] is None]
    if missing:
        raise ValueError(f"head-pose CSV is missing columns for {missing}; found {list(d.columns)}")
    out = d[[c for c in cols.values() if c]].rename(columns={v: k for k, v in cols.items() if v})
    out["timestamp"] = to_seconds(out["timestamp"])
    return out.sort_values("timestamp").reset_index(drop=True)   # NOTE: check units (degrees) and sign of yaw with Raphael


class AttentionDecider:
    def __init__(self, models_dir=MODELS):
        self.rule = joblib.load(os.path.join(models_dir, "attention_rule.joblib"))
        gp = os.path.join(models_dir, "gaze_correction.joblib")
        self.gaze_corr = joblib.load(gp) if os.path.exists(gp) else None
        self.center = None; self.zone_centers = {}

    # -- optional: improve the raw gaze with the learned correction (needs face box info) --
    def correct_gaze(self, yaw, pitch, face_w_rel, face_cx_rel, face_cy_rel):
        if self.gaze_corr is None:
            return yaw, pitch
        feats = dict(pred_gaze_yaw=yaw, pred_gaze_pitch=pitch, face_w_rel=face_w_rel,
                     face_cx_rel=face_cx_rel, face_cy_rel=face_cy_rel)
        x = pd.DataFrame([feats])[self.gaze_corr["features"]].values
        dy, dp = self.gaze_corr["model"].predict(x)[0]
        return yaw + dy, pitch + dp

    # -- decision 1: attentive or not (threshold rule, best method of Part 1) --
    def calibrate_attention(self, samples):
        if len(samples) == 0:
            raise ValueError("No samples for attention calibration - need at least one gaze frame.")
        a = np.asarray(samples, float); self.center = np.median(a, axis=0)

    def attentive(self, yaw, pitch):
        if self.center is None:
            raise RuntimeError("call calibrate_attention() first (student looks at the lesson for ~10 s)")
        return bool(np.hypot(yaw - self.center[0], pitch - self.center[1]) < self.rule["threshold_deg"])

    # -- decision 2: zone (nearest centroid of the student's own calibration) --
    def calibrate_zones(self, zone_samples):
        self.zone_centers = {z: np.median(np.asarray(v, float), axis=0) for z, v in zone_samples.items()}

    def zone(self, yaw, pitch):
        if not self.zone_centers:
            return "unknown (no zone calibration)"
        return min(self.zone_centers, key=lambda z: np.hypot(yaw - self.zone_centers[z][0], pitch - self.zone_centers[z][1]))

    # -- whole session --
    def process_session(self, df, calib_seconds=10, head=None):
        df = df.copy(); df["timestamp"] = to_seconds(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        if head is not None:                                   # attach nearest head pose in time
            df = pd.merge_asof(df, head, on="timestamp", direction="nearest", tolerance=1.0)
        t0 = df.timestamp.iloc[0]
        cal = df[df.timestamp < t0 + calib_seconds]
        if len(cal) == 0:
            raise ValueError(f"No gaze frames found in the first {calib_seconds} seconds for calibration.")
        self.calibrate_attention(cal[["pred_gaze_yaw", "pred_gaze_pitch"]].values)
        df["attentive"] = [self.attentive(y, p) for y, p in zip(df.pred_gaze_yaw, df.pred_gaze_pitch)]
        df["zone"] = [self.zone(y, p) for y, p in zip(df.pred_gaze_yaw, df.pred_gaze_pitch)]
        dt = df["timestamp"].diff().shift(-1).fillna(df["timestamp"].diff().median())
        df["dt"] = dt
        by_zone = df.groupby("zone")["dt"].sum().rename("seconds").reset_index()
        by_zone["share"] = (by_zone["seconds"] / by_zone["seconds"].sum()).round(3)
        summary = by_zone
        score = float((df.attentive * df.dt).sum() / df.dt.sum())      # attention score = share of time attentive
        summary.loc[len(summary)] = ["ATTENTION SCORE (share of time attentive)", df.dt.sum(), round(score, 3)]
        return df, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze", required=True); ap.add_argument("--head"); ap.add_argument("--calib_seconds", type=float, default=10)
    ap.add_argument("--zone_calib", help="csv with columns zone,pred_gaze_yaw,pred_gaze_pitch (a few seconds per zone)")
    a = ap.parse_args()
    dec = AttentionDecider()
    if a.zone_calib:
        zc = pd.read_csv(a.zone_calib)
        dec.calibrate_zones({z: g[["pred_gaze_yaw", "pred_gaze_pitch"]].values for z, g in zc.groupby("zone")})
    head = load_head_pose_csv(a.head) if a.head else None
    dec_df, summary = dec.process_session(pd.read_csv(a.gaze), a.calib_seconds, head)
    dec_df.to_csv("session_decisions.csv", index=False); summary.to_csv("session_summary.csv", index=False)
    print(summary.to_string(index=False))