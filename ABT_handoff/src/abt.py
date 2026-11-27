"""Analytics Base Tables (ABTs) for the models in our system, with data quality reports.

One ABT per model, one row per prediction unit, a documented role for every column
(id / group / feature / target / reference), and a continuous + categorical data quality report
(same format as Lab 1 and the "Input analysis" lecture).

  ABT                      unit                       target                  model it trains
  abt_attention            Mendeley frame             inattentive (0/1)       attention classifier
  abt_gaze                 MPIIFaceGaze image         gaze_yaw, gaze_pitch    gaze correction / head-pose experiment
  abt_zone                 GESCAM student gaze line   zone (5 classes)        zone classifier
  abt_vat                  VideoAttentionTarget frame in_frame, gaze point    gaze-target / looking-away (when downloaded)
  abt_ouc_cge              OUC-CGE 10 s classroom clip engagement 0/1/2       class-level attention (when downloaded)
  abt_daisee               DAiSEE 10 s webcam clip    engagement 0-3          attention score check (when access granted)
  abt_dipser               DIPSER student second      attention 1-5           attention classifier (when access granted)

Run: python -m src.abt  ->  results/abt/   (ABTs whose data is missing are skipped and listed)
"""
import numpy as np
import pandas as pd

from . import config, loaders as L

OUT = config.RESULTS / "abt"
GESCAM_W, GESCAM_H = 1920, 1080


# ---------------------------------------------------------------------------
# Data quality reports (Lab 1 format)
# ---------------------------------------------------------------------------
def continuous_quality_report(data, columns):
    n, rows = len(data), []
    for c in columns:
        s = pd.to_numeric(data[c], errors="coerce")
        cnt = int(s.notna().sum())
        rows.append({"Feature": c, "Count": cnt, "% Miss": round((n - cnt) / n * 100, 2), "Card.": s.nunique(),
                     "Min": s.min(), "Q1": s.quantile(.25), "Mean": round(s.mean(), 3), "Median": s.median(),
                     "Q3": s.quantile(.75), "Max": s.max(), "Std. Dev.": round(s.std(), 3)})
    return pd.DataFrame(rows).set_index("Feature")


def categorical_quality_report(data, columns):
    n, rows = len(data), []
    for c in columns:
        s = data[c]
        cnt = int(s.notna().sum())
        vc = s.value_counts()
        m1, f1 = (vc.index[0], int(vc.iloc[0])) if len(vc) else (np.nan, 0)
        m2, f2 = (vc.index[1], int(vc.iloc[1])) if len(vc) > 1 else (np.nan, 0)
        rows.append({"Feature": c, "Count": cnt, "% Miss": round((n - cnt) / n * 100, 2), "Card.": s.nunique(),
                     "Mode": m1, "Mode Freq": f1, "Mode %": round(f1 / cnt * 100, 2) if cnt else 0,
                     "2nd Mode": m2, "2nd Mode Freq": f2, "2nd Mode %": round(f2 / cnt * 100, 2) if cnt else 0})
    return pd.DataFrame(rows).set_index("Feature")


def save_abt(name, df, roles, notes, md):
    """roles: {column: role}; continuous/categorical split decided by dtype."""
    df = df[list(roles)]
    df.to_csv(OUT / f"{name}.csv", index=False)
    pd.Series(roles, name="role").rename_axis("column").to_csv(OUT / f"{name}_columns.csv")
    report_cols = [c for c, r in roles.items() if r in ("feature", "target")]
    cont = [c for c in report_cols if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10]
    cat = [c for c in report_cols if c not in cont]
    dq_c = continuous_quality_report(df, cont) if cont else pd.DataFrame()
    dq_k = categorical_quality_report(df, cat) if cat else pd.DataFrame()
    dq_c.to_csv(OUT / f"{name}_dqr_continuous.csv")
    dq_k.to_csv(OUT / f"{name}_dqr_categorical.csv")
    tgt = [c for c, r in roles.items() if r == "target"]
    md += [f"## {name}", "", f"Rows {len(df):,}; features {sum(r == 'feature' for r in roles.values())}; "
           f"target {', '.join(tgt)}; group column {', '.join(c for c, r in roles.items() if r == 'group') or 'none'}.", ""]
    md += [f"- {x}" for x in notes] + [""]
    for d in (dq_c, dq_k):
        for c in ("Count", "Card.", "Mode Freq", "2nd Mode Freq"):
            if c in d:
                d[c] = d[c].astype(int)
    near_const = [i for i, r in dq_k.iterrows() if r["Mode %"] >= 99] + \
                 [i for i, r in dq_c.iterrows() if r["Std. Dev."] == 0]
    if near_const:
        md += [f"- Near-constant (99%+ one value or zero spread), consider dropping: {', '.join(near_const)}.", ""]
    if len(dq_c):
        md += ["Continuous features:", "", dq_c.astype(object).to_markdown(floatfmt=".3f"), ""]
    if len(dq_k):
        md += ["Categorical features:", "", dq_k.astype(object).to_markdown(floatfmt=".2f"), ""]


# ---------------------------------------------------------------------------
# 1. Attention ABT (Mendeley)
# ---------------------------------------------------------------------------
def abt_attention(md):
    df = pd.read_csv(config.RESULTS / "refined" / "mendeley_refined.csv")
    df["frame_id"] = df["row_order"]
    roles = {"frame_id": "id", "block": "group"}
    for g in ["face", "head_pose", "gaze", "phone", "hands"]:
        for c in L.MENDELEY_GROUPS[g]:
            roles[c] = "feature"
    roles["detection_failed"] = "feature"
    roles["label"] = "target"
    save_abt("abt_attention", df, roles, [
        "Mendeley v3 after removing 3 duplicate or conflicting rows; landmark pixel coordinates dropped (they add nothing, see baselines).",
        "Split with GroupKFold on `block` (20 contiguous chunks), never randomly.",
        "`detection_failed` = no face, or head pose or gaze direction 'None'. Shared-signal version: results/refined/mendeley_shared_features.csv.",
        "Label behaves like a rule (0.918 accuracy with 3 conditions): use to check our score, not as true attention."], md)


# ---------------------------------------------------------------------------
# 2. Gaze ABT (MPIIFaceGaze + our extractor)
# ---------------------------------------------------------------------------
def abt_gaze(md):
    p = config.RESULTS / "extracted" / "mpii_l2cs.csv"
    if not p.exists():
        return "abt_gaze: run `python -m src.extract_features mpii` first"
    sub = pd.read_csv(config.RESULTS / "refined" / "mpii_eval_subset.csv")
    ext = pd.read_csv(p)
    ext = ext[ext.face_present == 1].rename(columns={"head_yaw": "est_head_yaw", "head_pitch": "est_head_pitch",
                                                     "head_roll": "est_head_roll"})
    df = sub.merge(ext, left_on="file", right_on="source")
    df["face_cx_rel"] = (df.x1 + df.x2) / 2 / 1280
    df["face_cy_rel"] = (df.y1 + df.y2) / 2 / 720
    df["distance_cm"] = df["distance_mm"] / 10
    roles = {"file": "id", "participant": "group",
             "pred_gaze_yaw": "feature", "pred_gaze_pitch": "feature",
             "est_head_yaw": "feature", "est_head_pitch": "feature", "est_head_roll": "feature",
             "face_w_rel": "feature", "face_cx_rel": "feature", "face_cy_rel": "feature", "face_conf": "feature",
             "abs_head_yaw_bin": "reference", "head_yaw": "reference", "distance_cm": "reference",
             "gaze_yaw": "target", "gaze_pitch": "target"}
    save_abt("abt_gaze", df, roles, [
        "Features are what our system computes at run time: RetinaFace box, L2CS-style gaze (Gaze360 weights), solvePnP head pose.",
        "Targets are MPIIFaceGaze ground-truth gaze angles. `head_yaw` (dataset head pose) and the bin are for analysis only.",
        "Split by participant (leave-one-person-out). Use for: gaze correction model, with vs without head-pose features."], md)


# ---------------------------------------------------------------------------
# 3. Zone ABT (GESCAM)
# ---------------------------------------------------------------------------
def abt_zone(md):
    p = config.RESULTS / "extracted" / "gescam_headcrop_gaze.csv"
    b, l = L.load_gescam()
    g = L.gescam_gaze_table(b, l)
    g = g[g.looker.notna() & (g.looker != "person1")].copy()
    g["zone"] = g.target.map(L.gescam_zone)
    heads = b[b.label.str.startswith("person")].rename(columns={"label": "looker"})
    g = g.merge(heads[["frame", "looker", "xtl", "ytl", "xbr", "ybr"]], on=["frame", "looker"], how="left")
    g["head_cx_rel"] = (g.xtl + g.xbr) / 2 / GESCAM_W
    g["head_cy_rel"] = (g.ytl + g.ybr) / 2 / GESCAM_H
    g["head_w_rel"] = (g.xbr - g.xtl) / GESCAM_W
    g["head_h_rel"] = (g.ybr - g.ytl) / GESCAM_H
    d = np.stack([g.x1 - g.x0, g.y1 - g.y0], 1)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    g["true_dir_x"], g["true_dir_y"] = d[:, 0], d[:, 1]
    g["true_dir_angle"] = np.degrees(np.arctan2(g.true_dir_y, g.true_dir_x))
    g["line_id"] = np.arange(len(g))
    g["segment"] = g.frame // 60                      # 10 blocks of 60 frames for grouped CV over time
    notes = ["One row per student line of sight (teacher excluded as looker); 12 students, 1 video.",
             "Zone mapping: teacher = person1, notebook = paper/book/pen/ruler, phone = mobile phone, other = students, objects, nothing. No slides examples."]
    roles = {"line_id": "id", "frame": "id", "looker": "group", "segment": "group",
             "head_cx_rel": "feature", "head_cy_rel": "feature", "head_w_rel": "feature", "head_h_rel": "feature"}
    if p.exists():
        pr = pd.read_csv(p)
        g = g.merge(pr[["frame", "looker", "pred_gaze_yaw", "pred_gaze_pitch"]], on=["frame", "looker"], how="inner")
        yaw, pitch = np.radians(g.pred_gaze_yaw), np.radians(g.pred_gaze_pitch)
        # image-plane projection of the 3D gaze direction (camera looks at the person, so x is mirrored)
        cands = {}
        for sx in (1, -1):
            for sy in (1, -1):
                px, py = sx * np.sin(yaw) * np.cos(pitch), sy * np.sin(pitch)
                a = np.degrees(np.arctan2(py, px))
                err = np.abs((a - g.true_dir_angle + 180) % 360 - 180)
                cands[(sx, sy)] = (err.median(), px, py, err)
        (sx, sy), (med, px, py, err) = min(cands.items(), key=lambda kv: kv[1][0])
        g["pred_dir_x"], g["pred_dir_y"] = px, py
        g["pred_dir_angle"] = np.degrees(np.arctan2(py, px))
        g["dir_angle_error"] = err
        roles.update({"pred_gaze_yaw": "feature", "pred_gaze_pitch": "feature", "pred_dir_x": "feature",
                      "pred_dir_y": "feature", "pred_dir_angle": "feature"})
        notes += [f"Sampled every 10th frame (GESCAM states no frame rate, so 1 frame per second cannot be set exactly; one short video); "
                  "gaze predicted on annotated head crops (face detector found only 1-2 of 13 people).",
                  f"Image-plane direction error of predicted vs annotated line of sight: median {med:.1f} deg, "
                  f"mean {err.mean():.1f} deg, within 30 deg for {(err <= 30).mean():.0%} of lines.",
                  "`true_dir_*` columns are the annotated direction: reference only, an upper bound for the zone classifier."]
    roles.update({"true_dir_x": "reference", "true_dir_y": "reference", "true_dir_angle": "reference",
                  "target": "reference", "zone": "target"})
    save_abt("abt_zone", g, roles, notes, md)


# ---------------------------------------------------------------------------
# 4-7. Video datasets (built from `python -m src.extract_features video ...` output)
# ---------------------------------------------------------------------------
def clip_aggregates(frames):
    """Per-clip features from per-frame, per-face rows of extract_features."""
    f = frames.copy()
    faces = f[f.face_present == 1]
    per_frame = f.groupby(["source", "frame"]).agg(n_faces=("face_present", "sum")).reset_index()
    agg = per_frame.groupby("source").agg(frames=("frame", "nunique"), mean_faces=("n_faces", "mean"),
                                          face_present_share=("n_faces", lambda s: (s > 0).mean()))
    if len(faces):
        fa = faces.assign(looking_forward=(faces.pred_gaze_yaw.abs() < 15) & (faces.pred_gaze_pitch.abs() < 15),
                          looking_down=faces.pred_gaze_pitch < -20,
                          head_turned=faces.head_yaw.abs() > 30)
        agg = agg.join(fa.groupby("source").agg(
            gaze_yaw_mean=("pred_gaze_yaw", "mean"), gaze_yaw_std=("pred_gaze_yaw", "std"),
            gaze_pitch_mean=("pred_gaze_pitch", "mean"), gaze_pitch_std=("pred_gaze_pitch", "std"),
            head_yaw_abs_mean=("head_yaw", lambda s: s.abs().mean()), head_pitch_mean=("head_pitch", "mean"),
            looking_forward_share=("looking_forward", "mean"), looking_down_share=("looking_down", "mean"),
            head_turned_share=("head_turned", "mean"), face_size_mean=("face_w_rel", "mean"),
            face_conf_mean=("face_conf", "mean")))
    return agg.reset_index()


CLIP_FEATURES = ["frames", "mean_faces", "face_present_share", "gaze_yaw_mean", "gaze_yaw_std", "gaze_pitch_mean",
                 "gaze_pitch_std", "head_yaw_abs_mean", "head_pitch_mean", "looking_forward_share",
                 "looking_down_share", "head_turned_share", "face_size_mean", "face_conf_mean"]


def abt_ouc_cge(md):
    p = config.RESULTS / "extracted" / "ouc_cge_frames.csv"
    if not p.exists():
        return ("abt_ouc_cge: download OUC-CGE (start with the 3 sample zips), unzip into data/ouc_cge/, then "
                "`python -m src.extract_features video data/ouc_cge results/extracted/ouc_cge_frames.csv`")
    agg = clip_aggregates(pd.read_csv(p))
    lvl = agg.source.str.split("/").str[0].str.lower().map({"high": 2, "mid": 1, "medium": 1, "low": 0})
    agg["engagement"] = lvl
    agg["clip"] = agg.source                          # no recording id in the file names: each clip is its own group
    feats = [c for c in CLIP_FEATURES if c in agg and c != "frames"]
    roles = {"source": "id", "clip": "group", **{c: "feature" for c in feats}, "frames": "reference", "engagement": "target"}
    by = agg.groupby("engagement")[["mean_faces", "looking_forward_share", "looking_down_share", "face_size_mean"]].mean().round(3)
    save_abt("abt_ouc_cge", agg, roles, [
        "One row per real-classroom clip (OUC-CGE samples: 12 high, 12 medium, 12 low); faces of all visible students pooled; 1 frame per second.",
        "Engagement is a group label (2 high, 1 medium, 0 low) from the folder name.",
        "Shortcut in the samples: every high clip is 1092 px wide, low and medium 1920 px; only low clips are not 30 fps and they are about half as long. "
        "Frames are resized to 1092 px before detection and clip length (`frames`) is not a feature.",
        "36 clips from different camera set-ups per class: use to test the pipeline, not to report accuracy. Use the full dataset for that.",
        "Class means: " + "; ".join(f"{int(k)}: " + ", ".join(f"{c} {v}" for c, v in r.items()) for k, r in by.iterrows())], md)


def abt_daisee(md):
    p = config.RESULTS / "extracted" / "daisee_frames.csv"
    lab = config.DATA / "daisee" / "Labels" / "AllLabels.csv"
    if not (p.exists() and lab.exists()):
        return "abt_daisee: request access (form, ~1 week), put DAiSEE in data/daisee/, run extract_features video on data/daisee/DataSet (1 frame per second)"
    agg = clip_aggregates(pd.read_csv(p))
    agg["ClipID"] = agg.source.str.split("/").str[-1]
    labels = pd.read_csv(lab)
    labels.columns = labels.columns.str.strip()
    df = agg.merge(labels, on="ClipID")
    df["user"] = df.ClipID.str[:6]
    roles = {"ClipID": "id", "user": "group", **{c: "feature" for c in CLIP_FEATURES if c in df}, "Engagement": "target",
             "Boredom": "reference", "Confusion": "reference", "Frustration": "reference"}
    save_abt("abt_daisee", df, roles, ["One row per 10 s online-learning webcam clip, features from 1 frame per second; split by user."], md)


def abt_vat(md):
    p = config.RESULTS / "extracted" / "vat_headcrop_gaze.csv"
    if not p.exists():
        return ("abt_vat: put VideoAttentionTarget in data/videoattentiontarget/ (or the zip in data/), then "
                "`python -m src.vat_gaze` (gaze on annotated head crops, 1 frame per second)")
    df = pd.read_csv(p)
    df["in_frame"] = (df.gaze_x >= 0).astype(int)
    roles = {"image": "id", "show": "group", "clip": "group", "head_cx_rel": "feature", "head_cy_rel": "feature",
             "head_w_rel": "feature", "head_h_rel": "feature", "pred_gaze_yaw": "feature", "pred_gaze_pitch": "feature",
             "in_frame": "target", "gaze_x_rel": "target", "gaze_y_rel": "target", "split": "reference"}
    save_abt("abt_vat", df, roles, ["One row per annotated head, 1 frame per second; split by show (official train/test)."], md)


def abt_dipser(md):
    p = config.RESULTS / "extracted" / "dipser_frames.csv"
    if not p.exists():
        return ("abt_dipser: put DIPSER subject zips in data/dipser/<group>/<experiment>/ "
                "(public on ScienceDB, doi:10.57760/sciencedb.11541), then `python -m src.dipser`")
    df = pd.read_csv(p)
    experts = [c for c in df.columns if c.startswith("att_labeler_")]
    df["attention"] = df[experts].median(axis=1).round().astype("Int64")
    df["attention_expert_mean"] = df[experts].mean(axis=1)
    df["expert_disagreement"] = df[experts].std(axis=1)
    df["row_id"] = df.subject_id + "/" + df.second
    feats = ["face_present", "face_conf", "face_w_rel", "face_cx_rel", "face_cy_rel",
             "pred_gaze_yaw", "pred_gaze_pitch", "head_yaw", "head_pitch", "head_roll"]
    roles = {"row_id": "id", "second": "id", "subject_id": "group", **{c: "feature" for c in feats},
             "attention": "target", "attention_expert_mean": "reference", "expert_disagreement": "reference",
             "att_self": "reference", **{c: "reference" for c in experts},
             "ds_head_yaw": "reference", "ds_head_pitch": "reference", "ds_head_roll": "reference"}
    dist = {int(k): int(v) for k, v in df.attention.value_counts().sort_index().items()}
    save_abt("abt_dipser", df, roles, [
        f"One row per student per second (1 frame per second from the ~9 fps desk camera); {df.subject_id.nunique()} student(s) so far: "
        + ", ".join(sorted(df.subject_id.unique())) + ".",
        "Target `attention` = median of the 4 expert annotators (1-5), each carried forward from their last change. "
        f"Distribution: {dist}. Self-report (`att_self`) and each expert are kept as reference.",
        "Features are our own pipeline (RetinaFace, L2CS-style gaze, head pose). The dataset's own head pose (`ds_*`) is reference only. "
        "DIPSER's age, gender and race estimates are not used.",
        "Split by `subject_id` (a student never in both train and test). Licence CC BY-NC 4.0."], md)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Analytics Base Tables", "",
          "Roles: id (never a feature), group (use for GroupKFold), feature, target, reference (analysis only, not a feature).", ""]
    skipped = []
    for fn in [abt_attention, abt_gaze, abt_zone, abt_vat, abt_ouc_cge, abt_daisee, abt_dipser]:
        r = fn(md)
        if isinstance(r, str):
            skipped.append(r)
    md += ["## Not built yet", ""] + [f"- {s}" for s in skipped]
    (OUT / "abt_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
