"""Turn the three public datasets into files our system can use directly.

Outputs (results/refined/):
  mendeley_refined.csv          duplicates and conflicting rows removed, failures flagged, blocks for grouped CV
  mendeley_shared_features.csv  only the signals our own pipeline also produces (for train-on-Mendeley, test-on-ours)
  mendeley_column_map.csv       Mendeley column -> our column
  mpii_eval_subset.csv          balanced L2CS-Net test set: per person x |head yaw| bin; images in data/mpii_eval_images/
  gescam_gaze_zones.csv         one row per student line of sight, mapped to our zones (teacher excluded as looker)
  gescam_fixations.csv          consecutive frames with the same target merged into fixations (for dwell-time tests)
  refine_summary.md

Run: python -m src.refine
"""
import zipfile

import pandas as pd

from . import config, loaders as L

OUT = config.RESULTS / "refined"
MPII_IMAGES_OUT = config.DATA / "mpii_eval_images"
PER_BIN = 60                         # images per person per head-yaw bin (fewer if not available)
YAW_BINS, YAW_LABELS = [0, 10, 20, 30, 180], ["0-10", "10-20", "20-30", ">30"]
N_BLOCKS = 20

# Mendeley column -> name in our per-frame CSV schema
COLUMN_MAP = {
    "face_present": "face_present", "face_conf": "face_conf",
    "head_pitch": "head_pitch", "head_yaw": "head_yaw", "head_roll": "head_roll",
    "gaze_on_screen": "gaze_on_screen", "gaze_direction": "gaze_region",
    "phone_present": "phone_present", "phone_conf": "phone_conf",
    "hand_obj_interaction": "hand_object", "label": "inattentive",
}
SHARED = ["face_present", "face_conf", "head_pitch", "head_yaw", "head_roll",
          "gaze_on_screen", "gaze_region", "phone_present"]


def refine_mendeley(md):
    df = L.load_mendeley()
    feats = [c for g in L.MENDELEY_GROUPS.values() for c in g]
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ["label"])
    conflict = df.groupby(feats, dropna=False)["label"].transform("nunique") > 1
    df = df[~conflict].copy()
    df["detection_failed"] = ((df.gaze_direction == "None") | (df.head_pose == "None") | (df.face_present == 0)).astype(int)
    df["block"] = pd.qcut(df["row_order"], N_BLOCKS, labels=False)
    df.to_csv(OUT / "mendeley_refined.csv", index=False)

    shared = df.rename(columns=COLUMN_MAP)[SHARED + ["detection_failed", "block", "inattentive"]]
    shared.to_csv(OUT / "mendeley_shared_features.csv", index=False)
    pd.Series(COLUMN_MAP, name="our_column").rename_axis("mendeley_column").to_csv(OUT / "mendeley_column_map.csv")
    md += ["## Mendeley", "",
           f"- {n0} rows -> {len(df)} after removing {n0 - len(df)} duplicate/conflicting rows.",
           f"- detection_failed flag set on {df.detection_failed.sum()} rows; block = {N_BLOCKS} contiguous chunks "
           "for grouped cross-validation (never split randomly).",
           f"- Shared-feature table keeps {len(SHARED)} signals our pipeline also outputs: {', '.join(SHARED)}.", ""]


def refine_mpii(md):
    df = L.load_mpii()
    df["abs_head_yaw_bin"] = pd.cut(df.head_yaw.abs(), YAW_BINS, labels=YAW_LABELS, right=False)
    sub = (df.sample(frac=1, random_state=config.RANDOM_STATE)
             .groupby(["participant", "abs_head_yaw_bin"], observed=True).head(PER_BIN)
             .sort_values(["participant", "image"]))
    sub["zip_path"] = "Data/" + sub.participant + "/" + sub.image
    sub["file"] = sub.participant + "_" + sub.image.str.replace("/", "_")
    keep = ["participant", "image", "file", "zip_path", "abs_head_yaw_bin", "gaze_pitch", "gaze_yaw",
            "head_pitch", "head_yaw", "distance_mm"]
    sub[keep].to_csv(OUT / "mpii_eval_subset.csv", index=False)

    MPII_IMAGES_OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(config.MPII_IMAGES_ZIP) as z:
        for r in sub.itertuples():
            target = MPII_IMAGES_OUT / r.file
            if not target.exists():
                target.write_bytes(z.read(r.zip_path))
    counts = sub.groupby("abs_head_yaw_bin", observed=True).agg(images=("image", "size"), people=("participant", "nunique"))
    md += ["## MPIIFaceGaze", "",
           f"- Evaluation subset: {len(sub)} images, up to {PER_BIN} per person per |head yaw| bin, "
           f"extracted to data/mpii_eval_images/.",
           "", counts.to_markdown(), "",
           "- Use it to measure L2CS-Net angular error overall and per head-yaw bin (the head-position experiment).", ""]


def refine_gescam(md):
    b, l = L.load_gescam()
    g = L.gescam_gaze_table(b, l)
    g = g[g.looker.notna() & (g.looker != "person1")].copy()          # students only
    g["zone"] = g.target.map(L.gescam_zone)
    g["target"] = g.target.fillna("(no object)")
    g = g.sort_values(["looker", "frame"])
    g.to_csv(OUT / "gescam_gaze_zones.csv", index=False)

    new_fix = (g.target != g.target.shift()) | (g.looker != g.looker.shift()) | (g.frame.diff() != 1)
    g["fixation_id"] = new_fix.cumsum()
    fx = g.groupby("fixation_id").agg(looker=("looker", "first"), target=("target", "first"), zone=("zone", "first"),
                                      start_frame=("frame", "min"), end_frame=("frame", "max"), frames=("frame", "size"))
    fx.to_csv(OUT / "gescam_fixations.csv", index=False)
    time_share = g.zone.value_counts(normalize=True).reindex(config.ZONES, fill_value=0)
    md += ["## GESCAM", "",
           f"- {len(g)} student lines of sight ({g.looker.nunique()} students; teacher removed as looker).",
           f"- Merged into {len(fx)} fixations, median {fx.frames.median():.0f} frames, longest {fx.frames.max()}.",
           "- Share of student gaze time per zone: " + ", ".join(f"{z} {v:.0%}" for z, v in time_share.items()) + ".",
           "- Use fixations as ground truth for dwell-time logic (zone switching, smoothing), not for training a model.", ""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Refined data", ""]
    refine_mendeley(md)
    refine_mpii(md)
    refine_gescam(md)
    (OUT / "refine_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
