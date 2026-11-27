"""Dataset comparison table: size, labels, balance, people, features, duplicates, conflicts.

Run: python -m src.survey   ->  results/survey.md, results/survey.csv
"""
import pandas as pd

from . import config, loaders as L


def mendeley_summary(df):
    feats = [c for c in df.columns if c not in ("label", "row_order")]
    dup_rows = int(df.duplicated(subset=feats + ["label"]).sum())
    conflicts = int((df.groupby(feats, dropna=False)["label"].nunique() > 1).sum())
    runs = int((df["label"] != df["label"].shift()).sum())
    return {
        "type": "tabular features from webcam video (online class)",
        "viewpoint": "front webcam, one student",
        "samples": len(df),
        "people / sessions": "not stated",
        "label": "attentive (0) / inattentive (1)",
        "label balance": f"{(df.label == 0).sum()} / {(df.label == 1).sum()}",
        "features": f"{len(feats)} ({', '.join(f'{g} {len(c)}' for g, c in L.MENDELEY_GROUPS.items())})",
        "raw images": "no",
        "missing values": int(df.isna().sum().sum()),
        "detection failures ('None')": f"gaze_direction {int((df.gaze_direction == 'None').sum())}, "
                                         f"head_pose {int((df.head_pose == 'None').sum())}",
        "duplicate rows": dup_rows,
        "feature sets with conflicting labels": conflicts,
        "label runs in file order": f"{runs} (rows look like consecutive frames)",
        "licence": "CC BY 4.0",
    }


def mpii_summary(df):
    return {
        "type": "real face images from a laptop webcam (everyday use, ~3 months)",
        "viewpoint": "front webcam, one person",
        "samples": len(df),
        "people / sessions": f"{df.participant.nunique()} people, {df.groupby('participant').day.nunique().sum()} person-days of recording",
        "label": "3D gaze vector (pitch/yaw), head pose, 6 landmarks",
        "label balance": f"{df.groupby('participant').size().min()}-{df.groupby('participant').size().max()} images per person",
        "features": "image + 27 annotation values",
        "raw images": "yes (face region only)",
        "missing values": int(df.isna().sum().sum()),
        "detection failures ('None')": "n/a",
        "duplicate rows": int(df.duplicated(subset=["participant", "image"]).sum()),
        "feature sets with conflicting labels": "n/a",
        "label runs in file order": "n/a",
        "gaze range (pitch, yaw)": f"{df.gaze_pitch.min():.0f} to {df.gaze_pitch.max():.0f} deg, "
                                    f"{df.gaze_yaw.min():.0f} to {df.gaze_yaw.max():.0f} deg",
        "head yaw range (5-95%)": f"{df.head_yaw.quantile(.05):.0f} to {df.head_yaw.quantile(.95):.0f} deg",
        "licence": "CC BY-NC-SA 4.0",
    }


def gescam_summary(boxes, gaze):
    objs = boxes[~boxes.label.str.startswith("person")].label.unique()
    return {
        "type": "synthetic (rendered) classroom video, test subset",
        "viewpoint": "classroom camera, many people",
        "samples": f"{boxes.frame.nunique()} frames, {len(gaze)} gaze lines",
        "people / sessions": f"{boxes[boxes.label.str.startswith('person')].label.nunique()} people, 1 video",
        "label": "line of sight per person + boxes for people and objects",
        "label balance": f"{gaze.target.isna().mean():.1%} of gaze lines end on no labelled object",
        "features": f"{len(objs)} object classes: {', '.join(sorted(objs))}",
        "raw images": "yes (1920x1080 PNG)",
        "missing values": "n/a",
        "detection failures ('None')": "n/a",
        "duplicate rows": "n/a",
        "feature sets with conflicting labels": "n/a",
        "label runs in file order": "n/a (interpolated tracks)",
        "licence": "not stated (website CC BY-SA 4.0); full set on request",
    }


def main():
    config.RESULTS.mkdir(exist_ok=True)
    m = L.load_mendeley()
    p = L.load_mpii()
    b, l = L.load_gescam()
    g = L.gescam_gaze_table(b, l)
    t = pd.DataFrame({"Mendeley Students Attention (v3)": mendeley_summary(m),
                      "MPIIFaceGaze": mpii_summary(p),
                      "GESCAM (test subset)": gescam_summary(b, g)})
    t.to_csv(config.RESULTS / "survey.csv")
    (config.RESULTS / "survey.md").write_text("# Dataset survey\n\n" + t.fillna("").to_markdown() + "\n")
    print(t.fillna("").to_markdown())


if __name__ == "__main__":
    main()
