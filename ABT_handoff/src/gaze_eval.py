"""Evaluate the gaze model (L2CS-Net architecture, Gaze360 weights) on the MPIIFaceGaze evaluation subset.

Cross-dataset: the model never saw MPIIFaceGaze. Reports angular error overall, per |head yaw| bin,
per person, and after a per-person offset (what our 10-second calibration would do, estimated
from a held-out 20% of each person's images).

Run after `python -m src.extract_features mpii`:  python -m src.gaze_eval  ->  results/gaze_eval/
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

OUT = config.RESULTS / "gaze_eval"
ORDER = ["0-10", "10-20", "20-30", ">30"]


def vec(p, y):
    p, y = np.radians(np.asarray(p, float)), np.radians(np.asarray(y, float))
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], 1)


def ang(p1, y1, p2, y2):
    return np.degrees(np.arccos(np.clip((vec(p1, y1) * vec(p2, y2)).sum(1), -1, 1)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.read_csv(config.RESULTS / "refined" / "mpii_eval_subset.csv")
    ext = pd.read_csv(config.RESULTS / "extracted" / "mpii_l2cs.csv")
    m = sub.merge(ext[ext.face_present == 1].drop(columns=["head_yaw", "head_pitch"]), left_on="file", right_on="source")
    m["err_raw"] = ang(m.pred_gaze_pitch, m.pred_gaze_yaw, m.gaze_pitch, m.gaze_yaw)

    # per-person offset from a calibration split (20%), evaluated on the other 80%
    rng = np.random.default_rng(config.RANDOM_STATE)
    m["calib"] = rng.random(len(m)) < 0.2
    off = (m[m.calib].assign(dp=lambda d: d.gaze_pitch - d.pred_gaze_pitch, dy=lambda d: d.gaze_yaw - d.pred_gaze_yaw)
             .groupby("participant")[["dp", "dy"]].mean())
    m = m.join(off, on="participant")
    m["err_calibrated"] = ang(m.pred_gaze_pitch + m.dp, m.pred_gaze_yaw + m.dy, m.gaze_pitch, m.gaze_yaw)
    test = m[~m.calib]

    summ = pd.DataFrame({
        "images": [len(m), len(test)],
        "mean_error_deg": [m.err_raw.mean(), test.err_calibrated.mean()],
        "median_error_deg": [m.err_raw.median(), test.err_calibrated.median()],
    }, index=["no calibration (all images)", "per-person offset (held-out 80%)"])
    bias = f"Mean bias (true - predicted): pitch {(m.gaze_pitch - m.pred_gaze_pitch).mean():.2f} deg, yaw {(m.gaze_yaw - m.pred_gaze_yaw).mean():.2f} deg."
    summ.to_csv(OUT / "summary.csv")

    by_bin = (test.groupby("abs_head_yaw_bin").agg(images=("file", "size"), people=("participant", "nunique"),
                                                   raw_mean=("err_raw", "mean"), calibrated_mean=("err_calibrated", "mean"),
                                                   calibrated_median=("err_calibrated", "median")).reindex(ORDER))
    by_bin.to_csv(OUT / "by_head_yaw_bin.csv")
    by_person = test.groupby("participant").agg(raw_mean=("err_raw", "mean"), calibrated_mean=("err_calibrated", "mean"))
    by_person.to_csv(OUT / "by_person.csv")
    m[["file", "participant", "abs_head_yaw_bin", "gaze_pitch", "gaze_yaw", "pred_gaze_pitch", "pred_gaze_yaw",
       "err_raw", "err_calibrated", "calib"]].to_csv(OUT / "per_image.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(ORDER))
    axes[0].bar(x - 0.2, by_bin.raw_mean, 0.4, label="no calibration", color="#c0504d")
    axes[0].bar(x + 0.2, by_bin.calibrated_mean, 0.4, label="per-person offset", color="#4f81bd")
    axes[0].set_xticks(x, ORDER); axes[0].set_xlabel("|head yaw| (deg)"); axes[0].set_ylabel("mean angular error (deg)")
    axes[0].set_title("Gaze error by head turn"); axes[0].legend()
    axes[1].scatter(m.gaze_yaw, m.pred_gaze_yaw, s=3, alpha=.3); axes[1].plot([-40, 40], [-40, 40], "k--", lw=1)
    axes[1].set_xlabel("true yaw (deg)"); axes[1].set_ylabel("predicted yaw (deg)"); axes[1].set_title("Yaw: predicted vs true")
    fig.tight_layout(); fig.savefig(OUT / "gaze_error.png", dpi=130); plt.close(fig)

    md = ["# Gaze model on MPIIFaceGaze (cross-dataset)", "",
          "Model: L2CS-Net architecture, ResNet-50, trained on Gaze360 only (yakhyo/gaze-estimation ONNX). Faces: RetinaFace.",
          f"Faces found: {len(m)}/{len(sub)}.", "", summ.to_markdown(floatfmt=".2f"), "", bias, "",
          "## By |head yaw| bin (held-out images)", "", by_bin.to_markdown(floatfmt=".2f"), "",
          "## By person (held-out images)", "", by_person.to_markdown(floatfmt=".2f"), "",
          f"Correlation predicted vs true: yaw {np.corrcoef(m.pred_gaze_yaw, m.gaze_yaw)[0, 1]:.2f}, "
          f"pitch {np.corrcoef(m.pred_gaze_pitch, m.gaze_pitch)[0, 1]:.2f}.",
          "For reference: L2CS-Net paper 3.92 deg (trained and tested on MPIIFaceGaze, leave-one-person-out)."]
    (OUT / "gaze_eval_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
