"""Exploratory analysis for all three datasets.

Run: python -m src.eda  ->  results/eda/
"""
import io
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import config, loaders as L

OUT = config.RESULTS / "eda"
YAW_BINS = [0, 10, 20, 30, 180]
YAW_LABELS = ["0-10", "10-20", "20-30", ">30"]


def angle_between(pa, ya, pb, yb):
    """Angle in degrees between two (pitch, yaw) directions."""
    def vec(p, y):
        p, y = np.radians(p), np.radians(y)
        return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], 1)
    a, b = vec(np.asarray(pa), np.asarray(ya)), vec(np.asarray(pb), np.asarray(yb))
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def head_as_gaze_baselines(df):
    """How well does head direction alone predict gaze? Compared with predicting nothing but a person's average."""
    pp = df.groupby("participant")
    off_p = pp.gaze_pitch.transform("mean") - pp.head_pitch.transform("mean")
    off_y = pp.gaze_yaw.transform("mean") - pp.head_yaw.transform("mean")
    rows = {
        "head direction, raw": angle_between(df.head_pitch, df.head_yaw, df.gaze_pitch, df.gaze_yaw),
        "head direction, one global offset": angle_between(df.head_pitch + (df.gaze_pitch - df.head_pitch).mean(),
                                                           df.head_yaw + (df.gaze_yaw - df.head_yaw).mean(),
                                                           df.gaze_pitch, df.gaze_yaw),
        "head direction, per-person offset (calibration)": angle_between(df.head_pitch + off_p, df.head_yaw + off_y,
                                                                         df.gaze_pitch, df.gaze_yaw),
        "no input: each person's average gaze": angle_between(pp.gaze_pitch.transform("mean"), pp.gaze_yaw.transform("mean"),
                                                              df.gaze_pitch, df.gaze_yaw),
    }
    t = pd.DataFrame({"median_error_deg": {k: np.median(v) for k, v in rows.items()},
                      "mean_error_deg": {k: np.mean(v) for k, v in rows.items()}})
    t.loc["L2CS-Net (paper, MPIIFaceGaze leave-one-out)"] = [np.nan, 3.92]
    return t


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def mendeley(df, md):
    rate = lambda col: df.groupby(col)["label"].agg(rows="size", inattentive_share="mean")
    tabs = {c: rate(c) for c in ["gaze_direction", "head_pose", "gaze_on_screen", "phone_present",
                                  "hand_obj_interaction", "face_present"]}
    for c, t in tabs.items():
        t.to_csv(OUT / f"mendeley_inattentive_by_{c}.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c in zip(axes, ["gaze_direction", "head_pose", "gaze_on_screen"]):
        t = tabs[c].sort_values("inattentive_share")
        ax.barh(t.index.astype(str), t["inattentive_share"], color="#c0504d")
        for i, (r, s) in enumerate(zip(t["rows"], t["inattentive_share"])):
            ax.text(s + 0.01, i, f"n={r}", va="center", fontsize=8)
        ax.set_xlim(0, 1.15); ax.set_title(f"Inattentive share by {c}"); ax.set_xlabel("share labelled inattentive")
    save(fig, "mendeley_label_by_category.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, c in zip(axes, ["head_yaw", "head_pitch", "gazePoint_x"]):
        for lab, col in [(0, "#4f81bd"), (1, "#c0504d")]:
            ax.hist(df.loc[df.label == lab, c], bins=40, alpha=.6, color=col,
                    label="attentive" if lab == 0 else "inattentive")
        ax.set_title(c); ax.legend(fontsize=8)
    save(fig, "mendeley_numeric_by_label.png")

    runs = (df["label"] != df["label"].shift()).cumsum()
    run_len = df.groupby(runs).size()
    md += ["## Mendeley Students Attention (v3)", "",
           f"- Rows {len(df)}; label runs in file order {runs.max()}, median run length {run_len.median():.0f} rows, longest {run_len.max()}.",
           f"- Failed gaze detection ('None'): {(df.gaze_direction == 'None').sum()} rows, "
           f"{tabs['gaze_direction'].loc['None', 'inattentive_share']:.0%} of them labelled inattentive.",
           f"- gaze_on_screen = 0: {tabs['gaze_on_screen'].loc[0, 'inattentive_share']:.0%} inattentive; "
           f"gaze_on_screen = 1: {1 - tabs['gaze_on_screen'].loc[1, 'inattentive_share']:.0%} attentive.",
           f"- phone_present = 1: {tabs['phone_present'].loc[1, 'inattentive_share']:.0%} inattentive "
           f"({tabs['phone_present'].loc[1, 'rows']} rows).", ""]


# ---------------------------------------------------------------------------
def mpii(df, md):
    df = df.copy()
    df["abs_head_yaw_bin"] = pd.cut(df.head_yaw.abs(), YAW_BINS, labels=YAW_LABELS, right=False)
    per_p = df.groupby("participant").agg(images=("image", "size"), days=("day", "nunique"),
                                          head_yaw_sd=("head_yaw", "std"), gaze_yaw_sd=("gaze_yaw", "std"),
                                          head_gaze_angle_median=("head_gaze_angle", "median"))
    per_p.to_csv(OUT / "mpii_per_participant.csv")
    bins = df.groupby("abs_head_yaw_bin", observed=False).agg(
        images=("image", "size"), participants=("participant", "nunique"),
        head_as_gaze_error_median=("head_gaze_angle", "median"),
        head_as_gaze_error_mean=("head_gaze_angle", "mean"))
    bins.to_csv(OUT / "mpii_head_yaw_bins.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist2d(df.gaze_yaw, df.gaze_pitch, bins=60, cmap="Blues"); axes[0].set_title("Gaze direction (deg)")
    axes[0].set_xlabel("yaw"); axes[0].set_ylabel("pitch")
    axes[1].hist2d(df.head_yaw.clip(-60, 60), df.head_pitch.clip(-60, 60), bins=60, cmap="Oranges")
    axes[1].set_title("Head direction (deg)"); axes[1].set_xlabel("yaw"); axes[1].set_ylabel("pitch")
    axes[2].hist(df.head_gaze_angle, bins=60, color="#7f7f7f")
    axes[2].axvline(df.head_gaze_angle.median(), color="k", ls="--")
    axes[2].set_title(f"Head direction vs gaze: median {df.head_gaze_angle.median():.1f} deg")
    axes[2].set_xlabel("angle between head and gaze (deg)")
    save(fig, "mpii_gaze_head.png")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins["images"].plot.bar(ax=ax, color="#4f81bd"); ax.set_title("MPIIFaceGaze images per |head yaw| bin")
    ax.set_xlabel("|head yaw| (deg)"); ax.set_ylabel("images")
    for i, v in enumerate(bins["images"]):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    save(fig, "mpii_head_yaw_bins.png")

    base = head_as_gaze_baselines(df)
    base.to_csv(OUT / "mpii_head_as_gaze_baselines.csv")

    md += ["## MPIIFaceGaze", "",
           f"- {len(df)} images, {df.participant.nunique()} people ({per_p.images.min()}-{per_p.images.max()} each), "
           f"camera distance median {df.distance_mm.median() / 10:.0f} cm.",
           f"- Gaze range: pitch {df.gaze_pitch.quantile(.05):.0f} to {df.gaze_pitch.quantile(.95):.0f} deg, "
           f"yaw {df.gaze_yaw.quantile(.05):.0f} to {df.gaze_yaw.quantile(.95):.0f} deg (5-95%): a laptop screen.",
           f"- Head yaw is mostly small: {(df.head_yaw.abs() < 10).mean():.0%} of images within 10 deg, "
           f"{(df.head_yaw.abs() >= 30).mean():.1%} at 30 deg or more.",
           f"- Head direction as a stand-in for gaze is off by a median {df.head_gaze_angle.median():.1f} deg "
           f"(mean {df.head_gaze_angle.mean():.1f}); correlation head vs gaze yaw {np.corrcoef(df.head_yaw, df.gaze_yaw)[0, 1]:.2f}.",
           "- The raw head-gaze angle includes a fixed offset of the 6-point face model (head pitch sits about 25 deg above gaze).",
           "  Even after removing it per person, head direction is worse than just predicting each person's average gaze:",
           "", base.to_markdown(floatfmt=".1f"), "",
           "Images per |head yaw| bin (raw head-as-gaze error):", "",
           bins.to_markdown(floatfmt=".1f"), ""]


# ---------------------------------------------------------------------------
def gescam(boxes, lines, gaze, md):
    gaze = gaze.copy()
    gaze["zone"] = gaze.target.map(L.gescam_zone)
    zone = gaze.zone.value_counts().reindex(config.ZONES, fill_value=0)
    tgt = gaze.target.fillna("(no object)").value_counts()
    tgt.to_csv(OUT / "gescam_targets.csv", header=["gaze_lines"])
    per_looker = pd.crosstab(gaze.looker, gaze.zone, normalize="index").reindex(columns=config.ZONES, fill_value=0)
    per_looker.to_csv(OUT / "gescam_zone_share_per_person.csv")

    # how often does a person\'s target change between frames? (interpolated tracks -> long runs)
    g = gaze.dropna(subset=["looker"]).sort_values(["looker", "frame"])
    changes = g.groupby("looker")["target"].apply(lambda s: (s.fillna("-") != s.fillna("-").shift()).sum())
    lines_per_frame = lines.groupby("frame").size()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    tgt.plot.barh(ax=axes[0], color="#9bbb59"); axes[0].invert_yaxis(); axes[0].set_title("GESCAM gaze targets (lines of sight)")
    zone.plot.bar(ax=axes[1], color="#8064a2"); axes[1].set_title("Mapped to our zones"); axes[1].set_ylabel("gaze lines")
    save(fig, "gescam_targets_zones.png")

    # one annotated frame
    frame = 100
    with zipfile.ZipFile(config.GESCAM_ZIP) as z:
        img = Image.open(io.BytesIO(z.read(f"task_classroom_11_video-01_final/images/frame_{frame:06d}.PNG"))).convert("RGB")
    d = ImageDraw.Draw(img)
    for b in boxes[boxes.frame == frame].itertuples():
        col = (255, 200, 0) if b.label.startswith("person") else (0, 200, 255)
        d.rectangle([b.xtl, b.ytl, b.xbr, b.ybr], outline=col, width=3)
    for ln in lines[lines.frame == frame].itertuples():
        d.line([ln.x0, ln.y0, ln.x1, ln.y1], fill=(255, 40, 40), width=4)
    img.resize((960, 540)).save(OUT / "gescam_frame_example.png")

    md += ["## GESCAM (test subset)", "",
           f"- One rendered video: {boxes.frame.nunique()} frames, "
           f"{boxes[boxes.label.str.startswith('person')].label.nunique()} people, "
           f"{len(lines)} lines of sight ({lines_per_frame.mean():.1f} per frame).",
           f"- Lines ending on no labelled object: {gaze.target.isna().mean():.1%}.",
           f"- Our zones: " + ", ".join(f"{z} {n} ({n / len(gaze):.0%})" for z, n in zone.items()) + ".",
           "- No screen, board or computer box exists in this video, so the 'slides' zone has no examples.",
           f"- Targets change only {int(changes.sum())} times across all {len(changes)} people and {boxes.frame.nunique()} frames "
           f"(tracks are interpolated), so the effective number of independent samples is about {int(changes.sum())}, not {len(gaze)}.",
           ""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Exploratory analysis summary", ""]
    mendeley(L.load_mendeley(), md)
    mpii(L.load_mpii(), md)
    b, l = L.load_gescam()
    gescam(b, l, L.gescam_gaze_table(b, l), md)
    (OUT / "eda_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
