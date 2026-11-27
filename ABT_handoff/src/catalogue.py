"""Catalogue of every dataset we considered: what it is, access, licence, fit, decision.

Facts checked on each dataset's page or paper (November 2026). Run: python -m src.catalogue -> results/dataset_catalogue.md/.csv
"""
import pandas as pd

from . import config

ROWS = [
    dict(dataset="Mendeley Students Attention v3", setting="online class, front webcam", real="real",
         size="6,244 frames, 37 features", labels="attentive / inattentive", access="open download", licence="CC BY 4.0",
         status="analysed", abt="abt_attention", decision="use: check our attention score; label is rule-like"),
    dict(dataset="MPIIFaceGaze", setting="laptop webcam, everyday use", real="real", size="37,667 images, 15 people",
         labels="3D gaze, head pose", access="open download", licence="CC BY-NC-SA 4.0", status="analysed",
         abt="abt_gaze", decision="use: gaze model test set (2,728 balanced images)"),
    dict(dataset="GESCAM (test subset)", setting="classroom camera, rendered", real="synthetic",
         size="599 frames, 13 people", labels="line of sight, object boxes", access="subset open; full set by email",
         licence="not stated", status="analysed", abt="abt_zone", decision="use: zone mapping and dwell logic; full set requested"),
    dict(dataset="VideoAttentionTarget", setting="TV shows, interviews, films", real="real",
         size="1,331 tracks, 50 shows, 164,541 head boxes", labels="gaze point or out of frame, per frame",
         access="open (Dropbox link in repo)", licence="code MIT; data research use", status="analysed (all 1,331 tracks)",
         abt="abt_vat", decision="use: real-world gaze target and looking-away test; not classroom"),
    dict(dataset="OUC-CGE", setting="real classrooms, front/side/back cameras", real="real",
         size="7,705 clips of 10 s (12 h 50 min), ~33 GB", labels="group engagement high / medium / low",
         access="open on OSF, no approval", licence="CC BY 4.0", status="analysed (36 sample clips)",
         abt="abt_ouc_cge", decision="use: real classroom test of class-level attention; group labels only"),
    dict(dataset="DIPSER (DIPSEER)", setting="real classroom, desk camera per student + room cameras", real="real",
         size="54 students, 9 sessions, 718 GB (5 students of the lecture session downloaded, 5.9 GB)",
         labels="attention 1-5 per second, 9 emotions, 4 experts + self", access="public download on ScienceDB, no application",
         licence="CC BY-NC 4.0", status="analysed (group 1, lecture, subjects 1-5)",
         abt="abt_dipser", decision="use: real-classroom attention labels from a front camera per student"),
    dict(dataset="DAiSEE", setting="online learning, webcam", real="real", size="9,068 clips, 112 users, ~15 GB",
         labels="engagement, boredom, confusion, frustration (4 levels)", access="form, about 1 week",
         licence="research only, no redistribution", status="apply", abt="abt_daisee",
         decision="use: engagement check for our attention score (online, not classroom)"),
    dict(dataset="EYEDIAP", setting="lab, RGB-D, screen and 3D targets", real="real", size="16 people, 94 sessions",
         labels="gaze targets, head pose, static vs moving head", access="EULA signed by permanent staff (lecturer)",
         licence="non-commercial research", status="ask lecturer", abt="(gaze test)",
         decision="optional: head-movement and lighting test for the gaze model"),
    dict(dataset="B2SHARE gaze tracking experiments", setting="head-mounted eye-tracking glasses, dim lab", real="real",
         size="19 people, ~3.5 GB raw video", labels="none (raw eye and scene videos)", access="open",
         licence="not stated", status="excluded", abt="-",
         decision="exclude: eye-camera glasses, no labels, no classroom, does not match a webcam system"),
]


def main():
    t = pd.DataFrame(ROWS)
    t.to_csv(config.RESULTS / "dataset_catalogue.csv", index=False)
    (config.RESULTS / "dataset_catalogue.md").write_text("# Dataset catalogue\n\n" + t.to_markdown(index=False) + "\n")
    print(t[["dataset", "status", "abt", "decision"]].to_markdown(index=False))


if __name__ == "__main__":
    main()
