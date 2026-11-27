"""Paths and settings shared by all scripts.

Edit the paths below if your data lives somewhere else.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# --- Mendeley Students Attention Detection, v3 (CC BY 4.0) ------------------
MENDELEY_CSV = DATA / "mendeley_attention" / "attention_detection_dataset_v3.csv"

# --- MPIIFaceGaze (CC BY-NC-SA 4.0) -----------------------------------------
# Outer DaRUS zip -> MPIIFaceGaze/Data.zip. Annotations are extracted to data/mpiifacegaze/Data/pXX/pXX.txt,
# images stay inside Data.zip (read on demand).
MPII_DIR = DATA / "mpiifacegaze"
MPII_ANNOT = MPII_DIR / "Data"
MPII_IMAGES_ZIP = MPII_DIR / "MPIIFaceGaze" / "Data.zip"

# --- GESCAM test subset (Mendeley, doi:10.17632/76s5pymmp3.1) ----------------
GESCAM_DIR = DATA / "gescam_subset"
GESCAM_ZIP = GESCAM_DIR / "test_subset.zip"
GESCAM_XML = GESCAM_DIR / "task_classroom_11_video-01_final" / "annotations.xml"

# --- Our attention zones ----------------------------------------------------
ZONES = ["slides", "teacher", "notebook", "phone", "other"]

# --- General ----------------------------------------------------------------
RANDOM_STATE = 42
