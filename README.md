# Engineering Project: Smart Classroom Attention Analyzer (Rahul side)

Dataset analysis and refinement for Group 1, Topic 1 (P170M109, KTU). Same structure as the thesis analysis repo: one script per question, all outputs in `results/`.

## Setup

```bash
cd EngineeringProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data layout

The `data/` folder is ignored by Git:

```
data/
  mpii/  # not used directly
  mpii_facegaze/
    Data.zip (images, read on demand)
    Data/pXX/pXX.txt + Calibration/ (annotations, extracted)
  gescam_subset/
    test_subset.zip
    task_classroom_11_video-01_final/annotations.xml (extracted)
  mpii_eval_images/
    written by src.refine
```

The ABT files are placed in `results/abt/`:

- `abt_dipser.csv` – attention classifier (attentive vs less attentive)  
- `abt_zone.csv` – zone classifier (notebook, other, phone, teacher)  
- `abt_gaze.csv` – gaze correction model (gaze yaw, pitch)

Each ABT has a `<name>_columns.csv` (role of each column) and a `<name>_dqr_continuous.csv` / `<name>_dqr_categorical.csv` (data‑quality report).

## Models

`models/attention_rule.joblib` – threshold rule for attentive vs less attentive  
`models/gaze_correction.joblib` – gaze correction model (random forest)  
`models/zone_classifier_baseline.pkl` – baseline zone classifier  
`models/zone_classifier_calibrated.pkl` – calibrated zone classifier  

All models are saved as joblib files and loaded by `attention_runtime.py`.

## Run

```bash
# 1. Train attention classifier on ABT dipser
python src/rahul_pipeline.py part1_dipser

# 2. Train zone classifier on ABT zone
python src/rahul_pipeline.py part2_zone

# 3. Train gaze correction model on ABT gaze
python src/rahul_pipeline.py gaze

# 4. Run all steps at once
python src/rahul_pipeline.py all

# 5. Run the live decision layer on a student session
python src/attention_runtime.py --gaze session.csv --head head_pose.csv --calib_seconds 10
```

All CSV/JSON results are written to `results/rahul/` and the trained models to `models/`.

## ABTs

| ABT | Unit | Target | Group (split by) | Trains |
|-----|------|--------|------------------|--------|
| abt_dipser | Mendeley frame | inattentive | subject_id | attention classifier |
| abt_zone | GESCAM student gaze line | zone | looker / segment | zone classifier |
| abt_gaze | MPIIFaceGaze image | gaze yaw, pitch | participant | gaze correction, head‑pose experiment |
| abt_vat | VideoAttentionTarget head per frame | in frame, gaze point | show | looking‑away, gaze target |
| abt_ouc_cge | OUC‑CGE 10 s clip | engagement 0‑2 | folder | class‑level attention |
| abt_daisee | DAiSEE 10 s clip | engagement 0‑3 | user | attention score check |
| abt_dipser (real classroom) | DIPSER student second (1 fps) | attention (expert median; 2 or 3 in lecture) | subject_id | attention classifier, real classroom |

Each ABT has a `<name>_columns.csv` (column role) and a `<name>_dqr_continuous.csv` / `<name>_dqr_categorical.csv` (data‑quality report).

## What each script does

- **src/rahul_pipeline.py** – runs the full pipeline: part 1 (attention classifier), part 2 (zone classifier), part 8 (gaze correction) and runs grouped leave‑one‑student‑out cross‑validation for all models. Outputs CSV tables, PNG plots and joblib model files.
- **src/attention_runtime.py** – live decision layer (step 9). Takes a session CSV (timestamp, pred_gaze_yaw, pred_gaze_pitch) and optionally a head‑pose CSV, calibrates the attention rule and zones, computes attentive and zone decisions per frame, aggregates time per zone and writes `session_decisions.csv` and `session_summary.csv`.
- **src/head_pose.py** – extracts head pose (yaw, pitch, roll, reprojection error) from video frames using MediaPipe Face Landmarker + `cv2.solvePnP`. Output CSV columns match those expected by `attention_runtime.py`.
- **src/gaze_estimation.py** – trains and evaluates gaze correction models (random forest, gradient boosting, k‑NN) on `abt_gaze` and provides per‑head‑yaw‑bin error plots.
- **src/attention_classifier.py** – contains the training and evaluation logic for the attention and zone classifiers (part 1 and part 2 of the pipeline).
- **src/utils.py** – shared helpers for loading ABT files, splitting features/targets, performing leave‑one‑student‑out CV and computing metrics.
- **src/dashboard.py** – optional Streamlit dashboard for visualising attention statistics and zone distributions (optional, not required for the core pipeline).

## Zone mapping for GESCAM (used in `abt_zone`)

| GESCAM target | Our zone |
|---------------|----------|
| teacher (person at front desk) | teacher |
| computer | slides (none annotated in this video) |
| drawing paper, book, pen, scale | notebook |
| mobile phone | phone |
| other students, mug, lamp, clock, food, no object | other |

## Limitations

- Gaze estimation is approximate; it cannot determine understanding or mental focus.  
- Looking away does not necessarily mean distraction.  
- Privacy and informed consent are required for any data collection.  
- Small number of students limits generalisation; results depend on per‑student calibration.  
- The pipeline assumes a 1 fps sampling rate for video processing (as recommended by the supervisors).

## Main Idea
The Smart Classroom Attention Analyzer uses a webcam to capture a student’s face, detects eye landmarks with MediaPipe, and estimates gaze direction (yaw/pitch/roll) via a L2CS‑Net style model. By combining those gaze angles with the student’s head pose (yaw, pitch, roll) it decides which classroom zone (teacher, slides, notebook, phone, other) the student is looking at, how long they focus on each zone, and computes an attention score based on gaze duration and direction alignment. This live decision layer (attention_runtime.py) can be used on a per‑student session to generate per‑frame decisions and a summary dashboard.