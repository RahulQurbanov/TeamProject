# Analytics Base Tables

Roles: id (never a feature), group (use for GroupKFold), feature, target, reference (analysis only, not a feature).

## abt_attention

Rows 6,241; features 30; target label; group column block.

- Mendeley v3 after removing 3 duplicate or conflicting rows; landmark pixel coordinates dropped (they add nothing, see baselines).
- Split with GroupKFold on `block` (20 contiguous chunks), never randomly.
- `detection_failed` = no face, or head pose or gaze direction 'None'. Shared-signal version: results/refined/mendeley_shared_features.csv.
- Label behaves like a rule (0.918 accuracy with 3 conditions): use to check our score, not as true attention.

- Near-constant (99%+ one value or zero spread), consider dropping: face_present, no_of_face, head_roll.

Continuous features:

| Feature       |   Count |   % Miss |   Card. |     Min |      Q1 |    Mean |   Median |      Q3 |      Max |   Std. Dev. |
|:--------------|--------:|---------:|--------:|--------:|--------:|--------:|---------:|--------:|---------:|------------:|
| face_x        |    6241 |    0.000 |    6208 |   0.000 | 500.326 | 524.241 |  569.774 | 613.733 |  945.089 |     159.915 |
| face_y        |    6241 |    0.000 |    6206 | -37.371 | 232.075 | 262.519 |  260.082 | 293.266 |  560.320 |      49.482 |
| face_w        |    6241 |    0.000 |    6202 |   0.000 | 173.279 | 211.748 |  193.869 | 219.213 |  499.035 |      76.066 |
| face_h        |    6241 |    0.000 |    6205 |   0.000 | 173.279 | 211.748 |  193.869 | 219.214 |  499.024 |      76.066 |
| face_conf     |    6241 |    0.000 |    6174 |   0.000 |  92.883 |  93.174 |   95.199 |  96.675 |   99.230 |       8.728 |
| head_pitch    |    6241 |    0.000 |    5985 |  -0.057 |   0.003 |   0.010 |    0.010 |   0.015 |    0.074 |       0.011 |
| head_yaw      |    6241 |    0.000 |    5983 |  -0.077 |   0.000 |   0.004 |    0.003 |   0.008 |    0.062 |       0.013 |
| head_roll     |    6241 |    0.000 |    4088 |  -0.004 |  -0.000 |  -0.000 |   -0.000 |   0.000 |    0.002 |       0.000 |
| gazePoint_x   |    6241 |    0.000 |     908 |   0.000 | 288.000 | 504.198 |  610.000 | 699.000 | 1696.000 |     305.260 |
| gazePoint_y   |    6241 |    0.000 |     562 |   0.000 | 165.000 | 233.849 |  252.000 | 306.000 |  884.000 |     154.251 |
| pupil_left_x  |    6241 |    0.000 |     668 |   0.000 | 281.000 | 480.240 |  595.000 | 663.000 | 1155.000 |     276.693 |
| pupil_left_y  |    6241 |    0.000 |     332 |   0.000 | 244.000 | 260.118 |  294.000 | 339.000 |  598.000 |     138.419 |
| pupil_right_x |    6241 |    0.000 |     683 |   0.000 | 344.000 | 552.691 |  678.000 | 740.000 | 1221.000 |     316.702 |
| pupil_right_y |    6241 |    0.000 |     337 |   0.000 | 240.000 | 258.524 |  292.000 | 337.000 |  578.000 |     138.112 |
| phone_loc_x   |    6241 |    0.000 |     282 |   0.000 |   0.000 |  27.919 |    0.000 |   0.000 |  935.000 |     113.776 |
| phone_loc_y   |    6241 |    0.000 |     229 |   0.000 |   0.000 |  31.119 |    0.000 |   0.000 |  817.000 |     109.946 |
| phone_conf    |    6241 |    0.000 |     498 |   0.000 |   0.000 |   0.062 |    0.000 |   0.000 |    0.934 |       0.212 |
| left_hand_x   |    6241 |    0.000 |     582 |   0.000 |   0.000 |   0.034 |    0.000 |   0.000 |    0.500 |       0.111 |
| left_hand_y   |    6241 |    0.000 |     582 |   0.000 |   0.000 |   0.078 |    0.000 |   0.000 |    1.075 |       0.250 |
| right_hand_x  |    6241 |    0.000 |     527 |   0.000 |   0.000 |   0.052 |    0.000 |   0.000 |    0.850 |       0.174 |
| right_hand_y  |    6241 |    0.000 |     527 |   0.000 |   0.000 |   0.072 |    0.000 |   0.000 |    1.103 |       0.242 |

Categorical features:

| Feature              |   Count |   % Miss |   Card. | Mode    |   Mode Freq |   Mode % | 2nd Mode   |   2nd Mode Freq |   2nd Mode % |
|:---------------------|--------:|---------:|--------:|:--------|------------:|---------:|:-----------|----------------:|-------------:|
| face_present         |    6241 |     0.00 |       2 | 1       |        6209 |    99.49 | 0          |              32 |         0.51 |
| no_of_face           |    6241 |     0.00 |       3 | 1       |        6201 |    99.36 | 0          |              32 |         0.51 |
| head_pose            |    5985 |     4.10 |       4 | forward |        5033 |    84.09 | right      |             601 |        10.04 |
| gaze_on_screen       |    6241 |     0.00 |       2 | 1       |        4093 |    65.58 | 0          |            2148 |        34.42 |
| gaze_direction       |    5065 |    18.84 |       5 | center  |        4093 |    80.81 | top_right  |             427 |         8.43 |
| phone_present        |    6241 |     0.00 |       2 | 0       |        5744 |    92.04 | 1          |             497 |         7.96 |
| hand_count           |    6241 |     0.00 |       4 | 0       |        5337 |    85.52 | 1          |             652 |        10.45 |
| hand_obj_interaction |    6241 |     0.00 |       2 | 0       |        5593 |    89.62 | 1          |             648 |        10.38 |
| detection_failed     |    6241 |     0.00 |       2 | 0       |        4988 |    79.92 | 1          |            1253 |        20.08 |
| label                |    6241 |     0.00 |       2 | 0       |        3243 |    51.96 | 1          |            2998 |        48.04 |

## abt_gaze

Rows 2,728; features 9; target gaze_yaw, gaze_pitch; group column participant.

- Features are what our system computes at run time: RetinaFace box, L2CS-style gaze (Gaze360 weights), solvePnP head pose.
- Targets are MPIIFaceGaze ground-truth gaze angles. `head_yaw` (dataset head pose) and the bin are for analysis only.
- Split by participant (leave-one-person-out). Use for: gaze correction model, with vs without head-pose features.

- Near-constant (99%+ one value or zero spread), consider dropping: face_conf.

Continuous features:

| Feature         |   Count |   % Miss |   Card. |     Min |      Q1 |   Mean |   Median |     Q3 |    Max |   Std. Dev. |
|:----------------|--------:|---------:|--------:|--------:|--------:|-------:|---------:|-------:|-------:|------------:|
| pred_gaze_yaw   |    2728 |    0.000 |    2620 | -54.917 |  -5.883 |  1.749 |    1.819 |  9.281 | 42.850 |      10.153 |
| pred_gaze_pitch |    2728 |    0.000 |    2590 | -38.490 | -12.803 | -7.336 |   -6.793 | -1.772 | 26.686 |       8.152 |
| est_head_yaw    |    2728 |    0.000 |    2613 | -38.757 |  -9.643 | -3.812 |   -3.850 |  1.619 | 45.442 |       9.488 |
| est_head_pitch  |    2728 |    0.000 |    2627 | -37.062 |  -6.669 | -1.218 |   -0.849 |  4.729 | 41.780 |       8.936 |
| est_head_roll   |    2728 |    0.000 |    2497 | -24.858 |  -2.466 |  0.412 |    0.256 |  2.983 | 35.341 |       5.793 |
| face_w_rel      |    2728 |    0.000 |     252 |   0.118 |   0.189 |  0.217 |    0.214 |  0.243 |  0.348 |       0.039 |
| face_cx_rel     |    2728 |    0.000 |     629 |   0.129 |   0.503 |  0.534 |    0.534 |  0.568 |  0.840 |       0.056 |
| face_cy_rel     |    2728 |    0.000 |     746 |   0.178 |   0.438 |  0.529 |    0.531 |  0.622 |  0.839 |       0.127 |
| face_conf       |    2728 |    0.000 |      16 |   0.996 |   1.000 |  1.000 |    1.000 |  1.000 |  1.000 |       0.000 |
| gaze_yaw        |    2728 |    0.000 |    2728 | -36.986 |  -6.719 |  1.652 |    1.373 | 10.369 | 32.047 |      11.035 |
| gaze_pitch      |    2728 |    0.000 |    2728 | -34.692 | -13.659 | -8.163 |   -7.854 | -2.163 | 15.020 |       8.362 |

## abt_zone

Rows 720; features 9; target zone; group column looker, segment.

- One row per student line of sight (teacher excluded as looker); 12 students, 1 video.
- Zone mapping: teacher = person1, notebook = paper/book/pen/ruler, phone = mobile phone, other = students, objects, nothing. No slides examples.
- Sampled every 10th frame (GESCAM states no frame rate, so 1 frame per second cannot be set exactly; one short video); gaze predicted on annotated head crops (face detector found only 1-2 of 13 people).
- Image-plane direction error of predicted vs annotated line of sight: median 36.1 deg, mean 47.0 deg, within 30 deg for 44% of lines.
- `true_dir_*` columns are the annotated direction: reference only, an upper bound for the zone classifier.

Continuous features:

| Feature         |   Count |   % Miss |   Card. |      Min |      Q1 |    Mean |   Median |      Q3 |     Max |   Std. Dev. |
|:----------------|--------:|---------:|--------:|---------:|--------:|--------:|---------:|--------:|--------:|------------:|
| head_cx_rel     |     720 |    0.000 |     509 |    0.253 |   0.467 |   0.597 |    0.560 |   0.776 |   0.943 |       0.204 |
| head_cy_rel     |     720 |    0.000 |     514 |    0.034 |   0.104 |   0.169 |    0.128 |   0.232 |   0.447 |       0.103 |
| head_w_rel      |     720 |    0.000 |      93 |    0.024 |   0.029 |   0.037 |    0.035 |   0.044 |   0.056 |       0.010 |
| head_h_rel      |     720 |    0.000 |     109 |    0.048 |   0.058 |   0.069 |    0.064 |   0.087 |   0.105 |       0.018 |
| pred_gaze_yaw   |     720 |    0.000 |     718 |  -51.299 |   3.155 |  16.163 |   19.244 |  33.887 |  64.146 |      23.403 |
| pred_gaze_pitch |     720 |    0.000 |     709 |  -45.692 | -20.700 | -14.148 |  -11.870 |  -7.293 |   7.215 |      10.023 |
| pred_dir_x      |     720 |    0.000 |     720 |   -0.900 |  -0.533 |  -0.251 |   -0.313 |  -0.052 |   0.769 |       0.364 |
| pred_dir_y      |     720 |    0.000 |     709 |   -0.126 |   0.127 |   0.240 |    0.206 |   0.353 |   0.716 |       0.164 |
| pred_dir_angle  |     720 |    0.000 |     720 | -179.881 |  80.400 | 107.267 |  135.165 | 157.467 | 179.789 |      76.681 |

Categorical features:

| Feature   |   Count |   % Miss |   Card. | Mode     |   Mode Freq |   Mode % | 2nd Mode   |   2nd Mode Freq |   2nd Mode % |
|:----------|--------:|---------:|--------:|:---------|------------:|---------:|:-----------|----------------:|-------------:|
| zone      |     720 |     0.00 |       4 | notebook |         281 |    39.03 | other      |             266 |        36.94 |

## abt_vat

Rows 6,272; features 6; target in_frame, gaze_x_rel, gaze_y_rel; group column show, clip.

- One row per annotated head, 1 frame per second; split by show (official train/test).

Continuous features:

| Feature         |   Count |   % Miss |   Card. |     Min |      Q1 |   Mean |   Median |     Q3 |    Max |   Std. Dev. |
|:----------------|--------:|---------:|--------:|--------:|--------:|-------:|---------:|-------:|-------:|------------:|
| head_cx_rel     |    6272 |    0.000 |    3416 |   0.029 |   0.317 |  0.494 |    0.482 |  0.674 |  0.975 |       0.211 |
| head_cy_rel     |    6272 |    0.000 |    1740 |   0.048 |   0.231 |  0.313 |    0.294 |  0.372 |  0.847 |       0.115 |
| head_w_rel      |    6272 |    0.000 |     981 |   0.028 |   0.104 |  0.159 |    0.149 |  0.199 |  0.513 |       0.074 |
| head_h_rel      |    6272 |    0.000 |    1025 |   0.054 |   0.202 |  0.304 |    0.287 |  0.375 |  0.994 |       0.138 |
| pred_gaze_yaw   |    6272 |    0.000 |    6060 | -72.670 |  -8.326 | 10.660 |   12.308 | 31.141 | 72.875 |      25.549 |
| pred_gaze_pitch |    6272 |    0.000 |    5791 | -58.123 | -13.954 | -6.842 |   -6.649 |  0.732 | 27.687 |      11.050 |
| gaze_x_rel      |    6272 |    0.000 |    1911 |  -1.000 |  -1.000 | -0.007 |    0.342 |  0.565 |  0.981 |       0.725 |
| gaze_y_rel      |    6272 |    0.000 |    1302 |  -1.000 |  -1.000 | -0.060 |    0.256 |  0.430 |  0.992 |       0.691 |

Categorical features:

| Feature   |   Count |   % Miss |   Card. |   Mode |   Mode Freq |   Mode % |   2nd Mode |   2nd Mode Freq |   2nd Mode % |
|:----------|--------:|---------:|--------:|-------:|------------:|---------:|-----------:|----------------:|-------------:|
| in_frame  |    6272 |     0.00 |       2 |      1 |        4165 |    66.41 |          0 |            2107 |        33.59 |

## abt_ouc_cge

Rows 36; features 13; target engagement; group column clip.

- One row per real-classroom clip (OUC-CGE samples: 12 high, 12 medium, 12 low); faces of all visible students pooled; 1 frame per second.
- Engagement is a group label (2 high, 1 medium, 0 low) from the folder name.
- Shortcut in the samples: every high clip is 1092 px wide, low and medium 1920 px; only low clips are not 30 fps and they are about half as long. Frames are resized to 1092 px before detection and clip length (`frames`) is not a feature.
- 36 clips from different camera set-ups per class: use to test the pipeline, not to report accuracy. Use the full dataset for that.
- Class means: 0: mean_faces 3.234, looking_forward_share 0.203, looking_down_share 0.316, face_size_mean 0.034; 1: mean_faces 4.479, looking_forward_share 0.32, looking_down_share 0.093, face_size_mean 0.03; 2: mean_faces 4.178, looking_forward_share 0.188, looking_down_share 0.047, face_size_mean 0.031

- Near-constant (99%+ one value or zero spread), consider dropping: face_present_share.

Continuous features:

| Feature               |   Count |   % Miss |   Card. |     Min |      Q1 |    Mean |   Median |     Q3 |    Max |   Std. Dev. |
|:----------------------|--------:|---------:|--------:|--------:|--------:|--------:|---------:|-------:|-------:|------------:|
| mean_faces            |      36 |    0.000 |      25 |   2.667 |   3.143 |   3.964 |    4.000 |  4.511 |  7.833 |       0.963 |
| gaze_yaw_mean         |      36 |    0.000 |      32 | -23.480 | -15.554 | -12.519 |  -13.381 | -8.172 | 15.940 |       7.215 |
| gaze_yaw_std          |      36 |    0.000 |      32 |  19.428 |  28.207 |  31.093 |   32.069 | 33.963 | 38.133 |       4.487 |
| gaze_pitch_mean       |      36 |    0.000 |      32 | -16.579 | -14.147 |  -9.668 |   -9.326 | -5.689 | -3.067 |       4.461 |
| gaze_pitch_std        |      36 |    0.000 |      32 |   5.723 |   7.642 |   9.378 |    9.086 | 10.594 | 14.996 |       2.222 |
| head_yaw_abs_mean     |      36 |    0.000 |      32 |  19.394 |  30.479 |  39.792 |   38.452 | 50.384 | 62.621 |      11.186 |
| head_pitch_mean       |      36 |    0.000 |      32 |  -3.267 |   5.597 |   7.541 |    7.505 |  9.857 | 13.828 |       3.743 |
| looking_forward_share |      36 |    0.000 |      28 |   0.075 |   0.181 |   0.237 |    0.227 |  0.272 |  0.486 |       0.082 |
| looking_down_share    |      36 |    0.000 |      26 |   0.000 |   0.033 |   0.152 |    0.109 |  0.280 |  0.381 |       0.134 |
| head_turned_share     |      36 |    0.000 |      31 |   0.216 |   0.427 |   0.562 |    0.538 |  0.706 |  0.825 |       0.165 |
| face_size_mean        |      36 |    0.000 |      32 |   0.026 |   0.030 |   0.032 |    0.032 |  0.033 |  0.036 |       0.002 |
| face_conf_mean        |      36 |    0.000 |      32 |   0.807 |   0.884 |   0.899 |    0.905 |  0.928 |  0.962 |       0.042 |

Categorical features:

| Feature            |   Count |   % Miss |   Card. |   Mode |   Mode Freq |   Mode % |   2nd Mode |   2nd Mode Freq |   2nd Mode % |
|:-------------------|--------:|---------:|--------:|-------:|------------:|---------:|-----------:|----------------:|-------------:|
| face_present_share |      36 |     0.00 |       1 |   1.00 |          36 |   100.00 |     nan    |               0 |         0.00 |
| engagement         |      36 |     0.00 |       3 |   2.00 |          12 |    33.33 |       0.00 |              12 |        33.33 |

## abt_dipser

Rows 1,395; features 10; target attention; group column subject_id.

- One row per student per second (1 frame per second from the ~9 fps desk camera); 5 student(s) so far: group_01/experiment_03/subject_01, group_01/experiment_03/subject_02, group_01/experiment_03/subject_03, group_01/experiment_03/subject_04, group_01/experiment_03/subject_05.
- Target `attention` = median of the 4 expert annotators (1-5), each carried forward from their last change. Distribution: {2: 388, 3: 1007}. Self-report (`att_self`) and each expert are kept as reference.
- Features are our own pipeline (RetinaFace, L2CS-style gaze, head pose). The dataset's own head pose (`ds_*`) is reference only. DIPSER's age, gender and race estimates are not used.
- Split by `subject_id` (a student never in both train and test). Licence CC BY-NC 4.0.

- Near-constant (99%+ one value or zero spread), consider dropping: face_present, face_conf.

Continuous features:

| Feature         |   Count |   % Miss |   Card. |     Min |      Q1 |    Mean |   Median |     Q3 |    Max |   Std. Dev. |
|:----------------|--------:|---------:|--------:|--------:|--------:|--------:|---------:|-------:|-------:|------------:|
| face_conf       |    1395 |    0.000 |      14 |   0.996 |   1.000 |   1.000 |    1.000 |  1.000 |  1.000 |       0.000 |
| face_w_rel      |    1395 |    0.000 |     118 |   0.069 |   0.178 |   0.242 |    0.236 |  0.287 |  0.377 |       0.055 |
| face_cx_rel     |    1395 |    0.000 |     273 |   0.284 |   0.477 |   0.493 |    0.502 |  0.537 |  0.649 |       0.059 |
| face_cy_rel     |    1395 |    0.000 |     287 |   0.207 |   0.320 |   0.396 |    0.413 |  0.458 |  0.667 |       0.087 |
| pred_gaze_yaw   |    1395 |    0.000 |    1362 | -42.624 |  29.690 |  32.375 |   36.694 | 40.573 | 64.615 |      15.975 |
| pred_gaze_pitch |    1395 |    0.000 |    1350 | -60.894 |   9.925 |  12.871 |   13.576 | 18.299 | 51.452 |      13.226 |
| head_yaw        |    1395 |    0.000 |    1373 | -75.087 |  22.476 |  31.755 |   35.096 | 42.483 | 74.724 |      14.676 |
| head_pitch      |    1395 |    0.000 |    1375 | -62.088 | -19.052 | -10.286 |   -9.936 | -1.718 | 43.832 |      11.863 |
| head_roll       |    1395 |    0.000 |    1362 | -43.766 |  -6.934 |  -1.321 |   -2.597 |  5.040 | 24.987 |       9.676 |

Categorical features:

| Feature      |   Count |   % Miss |   Card. |   Mode |   Mode Freq |   Mode % |   2nd Mode |   2nd Mode Freq |   2nd Mode % |
|:-------------|--------:|---------:|--------:|-------:|------------:|---------:|-----------:|----------------:|-------------:|
| face_present |    1395 |     0.00 |       1 |      1 |        1395 |   100.00 |     nan    |               0 |         0.00 |
| attention    |    1395 |     0.00 |       2 |      3 |        1007 |    72.19 |       2.00 |             388 |        27.81 |

## Not built yet

- abt_daisee: request access (form, ~1 week), put DAiSEE in data/daisee/, run extract_features video on data/daisee/DataSet (1 frame per second)
