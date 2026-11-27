# First models on the ABTs

## Gaze (abt_gaze, leave-one-person-out, 5 groups)

| model                                   |   mean_error_deg |   median_error_deg |   head_yaw_over_30_mean |
|:----------------------------------------|-----------------:|-------------------:|------------------------:|
| predicted gaze, no correction           |             9.98 |               8.61 |                   12.08 |
| RF correction: predicted gaze           |             9.70 |               8.79 |                   11.49 |
| RF correction: + face position and size |             7.35 |               6.54 |                    8.13 |
| RF correction: + head pose              |             7.42 |               6.59 |                    8.17 |
| head pose only (no eye gaze)            |            10.78 |              10.20 |                   11.00 |

## Zone (abt_zone, random forest, grouped CV)

Zone counts: {'notebook': 281, 'other': 266, 'phone': 143, 'teacher': 30}

| features                                                        |   accuracy |   macro_f1 |
|:----------------------------------------------------------------|-----------:|-----------:|
| majority class                                                  |      0.390 |      0.140 |
| head position only (split by looker)                            |      0.122 |      0.097 |
| position + predicted gaze (split by looker)                     |      0.229 |      0.173 |
| position + annotated direction (upper bound) (split by looker)  |      0.261 |      0.185 |
| head position only (split by segment)                           |      0.838 |      0.831 |
| position + predicted gaze (split by segment)                    |      0.824 |      0.829 |
| position + annotated direction (upper bound) (split by segment) |      0.867 |      0.864 |

Split by looker = unseen students; split by segment = unseen time blocks of the same students.

## Looking away (abt_vat, official train/test split, random forest)

| model                       |   accuracy |   roc_auc |
|:----------------------------|-----------:|----------:|
| majority class (in frame)   |      0.639 |     0.500 |
| head position and size only |      0.616 |     0.557 |
| + predicted gaze            |      0.643 |     0.618 |

Gaze direction on real faces (in-frame targets, image plane):

|   in-frame rows |   median_error_deg |   mean_error_deg |   within_30_deg |
|----------------:|-------------------:|-----------------:|----------------:|
|        4165.000 |             41.204 |           57.553 |           0.391 |

## Attention in a real classroom (abt_dipser, leave-one-student-out, random forest)

| features                         |   accuracy |   balanced_accuracy |
|:---------------------------------|-----------:|--------------------:|
| majority class                   |      0.722 |               0.500 |
| gaze only                        |      0.649 |               0.595 |
| head pose only                   |      0.521 |               0.538 |
| gaze + head pose + face position |      0.310 |               0.354 |
