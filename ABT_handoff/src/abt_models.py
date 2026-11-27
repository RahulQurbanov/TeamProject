"""First models on the ABTs: shows each ABT is usable and answers two planned experiments.

  Gaze:  does adding head pose to the predicted gaze reduce error? (leave-one-person-out)
  Zone:  how well can a zone be predicted from head position and gaze direction? (grouped by student)

Run after src.abt:  python -m src.abt_models  ->  results/abt/models_summary.md
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from . import config
from .gaze_eval import ang

ABT = config.RESULTS / "abt"
RS = config.RANDOM_STATE


def gaze_models():
    df = pd.read_csv(ABT / "abt_gaze.csv")
    y = df[["gaze_pitch", "gaze_yaw"]].to_numpy()
    sets = {
        "predicted gaze, no correction": None,
        "RF correction: predicted gaze": ["pred_gaze_yaw", "pred_gaze_pitch"],
        "RF correction: + face position and size": ["pred_gaze_yaw", "pred_gaze_pitch", "face_w_rel", "face_cx_rel", "face_cy_rel"],
        "RF correction: + head pose": ["pred_gaze_yaw", "pred_gaze_pitch", "face_w_rel", "face_cx_rel", "face_cy_rel",
                                       "est_head_yaw", "est_head_pitch", "est_head_roll"],
        "head pose only (no eye gaze)": ["est_head_yaw", "est_head_pitch", "est_head_roll", "face_w_rel", "face_cx_rel", "face_cy_rel"],
    }
    rows = []
    for name, cols in sets.items():
        pred = np.zeros_like(y)
        if cols is None:
            pred[:, 0], pred[:, 1] = df.pred_gaze_pitch, df.pred_gaze_yaw
        else:
            for tr, te in GroupKFold(5).split(df, groups=df.participant):
                m = RandomForestRegressor(300, min_samples_leaf=5, random_state=RS, n_jobs=-1).fit(df.iloc[tr][cols], y[tr])
                pred[te] = m.predict(df.iloc[te][cols])
        e = ang(pred[:, 0], pred[:, 1], y[:, 0], y[:, 1])
        b = df.abs_head_yaw_bin
        rows.append({"model": name, "mean_error_deg": e.mean(), "median_error_deg": np.median(e),
                     "head_yaw_over_30_mean": e[b == ">30"].mean()})
    return pd.DataFrame(rows)


def zone_models():
    df = pd.read_csv(ABT / "abt_zone.csv")
    pos = ["head_cx_rel", "head_cy_rel", "head_w_rel", "head_h_rel"]
    sets = {"head position only": pos,
            "position + predicted gaze": pos + ["pred_gaze_yaw", "pred_gaze_pitch", "pred_dir_x", "pred_dir_y"],
            "position + annotated direction (upper bound)": pos + ["true_dir_x", "true_dir_y"]}
    rows = []
    maj = df.zone.value_counts().idxmax()
    rows.append({"features": "majority class", "accuracy": (df.zone == maj).mean(), "macro_f1": f1_score(df.zone, [maj] * len(df), average="macro")})
    for grp in ["looker", "segment"]:
        for name, cols in sets.items():
            pred = np.empty(len(df), dtype=object)
            for tr, te in GroupKFold(min(5, df[grp].nunique())).split(df, groups=df[grp]):
                m = RandomForestClassifier(300, random_state=RS, n_jobs=-1, class_weight="balanced").fit(df.iloc[tr][cols], df.zone.iloc[tr])
                pred[te] = m.predict(df.iloc[te][cols])
            rows.append({"features": f"{name} (split by {grp})", "accuracy": accuracy_score(df.zone, pred),
                         "macro_f1": f1_score(df.zone, pred, average="macro")})
    return pd.DataFrame(rows), df.zone.value_counts()


def vat_models():
    """Looking-away (out of frame) on the official train/test split, and image-plane direction error on real faces."""
    from sklearn.metrics import roc_auc_score
    p = ABT / "abt_vat.csv"
    if not p.exists():
        return None, None
    df = pd.read_csv(p)
    df = df[df.head_w_rel > 0].copy()
    tr, te = df[df.split == "train"], df[df.split == "test"]
    feats = ["head_cx_rel", "head_cy_rel", "head_w_rel", "head_h_rel", "pred_gaze_yaw", "pred_gaze_pitch"]
    rows = [{"model": "majority class (in frame)", "accuracy": (te.in_frame == 1).mean(), "roc_auc": 0.5}]
    for name, cols in {"head position and size only": feats[:4], "+ predicted gaze": feats}.items():
        m = RandomForestClassifier(300, min_samples_leaf=5, random_state=RS, n_jobs=-1).fit(tr[cols], tr.in_frame)
        rows.append({"model": name, "accuracy": accuracy_score(te.in_frame, m.predict(te[cols])),
                     "roc_auc": roc_auc_score(te.in_frame, m.predict_proba(te[cols])[:, 1])})
    # direction error for in-frame targets: predicted image-plane direction vs head -> annotated point
    inf = df[df.in_frame == 1].copy()
    true_ang = np.degrees(np.arctan2(inf.gaze_y_rel - inf.head_cy_rel, inf.gaze_x_rel - inf.head_cx_rel))
    yaw, pitch = np.radians(inf.pred_gaze_yaw), np.radians(inf.pred_gaze_pitch)
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            pa = np.degrees(np.arctan2(sy * np.sin(pitch), sx * np.sin(yaw) * np.cos(pitch)))
            err = np.abs((pa - true_ang + 180) % 360 - 180)
            if best is None or err.median() < best.median():
                best = err
    direction = pd.DataFrame([{"in-frame rows": len(inf), "median_error_deg": best.median(), "mean_error_deg": best.mean(),
                               "within_30_deg": (best <= 30).mean()}])
    return pd.DataFrame(rows), direction


def dipser_models():
    """Attention (expert median) from our features, leave-one-student-out."""
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    p = ABT / "abt_dipser.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p).dropna(subset=["attention"])
    feats = {"gaze only": ["pred_gaze_yaw", "pred_gaze_pitch"],
             "head pose only": ["head_yaw", "head_pitch", "head_roll"],
             "gaze + head pose + face position": ["pred_gaze_yaw", "pred_gaze_pitch", "head_yaw", "head_pitch", "head_roll",
                                                  "face_w_rel", "face_cx_rel", "face_cy_rel"]}
    y = df.attention.astype(int)
    maj = y.value_counts().idxmax()
    rows = [{"features": "majority class", "accuracy": (y == maj).mean(), "balanced_accuracy": 0.5}]
    for name, cols in feats.items():
        pred = np.empty(len(df), dtype=int)
        X = df[cols].fillna(df[cols].median())
        for tr, te in LeaveOneGroupOut().split(X, y, df.subject_id):
            m = RandomForestClassifier(300, min_samples_leaf=5, random_state=RS, n_jobs=-1, class_weight="balanced").fit(X.iloc[tr], y.iloc[tr])
            pred[te] = m.predict(X.iloc[te])
        rows.append({"features": name, "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred)})
    return pd.DataFrame(rows)


def main():
    g = gaze_models()
    z, counts = zone_models()
    g.to_csv(ABT / "models_gaze.csv", index=False)
    z.to_csv(ABT / "models_zone.csv", index=False)
    md = ["# First models on the ABTs", "",
          "## Gaze (abt_gaze, leave-one-person-out, 5 groups)", "", g.to_markdown(index=False, floatfmt=".2f"), "",
          "## Zone (abt_zone, random forest, grouped CV)", "", f"Zone counts: {counts.to_dict()}", "",
          z.to_markdown(index=False, floatfmt=".3f"), "",
          "Split by looker = unseen students; split by segment = unseen time blocks of the same students."]
    v, vd = vat_models()
    if v is not None:
        v.to_csv(ABT / "models_vat.csv", index=False)
        vd.to_csv(ABT / "models_vat_direction.csv", index=False)
        md += ["", "## Looking away (abt_vat, official train/test split, random forest)", "", v.to_markdown(index=False, floatfmt=".3f"), "",
               "Gaze direction on real faces (in-frame targets, image plane):", "", vd.to_markdown(index=False, floatfmt=".3f")]
    dp = dipser_models()
    if dp is not None:
        dp.to_csv(ABT / "models_dipser.csv", index=False)
        md += ["", "## Attention in a real classroom (abt_dipser, leave-one-student-out, random forest)", "",
               dp.to_markdown(index=False, floatfmt=".3f")]
    (ABT / "models_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
