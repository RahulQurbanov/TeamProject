"""Mendeley baselines: how much of the score is real?

1. Random split vs blocked split (rows are consecutive frames -> leakage).
2. Feature-group ablation (which group carries the signal).
3. Shortcut checks: one feature alone, detection failures alone.
4. A depth-3 tree: can a few rules reproduce the label?

Run: python -m src.baselines  ->  results/baselines/
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from . import config, loaders as L

OUT = config.RESULTS / "baselines"
N_BLOCKS = 20          # contiguous chunks of ~5% of the file, used as groups


def models():
    rs = config.RANDOM_STATE
    return {
        "majority class": DummyClassifier(strategy="most_frequent"),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "kNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "decision tree": DecisionTreeClassifier(random_state=rs),
        "random forest": RandomForestClassifier(300, random_state=rs, n_jobs=-1),
    }


def cv_scores(model, X, y, split, groups=None):
    accs, f1s, aucs = [], [], []
    for tr, te in split.split(X, y, groups):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        prob = model.predict_proba(X.iloc[te])[:, 1]
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, zero_division=0))
        aucs.append(roc_auc_score(y.iloc[te], prob) if y.iloc[te].nunique() > 1 else np.nan)
    return {"accuracy": np.mean(accs), "f1": np.mean(f1s), "roc_auc": np.nanmean(aucs)}


def splits(df):
    blocks = pd.qcut(df["row_order"], N_BLOCKS, labels=False)
    return {
        "random 5-fold": (StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE), None),
        "blocked 5-fold": (GroupKFold(5), blocks),
    }, blocks


def near_duplicate_share(X, y, split, groups=None, eps=0.05):
    """Share of test rows whose nearest training row is almost identical (standardised distance < eps)."""
    shares = []
    for tr, te in split.split(X, y, groups):
        sc = StandardScaler().fit(X.iloc[tr])
        nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(X.iloc[tr]))
        d, _ = nn.kneighbors(sc.transform(X.iloc[te]))
        shares.append((d[:, 0] < eps * np.sqrt(X.shape[1])).mean())
    return float(np.mean(shares))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = L.load_mendeley()
    feats = [c for g in L.MENDELEY_GROUPS.values() for c in g]
    df = df.drop_duplicates(subset=feats + ["label"]).reset_index(drop=True)
    y = df["label"]
    X_all = L.mendeley_features(df)
    split_defs, blocks = splits(df)

    # 1. models x splits ------------------------------------------------------
    rows = []
    for sname, (sp, grp) in split_defs.items():
        for mname, m in models().items():
            rows.append({"split": sname, "model": mname, **cv_scores(m, X_all, y, sp, grp)})
    res1 = pd.DataFrame(rows)
    res1.to_csv(OUT / "models_by_split.csv", index=False)

    leak = pd.DataFrame([{"split": s, "test rows with a near-identical training row":
                          near_duplicate_share(X_all, y, sp, grp)} for s, (sp, grp) in split_defs.items()])
    leak.to_csv(OUT / "near_duplicates.csv", index=False)

    # 2. feature-group ablation (random forest, blocked split) ---------------------
    sp, grp = split_defs["blocked 5-fold"]
    rf = lambda: RandomForestClassifier(300, random_state=config.RANDOM_STATE, n_jobs=-1)
    sets = {"all features": list(L.MENDELEY_GROUPS)}
    sets.update({f"only {g}": [g] for g in L.MENDELEY_GROUPS})
    sets.update({f"all except {g}": [x for x in L.MENDELEY_GROUPS if x != g] for g in L.MENDELEY_GROUPS})
    rows = []
    for name, groups in sets.items():
        X = L.mendeley_features(df, groups)
        rows.append({"feature_set": name, "n_features": X.shape[1], **cv_scores(rf(), X, y, sp, grp)})
    # signals our own pipeline will also produce (MediaPipe + L2CS-Net + YOLO)
    shared_cols = ["face_present", "face_conf", "head_pitch", "head_yaw", "head_roll",
                   "gaze_on_screen", "gaze_direction", "phone_present"]
    Xs = pd.get_dummies(df[shared_cols], columns=["gaze_direction"], dtype=float)
    rows.append({"feature_set": "shared with our pipeline (8 signals)", "n_features": Xs.shape[1],
                 **cv_scores(rf(), Xs, y, sp, grp)})
    res2 = pd.DataFrame(rows)
    res2.to_csv(OUT / "feature_groups.csv", index=False)

    # 3. shortcut checks -------------------------------------------------------
    fail = pd.DataFrame({
        "gaze_direction_none": (df.gaze_direction == "None").astype(float),
        "head_pose_none": (df.head_pose == "None").astype(float),
        "no_face": (df.face_present == 0).astype(float),
    })
    shortcuts = {
        "gaze_on_screen only": df[["gaze_on_screen"]].astype(float),
        "phone_present only": df[["phone_present"]].astype(float),
        "detection failures only (3 flags)": fail,
        "gaze_on_screen + phone + failures": pd.concat([df[["gaze_on_screen", "phone_present"]].astype(float), fail], axis=1),
        "all features": X_all,
        "all features except gaze_on_screen": X_all.drop(columns=["gaze_on_screen"]),
    }
    rows = []
    for name, X in shortcuts.items():
        rows.append({"feature_set": name, "n_features": X.shape[1],
                     **cv_scores(DecisionTreeClassifier(max_depth=4, random_state=config.RANDOM_STATE), X, y, sp, grp)})
    res3 = pd.DataFrame(rows)
    res3.to_csv(OUT / "shortcuts.csv", index=False)

    ct = pd.crosstab([df.gaze_on_screen, df.phone_present], df.label, margins=True)
    ct.to_csv(OUT / "label_vs_gaze_on_screen_phone.csv")

    # 3b. a hand-written rule, no training at all
    rule = ((df.gaze_on_screen == 1) & (df.head_pose == "forward") & (df.hand_obj_interaction == 0))
    rule_pred = (~rule).astype(int)                       # 1 = inattentive
    rule_res = pd.DataFrame([{"rule": "attentive if gaze_on_screen and head forward and no hand-object interaction",
                              "accuracy": accuracy_score(y, rule_pred), "f1": f1_score(y, rule_pred)},
                             {"rule": "attentive if gaze_on_screen",
                              "accuracy": accuracy_score(y, 1 - df.gaze_on_screen), "f1": f1_score(y, 1 - df.gaze_on_screen)}])
    rule_res.to_csv(OUT / "hand_rule.csv", index=False)

    # 4. depth-3 tree rules ----------------------------------------------------
    tree = DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE).fit(X_all, y)
    rules = export_text(tree, feature_names=list(X_all.columns))
    tree_acc = cv_scores(DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE), X_all, y, sp, grp)

    imp = pd.Series(RandomForestClassifier(300, random_state=config.RANDOM_STATE, n_jobs=-1)
                    .fit(X_all, y).feature_importances_, index=X_all.columns).sort_values(ascending=False)
    imp.to_csv(OUT / "rf_importance.csv", header=["importance"])

    fmt = lambda d: d.to_markdown(index=False, floatfmt=".3f")
    md = ["# Mendeley baselines", "",
          f"Rows after removing exact duplicates: {len(df)} (attentive {(y == 0).sum()}, inattentive {(y == 1).sum()}).",
          f"Blocked split = {N_BLOCKS} contiguous chunks of the file kept whole, GroupKFold(5).", "",
          "## 1. Models: random vs blocked split", "", fmt(res1), "",
          "Near-identical rows between train and test:", "", fmt(leak), "",
          "## 2. Feature groups (random forest, blocked split)", "", fmt(res2), "",
          "## 3. Shortcut checks (decision tree depth 4, blocked split)", "", fmt(res3), "",
          "Label by gaze_on_screen and phone_present:", "", ct.to_markdown(), "",
          "Hand-written rules (no training, whole dataset):", "", fmt(rule_res), "",
          "## 4. Depth-3 tree", "", f"Blocked CV: {tree_acc}", "", "```", rules, "```", "",
          "## Top 15 random forest importances", "", imp.head(15).to_frame("importance").to_markdown(floatfmt=".3f")]
    (OUT / "baselines_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
