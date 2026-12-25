"""
ML-BASED NETWORK INTRUSION AND ANOMALY DETECTION  (NSL-KDD)
===========================================================
Files needed in the SAME folder as this script:
    KDDTrain.csv   (125,973 connections)
    KDDTest.csv    ( 22,544 connections)

Run:   python nslkdd_ids_project.py
Needs: pip install pandas numpy matplotlib seaborn scikit-learn

What it does
    1. Loads and explores the data
    2. Groups attacks into 4 families (DoS, Probe, R2L, U2R)
    3. Preprocesses (one-hot encoding, scaling fitted on TRAIN only)
    4. Supervised models: Logistic Regression, Decision Tree, Random Forest
    5. Anomaly detector: Isolation Forest trained on NORMAL traffic only
    6. Evaluates everything on the separate test file
    7. Multi-class attack-family detection and feature importance
    8. Saves charts to ./charts and tables to ./results
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")
SEED = 42
BASE = Path(__file__).parent
CHARTS = BASE / "charts"
RESULTS = BASE / "results"
CHARTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(CHARTS / f"{name}.png", dpi=120)
    plt.close()


# ------------------------------------------------------------------
# STEP 1: Load the data
# ------------------------------------------------------------------
train = pd.read_csv(BASE / "KDDTrain.csv")
test = pd.read_csv(BASE / "KDDTest.csv")
print("Train:", train.shape, " Test:", test.shape)
print("Missing values:", int(train.isnull().sum().sum()), "/", int(test.isnull().sum().sum()))
print("Duplicate rows in train:", int(train.duplicated().sum()))

# The last two columns are "attack" (the label) and "level" (difficulty score).
# We keep "attack" and drop "level" because it is not a real network feature.

# ------------------------------------------------------------------
# STEP 2: Create labels (binary and attack family)
# ------------------------------------------------------------------
FAMILY = {"normal": "Normal"}
for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
          "udpstorm", "processtable", "mailbomb", "worm"]:
    FAMILY[a] = "DoS"
for a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]:
    FAMILY[a] = "Probe"
for a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
          "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
          "httptunnel", "sendmail", "named"]:
    FAMILY[a] = "R2L"
for a in ["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm", "ps"]:
    FAMILY[a] = "U2R"

for d in (train, test):
    d["family"] = d["attack"].map(FAMILY)
    d["binary"] = (d["attack"] != "normal").astype(int)   # 0 normal, 1 attack

unmapped = set(test["attack"]) - set(FAMILY)
print("Unmapped attack names (should be empty):", unmapped)

print("\nTrain class counts:\n", train["family"].value_counts())
print("\nTest class counts:\n", test["family"].value_counts())
unseen = sorted(set(test["attack"]) - set(train["attack"]))
print(f"\n{len(unseen)} attack types appear ONLY in the test file (never seen in training):")
print(unseen)

# Chart 1: class distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
order = ["Normal", "DoS", "Probe", "R2L", "U2R"]
for a, d, t in zip(ax, (train, test), ("Train", "Test")):
    d["family"].value_counts().reindex(order).plot(kind="bar", ax=a, color="steelblue", rot=0)
    a.set_title(f"{t} file: traffic by family")
    a.set_ylabel("connections")
save("01_class_distribution")

# ------------------------------------------------------------------
# STEP 3: Preprocessing
# ------------------------------------------------------------------
drop_cols = ["attack", "level", "family", "binary"]
cat_cols = ["protocol_type", "service", "flag"]

X_train = pd.get_dummies(train.drop(columns=drop_cols), columns=cat_cols)
X_test = pd.get_dummies(test.drop(columns=drop_cols), columns=cat_cols)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)   # same columns as train

scaler = StandardScaler().fit(X_train)          # learn scaling from TRAIN only
Xtr = scaler.transform(X_train)
Xte = scaler.transform(X_test)
ytr, yte = train["binary"].values, test["binary"].values
print("\nFeatures after encoding:", Xtr.shape[1])

# ------------------------------------------------------------------
# STEP 4: Supervised models (binary: normal vs attack)
# ------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
}

rows, preds, scores = [], {}, {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    s = m.predict_proba(Xte)[:, 1]
    preds[name], scores[name] = p, s
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(yte, p),
        "Precision": precision_score(yte, p),
        "Recall": recall_score(yte, p),
        "F1": f1_score(yte, p),
        "ROC-AUC": roc_auc_score(yte, s),
    })

# ------------------------------------------------------------------
# STEP 5: Anomaly detection - learn NORMAL traffic only
# ------------------------------------------------------------------
Xtr_normal = Xtr[ytr == 0]
iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED, n_jobs=-1)
iso.fit(Xtr_normal)                              # no attack labels used
p = (iso.predict(Xte) == -1).astype(int)         # -1 = anomaly -> predicted attack
s = -iso.decision_function(Xte)                  # higher = more abnormal
preds["Isolation Forest"], scores["Isolation Forest"] = p, s
rows.append({
    "Model": "Isolation Forest (anomaly)",
    "Accuracy": accuracy_score(yte, p),
    "Precision": precision_score(yte, p),
    "Recall": recall_score(yte, p),
    "F1": f1_score(yte, p),
    "ROC-AUC": roc_auc_score(yte, s),
})

# ------------------------------------------------------------------
# STEP 6: Results table, confusion matrices, ROC curves
# ------------------------------------------------------------------
table = pd.DataFrame(rows).set_index("Model").round(4)
table.to_csv(RESULTS / "model_comparison.csv")
print("\n=========== RESULTS ON KDDTest (binary) ===========")
print(table)

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, p) in zip(axes, preds.items()):
    ConfusionMatrixDisplay.from_predictions(
        yte, p, display_labels=["Normal", "Attack"], ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
    ax.grid(False)
save("02_confusion_matrices")

plt.figure(figsize=(6, 5))
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(yte, s)
    plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yte, s):.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curves on KDDTest")
plt.legend(fontsize=8)
save("03_roc_curves")

# Metrics bar chart
table[["Precision", "Recall", "F1"]].plot(kind="bar", figsize=(8, 4), rot=15)
plt.title("Precision, recall and F1 on KDDTest")
plt.ylim(0, 1)
save("04_metrics_bar")

# ------------------------------------------------------------------
# STEP 7: Which attack families are caught? (recall per family)
# ------------------------------------------------------------------
fam = test["family"].values
fam_rows = []
for name, p in preds.items():
    row = {"Model": name}
    for f in ["DoS", "Probe", "R2L", "U2R"]:
        mask = fam == f
        row[f] = p[mask].mean()          # share of that family flagged as attack
    fam_rows.append(row)
fam_table = pd.DataFrame(fam_rows).set_index("Model").round(3)
fam_table.to_csv(RESULTS / "recall_by_family.csv")
print("\n=========== RECALL BY ATTACK FAMILY ===========")
print(fam_table)
print("Test connections per family:", test["family"].value_counts().to_dict())

plt.figure(figsize=(8, 4.5))
sns.heatmap(fam_table, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
plt.title("Share of each attack family detected")
save("05_recall_by_family")

# Detection of attacks NEVER seen in training
seen_mask = test["attack"].isin(set(train["attack"])).values
atk = yte == 1
unseen_rows = []
for name, p in preds.items():
    unseen_rows.append({
        "Model": name,
        "Recall on KNOWN attack types": p[atk & seen_mask].mean(),
        "Recall on UNSEEN attack types": p[atk & ~seen_mask].mean(),
    })
unseen_table = pd.DataFrame(unseen_rows).set_index("Model").round(3)
unseen_table.to_csv(RESULTS / "known_vs_unseen_attacks.csv")
print("\n=========== KNOWN vs UNSEEN ATTACK TYPES ===========")
print(unseen_table)
print("Attack rows in test: known =", int((atk & seen_mask).sum()),
      " unseen =", int((atk & ~seen_mask).sum()))

unseen_table.plot(kind="bar", figsize=(8, 4), rot=15)
plt.title("Detection of known vs never-seen attack types")
plt.ylim(0, 1)
save("06_known_vs_unseen")

# ------------------------------------------------------------------
# STEP 8: Multi-class (which family of attack?) with Random Forest
# ------------------------------------------------------------------
rf_multi = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
rf_multi.fit(Xtr, train["family"])
pm = rf_multi.predict(Xte)
print("\n=========== MULTI-CLASS (Random Forest) ===========")
print(classification_report(test["family"], pm, zero_division=0, digits=3))
report = pd.DataFrame(classification_report(test["family"], pm, zero_division=0,
                                            output_dict=True)).T.round(3)
report.to_csv(RESULTS / "multiclass_report.csv")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    test["family"], pm, labels=order, ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Random Forest: attack family (test)")
ax.grid(False)
save("07_multiclass_confusion")

# ------------------------------------------------------------------
# STEP 9: Feature importance
# ------------------------------------------------------------------
imp = pd.Series(models["Random Forest"].feature_importances_, index=X_train.columns)
top = imp.sort_values(ascending=False).head(15)
top.to_csv(RESULTS / "top15_features.csv")
print("\n=========== TOP 15 FEATURES ===========")
print(top.round(4))

plt.figure(figsize=(8, 6))
top.sort_values().plot(kind="barh", color="slateblue")
plt.title("Top 15 features (Random Forest)")
save("08_feature_importance")

print("\nDone. Charts in:", CHARTS)
print("Tables in:", RESULTS)
