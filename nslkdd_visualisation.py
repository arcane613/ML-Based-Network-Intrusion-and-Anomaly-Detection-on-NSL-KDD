"""
NSL-KDD DATA VISUALISATION
==========================
Draws the dataset charts and saves them as PNG files in ./eda_charts

Needs in the SAME folder:  KDDTrain.csv  and  KDDTest.csv
Install (in your venv):    uv pip install pandas numpy matplotlib seaborn
Run:                       python nslkdd_visualisation.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
BASE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "eda_charts"
OUT.mkdir(exist_ok=True)
BLUE, AQUA, ORANGE = "#257de0", "#00b894", "#f47230"

# ------------------------------------------------------------------
# 1. Load the data and add the family labels
# ------------------------------------------------------------------
train = pd.read_csv(BASE / "KDDTrain.csv")
test = pd.read_csv(BASE / "KDDTest.csv")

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
    d["class"] = np.where(d["attack"] == "normal", "Normal", "Attack")

print("Train:", train.shape, " Test:", test.shape)
print("Features: 41 | Label column: 'attack' | Missing values:",
      int(train.isnull().sum().sum() + test.isnull().sum().sum()))


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=130)
    plt.show()


# ------------------------------------------------------------------
# 2. Traffic family share: train vs test
# ------------------------------------------------------------------
order = ["Normal", "DoS", "Probe", "R2L", "U2R"]
share = pd.DataFrame({
    "Train file": train["family"].value_counts(normalize=True).reindex(order) * 100,
    "Test file": test["family"].value_counts(normalize=True).reindex(order) * 100,
})
ax = share.plot(kind="bar", color=[BLUE, AQUA], figsize=(8, 4.5), rot=0, width=0.7)
ax.set_title("Share of each traffic family (% of file)")
ax.set_ylabel("% of connections")
for c in ax.containers:
    ax.bar_label(c, fmt="%.1f", fontsize=8, padding=2)
save("01_family_share")

# ------------------------------------------------------------------
# 3. Top 10 attack types in training
# ------------------------------------------------------------------
top = train[train["attack"] != "normal"]["attack"].value_counts().head(10)
plt.figure(figsize=(8, 5))
top.sort_values().plot(kind="barh", color=BLUE)
plt.title("Top 10 attack types in the training file")
plt.xlabel("connections")
save("02_top_attack_types")

# ------------------------------------------------------------------
# 4. Protocol by class (stacked)
# ------------------------------------------------------------------
proto = pd.crosstab(train["protocol_type"], train["class"])[["Normal", "Attack"]]
proto.plot(kind="barh", stacked=True, color=[BLUE, ORANGE], figsize=(8, 3.8))
plt.title("Protocol by class (training file)")
plt.xlabel("connections")
plt.ylabel("")
save("03_protocol_by_class")

# ------------------------------------------------------------------
# 5. Normal vs attack behaviour
# ------------------------------------------------------------------
g = train.groupby("class")
behave = pd.DataFrame({
    "Share logged in": g["logged_in"].mean() * 100,
    "Median same-service rate": g["same_srv_rate"].median() * 100,
    "Median SYN-error rate": g["serror_rate"].median() * 100,
}).T[["Normal", "Attack"]]
ax = behave.plot(kind="bar", color=[BLUE, ORANGE], figsize=(8, 4.5), rot=0, width=0.7)
ax.set_title("Normal vs attack behaviour (%, training file)")
ax.set_ylabel("%")
for c in ax.containers:
    ax.bar_label(c, fmt="%.1f", fontsize=8, padding=2)
save("04_normal_vs_attack_behaviour")

# ------------------------------------------------------------------
# 6. Extra: distributions of key numeric features (log scale)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["src_bytes", "dst_bytes", "count"]):
    for cls, color in [("Normal", BLUE), ("Attack", ORANGE)]:
        vals = train.loc[train["class"] == cls, col]
        ax.hist(np.log1p(vals), bins=40, alpha=0.6, color=color, label=cls)
    ax.set_title(f"{col} (log scale)")
    ax.set_xlabel(f"log(1 + {col})")
axes[0].legend()
save("05_feature_distributions")

# ------------------------------------------------------------------
# 7. Extra: correlation heatmap of the numeric features
# ------------------------------------------------------------------
num = train.select_dtypes("number").drop(columns=["level"], errors="ignore")
num = num.loc[:, num.nunique() > 1]       # drop constant columns
plt.figure(figsize=(11, 9))
sns.heatmap(num.corr(), cmap="coolwarm", center=0, xticklabels=True, yticklabels=True)
plt.title("Correlation between numeric features")
plt.xticks(fontsize=6)
plt.yticks(fontsize=6)
save("06_correlation_heatmap")

# ------------------------------------------------------------------
# 8. Extra: seen vs unseen attack types in the test file
# ------------------------------------------------------------------
seen = set(train["attack"])
atk = test[test["attack"] != "normal"].copy()
atk["Seen in training?"] = np.where(atk["attack"].isin(seen), "Seen", "Never seen")
counts = atk["Seen in training?"].value_counts()
plt.figure(figsize=(5, 4))
counts.plot(kind="bar", color=[BLUE, ORANGE], rot=0)
plt.title("Test attacks: seen vs never seen in training")
plt.ylabel("connections")
save("07_seen_vs_unseen")

print("\nSaved charts in:", OUT)
