"""NSL-KDD: Decision Tree + SVM (binary: normal = 0, attack = 1).

Run from the repo root:
    python src/nsl_kdd.py

Needs: data/nsl_kdd/KDDTrain+.txt and data/nsl_kdd/KDDTest+.txt
Writes: results/nsl_kdd_results.json and models/nsl_kdd_*.joblib
"""
import json
import os
import time

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from evaluate import evaluate_model   # works because src/ is on the path when you run src/nsl_kdd.py

# SVM is slow on ~126k rows. Train it on a stratified sample.
# Set to None to train on ALL rows (can take 20+ minutes).
SVM_SAMPLE = 30000

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_srv_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "label", "difficulty"]

# 1) load
train = pd.read_csv("data/nsl_kdd/KDDTrain+.txt", names=COLS)
test = pd.read_csv("data/nsl_kdd/KDDTest+.txt", names=COLS)
print("train:", train.shape, " test:", test.shape)

# 2) binary target: normal = 0, any attack = 1
for df in (train, test):
    df["target"] = (df["label"] != "normal").astype(int)
    df.drop(columns=["label", "difficulty"], inplace=True)
print("train class counts:\n", train["target"].value_counts())

# 3) preprocessing: one-hot the 3 text columns, scale the numbers
cat = ["protocol_type", "service", "flag"]
num = [c for c in train.columns if c not in cat + ["target"]]
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", StandardScaler(), num),
])

X_train, y_train = train.drop(columns="target"), train["target"]
X_test, y_test = test.drop(columns="target"), test["target"]

# 4) models
# clone(pre) gives each model its OWN copy of the preprocessor. If both models
# share one `pre`, training the SVM re-fits it and breaks the Decision Tree.
dt = Pipeline([("pre", clone(pre)), ("clf", DecisionTreeClassifier(max_depth=15, random_state=42))])
svm = Pipeline([("pre", clone(pre)), ("clf", SVC(kernel="rbf", C=1.0, gamma="scale"))])

t0 = time.time()
dt.fit(X_train, y_train)
print(f"Decision Tree trained in {time.time() - t0:.1f}s")

if SVM_SAMPLE:
    X_svm, _, y_svm, _ = train_test_split(
        X_train, y_train, train_size=SVM_SAMPLE, stratify=y_train, random_state=42)
else:
    X_svm, y_svm = X_train, y_train
t0 = time.time()
svm.fit(X_svm, y_svm)
print(f"SVM trained on {len(X_svm)} rows in {time.time() - t0:.1f}s")

# 5) evaluate on the official test file
res_dt = evaluate_model(y_test, dt.predict(X_test), "Decision Tree", "NSL-KDD")
res_svm = evaluate_model(y_test, svm.predict(X_test), "SVM", "NSL-KDD")

# 6) save
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
with open("results/nsl_kdd_results.json", "w") as f:
    json.dump([res_dt, res_svm], f, indent=2)
joblib.dump(dt, "models/nsl_kdd_decision_tree.joblib")
joblib.dump(svm, "models/nsl_kdd_svm.joblib")
print("\nSaved results/nsl_kdd_results.json and models/")



