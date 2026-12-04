# ROADMAP — AI-Based Industrial Cybersecurity Log Anomaly Detection System

> **This file is the team's single source of truth.** If anything in chat, notes or memory
> disagrees with this file, this file wins. Update it (and commit) when a decision changes.

- **Institute:** Shri Shankaracharya Technical Campus, Bhilai — CSE (AI ML & AI), B.Tech Sem V
- **Guide:** Dr. Avinash Dhole
- **Team:** Member A = ____________________  |  Member B = ____________________
  (Chandni Dewangan, K Laxmi Narayan Rao — decide who is A and who is B, then write names above)
- **Time available:** 3 days
- **Environment:** Windows 11 + VS Code + Python 3.10+

---

## 1. Approved scope (after teacher's suggestion)

The guide suggested **supervised learning (SVM, Decision Tree)** on **2–3 dataset categories**.
The synopsis originally promised unsupervised/deep models. Scope is now:

| Part | Original synopsis | **Current plan** |
|---|---|---|
| Goal | Detect abnormal behaviour in logs | Same |
| Pipeline | Collect → preprocess → features → model → evaluate → dashboard | Same |
| Models | Isolation Forest, Autoencoder, LSTM, ensemble | **Decision Tree + SVM (supervised)** |
| Parsing | Drain | Dropped (HDFS used in pre-processed form) |
| Datasets | HDFS, BGL, simulated ICS logs | **Kaggle intrusion + NSL-KDD + HDFS_v1** |
| Simulation | OpenPLC / Modbus | Dropped |
| Metrics | Precision, recall, F1, FPR | Same (+ confusion matrix) |
| Dashboard | Flask | **Streamlit (recommended) — PENDING APPROVAL; fallback = Flask** |

**Moved to "Future Scope — Not Required Now":** Isolation Forest, Autoencoder, LSTM, Drain parsing,
ensemble scoring, BGL, simulated ICS logs, SHAP, real-time streaming.

**Report wording to use:** "Supervised models are used as a baseline on labelled public datasets,
as suggested by the project guide. Unsupervised and sequence-based models are future work for
settings where labelled attacks are scarce."

> Also update the title slide, objectives and expected-outcome slides in the PPT to match this scope.

---

## 2. Datasets (3 categories)

| ID | Category | Dataset | Link | Files to use |
|---|---|---|---|---|
| A | Session / authentication | Cybersecurity Intrusion Detection (Kaggle, dnkumars) | https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset | the CSV |
| B | Network intrusion | NSL-KDD | https://zenodo.org/records/17424143 | `KDDTrain+.txt`, `KDDTest+.txt` (no header row — add column names) |
| C | System logs | HDFS_v1 (Loghub) | https://github.com/logpai/loghub | `Event_occurrence_matrix.csv`, `anomaly_label.csv` (NOT the 1.47 GiB raw log) |

Optional backup for B: UNSW-NB15 — https://www.kaggle.com/datasets/dhoogla/unswnb15

**Cut order if time runs short:** drop C first. A + B still satisfy "2–3 categories".

Never commit raw data to Git (large files). Keep it in `data/raw/` and list it in `.gitignore`.

---

## 3. Models and evaluation

- **Decision Tree** — fast, explainable (good for viva).
- **SVM** — slow with RBF kernel on big data → train on a ~20,000-row sample, or use `LinearSVC`.
- Use `class_weight="balanced"` because attacks are rare.
- Light tuning only (`max_depth`, SVM `C`).
- Metrics on held-out test data: **precision, recall, F1, false-positive rate, confusion matrix**.
  Do not rely on accuracy alone.
- Save trained models with `joblib` into `models/`.

---

## 4. Work distribution

Each member owns their datasets **end to end** (prepare → Decision Tree → SVM → evaluate),
so nobody is blocked waiting for the other.

| | **Member A** | **Member B** |
|---|---|---|
| Datasets | A (Kaggle) and C (HDFS) | B (NSL-KDD) |
| Models | DT + SVM on own datasets | DT + SVM on own datasets |
| Shared / extra | Creates GitHub repo + folder structure + `src/evaluate.py` | Builds combined comparison table + plots |
| Day 3 main job | Dashboard | README, report results section, PPT update |

Both members: on Day 3, **swap and review each other's code**, so both can explain the whole project in a viva.

### Git rules (solo-dev style, kept simple)
- `main` always works. Work on branches: `memberA/<task>` and `memberB/<task>`.
- Commit small, with meaningful messages. Pull before you push.
- Never commit: datasets, `.venv`, passwords/keys, `.pkl` files if large.

---

## 5. Proposed folder structure

```
log-anomaly-detection/
├── data/
│   ├── raw/            # downloaded datasets (NOT committed)
│   └── processed/      # cleaned train/test files
├── notebooks/          # exploration
├── src/
│   ├── evaluate.py     # shared metrics function (Member A)
│   ├── prepare_kaggle.py   # Member A
│   ├── prepare_hdfs.py     # Member A
│   ├── prepare_nslkdd.py   # Member B
│   └── train_*.py          # DT + SVM scripts per dataset (owner of that dataset)
├── models/             # saved .pkl models
├── results/            # metrics tables, confusion matrices, charts
├── app/                # dashboard (Member A)
├── ROADMAP.md
├── README.md           # Member B
├── requirements.txt
└── .gitignore
```

---

## 6. Three-day plan (tick the boxes as tasks are VERIFIED, not just written)

### Day 1 — Setup and data
- [ ] **Both (~45 min):** install Python, VS Code, Git. A creates GitHub repo; B clones it. Create `.venv`; install `pandas numpy scikit-learn matplotlib joblib`. *Checkpoint: `python --version` and imports work.*
- [ ] **A:** download datasets A and C; explore (shape, labels, nulls); clean; train/test split. *Checkpoint: class counts printed.*
- [ ] **B:** download NSL-KDD; add column names; explore; encode categorical columns; scale; split. *Checkpoint: class counts printed.*
- [ ] **A:** write `src/evaluate.py` (prints precision, recall, F1, FPR; saves confusion matrix). *Checkpoint: runs on a dummy example.*

### Day 2 — Models and evaluation
- [ ] **Both:** train Decision Tree on own datasets and evaluate. *Checkpoint: metrics table per dataset.*
- [ ] **Both:** train SVM (sampled or linear) and evaluate. *Checkpoint: metrics table per dataset.*
- [ ] **Both:** light tuning; save models with `joblib`. *Checkpoint: `.pkl` files in `models/`.*
- [ ] **B:** combine all results into `results/results.csv` + one comparison bar chart.

### Day 3 — Dashboard, docs, testing
- [ ] **A:** minimal dashboard: upload CSV → choose dataset + model → predictions with severity (from predicted probability) + results table. *Checkpoint: runs in browser.*
- [ ] **B:** `README.md`, report results section, PPT update.
- [ ] **Both:** test valid / invalid / empty inputs; cross-review each other's code; final commit and push.

---

## 7. Definition of Done (project)
- [ ] Pipeline runs for each dataset used (A, B, and C if time permits)
- [ ] Decision Tree and SVM trained and evaluated on each
- [ ] Results table + confusion matrices + comparison chart saved in `results/`
- [ ] Dashboard runs and shows predictions with severity
- [ ] Failure cases tested (wrong file, empty file, missing columns)
- [ ] README explains setup, how to run, results, known limitations
- [ ] PPT and report match this scope
- [ ] Everything committed and pushed; no data / secrets / `.venv` in Git
- [ ] Both members can explain every step

---

## 8. Known limitations (write these in the report)
- Kaggle dataset A is synthetic and tabular, not real log text.
- HDFS has very few distinct event-count patterns, so a random split can repeat the same pattern in train and test and inflate scores. Mention this when reporting HDFS results.
- NSL-KDD is an older benchmark.
- Supervised models need labelled data, which is scarce in real industrial settings (hence unsupervised future work).
- Severity levels are derived from predicted probability thresholds that we choose ourselves.

---

## 9. Pending decisions
- [ ] Teacher informed about the scope change
- [ ] Dashboard framework approved: Streamlit (recommended) / Flask
- [ ] Member A / Member B names filled in at the top
- [ ] Column names and label column of Kaggle dataset A verified after download

---

## 10. Progress log (add one line per session)

| Date | Done | Verified? | Next |
|---|---|---|---|
| | | | |
