# ics-intrusion-detection-m
Supervised ML (Decision Tree, SVM) based Intrusion Detection - Minor Project, SSTC

## Run the Streamlit dashboard

From the project root, install the pinned dependencies and start the dashboard:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

The dashboard reads saved evaluation metrics from `models/*/*.metadata.json` and
`results/nsl_kdd_results.json`, and reads class labels from the project datasets.
Keep the existing `models/` and dataset files in place for their corresponding
views. Log prediction currently supports Kaggle and HDFS through `src/predict.py`;
NSL-KDD metrics and dataset analysis are available, but its saved models do not
have a supported raw-record inference path in that module.
