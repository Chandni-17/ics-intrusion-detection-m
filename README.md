# AI-Based Industrial Cybersecurity Log Anomaly Detection System

An AI-powered cybersecurity project that detects suspicious activities and anomalies in industrial and network security logs using Machine Learning.

## Live Dashboard

**[Open the Streamlit Dashboard](https://ics-intrusion-detection-m-eow4gwpcfnorffogkegh2n.streamlit.app/)**

The dashboard provides an interactive interface for exploring datasets, comparing machine learning models, and detecting anomalies in uploaded log data.

## Project Overview

The goal of this project is to identify potentially malicious or abnormal activities in security logs using supervised machine learning.

The system uses two machine learning algorithms:

- Decision Tree
- Support Vector Machine (SVM)

It works with three public datasets:

- Kaggle Cybersecurity Intrusion Detection Dataset
- HDFS Log Dataset
- NSL-KDD Dataset

## Main Features

- Data exploration and preprocessing
- Dataset preparation and feature encoding
- Decision Tree and SVM model training
- Model evaluation using accuracy, precision, recall, F1-score, and false positive rate
- Confusion matrix generation
- Model comparison and visualization
- Saved model artifacts for inference
- CSV-based anomaly detection
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Plotly
- Streamlit
- Joblib
- Pytest
- Git and GitHub

## Project Structure

```text
ics-intrusion-detection-m/
│
├── app/
│   └── dashboard.py
│
├── data/
│   └── raw/                 # Local datasets (not committed)
│
├── models/
│   ├── hdfs/
│   ├── kaggle/
│   ├── nsl_kdd_decision_tree.joblib
│   └── nsl_kdd_svm.joblib
│
├── results/
│   ├── comparison_chart.png
│   ├── comparison_table.csv
│   ├── kaggle_dataset_summary.json
│   ├── nsl_kdd_results.json
│   └── confusion matrix images
│
├── src/
│   ├── compare.py
│   ├── evaluate.py
│   ├── explore_kaggle.py
│   ├── nsl_kdd.py
│   ├── predict.py
│   ├── prepare_hdfs.py
│   └── prepare_kaggle.py
│
├── tests/
│   ├── test_dashboard.py
│   └── test_predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Chandni-17/ics-intrusion-detection-m.git
cd ics-intrusion-detection-m
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Dashboard Locally

Start the Streamlit application:

```bash
python -m streamlit run app/dashboard.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

You can also use the live dashboard link without running the application locally.

## Machine Learning Models

The project uses two supervised machine learning algorithms.

| Algorithm | Purpose |
|---|---|
| Decision Tree | Classifies log records into normal and anomalous activities |
| Support Vector Machine | Separates normal and anomalous records using a classification boundary |

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate
- Confusion Matrix

## Dataset Information

The project uses Kaggle, HDFS, and NSL-KDD datasets for model development and evaluation.

Raw datasets are not included in the GitHub repository because of their size and to avoid committing unnecessary data files. Download and prepare the required datasets locally before running the corresponding training or preprocessing scripts.

The dashboard uses saved model artifacts and available evaluation summaries. Some dataset statistics or detection options may be unavailable if their required raw data files are not present.

## Testing

Run the project tests using:

```bash
python -m pytest -v
```

## Team Contributions

This project was developed collaboratively.

**Member A**
- Kaggle dataset exploration and preparation
- HDFS preprocessing and inference integration
- Shared model evaluation functionality
- Model prediction pipeline
- Streamlit dashboard development
- Dashboard testing and integration

**Member B**
- NSL-KDD dataset integration
- Decision Tree and SVM training on NSL-KDD
- Model comparison and evaluation artifacts

## Future Improvements

- Support for additional industrial log datasets
- Real-time log monitoring
- Improved anomaly detection models
- More comprehensive dataset comparisons
- Alert generation for suspicious activities
- Integration with industrial security monitoring systems

## License

This project is developed for academic and educational purposes.
