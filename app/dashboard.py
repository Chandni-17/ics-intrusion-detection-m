"""Streamlit SOC dashboard for the industrial log anomaly detection project."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_predictor

DATASETS = {
    "Kaggle": "kaggle",
    "HDFS": "hdfs",
    "NSL-KDD": "nsl_kdd",
}
PREDICTION_MODELS = {
    "Kaggle": {"Decision Tree": "decision_tree", "SVM (RBF)": "svm_rbf"},
    "HDFS": {"Decision Tree": "decision_tree", "SVM (Linear)": "svm_linear"},
}
METADATA_FILES = (
    ("Kaggle", "Decision Tree", Path("models/kaggle/decision_tree.metadata.json")),
    ("Kaggle", "SVM (RBF)", Path("models/kaggle/svm_rbf.metadata.json")),
    ("HDFS", "Decision Tree", Path("models/hdfs/decision_tree.metadata.json")),
    ("HDFS", "SVM (Linear)", Path("models/hdfs/svm_linear.metadata.json")),
)
NSL_RESULTS_FILE = Path("results/nsl_kdd_results.json")
KAGGLE_SUMMARY_FILE = Path("results/kaggle_dataset_summary.json")
DATASET_FILES = {
    "Kaggle": Path("data/raw/kaggle_intrusion/cybersecurity_intrusion_data.csv"),
    "HDFS": Path("data/raw/hdfs_v1/anomaly_label.csv"),
    "NSL-KDD": (
        Path("data/nsl_kdd/KDDTrain+.txt"),
        Path("data/nsl_kdd/KDDTest+.txt"),
    ),
}


def _load_kaggle_summary(project_root: Path) -> dict[str, Any]:
    summary_path = project_root / KAGGLE_SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    if not isinstance(summary, dict):
        raise ValueError(f"Kaggle summary must be a JSON object: {summary_path}")
    if summary.get("dataset") != "Kaggle" or summary.get("label_column") != "attack_detected":
        raise ValueError(
            f"Kaggle summary must identify the attack_detected label column: "
            f"{summary_path}"
        )

    total = summary.get("total_records")
    normal = summary.get("normal_records")
    anomaly = summary.get("anomaly_records")
    counts = (total, normal, anomaly)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in counts
    ):
        raise ValueError(f"Kaggle summary contains invalid record counts: {summary_path}")
    if total != normal + anomaly:
        raise ValueError(
            f"Kaggle summary total does not match class counts: {summary_path}"
        )

    return {
        "dataset": "Kaggle",
        "total": total,
        "normal": normal,
        "anomaly": anomaly,
        "source": str(KAGGLE_SUMMARY_FILE),
    }


def _metric_row(
    dataset: str,
    model: str,
    evaluation: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    confusion = evaluation.get("confusion_matrix")
    if (
        not isinstance(confusion, list)
        or len(confusion) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in confusion)
    ):
        confusion = None
    if confusion is None:
        counts = [evaluation.get(name) for name in ("tn", "fp", "fn", "tp")]
        if all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in counts
        ):
            tn, fp, fn, tp = counts
            confusion = [[tn, fp], [fn, tp]]

    return {
        "dataset": dataset,
        "model": model,
        "accuracy": evaluation.get("accuracy"),
        "precision": evaluation.get("precision_positive", evaluation.get("precision")),
        "recall": evaluation.get("recall_positive", evaluation.get("recall")),
        "f1": evaluation.get("f1_positive", evaluation.get("f1")),
        "fpr": evaluation.get("false_positive_rate", evaluation.get("fpr")),
        "confusion_matrix": confusion,
        "source": source,
    }


def _load_metrics(project_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    for dataset, model, relative_path in METADATA_FILES:
        path = project_root / relative_path
        try:
            metadata = json.loads(path.read_text(encoding="utf-8-sig"))
            evaluation = metadata["evaluation"]
            rows.append(
                _metric_row(
                    dataset,
                    model,
                    evaluation,
                    str(relative_path),
                )
            )
        except FileNotFoundError:
            warnings.append(f"Metrics unavailable: {relative_path} was not found.")
        except (json.JSONDecodeError, KeyError, TypeError, UnicodeError) as error:
            warnings.append(f"Could not read metrics from {relative_path}: {error}")
        except OSError as error:
            warnings.append(f"Could not read metrics from {relative_path}: {error}")

    nsl_path = project_root / NSL_RESULTS_FILE
    try:
        nsl_results = json.loads(nsl_path.read_text(encoding="utf-8-sig"))
        for result in nsl_results:
            model_name = str(result.get("model", ""))
            if model_name not in {"Decision Tree", "SVM"}:
                continue
            rows.append(
                _metric_row(
                    "NSL-KDD",
                    model_name,
                    result,
                    str(NSL_RESULTS_FILE),
                )
            )
    except FileNotFoundError:
        warnings.append(f"Metrics unavailable: {NSL_RESULTS_FILE} was not found.")
    except (json.JSONDecodeError, AttributeError, TypeError, UnicodeError) as error:
        warnings.append(f"Could not read metrics from {NSL_RESULTS_FILE}: {error}")
    except OSError as error:
        warnings.append(f"Could not read metrics from {NSL_RESULTS_FILE}: {error}")

    return rows, warnings


@st.cache_data(show_spinner=False)
def load_metrics(project_root: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Load metrics only from the project's saved evaluation artifacts."""
    return _load_metrics(Path(project_root))


def _load_counts(dataset: str, project_root: Path) -> dict[str, Any]:
    if dataset == "Kaggle":
        path = project_root / DATASET_FILES[dataset]
        try:
            labels = pd.read_csv(path, usecols=["attack_detected"])["attack_detected"]
        except FileNotFoundError:
            return _load_kaggle_summary(project_root)
        numeric_labels = pd.to_numeric(labels, errors="coerce")
        if numeric_labels.isna().any() or not set(numeric_labels.unique()).issubset({0, 1}):
            raise ValueError("Kaggle attack_detected labels must contain only 0 and 1.")
        return {
            "dataset": dataset,
            "total": int(len(numeric_labels)),
            "normal": int((numeric_labels == 0).sum()),
            "anomaly": int((numeric_labels == 1).sum()),
            "source": str(DATASET_FILES[dataset]),
        }

    if dataset == "HDFS":
        path = project_root / DATASET_FILES[dataset]
        labels = pd.read_csv(path, usecols=["Label"])["Label"].astype(str).str.strip()
        counts = labels.value_counts()
        unknown = set(counts.index) - {"Normal", "Anomaly"}
        if unknown:
            raise ValueError(f"Unrecognized HDFS labels: {sorted(unknown)}")
        return {
            "dataset": dataset,
            "total": int(len(labels)),
            "normal": int(counts.get("Normal", 0)),
            "anomaly": int(counts.get("Anomaly", 0)),
            "source": str(DATASET_FILES[dataset]),
        }

    if dataset == "NSL-KDD":
        total = normal = anomaly = 0
        for relative_path in DATASET_FILES[dataset]:
            labels = pd.read_csv(
                project_root / relative_path,
                header=None,
                usecols=[41],
            ).iloc[:, 0].astype(str).str.strip().str.lower()
            total += len(labels)
            normal += int((labels == "normal").sum())
            anomaly += int((labels != "normal").sum())
        return {
            "dataset": dataset,
            "total": total,
            "normal": normal,
            "anomaly": anomaly,
            "source": "data/nsl_kdd/KDDTrain+.txt + KDDTest+.txt",
        }

    raise ValueError(f"Unsupported dataset: {dataset}")


@st.cache_data(show_spinner="Reading dataset labels...")
def load_dataset_counts(dataset: str, project_root: str) -> dict[str, Any]:
    """Return actual class counts, or a user-visible error for unavailable data."""
    try:
        return _load_counts(dataset, Path(project_root))
    except FileNotFoundError as error:
        return {
            "dataset": dataset,
            "error": f"Could not find labels for {dataset}: {error}",
        }
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError, KeyError) as error:
        return {"dataset": dataset, "error": f"Could not read {dataset} labels: {error}"}


@st.cache_data(show_spinner=False)
def load_sample_rows(dataset: str, project_root: str) -> pd.DataFrame:
    """Load a small local sample for the inference form."""
    root = Path(project_root)
    if dataset == "Kaggle":
        path = root / DATASET_FILES[dataset]
        return pd.read_csv(path, nrows=20)
    if dataset == "HDFS":
        path = root / "data/raw/hdfs_v1/Event_occurrence_matrix.csv"
        return pd.read_csv(path, nrows=20)
    raise ValueError(f"Sample records are not available for {dataset}.")


def _dark_layout(figure: Any, height: int = 340) -> Any:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d9e2ec"},
    )
    return figure


def _show_counts(counts: dict[str, Any]) -> None:
    if "error" in counts:
        st.warning(counts["error"])
        return
    columns = st.columns(3)
    columns[0].metric("Total records", f"{counts['total']:,}")
    columns[1].metric("Anomalies", f"{counts['anomaly']:,}")
    columns[2].metric("Normal", f"{counts['normal']:,}")
    st.caption(f"Label source: `{counts['source']}`")


def _dataset_metrics(
    rows: list[dict[str, Any]], dataset: str
) -> list[dict[str, Any]]:
    return [row for row in rows if row["dataset"] == dataset]


def _show_distribution(counts: dict[str, Any], height: int = 340) -> None:
    if "error" in counts:
        st.info("Class distribution is unavailable until the dataset labels are present.")
        return
    frame = pd.DataFrame(
        {
            "Class": ["Normal", "Anomaly"],
            "Records": [counts["normal"], counts["anomaly"]],
        }
    )
    figure = px.pie(
        frame,
        names="Class",
        values="Records",
        hole=0.68,
        color="Class",
        color_discrete_map={"Normal": "#2dd4bf", "Anomaly": "#fb7185"},
    )
    figure.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(_dark_layout(figure, height), width="stretch")


def _show_metric_comparison(rows: list[dict[str, Any]]) -> None:
    if not rows:
        st.info("No saved evaluation metrics are available for this dataset.")
        return
    frame = pd.DataFrame(rows)
    metrics = ["accuracy", "precision", "recall", "f1", "fpr"]
    melted = frame.melt(
        id_vars=["model"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(
        {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "fpr": "False positive rate",
        }
    )
    figure = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="model",
        barmode="group",
        range_y=[0, 1],
        color_discrete_sequence=["#2dd4bf", "#60a5fa"],
    )
    figure.update_yaxes(tickformat=".0%")
    st.plotly_chart(_dark_layout(figure), width="stretch")


def _show_confusion_matrix(row: dict[str, Any]) -> None:
    matrix = row.get("confusion_matrix")
    if matrix is None:
        st.caption(f"{row['model']}: no saved confusion matrix.")
        return
    figure = px.imshow(
        matrix,
        x=["Predicted normal", "Predicted anomaly"],
        y=["Actual normal", "Actual anomaly"],
        text_auto=True,
        color_continuous_scale=["#102a43", "#2dd4bf"],
        aspect="auto",
        labels={"x": "", "y": "", "color": "Records"},
        title=f"{row['dataset']} · {row['model']}",
    )
    st.plotly_chart(_dark_layout(figure, 360), width="stretch")


def _render_overview(
    dataset: str,
    counts: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    st.markdown(
        '<div class="hero"><div class="eyebrow">INDUSTRIAL SECURITY OPERATIONS</div>'
        '<h1>AI-Based Log Anomaly Detection</h1>'
        "<p>Monitor labelled security datasets and inspect supervised model performance "
        "with transparent, artifact-backed results.</p></div>",
        unsafe_allow_html=True,
    )
    st.subheader(f"{dataset} · operational snapshot")
    if "error" in counts:
        st.warning(counts["error"])
    else:
        dataset_rows = _dataset_metrics(rows, dataset)
        best = max(dataset_rows, key=lambda row: row["f1"] or -1, default=None)
        columns = st.columns(4)
        columns[0].metric("Total records", f"{counts['total']:,}")
        columns[1].metric("Detected anomalies", f"{counts['anomaly']:,}")
        columns[2].metric("Normal records", f"{counts['normal']:,}")
        if best and best["f1"] is not None:
            columns[3].metric(
                "Best saved F1",
                f"{best['f1']:.1%}",
                help=f"{best['model']} · held-out evaluation artifact",
            )
        else:
            columns[3].metric("Best saved F1", "Unavailable")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Class distribution")
        _show_distribution(counts)
    with right:
        st.markdown("#### Saved model performance")
        dataset_rows = _dataset_metrics(rows, dataset)
        if dataset_rows:
            view = pd.DataFrame(dataset_rows)[
                ["model", "accuracy", "precision", "recall", "f1", "fpr"]
            ].rename(
                columns={
                    "model": "Model",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1-score",
                    "fpr": "False positive rate",
                }
            )
            st.dataframe(
                view.style.format(
                    {
                        "Accuracy": "{:.2%}",
                        "Precision": "{:.2%}",
                        "Recall": "{:.2%}",
                        "F1-score": "{:.2%}",
                        "False positive rate": "{:.2%}",
                    },
                    na_rep="—",
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No saved evaluation metrics are available for this dataset.")

    if dataset == "HDFS":
        st.warning(
            "HDFS results use a random row split with substantial repeated-pattern "
            "overlap between train and test. The high score is not proof of "
            "generalization to unseen event patterns."
        )
    st.caption(
        "Performance values are read from saved evaluation artifacts; unavailable "
        "metrics are not estimated by the dashboard."
    )


def _render_performance(dataset: str, rows: list[dict[str, Any]]) -> None:
    st.title("Model performance")
    st.write(f"Decision Tree and SVM evaluation artifacts for **{dataset}**.")
    dataset_rows = _dataset_metrics(rows, dataset)
    if not dataset_rows:
        st.warning("No saved metrics are available for this dataset.")
        return

    _show_metric_comparison(dataset_rows)
    display = pd.DataFrame(dataset_rows)[
        ["model", "accuracy", "precision", "recall", "f1", "fpr"]
    ].rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "fpr": "False positive rate",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}",
                "False positive rate": "{:.2%}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### Confusion matrices")
    matrix_columns = st.columns(len(dataset_rows))
    for column, row in zip(matrix_columns, dataset_rows):
        with column:
            _show_confusion_matrix(row)


def _read_uploaded_csv(uploaded: Any) -> pd.DataFrame:
    if uploaded.size == 0:
        raise ValueError("The uploaded CSV is empty.")
    if uploaded.size > 50 * 1024 * 1024:
        raise ValueError("The uploaded CSV exceeds the 50 MB limit.")
    try:
        records = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The uploaded CSV has no readable columns or records.") from error
    if records.empty:
        raise ValueError("The uploaded CSV contains no data records.")
    if len(records) > 100_000:
        raise ValueError("The uploaded CSV exceeds the 100,000-record limit.")
    return records


def _render_prediction_result(result: pd.DataFrame) -> None:
    predicted_labels = result["predicted_label"].astype(str)
    anomaly_count = int((predicted_labels.str.lower() != "normal").sum())
    normal_count = int(len(result) - anomaly_count)
    left, right = st.columns(2)
    left.metric("NORMAL", f"{normal_count:,}")
    right.metric("ANOMALY", f"{anomaly_count:,}")

    probability_columns = [
        column
        for column in result.columns
        if column in {"probability_attack", "probability_anomaly"}
    ]
    if probability_columns:
        probability_column = probability_columns[0]
        confidence = result[probability_column].astype(float)
        st.caption(
            "Model probability estimate (not separately calibrated): "
            f"{confidence.iloc[0]:.1%}"
            if len(result) == 1
            else f"Mean model probability estimate (not separately calibrated): "
            f"{confidence.mean():.1%}"
        )
    elif "decision_score_class_1" in result.columns:
        score = result["decision_score_class_1"].astype(float)
        st.caption(
            "SVM decision score (uncalibrated margin; not a probability): "
            f"{score.iloc[0]:.4f}"
            if len(result) == 1
            else "SVM decision scores are available per record in the result list."
        )

    safe_result = pd.DataFrame(
        {
            "Record": range(1, len(result) + 1),
            "Prediction": predicted_labels.to_numpy(),
        }
    )
    for column in probability_columns:
        safe_result[column.replace("probability_", "Probability · ")] = result[
            column
        ].to_numpy()
    if "decision_score_class_1" in result.columns:
        safe_result["SVM decision score"] = result["decision_score_class_1"].to_numpy()
    st.dataframe(safe_result, hide_index=True, width="stretch")


def _render_detection(dataset: str) -> None:
    st.title("Log anomaly detection")
    st.write("Run the saved inference pipeline against a CSV or a local sample record.")
    if dataset not in PREDICTION_MODELS:
        st.info(
            "NSL-KDD models are saved as sklearn pipelines, but the existing "
            "`src/predict.py` inference API does not support NSL-KDD. Detection is "
            "disabled here to avoid duplicating or bypassing its preprocessing logic."
        )
        return

    model_label = st.selectbox("Model", list(PREDICTION_MODELS[dataset]))
    input_mode = st.radio(
        "Input source",
        [
            "Upload CSV",
            "Use a local sample record",
            "Edit a local sample record",
        ],
        horizontal=True,
    )
    records: pd.DataFrame | None = None
    if input_mode == "Upload CSV":
        uploaded = st.file_uploader("Choose a supported log CSV", type=["csv"])
        if uploaded is not None:
            try:
                records = _read_uploaded_csv(uploaded)
                st.success(f"Loaded {len(records):,} record(s) for validation.")
            except (ValueError, pd.errors.ParserError) as error:
                st.error(str(error))
    else:
        try:
            samples = load_sample_rows(dataset, str(PROJECT_ROOT))
            if input_mode == "Use a local sample record":
                selected_index = st.selectbox(
                    "Sample row",
                    range(len(samples)),
                    format_func=lambda index: f"Sample {index + 1}",
                )
                records = samples.iloc[[selected_index]].copy()
                st.caption(
                    "A local source row is selected. Input feature values are not rendered."
                )
            else:
                st.caption(
                    "Edit one source row. The saved predictor validates the raw schema "
                    "and applies its fitted preprocessing; source identifiers and labels "
                    "are ignored by the model."
                )
                records = st.data_editor(
                    samples.iloc[[0]].copy(),
                    num_rows="fixed",
                    hide_index=True,
                    width="stretch",
                    key=f"manual-record-{dataset}",
                )
        except FileNotFoundError:
            st.warning(f"No local sample data was found for {dataset}.")
        except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
            st.error(f"Could not load a local sample: {error}")

    st.caption(
        "Predictions use the project's saved model and matching preprocessor. "
        "Input feature values and identifier columns are not displayed in results."
    )
    if st.button("Run detection", type="primary", disabled=records is None):
        try:
            model_name = PREDICTION_MODELS[dataset][model_label]
            predictor = load_predictor(
                DATASETS[dataset],
                model_name,
                project_root=PROJECT_ROOT,
            )
            result = predictor.predict(records)
            _render_prediction_result(result)
            if (result["predicted_label"].str.lower() != "normal").any():
                st.error("Anomaly detected. Review the flagged record(s).")
            else:
                st.success("All submitted records were classified as NORMAL.")
        except FileNotFoundError:
            st.error(
                f"Required model artifacts for {dataset} are missing. "
                "Restore the model files under `models/` and try again."
            )
        except (EOFError, OSError, ImportError) as error:
            st.error(f"Could not load the saved {dataset} model artifacts: {error}")
        except (TypeError, ValueError) as error:
            st.error(f"Prediction could not be completed: {error}")


def _render_analysis(
    selected_dataset: str,
    counts_by_dataset: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    st.title("Dataset analysis")
    available_counts = [
        counts
        for counts in counts_by_dataset.values()
        if "error" not in counts
    ]
    if available_counts:
        distribution = pd.DataFrame(available_counts).melt(
            id_vars=["dataset"],
            value_vars=["normal", "anomaly"],
            var_name="Class",
            value_name="Records",
        )
        distribution["Class"] = distribution["Class"].map(
            {"normal": "Normal", "anomaly": "Anomaly"}
        )
        figure = px.bar(
            distribution,
            x="dataset",
            y="Records",
            color="Class",
            barmode="group",
            color_discrete_map={"Normal": "#2dd4bf", "Anomaly": "#fb7185"},
            title="Normal and anomaly records by dataset",
        )
        st.plotly_chart(_dark_layout(figure), width="stretch")
    else:
        st.info("Dataset distributions are unavailable because label files are missing.")

    if rows:
        performance = pd.DataFrame(rows)
        figure = px.bar(
            performance,
            x="dataset",
            y="f1",
            color="model",
            barmode="group",
            range_y=[0, 1],
            color_discrete_sequence=["#2dd4bf", "#60a5fa", "#c084fc"],
            title="Saved held-out F1-score by dataset and model",
            hover_data=["accuracy", "precision", "recall", "fpr"],
        )
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(_dark_layout(figure), width="stretch")
    else:
        st.info("Dataset performance comparison is unavailable without saved metrics.")

    st.markdown("#### Dataset summary")
    summary_rows = []
    for dataset, counts in counts_by_dataset.items():
        if "error" in counts:
            summary_rows.append(
                {"Dataset": dataset, "Status": counts["error"]}
            )
            continue
        anomaly_rate = counts["anomaly"] / counts["total"] if counts["total"] else 0
        summary_rows.append(
            {
                "Dataset": dataset,
                "Records": counts["total"],
                "Normal": counts["normal"],
                "Anomaly": counts["anomaly"],
                "Anomaly rate": anomaly_rate,
            }
        )
    st.dataframe(
        pd.DataFrame(summary_rows).style.format(
            {"Records": "{:,}", "Normal": "{:,}", "Anomaly": "{:,}", "Anomaly rate": "{:.2%}"},
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    if selected_dataset == "HDFS":
        st.warning(
            "HDFS scores are affected by repeated-pattern overlap across the project's "
            "random train/test split; consult ROADMAP.md before interpreting them."
        )


def main() -> None:
    st.set_page_config(
        page_title="Industrial Log Anomaly Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #07111f; color: #e6edf5; }
        [data-testid="stSidebar"] { background: #0b1727; border-right: 1px solid #1e334a; }
        .block-container { max-width: 1440px; padding-top: 2rem; }
        .hero { padding: 1.5rem 1.8rem; border: 1px solid #1e3a52; border-radius: 18px;
                background: linear-gradient(120deg, #10243a 0%, #0b1727 72%); margin-bottom: 1.5rem; }
        .hero h1 { margin: .25rem 0 .45rem; color: #f0f7ff; font-size: 2.1rem; }
        .hero p { color: #a9bdcf; margin: 0; font-size: 1rem; }
        .eyebrow { color: #2dd4bf; font-size: .72rem; font-weight: 700; letter-spacing: .16em; }
        [data-testid="stMetric"] { background: #0d1b2c; padding: 1rem; border: 1px solid #1c344b;
                                  border-radius: 12px; }
        div[data-testid="stDataFrame"] { border: 1px solid #1c344b; border-radius: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## 🛡️ SOC Monitor")
    st.sidebar.caption("Industrial cybersecurity · anomaly detection")
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Model performance", "Log anomaly detection", "Dataset analysis"],
    )
    dataset = st.sidebar.selectbox("Dataset", list(DATASETS))
    st.sidebar.markdown("---")
    st.sidebar.caption("Decision Tree · SVM · labelled public datasets")

    rows, metric_warnings = load_metrics(str(PROJECT_ROOT))
    counts = load_dataset_counts(dataset, str(PROJECT_ROOT))

    if metric_warnings:
        with st.expander("Some saved metrics could not be loaded"):
            for warning in metric_warnings:
                st.warning(warning)

    if page == "Overview":
        _render_overview(dataset, counts, rows)
    elif page == "Model performance":
        _render_performance(dataset, rows)
    elif page == "Log anomaly detection":
        _render_detection(dataset)
    else:
        counts_by_dataset = {
            name: load_dataset_counts(name, str(PROJECT_ROOT))
            for name in DATASETS
        }
        _render_analysis(dataset, counts_by_dataset, rows)


if __name__ == "__main__":
    main()
