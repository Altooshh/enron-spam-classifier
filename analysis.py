"""Leakage-aware EDA, grouped model validation and HTML reporting."""

from pathlib import Path
import html
import sqlite3
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, matthews_corrcoef, balanced_accuracy_score
)

from src.database import DB_PATH, create_database
from src.processing import EmailProcessor
from src.model import create_models, create_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
RANDOM_STATE = 42


def load_data():
    """Load the source records from SQLite without dropping Message IDs."""
    if not DB_PATH.exists():
        create_database()
    with sqlite3.connect(DB_PATH) as connection:
        data = pd.read_sql_query("""
            SELECT emails.message_id, emails.subject, emails.message,
                   emails.date, labels.label
            FROM emails
            JOIN labels ON emails.label_id = labels.label_id
        """, connection)
    if data.empty:
        raise ValueError("No email records found in the database")
    return data


def save_plot(filename):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close()


def make_content_groups(data):
    """Group identical normalized subject/body content to prevent duplicate leakage."""
    subject = data["subject"].fillna("").astype(str).str.lower().str.strip()
    message = data["message"].fillna("").astype(str).str.lower().str.strip()
    normalized = (subject + "\n" + message).str.replace(r"\s+", " ", regex=True)
    # Factorize is deterministic for a fixed row order and produces integer group IDs.
    return pd.factorize(normalized, sort=False)[0]


def create_eda_plots(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .2,
        "figure.facecolor": "white", "axes.facecolor": "#fbfcfe"
    })
    navy, blue, coral, gray = "#23395B", "#4C78A8", "#E07A5F", "#667085"

    counts = data.label.value_counts().reindex(["ham", "spam"]).fillna(0)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.barh(["Legitimate (Ham)", "Spam"], counts.values,
                   color=[blue, coral], height=.55)
    ax.set_title("Class distribution in the cleaned dataset", loc="left", color=navy)
    ax.set_xlabel("Number of emails")
    ax.set_xlim(0, max(counts.values) * 1.18)
    for bar, value in zip(bars, counts.values):
        ax.text(value + max(counts.values)*.015,
                bar.get_y()+bar.get_height()/2,
                f"{int(value):,} ({value/len(data):.1%})",
                va="center", color=navy, fontweight="bold")
    save_plot("01_class_balance.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, color in [("ham", blue), ("spam", coral)]:
        vals = np.log1p(data.loc[data.label == label, "message_length"])
        med = data.loc[data.label == label, "message_length"].median()
        ax.hist(vals, bins=45, density=True, histtype="step", linewidth=2.4,
                color=color, label=f"{label.title()} | median {med:.0f} chars")
    ticks = np.array([0, 50, 100, 250, 500, 1000, 2500, 5000, 10000])
    ax.set_xticks(np.log1p(ticks), [str(x) for x in ticks])
    ax.set_title("Email length is strongly right-skewed", loc="left", color=navy)
    ax.set_xlabel("Message length (characters; log-scaled axis)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    save_plot("02_message_length_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    vals = [data.loc[data.label == lab, "subject_length"] for lab in ["ham", "spam"]]
    bp = ax.boxplot(vals, tick_labels=["Legitimate (Ham)", "Spam"],
                    patch_artist=True, showfliers=False,
                    medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], [blue, coral]):
        patch.set_facecolor(color)
    ax.set_title("Subject-line length by email class", loc="left", color=navy)
    ax.set_ylabel("Subject length (characters)")
    ax.grid(axis="x", visible=False)
    save_plot("03_subject_length.png")

    noise = set(ENGLISH_STOP_WORDS) | {
        "enron", "ect", "hou", "com", "subject", "vince", "kaminski",
        "dynegy", "fastow", "ferc", "mmbtu", "dbcaps", "hourahead",
        "enronxgate", "computron", "voip", "nbsp", "wysak", "wiil",
        "width", "href", "http", "www", "email", "emails", "attached",
        "please", "company", "statements", "information"
    }
    counts_by_class = {}
    for label in ["spam", "ham"]:
        tokens = re.findall(r"\b[a-z]{3,}\b",
                            " ".join(data.loc[data.label == label, "combined_text"]).lower())
        counts_by_class[label] = Counter(w for w in tokens if w not in noise)
    total = {k: sum(v.values()) for k, v in counts_by_class.items()}
    vocab = set(counts_by_class["spam"]) | set(counts_by_class["ham"])
    ratios = []
    for word in vocab:
        s_count, h_count = counts_by_class["spam"][word], counts_by_class["ham"][word]
        if s_count + h_count >= 250:
            s_rate = (s_count + 1) / (total["spam"] + len(vocab))
            h_rate = (h_count + 1) / (total["ham"] + len(vocab))
            ratios.append((word, np.log2(s_rate / h_rate)))
    term_df = pd.DataFrame(ratios, columns=["word", "log2_ratio"]).sort_values("log2_ratio")
    chosen = pd.concat([term_df.head(12), term_df.tail(12)])
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(chosen.word, chosen.log2_ratio,
            color=[blue if v < 0 else coral for v in chosen.log2_ratio])
    ax.axvline(0, color=navy, linewidth=1)
    ax.set_title("Vocabulary associated with Spam and Ham", loc="left", color=navy)
    ax.set_xlabel("Log₂ relative-frequency ratio (Spam / Ham)")
    save_plot("04_words_spam_vs_ham.png")


def plot_confusion(name, y_true, predictions):
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    normalized = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for (i, j), value in np.ndenumerate(normalized):
        ax.text(j, i, f"{value:.1%}\n({cm[i,j]:,})", ha="center", va="center",
                fontsize=12, fontweight="bold",
                color="white" if value > .55 else navy_color())
    ax.set_xticks([0, 1], ["Predicted Ham", "Predicted Spam"])
    ax.set_yticks([0, 1], ["Actual Ham", "Actual Spam"])
    ax.set_title(f"{name}: grouped hold-out confusion matrix", loc="left")
    fig.colorbar(image, ax=ax, label="Share within actual class")
    save_plot(f"05_confusion_{name.lower().replace(' ', '_')}.png")


def navy_color():
    return "#23395B"


def make_report(data, quality, duplicate_summary, eda_summary,
                year_summary, cv_table, results_table, split_summary):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    order = [
        "01_class_balance.png", "02_message_length_distribution.png",
        "03_subject_length.png", "04_words_spam_vs_ham.png",
        "05_confusion_naive_bayes.png", "05_confusion_logistic_regression.png",
        "06_model_comparison.png", "07_yearly_label_distribution.png",
        "roc_curve_comparison.png",
        "precision_recall_comparison.png"
    ]
    explanations = {
        "01_class_balance.png": "Class proportions are calculated on the same cleaned dataset used throughout this report.",
        "02_message_length_distribution.png": "A log-scaled horizontal axis shows the long-tailed distribution without dropping long emails.",
        "03_subject_length.png": "The boxplot compares the distributions of subject length by class.",
        "04_words_spam_vs_ham.png": "Relative-frequency ratios show corpus-specific associations, not universal spam rules.",
        "05_confusion_naive_bayes.png": "Rows are normalized by actual class; counts are shown in parentheses.",
        "05_confusion_logistic_regression.png": "Rows are normalized by actual class; counts are shown in parentheses.",
        "06_model_comparison.png": "Metrics are calculated on the same grouped hold-out set.",
        "07_yearly_label_distribution.png": "The strong year-by-year label concentration is a dataset limitation and makes a naive chronological hold-out unsuitable for a balanced two-class evaluation.",
        "roc_curve_comparison.png": "ROC curves show the true-positive/false-positive trade-off across thresholds.",
        "precision_recall_comparison.png": "Precision–Recall curves show the precision/recall trade-off; the dashed line is test-set prevalence."
    }
    figure_html = "".join(
        f"<section><h3>{html.escape(Path(f).stem.replace('_',' ').title())}</h3>"
        f'<img src="figures/{f}" style="max-width:100%;height:auto">'
        f"<p>{explanations.get(f,'')}</p></section>"
        for f in order if (FIGURE_DIR/f).exists()
    )
    def table(frame):
        return frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x))
    quality_html = table(pd.DataFrame([quality]))
    dup_html = table(pd.DataFrame([duplicate_summary]))
    eda_html = table(eda_summary)
    year_html = table(year_summary)
    cv_html = table(cv_table)
    result_html = table(results_table)
    best = results_table.sort_values("F1-score", ascending=False).iloc[0]
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Enron Spam Classifier — Leakage-aware evaluation</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1080px;margin:32px auto;padding:0 24px;line-height:1.55;color:#202938}}
h1,h2{{color:#17365d}}h2{{margin-top:34px}}table{{border-collapse:collapse;width:100%;margin:14px 0}}
th,td{{border:1px solid #d9e0e8;padding:8px;text-align:left}}th{{background:#eef3f8}}
img{{border:1px solid #e2e8f0;margin:8px 0 18px}}.note{{background:#f3f6fa;padding:14px;border-left:4px solid #53799c}}
</style></head><body>
<h1>Enron Spam Classifier</h1>
<p><b>Evaluation protocol:</b> content-grouped train/test split and grouped cross-validation.</p>
<h2>1. Dataset and cleaning</h2>
<p>All counts, tables and figures below are generated from the same cleaned DataFrame in one run.</p>
<p>Rows after cleaning: <b>{len(data):,}</b>.</p>{quality_html}
<h2>2. Duplicate-content audit</h2>{dup_html}
<p>Identical normalized subject/body records are assigned to the same group. They are not allowed to cross the train/test boundary. Repeated records are retained for descriptive reporting, but grouped together during validation.</p>
<h2>3. EDA</h2>{eda_html}
<h3>Label distribution by year</h3>{year_html}
{figure_html}
<div class="note"><b>Temporal validation warning:</b> labels are strongly concentrated in different years in this dataset. A chronological split can therefore produce periods with only one class, making a standard two-class spam evaluation unreliable. This dataset needs a more suitable time-overlapping sample for a defensible future-period test.</div>
<h2>4. Validation design</h2>
<p>{html.escape(split_summary)}</p>
<p>TF-IDF and numeric scaling are inside each scikit-learn Pipeline. Group IDs are used only for splitting, never as predictive features.</p>
<h2>5. Cross-validation results</h2>{cv_html}
<h2>6. Grouped hold-out test results</h2>{result_html}
<div class="note"><b>Highest hold-out F1:</b> {html.escape(str(best['Model']))} ({best['F1-score']:.4f}). This is a dataset-specific result, not a guarantee of production performance.</div>
<h2>7. Error analysis</h2>
<p>False positives and false negatives are exported to <code>reports/error_analysis_*.csv</code> for manual inspection.</p>
<h2>8. Limitations</h2>
<ul><li>The data are historical Enron emails; external validation is needed before deployment.</li>
<li>Content grouping prevents exact normalized subject/body duplicates from crossing folds, but does not detect all semantic near-duplicates or sender-level dependence.</li>
<li>Grouped random hold-out does not fully simulate future deployment. A separate chronological evaluation is recommended.</li>
<li>Metrics depend on the dataset's class prevalence and chosen decision threshold.</li></ul>
<h2>9. Reproducibility</h2>
<p>Run <code>python -m src.database</code>, then <code>python -m src.analysis</code>, then <code>python -m pytest -v</code> from the project root.</p>
</body></html>"""
    (REPORT_DIR / "report.html").write_text(report, encoding="utf-8")


def run_analysis():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    processor = EmailProcessor(load_data())
    data = processor.clean_data()
    data = processor.create_features()
    quality = processor.quality_report.copy()
    # Keep original row identity and normalized content groups.
    data = data.reset_index(drop=True)
    data["content_group"] = make_content_groups(data)

    duplicate_groups = data.groupby("content_group").size()
    duplicate_summary = {
        "rows_after_cleaning": len(data),
        "unique_content_groups": int(duplicate_groups.size),
        "duplicate_content_groups": int((duplicate_groups > 1).sum()),
        "rows_in_duplicate_groups": int(duplicate_groups[duplicate_groups > 1].sum()),
        "duplicate_rows_beyond_first": int((duplicate_groups - 1).clip(lower=0).sum())
    }

    # Quality counts and EDA derive from this same cleaned frame.
    quality.update({
        "rows_after_cleaning": len(data),
        "missing_subjects": int(data.subject.eq("").sum()),
        "empty_messages": int(data.message.str.strip().eq("").sum()),
        "invalid_dates": int(pd.to_datetime(data.date, errors="coerce").isna().sum())
            if "date" in data else 0
    })
    create_eda_plots(data)
    eda_summary = data.groupby("label").agg(
        email_count=("message_id", "count"),
        average_message_length=("message_length", "mean"),
        median_message_length=("message_length", "median"),
        average_subject_length=("subject_length", "mean")
    ).reset_index()

    year_summary = (
        data.assign(year=pd.to_datetime(data["date"], errors="coerce").dt.year)
        .groupby(["year", "label"]).size().unstack(fill_value=0)
        .reset_index()
    )
    if not year_summary.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        year_plot = year_summary.set_index("year")
        for label, color in [("ham", "#4C78A8"), ("spam", "#E07A5F")]:
            if label in year_plot:
                ax.plot(year_plot.index, year_plot[label], marker="o",
                        linewidth=2.2, label=label.title(), color=color)
        ax.set_title("Email labels are strongly concentrated by year", loc="left")
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of emails")
        ax.legend(frameon=False)
        save_plot("07_yearly_label_distribution.png")

    # Model development uses a reproducible, class-balanced sample for runtime.
    # Sampling happens before the grouped split; duplicate content remains grouped.
    model_data = data.groupby("label", group_keys=False).sample(
        n=min(1500, int(data["label"].value_counts().min())),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)
    X = model_data[["combined_text", "message_length", "subject_length"]].copy()
    y = model_data.label.map({"ham": 0, "spam": 1}).astype(int)
    groups = model_data["content_group"].to_numpy()

    holdout_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(holdout_splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train, groups_test = groups[train_idx], groups[test_idx]

    overlap = set(groups_train).intersection(set(groups_test))
    if overlap:
        raise RuntimeError(f"Content leakage detected: {len(overlap)} groups cross the split")
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise RuntimeError("Grouped split did not retain both target classes")

    split_summary = (
        f"Model sample={len(model_data):,} class-balanced records (up to 1,500 per class). "
        f"StratifiedGroupKFold (one of five folds used as 20% hold-out); train={len(train_idx):,} rows, "
        f"test={len(test_idx):,} rows; train content groups={len(set(groups_train)):,}, "
        f"test content groups={len(set(groups_test)):,}; overlapping content groups=0. "
        f"Train spam prevalence={y_train.mean():.1%}; test spam prevalence={y_test.mean():.1%}."
    )

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    model_map = create_models()
    cv_rows, result_rows, roc_data, pr_data = [], [], [], []

    for name, model in model_map.items():
        pipeline = create_pipeline(model)
        # Keep CV computationally manageable while preserving group isolation.
        cv_positions = np.arange(len(X_train))
        cv_sample = (
            pd.DataFrame({"position": cv_positions, "label": y_train.to_numpy(),
                          "group": groups_train})
            .groupby("label", group_keys=False)
            .sample(n=min(300, int(y_train.value_counts().min())), random_state=RANDOM_STATE)
        )
        cv_pos = cv_sample["position"].to_numpy()
        cv_X, cv_y = X_train.iloc[cv_pos], y_train.iloc[cv_pos]
        cv_groups = groups_train[cv_pos]
        fold_scores = cross_validate(
            pipeline, cv_X, cv_y, groups=cv_groups, cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=1, return_train_score=False
        )
        cv_row = {"Model": name}
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            values = fold_scores[f"test_{metric}"]
            cv_row[f"{metric}_mean"] = float(np.mean(values))
            cv_row[f"{metric}_std"] = float(np.std(values, ddof=1))
        cv_rows.append(cv_row)

        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        result_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "Specificity": confusion_matrix(y_test, pred, labels=[0,1])[0,0] /
                           max(confusion_matrix(y_test, pred, labels=[0,1])[0].sum(), 1),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "PR-AUC (AP)": average_precision_score(y_test, prob),
            "MCC": matthews_corrcoef(y_test, pred)
        })
        plot_confusion(name, y_test, pred)

        err = pd.DataFrame({
            "message_id": data.iloc[test_idx]["message_id"].values,
            "subject": data.iloc[test_idx]["subject"].values,
            "message": data.iloc[test_idx]["message"].values,
            "actual": y_test.map({0:"ham",1:"spam"}).values,
            "predicted": pd.Series(pred, index=y_test.index).map({0:"ham",1:"spam"}).values,
            "spam_probability": prob
        })
        err["error_type"] = np.where(
            (err.actual == "ham") & (err.predicted == "spam"), "false_positive",
            np.where((err.actual == "spam") & (err.predicted == "ham"), "false_negative", "correct")
        )
        err.loc[err.error_type != "correct"].to_csv(
            REPORT_DIR / f"error_analysis_{name.lower().replace(' ','_')}.csv", index=False
        )
        fpr, tpr, _ = roc_curve(y_test, prob)
        precision, recall, _ = precision_recall_curve(y_test, prob)
        roc_data.append((name, fpr, tpr, roc_auc_score(y_test, prob)))
        pr_data.append((name, recall, precision, average_precision_score(y_test, prob)))

    cv_table = pd.DataFrame(cv_rows)
    results = pd.DataFrame(result_rows)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, fpr, tpr, auc in roc_data:
        ax.plot(fpr, tpr, lw=2.4, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0,1],[0,1],"--",color="#98A2B3",label="Random baseline")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curve — grouped hold-out test")
    ax.legend(frameon=False)
    save_plot("roc_curve_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, recall, precision, ap in pr_data:
        ax.plot(recall, precision, lw=2.4, label=f"{name} (AP={ap:.4f})")
    ax.axhline(y_test.mean(), linestyle="--", color="#98A2B3",
               label=f"No-skill baseline ({y_test.mean():.2f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision–Recall curve — grouped hold-out test")
    ax.legend(frameon=False)
    save_plot("precision_recall_comparison.png")

    # Metrics chart; annotate values and use an honest axis.
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = np.arange(len(results))
    width = .14
    palette = ["#4C78A8", "#72A0C1", "#2A9D8F", "#E07A5F", "#8A78B5"]
    for i, metric in enumerate(metric_cols):
        bars = ax.bar(x+(i-2)*width, results[metric], width, label=metric, color=palette[i])
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.006,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, results.Model)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on grouped hold-out test")
    ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5,-.22))
    save_plot("06_model_comparison.png")

    make_report(data, quality, duplicate_summary, eda_summary, year_summary,
                cv_table, results, split_summary)
    print("Data quality:", quality)
    print("Duplicate content audit:", duplicate_summary)
    print("Split:", split_summary)
    print("\nGrouped cross-validation:\n", cv_table.to_string(index=False))
    print("\nGrouped hold-out results:\n", results.to_string(index=False))
    print("Report:", REPORT_DIR / "report.html")


if __name__ == "__main__":
    run_analysis()
