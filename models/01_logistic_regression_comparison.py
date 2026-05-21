import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from datetime import datetime

DATASET_PATH = "../sportsbook_transactions_with_fraud.csv"
REPORT_HTML = "01_logistic_regression_comparison.html"
METRICS_CSV = "01_logistic_regression_metrics.csv"
COEFFICIENTS_CSV = "01_logistic_regression_coefficients.csv"

FEATURES = [
    "minutes_since_signup",
    "deposit_amount",
    "stake",
    "odds",
    "won_bet",
    "withdrawal_amount",
]

TARGET = "fraud"
GROUP_SPLIT_KEY = "user_id"
TEST_SIZE = 0.30
RANDOM_STATE = 42

MODEL_CONFIGS = [
    ("Unweighted", None),
    ("Balanced", "balanced"),
]

FEATURE_LABELS = {
    "minutes_since_signup": "Minutes Since Signup",
    "deposit_amount": "Deposit Amount",
    "stake": "Stake",
    "odds": "Odds",
    "won_bet": "Won Bet",
    "withdrawal_amount": "Withdrawal Amount",
}

PRIMARY = "#4A90D9"
ACCENT = "#E8A87C"
ALERT = "#D9534F"
SUCCESS = "#27AE60"
TEXT = "#333"
THRESHOLD_MARKERS = [0.9, 0.7, 0.5, 0.3]


def format_value(value, decimals=3):
    if pd.isna(value):
        return "-"
    return f"{value:,.{decimals}f}"


def build_pipeline(class_weight):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, FEATURES),
        ]
    )

    model = LogisticRegression(
        class_weight=class_weight,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def safe_write_csv(df, path, label):
    try:
        df.to_csv(path, index=False)
        print(f"{label} generated: models/{path}")
    except PermissionError:
        print(f"Warning: could not write {path} because the file is open in another program.")


def safe_write_text(path, content, label):
    try:
        with open(path, "w", encoding="utf-8") as file_handle:
            file_handle.write(content)
        print(f"{label} generated: models/{path}")
    except PermissionError:
        print(f"Warning: could not write {path} because the file is open in another program.")


def evaluate_model(name, pipeline, x_test, y_test):
    proba = pipeline.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    metrics = {
        "model": name,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision_at_0_5": precision_score(y_test, pred, zero_division=0),
        "recall_at_0_5": recall_score(y_test, pred, zero_division=0),
        "f1_at_0_5": f1_score(y_test, pred, zero_division=0),
        "predicted_positive_rate": pred.mean() * 100,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    fpr, tpr, roc_thresholds = roc_curve(y_test, proba)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, proba)

    threshold_points = []

    for threshold in THRESHOLD_MARKERS:
        threshold_pred = (proba >= threshold).astype(int)
        th_tn, th_fp, th_fn, th_tp = confusion_matrix(y_test, threshold_pred, labels=[0, 1]).ravel()

        precision = th_tp / (th_tp + th_fp) if (th_tp + th_fp) else 0.0
        recall = th_tp / (th_tp + th_fn) if (th_tp + th_fn) else 0.0
        fpr_value = th_fp / (th_fp + th_tn) if (th_fp + th_tn) else 0.0

        threshold_points.append(
            {
                "threshold": threshold,
                "roc_fpr": fpr_value,
                "roc_tpr": recall,
                "pr_recall": recall,
                "pr_precision": precision,
            }
        )

    coef = pipeline.named_steps["model"].coef_[0]
    coef_df = pd.DataFrame(
        {
            "model": name,
            "feature": FEATURES,
            "feature_label": [FEATURE_LABELS[col] for col in FEATURES],
            "coefficient": coef,
            "abs_coefficient": np.abs(coef),
        }
    )

    return {
        "metrics": metrics,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
        "pr_thresholds": pr_thresholds,
        "threshold_points": threshold_points,
        "coef_df": coef_df,
    }


def metrics_table_html(metrics_df):
    display_df = metrics_df.copy()
    rows = []

    for _, row in display_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['model']}</td>
                <td>{format_value(row['roc_auc'])}</td>
                <td>{format_value(row['pr_auc'])}</td>
                <td>{format_value(row['accuracy'])}</td>
                <td>{format_value(row['precision_at_0_5'])}</td>
                <td>{format_value(row['recall_at_0_5'])}</td>
                <td>{format_value(row['f1_at_0_5'])}</td>
                <td>{format_value(row['predicted_positive_rate'], 1)}%</td>
                <td>{int(row['tp']):,}</td>
                <td>{int(row['fp']):,}</td>
                <td>{int(row['fn']):,}</td>
                <td>{int(row['tn']):,}</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>ROC AUC</th>
                    <th>PR AUC</th>
                    <th>Accuracy</th>
                    <th>Precision @ 0.5</th>
                    <th>Recall @ 0.5</th>
                    <th>F1 @ 0.5</th>
                    <th>Predicted Positive Rate</th>
                    <th>TP</th>
                    <th>FP</th>
                    <th>FN</th>
                    <th>TN</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def threshold_table_html(results):
    rows = []

    for result in results:
        model_name = result["metrics"]["model"]

        for point in result["threshold_points"]:
            rows.append(
                f"""
                <tr>
                    <td>{model_name}</td>
                    <td>{point['threshold']:.1f}</td>
                    <td>{format_value(point['pr_precision'])}</td>
                    <td>{format_value(point['pr_recall'])}</td>
                    <td>{format_value(point['roc_fpr'])}</td>
                    <td>{format_value(point['roc_tpr'])}</td>
                </tr>
                """
            )

    return f"""
    <div class="table-wrap threshold-table">
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Threshold</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>FPR</th>
                    <th>TPR</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def build_roc_pr_figure(results, fraud_rate_pct):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>ROC Curve</b>",
            "<b>Precision-Recall Curve</b>",
        ),
        horizontal_spacing=0.12,
    )

    colors = {
        "Unweighted": PRIMARY,
        "Balanced": ALERT,
    }
    symbols = {
        "Unweighted": "circle",
        "Balanced": "diamond",
    }

    for result in results:
        name = result["metrics"]["model"]
        color = colors[name]

        fig.add_trace(
            go.Scatter(
                x=result["fpr"],
                y=result["tpr"],
                mode="lines",
                name=name,
                line=dict(color=color, width=3),
                hovertemplate="<b>FPR:</b> %{x:.3f}<br><b>TPR:</b> %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=result["recall_curve"],
                y=result["precision_curve"],
                mode="lines",
                name=name,
                line=dict(color=color, width=3),
                hovertemplate="<b>Recall:</b> %{x:.3f}<br><b>Precision:</b> %{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        fig.add_trace(
            go.Scatter(
                x=[point["roc_fpr"] for point in result["threshold_points"]],
                y=[point["roc_tpr"] for point in result["threshold_points"]],
                mode="markers",
                marker=dict(color=color, size=9, symbol=symbols[name], line=dict(color="white", width=1)),
                hovertemplate=(
                    "<b>Threshold:</b> %{customdata:.1f}<br>"
                    "<b>FPR:</b> %{x:.3f}<br>"
                    "<b>TPR:</b> %{y:.3f}<extra></extra>"
                ),
                customdata=[point["threshold"] for point in result["threshold_points"]],
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=[point["pr_recall"] for point in result["threshold_points"]],
                y=[point["pr_precision"] for point in result["threshold_points"]],
                mode="markers",
                marker=dict(color=color, size=9, symbol=symbols[name], line=dict(color="white", width=1)),
                hovertemplate=(
                    "<b>Threshold:</b> %{customdata:.1f}<br>"
                    "<b>Recall:</b> %{x:.3f}<br>"
                    "<b>Precision:</b> %{y:.3f}<extra></extra>"
                ),
                customdata=[point["threshold"] for point in result["threshold_points"]],
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#999", width=2, dash="dash"),
            hoverinfo="skip",
            name="Random ROC",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[fraud_rate_pct / 100, fraud_rate_pct / 100],
            mode="lines",
            line=dict(color="#999", width=2, dash="dash"),
            hoverinfo="skip",
            name="Fraud Rate Baseline",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        showlegend=True,
        height=560,
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color=TEXT),
        margin=dict(l=60, r=30, t=40, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    for annotation in fig.layout.annotations:
        annotation.font = dict(family="Segoe UI, -apple-system, sans-serif", size=13, color=TEXT)

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=False,
        ticks="outside",
        tickcolor="#999",
        ticklen=4,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=False,
        ticks="outside",
        tickcolor="#999",
        ticklen=4,
    )

    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)

    return fig


def build_confusion_figure(metrics_df):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>Confusion Matrix: Unweighted</b>",
            "<b>Confusion Matrix: Balanced</b>",
        ),
        horizontal_spacing=0.12,
    )

    for idx, model_name in enumerate(["Unweighted", "Balanced"], start=1):
        row = metrics_df.loc[metrics_df["model"] == model_name].iloc[0]
        z = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        labels = np.array([["TN", "FP"], ["FN", "TP"]])

        fig.add_trace(
            go.Heatmap(
                z=z,
                x=["Pred 0", "Pred 1"],
                y=["Actual 0", "Actual 1"],
                text=[[f"{labels[r, c]}<br>{int(z[r, c]):,}" for c in range(2)] for r in range(2)],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
                hovertemplate="<b>Count:</b> %{z:,}<extra></extra>",
            ),
            row=1,
            col=idx,
        )

    fig.update_layout(
        height=480,
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color=TEXT),
        margin=dict(l=60, r=30, t=40, b=50),
    )

    for annotation in fig.layout.annotations:
        annotation.font = dict(family="Segoe UI, -apple-system, sans-serif", size=13, color=TEXT)

    return fig


def build_coefficients_figure(coef_df):
    order = (
        coef_df.groupby("feature_label")["abs_coefficient"]
        .mean()
        .sort_values(ascending=True)
        .index
        .tolist()
    )

    fig = go.Figure()

    colors = {
        "Unweighted": PRIMARY,
        "Balanced": ALERT,
    }

    for model_name in ["Unweighted", "Balanced"]:
        subset = coef_df.loc[coef_df["model"] == model_name].copy()
        subset["feature_label"] = pd.Categorical(subset["feature_label"], categories=order, ordered=True)
        subset = subset.sort_values("feature_label")

        fig.add_trace(
            go.Bar(
                x=subset["coefficient"],
                y=subset["feature_label"],
                orientation="h",
                name=model_name,
                marker_color=colors[model_name],
                hovertemplate="<b>%{y}</b><br><b>Coefficient:</b> %{x:.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="group",
        height=520,
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color=TEXT),
        margin=dict(l=120, r=30, t=30, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    fig.update_xaxes(
        title_text="Coefficient on Standardized Feature",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=True,
        zerolinecolor="#999",
        ticks="outside",
        tickcolor="#999",
        ticklen=4,
    )
    fig.update_yaxes(showgrid=False)

    return fig


def report_html(
    summary_cards,
    metrics_table,
    roc_pr_html,
    threshold_table,
    confusion_html,
    coef_html,
    test_fraud_rate_pct,
):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Logistic Regression Comparison</title>
    <style>
        body {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 24px;
            background: #f0f2f5;
            color: #1a1a2e;
        }}
        h1 {{
            color: #1a1a2e;
            font-size: 1.9em;
            font-weight: 600;
            margin-bottom: 6px;
            padding-bottom: 12px;
            border-bottom: 3px solid #4A90D9;
        }}
        .subtitle {{
            color: #666;
            font-size: 0.9em;
            margin-bottom: 20px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin: 20px 0 28px 0;
        }}
        .stat-card {{
            background: white;
            padding: 16px 18px;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            border-left: 4px solid #4A90D9;
        }}
        .stat-label {{
            color: #888;
            font-size: 0.75em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 4px;
        }}
        .stat-value {{
            color: #1a1a2e;
            font-size: 1.35em;
            font-weight: 600;
        }}
        .section {{
            background: white;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin: 24px 0;
            overflow: hidden;
        }}
        .section-header {{
            padding: 18px 22px 12px 22px;
            border-bottom: 1px solid #eee;
        }}
        .section-header h2 {{
            margin: 0 0 6px 0;
            color: #333;
            font-size: 1.15em;
        }}
        .section-header p {{
            margin: 0;
            color: #666;
            font-size: 0.92em;
        }}
        .section-body {{
            padding: 14px 18px 18px 18px;
        }}
        .table-wrap {{
            overflow-x: auto;
        }}
        .threshold-table {{
            margin-top: 14px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92em;
        }}
        th, td {{
            padding: 10px 12px;
            border-bottom: 1px solid #eee;
            text-align: right;
            white-space: nowrap;
        }}
        th:first-child, td:first-child {{
            text-align: left;
        }}
        thead th {{
            background: #F7F9FC;
            color: #444;
            font-weight: 600;
        }}
    </style>
</head>
<body>
    <h1>Logistic Regression Comparison</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        {summary_cards}
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Setup</h2>
            <p>
                Both models use the same six behavioral features and the same
                user-level train/test split. The only difference is whether
                `class_weight='balanced'` is applied. Test-set fraud rate:
                {test_fraud_rate_pct:.2f}% of rows.
            </p>
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Metrics</h2>
            <p>
                Comparison at the default threshold of `0.5`, plus ranking metrics
                (`ROC AUC` and `PR AUC`) that do not depend on a single threshold.
            </p>
        </div>
        <div class="section-body">
            {metrics_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Ranking Curves</h2>
            <p>
                The ROC and precision-recall curves show how each model behaves
                across thresholds. Precision-recall is especially relevant because
                fraud is rare. The dots mark example score thresholds (`0.9`, `0.7`,
                `0.5`, `0.3`), and the table below shows what those thresholds mean.
            </p>
        </div>
        <div class="section-body">
            {roc_pr_html}
            {threshold_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Confusion Matrices</h2>
            <p>
                These matrices use the fixed threshold of `0.5`, so they make the
                recall vs false-positive tradeoff directly visible.
            </p>
        </div>
        <div class="section-body">
            {confusion_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Coefficients</h2>
            <p>
                Coefficients are shown on standardized features, so they are
                comparable in magnitude between variables.
            </p>
        </div>
        <div class="section-body">
            {coef_html}
        </div>
    </div>
</body>
</html>"""


df = pd.read_csv(DATASET_PATH)

if df.groupby(GROUP_SPLIT_KEY)[TARGET].nunique().max() != 1:
    raise ValueError("Target is not constant within user_id; user-level split assumptions are broken.")

users = df[[GROUP_SPLIT_KEY, TARGET]].drop_duplicates()

train_users, test_users = train_test_split(
    users[GROUP_SPLIT_KEY],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=users[TARGET],
)

train_mask = df[GROUP_SPLIT_KEY].isin(train_users)
test_mask = df[GROUP_SPLIT_KEY].isin(test_users)

x_train = df.loc[train_mask, FEATURES]
y_train = df.loc[train_mask, TARGET]
x_test = df.loc[test_mask, FEATURES]
y_test = df.loc[test_mask, TARGET]

results = []
metrics_rows = []
coef_frames = []

for name, class_weight in MODEL_CONFIGS:
    pipeline = build_pipeline(class_weight)
    pipeline.fit(x_train, y_train)

    result = evaluate_model(name, pipeline, x_test, y_test)
    results.append(result)
    metrics_rows.append(result["metrics"])
    coef_frames.append(result["coef_df"])

metrics_df = pd.DataFrame(metrics_rows)
coef_df = pd.concat(coef_frames, ignore_index=True)

safe_write_csv(metrics_df, METRICS_CSV, "Metrics CSV")
safe_write_csv(coef_df, COEFFICIENTS_CSV, "Coefficients CSV")

roc_pr_fig = build_roc_pr_figure(results, fraud_rate_pct=y_test.mean() * 100)
confusion_fig = build_confusion_figure(metrics_df)
coef_fig = build_coefficients_figure(coef_df)

summary_cards = "".join(
    [
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
        </div>
        """
        for label, value in [
            ("Total Rows", f"{len(df):,}"),
            ("Unique Users", f"{df[GROUP_SPLIT_KEY].nunique():,}"),
            ("Fraud Rows", f"{int(df[TARGET].sum()):,}"),
            ("Fraud Rate", f"{df[TARGET].mean() * 100:.2f}%"),
            ("Train Users", f"{len(train_users):,}"),
            ("Test Users", f"{len(test_users):,}"),
            ("Train Rows", f"{len(x_train):,}"),
            ("Test Rows", f"{len(x_test):,}"),
            ("Features", f"{len(FEATURES)}"),
        ]
    ]
)

html = report_html(
    summary_cards=summary_cards,
    metrics_table=metrics_table_html(metrics_df),
    roc_pr_html=roc_pr_fig.to_html(full_html=False, include_plotlyjs="cdn"),
    threshold_table=threshold_table_html(results),
    confusion_html=confusion_fig.to_html(full_html=False, include_plotlyjs=False),
    coef_html=coef_fig.to_html(full_html=False, include_plotlyjs=False),
    test_fraud_rate_pct=y_test.mean() * 100,
)

safe_write_text(REPORT_HTML, html, "HTML report")
