import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATASET_PATH = "../sportsbook_transactions_with_fraud.csv"
REPORT_HTML = "05_isolation_forest_analysis.html"
METRICS_CSV = "05_isolation_forest_metrics.csv"
OPERATING_POINTS_CSV = "05_isolation_forest_operating_points.csv"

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
FRAUD_TYPE = "fraud_type"
TEST_SIZE = 0.30
RANDOM_STATE = 42
N_ESTIMATORS = 300
MAX_SAMPLES = "auto"
CONTAMINATION = "auto"
TARGET_FLAG_RATES = [0.005, 0.01, 0.02, 0.05]
CAPTURE_CURVE_RATES = np.concatenate(
    [
        np.arange(0.001, 0.011, 0.001),
        np.arange(0.015, 0.101, 0.005),
    ]
)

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
TEXT = "#333"
GRID = "#E8ECF3"
BACKGROUND = "#FFFFFF"


def format_value(value, decimals=3):
    if pd.isna(value):
        return "-"
    return f"{value:,.{decimals}f}"


def build_pipeline():
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, FEATURES),
        ]
    )

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        contamination=CONTAMINATION,
        n_jobs=-1,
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


def compute_operating_point(label, threshold, train_scores, test_scores, y_test, fraud_types):
    train_pred = train_scores >= threshold
    test_pred = test_scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    result = {
        "policy": label,
        "threshold_score": threshold,
        "train_flagged_rate": train_pred.mean() * 100,
        "test_flagged_rate": test_pred.mean() * 100,
        "alert_precision": precision,
        "fraud_capture_rate": recall,
        "nonfraud_alert_rate": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if fraud_types is not None:
        ring_mask = fraud_types == "ring"
        solo_mask = fraud_types == "solo"

        result["ring_capture_rate"] = test_pred[ring_mask].mean() if ring_mask.any() else np.nan
        result["solo_capture_rate"] = test_pred[solo_mask].mean() if solo_mask.any() else np.nan
    else:
        result["ring_capture_rate"] = np.nan
        result["solo_capture_rate"] = np.nan

    return result


def metrics_table_html(metrics_df):
    rows = []

    for _, row in metrics_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['model']}</td>
                <td>{format_value(row['roc_auc'])}</td>
                <td>{format_value(row['pr_auc'])}</td>
                <td>{format_value(row['avg_legitimate_score'])}</td>
                <td>{format_value(row['avg_fraud_score'])}</td>
                <td>{format_value(row['median_legitimate_score'])}</td>
                <td>{format_value(row['median_fraud_score'])}</td>
                <td>{format_value(row['auto_threshold'])}</td>
                <td>{format_value(row['auto_test_alert_rate'], 2)}%</td>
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
                    <th>Avg Legitimate Score</th>
                    <th>Avg Fraud Score</th>
                    <th>Median Legitimate Score</th>
                    <th>Median Fraud Score</th>
                    <th>Auto Threshold</th>
                    <th>Auto Test Alert Rate</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def operating_points_table_html(points_df):
    rows = []

    for _, row in points_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['policy']}</td>
                <td>{format_value(row['threshold_score'])}</td>
                <td>{format_value(row['train_flagged_rate'], 2)}%</td>
                <td>{format_value(row['test_flagged_rate'], 2)}%</td>
                <td>{format_value(row['alert_precision'])}</td>
                <td>{format_value(row['fraud_capture_rate'])}</td>
                <td>{format_value(row['nonfraud_alert_rate'])}</td>
                <td>{format_value(row['ring_capture_rate'])}</td>
                <td>{format_value(row['solo_capture_rate'])}</td>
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
                    <th>Policy</th>
                    <th>Threshold Score</th>
                    <th>Train Flagged Rate</th>
                    <th>Test Flagged Rate</th>
                    <th>Alert Precision</th>
                    <th>Fraud Capture Rate</th>
                    <th>Non-Fraud Alert Rate</th>
                    <th>Ring Capture Rate</th>
                    <th>Solo Capture Rate</th>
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


def build_roc_pr_figure(fpr, tpr, recall_curve, precision_curve, operating_points, fraud_rate_pct):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ROC Curve", "Precision-Recall Curve"),
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name="Isolation Forest ROC",
            line={"color": PRIMARY, "width": 3},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=recall_curve,
            y=precision_curve,
            mode="lines",
            name="Isolation Forest PR",
            line={"color": ACCENT, "width": 3},
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    marker_labels = operating_points["policy"].tolist()

    fig.add_trace(
        go.Scatter(
            x=operating_points["nonfraud_alert_rate"],
            y=operating_points["fraud_capture_rate"],
            mode="markers+text",
            text=marker_labels,
            textposition="top center",
            marker={"color": ACCENT, "size": 10, "line": {"color": BACKGROUND, "width": 1}},
            name="Operating Points",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=operating_points["fraud_capture_rate"],
            y=operating_points["alert_precision"],
            mode="markers+text",
            text=marker_labels,
            textposition="top center",
            marker={"color": PRIMARY, "size": 10, "line": {"color": BACKGROUND, "width": 1}},
            name="Operating Points",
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
            line={"color": "#BBBBBB", "width": 1, "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[fraud_rate_pct / 100, fraud_rate_pct / 100],
            mode="lines",
            line={"color": "#BBBBBB", "width": 1, "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="False Positive Rate", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=2)

    fig.update_layout(
        height=480,
        margin={"l": 40, "r": 20, "t": 70, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "xanchor": "left", "x": 0},
    )

    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)

    return fig


def build_capture_figure(curve_df, fraud_rate_pct):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Fraud Capture vs Flagged Rate", "Alert Precision vs Flagged Rate"),
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["target_flag_rate_pct"],
            y=curve_df["fraud_capture_rate"],
            mode="lines",
            name="Fraud Capture",
            line={"color": PRIMARY, "width": 3},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["target_flag_rate_pct"],
            y=curve_df["alert_precision"],
            mode="lines",
            name="Alert Precision",
            line={"color": ACCENT, "width": 3},
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["target_flag_rate_pct"],
            y=curve_df["target_flag_rate_pct"] / 100,
            mode="lines",
            line={"color": "#BBBBBB", "width": 1, "dash": "dash"},
            name="Random Recall",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["target_flag_rate_pct"],
            y=np.full(len(curve_df), fraud_rate_pct / 100),
            mode="lines",
            line={"color": "#BBBBBB", "width": 1, "dash": "dash"},
            name="Fraud Rate",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Target Train Flagged Rate (%)", row=1, col=1)
    fig.update_xaxes(title_text="Target Train Flagged Rate (%)", row=1, col=2)
    fig.update_yaxes(title_text="Fraud Capture Rate", range=[0, 1.02], row=1, col=1)
    fig.update_yaxes(title_text="Alert Precision", range=[0, 1.02], row=1, col=2)

    fig.update_layout(
        height=460,
        margin={"l": 40, "r": 20, "t": 70, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "xanchor": "left", "x": 0},
    )

    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)

    return fig


def build_score_distribution_figure(test_scores, y_test, auto_threshold, threshold_2pct):
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=test_scores[y_test.to_numpy() == 0],
            nbinsx=40,
            name="Non-Fraud",
            marker={"color": PRIMARY},
            opacity=0.65,
        )
    )

    fig.add_trace(
        go.Histogram(
            x=test_scores[y_test.to_numpy() == 1],
            nbinsx=40,
            name="Fraud",
            marker={"color": ACCENT},
            opacity=0.70,
        )
    )

    fig.add_vline(
        x=auto_threshold,
        line_width=2,
        line_dash="dash",
        line_color="#555555",
        annotation_text="Model Auto",
        annotation_position="top left",
    )

    fig.add_vline(
        x=threshold_2pct,
        line_width=2,
        line_dash="dot",
        line_color="#222222",
        annotation_text="Top 2% Train",
        annotation_position="top right",
    )

    fig.update_layout(
        barmode="overlay",
        height=420,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        xaxis={"title": "Anomaly Score (Higher = More Suspicious)", "showgrid": True, "gridcolor": GRID, "zeroline": False},
        yaxis={"title": "Row Count", "showgrid": True, "gridcolor": GRID, "zeroline": False},
    )

    return fig


def report_html(
    summary_cards,
    metrics_table,
    operating_points_table,
    roc_pr_html,
    capture_html,
    score_distribution_html,
    train_fraud_rate_pct,
    test_fraud_rate_pct,
):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Isolation Forest Analysis</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            background: #F5F7FB;
            color: {TEXT};
            padding: 32px;
        }}
        h1 {{
            margin-bottom: 6px;
            font-size: 2.1rem;
        }}
        h2 {{
            margin: 0;
            font-size: 1.25rem;
        }}
        p {{
            line-height: 1.6;
        }}
        .subtitle {{
            color: #555;
            margin-bottom: 24px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 14px;
            margin-bottom: 22px;
        }}
        .stat-card {{
            background: white;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 8px 24px rgba(25, 35, 58, 0.06);
        }}
        .stat-label {{
            font-size: 0.86rem;
            color: #666;
            margin-bottom: 8px;
        }}
        .stat-value {{
            font-size: 1.5rem;
            font-weight: 700;
            color: #222;
        }}
        .section {{
            background: white;
            border-radius: 16px;
            padding: 22px 24px;
            margin-bottom: 18px;
            box-shadow: 0 8px 24px rgba(25, 35, 58, 0.06);
        }}
        .section-header {{
            margin-bottom: 12px;
        }}
        .section-header p {{
            margin: 8px 0 0 0;
            color: #555;
        }}
        .table-wrap {{
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
        }}
        th, td {{
            padding: 10px 12px;
            border-bottom: 1px solid #EEE;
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
    <h1>Isolation Forest Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        {summary_cards}
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Setup</h2>
            <p>
                Isolation Forest is fit on the training split without using fraud labels.
                The same six behavioral features and the same `user_id`-level split are used
                as in the supervised reports. `fraud` and `fraud_type` are not used in fitting;
                they are only used afterward for evaluation. The model uses {N_ESTIMATORS}
                trees, `max_samples='{MAX_SAMPLES}'`, and `contamination='{CONTAMINATION}'`.
                Train fraud rate: {train_fraud_rate_pct:.2f}% of rows. Test fraud rate:
                {test_fraud_rate_pct:.2f}% of rows.
            </p>
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Ranking Metrics</h2>
            <p>
                Because Isolation Forest outputs anomaly scores rather than calibrated fraud
                probabilities, the primary metrics are threshold-free ranking measures:
                `ROC AUC` and `PR AUC`. These tell you whether fraudulent rows tend to receive
                higher anomaly scores than legitimate rows before any alert cutoff is chosen.
            </p>
        </div>
        <div class="section-body">
            {metrics_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Operating Points</h2>
            <p>
                Thresholds are evaluated two ways: the model's default auto threshold, and
                thresholds chosen from the training-score distribution to alert on approximately
                `0.5%`, `1%`, `2%`, and `5%` of training rows. This is the operational part of
                the report: if you can only review the top `k%` most suspicious rows, how much
                fraud do you capture and how many legitimate rows do you also alert on?
            </p>
        </div>
        <div class="section-body">
            {operating_points_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Ranking Curves</h2>
            <p>
                ROC and precision-recall curves show how well the anomaly score ranks fraud
                above non-fraud before any single alert threshold is fixed. The operating-point
                markers show where the chosen alert policies land on those curves.
            </p>
        </div>
        <div class="section-body">
            {roc_pr_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Top-k Performance</h2>
            <p>
                These curves answer the more operational question: if only the top `k%` most
                anomalous rows can be reviewed, how much fraud is captured and how precise are
                those alerts?
            </p>
        </div>
        <div class="section-body">
            {capture_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Score Distribution</h2>
            <p>
                The score histogram shows how much overlap remains between legitimate and
                fraudulent rows. Blue and orange overlap means the alerting rule cannot cleanly
                separate all legitimate and fraudulent rows. The vertical lines mark the model's
                auto threshold and the threshold that alerts on roughly `2%` of training rows.
            </p>
        </div>
        <div class="section-body">
            {score_distribution_html}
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
test_fraud_types = df.loc[test_mask, FRAUD_TYPE].to_numpy() if FRAUD_TYPE in df.columns else None

pipeline = build_pipeline()
pipeline.fit(x_train)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

x_train_transformed = preprocessor.transform(x_train)
x_test_transformed = preprocessor.transform(x_test)

# score_samples is higher for normal points; negate it so higher means more anomalous.
train_scores = -model.score_samples(x_train_transformed)
test_scores = -model.score_samples(x_test_transformed)

auto_threshold = -model.offset_

fpr, tpr, _ = roc_curve(y_test, test_scores)
precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_scores)

metrics_df = pd.DataFrame(
    [
        {
            "model": "Isolation Forest",
            "roc_auc": roc_auc_score(y_test, test_scores),
            "pr_auc": average_precision_score(y_test, test_scores),
            "avg_legitimate_score": test_scores[y_test.to_numpy() == 0].mean(),
            "avg_fraud_score": test_scores[y_test.to_numpy() == 1].mean(),
            "median_legitimate_score": np.median(test_scores[y_test.to_numpy() == 0]),
            "median_fraud_score": np.median(test_scores[y_test.to_numpy() == 1]),
            "auto_threshold": auto_threshold,
            "auto_test_alert_rate": (test_scores >= auto_threshold).mean() * 100,
        }
    ]
)

operating_points = [
    compute_operating_point(
        label="Model Auto",
        threshold=auto_threshold,
        train_scores=train_scores,
        test_scores=test_scores,
        y_test=y_test,
        fraud_types=test_fraud_types,
    )
]

threshold_lookup = {}

for flag_rate in TARGET_FLAG_RATES:
    threshold = float(np.quantile(train_scores, 1 - flag_rate))
    label = f"Top {flag_rate * 100:.1f}% Train"
    threshold_lookup[flag_rate] = threshold
    operating_points.append(
        compute_operating_point(
            label=label,
            threshold=threshold,
            train_scores=train_scores,
            test_scores=test_scores,
            y_test=y_test,
            fraud_types=test_fraud_types,
        )
    )

operating_points_df = pd.DataFrame(operating_points)

curve_rows = []

for flag_rate in CAPTURE_CURVE_RATES:
    threshold = float(np.quantile(train_scores, 1 - flag_rate))
    point = compute_operating_point(
        label=f"{flag_rate * 100:.2f}%",
        threshold=threshold,
        train_scores=train_scores,
        test_scores=test_scores,
        y_test=y_test,
        fraud_types=test_fraud_types,
    )
    point["target_flag_rate_pct"] = flag_rate * 100
    curve_rows.append(point)

curve_df = pd.DataFrame(curve_rows)

safe_write_csv(metrics_df, METRICS_CSV, "Metrics CSV")
safe_write_csv(operating_points_df, OPERATING_POINTS_CSV, "Operating-points CSV")

roc_pr_fig = build_roc_pr_figure(
    fpr=fpr,
    tpr=tpr,
    recall_curve=recall_curve,
    precision_curve=precision_curve,
    operating_points=operating_points_df,
    fraud_rate_pct=y_test.mean() * 100,
)
capture_fig = build_capture_figure(curve_df, fraud_rate_pct=y_test.mean() * 100)
score_distribution_fig = build_score_distribution_figure(
    test_scores=test_scores,
    y_test=y_test,
    auto_threshold=auto_threshold,
    threshold_2pct=threshold_lookup[0.02],
)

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
            ("Train Rows", f"{len(x_train):,}"),
            ("Test Rows", f"{len(x_test):,}"),
            ("Fraud Rows", f"{int(df[TARGET].sum()):,}"),
            ("Train Fraud Rate", f"{y_train.mean() * 100:.2f}%"),
            ("Test Fraud Rate", f"{y_test.mean() * 100:.2f}%"),
            ("Isolation Trees", f"{N_ESTIMATORS:,}"),
            ("Features", f"{len(FEATURES)}"),
        ]
    ]
)

html = report_html(
    summary_cards=summary_cards,
    metrics_table=metrics_table_html(metrics_df),
    operating_points_table=operating_points_table_html(operating_points_df),
    roc_pr_html=roc_pr_fig.to_html(full_html=False, include_plotlyjs="cdn"),
    capture_html=capture_fig.to_html(full_html=False, include_plotlyjs=False),
    score_distribution_html=score_distribution_fig.to_html(full_html=False, include_plotlyjs=False),
    train_fraud_rate_pct=y_train.mean() * 100,
    test_fraud_rate_pct=y_test.mean() * 100,
)

safe_write_text(REPORT_HTML, html, "HTML report")
