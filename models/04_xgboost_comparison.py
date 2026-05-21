import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from xgboost import XGBClassifier

DATASET_PATH = "../sportsbook_transactions_with_fraud.csv"
REPORT_HTML = "04_xgboost_comparison.html"
METRICS_CSV = "04_xgboost_metrics.csv"
IMPORTANCES_CSV = "04_xgboost_feature_importances.csv"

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
THRESHOLD_MARKERS = [0.9, 0.7, 0.5, 0.3]
N_ESTIMATORS = 300
MAX_DEPTH = 4
LEARNING_RATE = 0.05
MIN_CHILD_WEIGHT = 5
SUBSAMPLE = 0.90
COLSAMPLE_BYTREE = 0.90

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


def build_pipeline(scale_pos_weight):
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

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        min_child_weight=MIN_CHILD_WEIGHT,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=RANDOM_STATE,
        verbosity=0,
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


def evaluate_model(name, pipeline, x_test, y_test, scale_pos_weight):
    proba = pipeline.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    model = pipeline.named_steps["model"]

    metrics = {
        "model": name,
        "scale_pos_weight": scale_pos_weight,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision_at_0_5": precision_score(y_test, pred, zero_division=0),
        "recall_at_0_5": recall_score(y_test, pred, zero_division=0),
        "f1_at_0_5": f1_score(y_test, pred, zero_division=0),
        "predicted_positive_rate": pred.mean() * 100,
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "learning_rate": model.learning_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    fpr, tpr, _ = roc_curve(y_test, proba)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, proba)

    threshold_points = []

    for threshold in THRESHOLD_MARKERS:
        threshold_pred = (proba >= threshold).astype(int)
        th_tn, th_fp, th_fn, th_tp = confusion_matrix(
            y_test,
            threshold_pred,
            labels=[0, 1],
        ).ravel()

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

    gain_by_feature = model.get_booster().get_score(importance_type="gain")
    importance_rows = []

    for idx, feature in enumerate(FEATURES):
        importance_rows.append(
            {
                "model": name,
                "feature": feature,
                "feature_label": FEATURE_LABELS[feature],
                "importance_gain": float(gain_by_feature.get(f"f{idx}", 0.0)),
            }
        )

    importances_df = pd.DataFrame(importance_rows).sort_values("importance_gain", ascending=False)

    return {
        "metrics": metrics,
        "fpr": fpr,
        "tpr": tpr,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
        "threshold_points": threshold_points,
        "importances_df": importances_df,
        "proba": proba,
    }


def metrics_table_html(metrics_df):
    rows = []

    for _, row in metrics_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['model']}</td>
                <td>{format_value(row['scale_pos_weight'], 2)}</td>
                <td>{format_value(row['roc_auc'])}</td>
                <td>{format_value(row['pr_auc'])}</td>
                <td>{format_value(row['accuracy'])}</td>
                <td>{format_value(row['precision_at_0_5'])}</td>
                <td>{format_value(row['recall_at_0_5'])}</td>
                <td>{format_value(row['f1_at_0_5'])}</td>
                <td>{format_value(row['predicted_positive_rate'], 1)}%</td>
                <td>{int(row['n_estimators']):,}</td>
                <td>{int(row['max_depth']):,}</td>
                <td>{format_value(row['learning_rate'], 2)}</td>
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
                    <th>Scale Pos Weight</th>
                    <th>ROC AUC</th>
                    <th>PR AUC</th>
                    <th>Accuracy</th>
                    <th>Precision @ 0.5</th>
                    <th>Recall @ 0.5</th>
                    <th>F1 @ 0.5</th>
                    <th>Predicted Positive Rate</th>
                    <th>Boosting Rounds</th>
                    <th>Max Depth</th>
                    <th>Learning Rate</th>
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
                    <th>False Positive Rate</th>
                    <th>True Positive Rate</th>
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
        subplot_titles=("ROC Curve", "Precision-Recall Curve"),
        horizontal_spacing=0.10,
    )

    colors = [PRIMARY, ACCENT]

    for result, color in zip(results, colors):
        name = result["metrics"]["model"]

        fig.add_trace(
            go.Scatter(
                x=result["fpr"],
                y=result["tpr"],
                mode="lines",
                name=f"{name} ROC",
                line={"color": color, "width": 3},
                legendgroup=name,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=result["recall_curve"],
                y=result["precision_curve"],
                mode="lines",
                name=f"{name} PR",
                line={"color": color, "width": 3, "dash": "dot"},
                legendgroup=name,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        fig.add_trace(
            go.Scatter(
                x=[point["roc_fpr"] for point in result["threshold_points"]],
                y=[point["roc_tpr"] for point in result["threshold_points"]],
                mode="markers+text",
                text=[f"{point['threshold']:.1f}" for point in result["threshold_points"]],
                textposition="top center",
                marker={"color": color, "size": 10, "line": {"color": BACKGROUND, "width": 1}},
                name=f"{name} thresholds",
                legendgroup=name,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=[point["pr_recall"] for point in result["threshold_points"]],
                y=[point["pr_precision"] for point in result["threshold_points"]],
                mode="markers+text",
                text=[f"{point['threshold']:.1f}" for point in result["threshold_points"]],
                textposition="top center",
                marker={"color": color, "size": 10, "line": {"color": BACKGROUND, "width": 1}},
                name=f"{name} thresholds",
                legendgroup=name,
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


def build_confusion_figure(metrics_df):
    fig = make_subplots(
        rows=1,
        cols=len(metrics_df),
        subplot_titles=[row["model"] for _, row in metrics_df.iterrows()],
        horizontal_spacing=0.16,
    )

    colorscales = [
        [[0.0, "#EEF5FC"], [1.0, PRIMARY]],
        [[0.0, "#FDF2EA"], [1.0, ACCENT]],
    ]

    for idx, (_, row) in enumerate(metrics_df.iterrows(), start=1):
        matrix = np.array(
            [
                [row["tn"], row["fp"]],
                [row["fn"], row["tp"]],
            ]
        )

        annotations = np.array(
            [
                [f"TN<br>{int(row['tn']):,}", f"FP<br>{int(row['fp']):,}"],
                [f"FN<br>{int(row['fn']):,}", f"TP<br>{int(row['tp']):,}"],
            ]
        )

        fig.add_trace(
            go.Heatmap(
                z=matrix,
                x=["Pred 0", "Pred 1"],
                y=["Actual 0", "Actual 1"],
                text=annotations,
                texttemplate="%{text}",
                hovertemplate="Count: %{z:,}<extra></extra>",
                colorscale=colorscales[idx - 1],
                showscale=False,
            ),
            row=1,
            col=idx,
        )

    fig.update_layout(
        height=360,
        margin={"l": 40, "r": 20, "t": 60, "b": 30},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
    )

    return fig


def build_importances_figure(importances_df):
    pivot_df = (
        importances_df.pivot(index="feature_label", columns="model", values="importance_gain")
        .fillna(0.0)
    )

    ordered_features = (
        pivot_df.max(axis=1)
        .sort_values(ascending=True)
        .index
        .tolist()
    )

    fig = go.Figure()

    for model_name, color in zip(["Unweighted", "Balanced"], [PRIMARY, ACCENT]):
        fig.add_trace(
            go.Bar(
                x=pivot_df.loc[ordered_features, model_name],
                y=ordered_features,
                name=model_name,
                orientation="h",
                marker={"color": color},
            )
        )

    fig.update_layout(
        barmode="group",
        height=420,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        xaxis={"title": "Average Split Gain", "showgrid": True, "gridcolor": GRID, "zeroline": False},
        yaxis={"title": ""},
    )

    return fig


def build_score_distribution_figure(results, y_test):
    fig = make_subplots(
        rows=1,
        cols=len(results),
        subplot_titles=[result["metrics"]["model"] for result in results],
        horizontal_spacing=0.10,
    )

    nonfraud_mask = y_test.to_numpy() == 0
    fraud_mask = y_test.to_numpy() == 1

    for idx, result in enumerate(results, start=1):
        proba = result["proba"]

        fig.add_trace(
            go.Histogram(
                x=proba[nonfraud_mask],
                nbinsx=25,
                name="Non-Fraud",
                marker={"color": PRIMARY},
                opacity=0.65,
                showlegend=idx == 1,
            ),
            row=1,
            col=idx,
        )

        fig.add_trace(
            go.Histogram(
                x=proba[fraud_mask],
                nbinsx=25,
                name="Fraud",
                marker={"color": ACCENT},
                opacity=0.70,
                showlegend=idx == 1,
            ),
            row=1,
            col=idx,
        )

        fig.update_xaxes(title_text="Predicted Fraud Probability", range=[0, 1], row=1, col=idx)

    fig.update_yaxes(title_text="Row Count", row=1, col=1)

    fig.update_layout(
        barmode="overlay",
        height=420,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )

    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)

    return fig


def report_html(
    summary_cards,
    metrics_table,
    roc_pr_html,
    threshold_table,
    confusion_html,
    importance_html,
    score_distribution_html,
    test_fraud_rate_pct,
    balanced_scale_pos_weight,
):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>XGBoost Comparison</title>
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
        .threshold-table {{
            margin-top: 14px;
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
    <h1>XGBoost Comparison</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        {summary_cards}
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Setup</h2>
            <p>
                Both models use the same six behavioral features and the same user-level
                train/test split as the earlier reports. The unweighted model uses
                `scale_pos_weight=1.0`. The balanced model uses
                `scale_pos_weight={balanced_scale_pos_weight:.2f}`, which is the train-set
                negative-to-positive ratio. Each model runs for {N_ESTIMATORS} boosting rounds
                with `max_depth={MAX_DEPTH}`, `learning_rate={LEARNING_RATE}`, `min_child_weight={MIN_CHILD_WEIGHT}`,
                `subsample={SUBSAMPLE}`, and `colsample_bytree={COLSAMPLE_BYTREE}`. Test-set
                fraud rate: {test_fraud_rate_pct:.2f}% of rows.
            </p>
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Metrics</h2>
            <p>
                Threshold-dependent metrics use the default fraud cutoff of `0.5`.
                `scale_pos_weight` is the XGBoost analogue of upweighting the rare fraud class.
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
                ROC and precision-recall curves show ranking quality before a fixed decision
                threshold is chosen. The dots mark example thresholds (`0.9`, `0.7`, `0.5`, `0.3`).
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
                These matrices show the fraud versus false-positive tradeoff at the `0.5` cutoff.
            </p>
        </div>
        <div class="section-body">
            {confusion_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Feature Importances</h2>
            <p>
                These importances use XGBoost split gain, so they show which variables delivered
                the largest average reduction in objective value when selected for a split.
            </p>
        </div>
        <div class="section-body">
            {importance_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Score Distribution</h2>
            <p>
                The predicted probability distributions show how sharply the boosted ensemble
                separates fraud and non-fraud rows in the held-out test set.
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

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
balanced_scale_pos_weight = negative_count / positive_count

model_configs = [
    ("Unweighted", 1.0),
    ("Balanced", balanced_scale_pos_weight),
]

results = []
metrics_rows = []
importance_frames = []

for name, scale_pos_weight in model_configs:
    pipeline = build_pipeline(scale_pos_weight)
    pipeline.fit(x_train, y_train)

    result = evaluate_model(name, pipeline, x_test, y_test, scale_pos_weight)
    results.append(result)
    metrics_rows.append(result["metrics"])
    importance_frames.append(result["importances_df"])

metrics_df = pd.DataFrame(metrics_rows)
importances_df = pd.concat(importance_frames, ignore_index=True)

safe_write_csv(metrics_df, METRICS_CSV, "Metrics CSV")
safe_write_csv(importances_df, IMPORTANCES_CSV, "Feature importances CSV")

roc_pr_fig = build_roc_pr_figure(results, fraud_rate_pct=y_test.mean() * 100)
confusion_fig = build_confusion_figure(metrics_df)
importance_fig = build_importances_figure(importances_df)
score_distribution_fig = build_score_distribution_figure(results, y_test)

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
            ("Boosting Rounds", f"{N_ESTIMATORS:,}"),
        ]
    ]
)

html = report_html(
    summary_cards=summary_cards,
    metrics_table=metrics_table_html(metrics_df),
    roc_pr_html=roc_pr_fig.to_html(full_html=False, include_plotlyjs="cdn"),
    threshold_table=threshold_table_html(results),
    confusion_html=confusion_fig.to_html(full_html=False, include_plotlyjs=False),
    importance_html=importance_fig.to_html(full_html=False, include_plotlyjs=False),
    score_distribution_html=score_distribution_fig.to_html(full_html=False, include_plotlyjs=False),
    test_fraud_rate_pct=y_test.mean() * 100,
    balanced_scale_pos_weight=balanced_scale_pos_weight,
)

safe_write_text(REPORT_HTML, html, "HTML report")
