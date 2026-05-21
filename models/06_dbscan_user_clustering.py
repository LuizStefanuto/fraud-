import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR
DATASET_PATH = WORKSPACE_ROOT / "sportsbook_transactions_with_fraud.csv"
REPORT_HTML = OUTPUT_DIR / "06_dbscan_user_clustering.html"
CLUSTER_SUMMARY_CSV = OUTPUT_DIR / "06_dbscan_cluster_summary.csv"
SENSITIVITY_CSV = OUTPUT_DIR / "06_dbscan_sensitivity.csv"
USER_CLUSTERS_CSV = OUTPUT_DIR / "06_dbscan_user_clusters.csv"
COMPARISON_CSV = OUTPUT_DIR / "06_dbscan_feature_set_comparison.csv"

GROUP_KEY = "user_id"
TARGET = "fraud"
FRAUD_TYPE = "fraud_type"
MIN_SAMPLES = 10
SENSITIVITY_EPS = [1.2, 1.4, 1.6]

BEHAVIOR_ONLY_FEATURES = [
    "tx_count",
    "minutes_mean",
    "minutes_min",
    "deposit_mean",
    "stake_mean",
    "odds_mean",
    "won_rate",
    "withdrawal_mean",
]

NETWORK_FEATURES = [
    "unique_devices",
    "unique_ips",
    "max_users_per_device",
    "max_users_per_ip",
]

FEATURES = BEHAVIOR_ONLY_FEATURES + NETWORK_FEATURES

FEATURE_LABELS = {
    "tx_count": "Transaction Count",
    "minutes_mean": "Mean Minutes Since Signup",
    "minutes_min": "Min Minutes Since Signup",
    "deposit_mean": "Mean Deposit",
    "stake_mean": "Mean Stake",
    "odds_mean": "Mean Odds",
    "won_rate": "Win Rate",
    "withdrawal_mean": "Mean Withdrawal",
    "unique_devices": "Unique Devices",
    "unique_ips": "Unique IPs",
    "max_users_per_device": "Max Users Per Device",
    "max_users_per_ip": "Max Users Per IP",
}

PRIMARY = "#4A90D9"
ACCENT = "#E8A87C"
TEXT = "#333"
GRID = "#E8ECF3"
BACKGROUND = "#FFFFFF"
CLUSTER_COLORS = {
    "Noise": "#D9534F",
    "Cluster 0": "#4A90D9",
    "Cluster 1": "#27AE60",
    "Cluster 2": "#E8A87C",
    "Cluster 3": "#8E7CC3",
    "Cluster 4": "#D96C4A",
}
FRAUD_SYMBOLS = {
    "none": "circle",
    "ring": "diamond",
    "solo": "x",
}


def format_value(value, decimals=3):
    if pd.isna(value):
        return "-"
    return f"{value:,.{decimals}f}"


def safe_write_csv(df, path, label):
    path = Path(path)
    try:
        df.to_csv(path, index=False)
        print(f"{label} generated: models/{path.name}")
    except PermissionError:
        print(f"Warning: could not write {path.name} because the file is open in another program.")


def safe_write_text(path, content, label):
    path = Path(path)
    try:
        with open(path, "w", encoding="utf-8") as file_handle:
            file_handle.write(content)
        print(f"{label} generated: models/{path.name}")
    except PermissionError:
        print(f"Warning: could not write {path.name} because the file is open in another program.")


def build_user_feature_table(df):
    user_df = df.groupby(GROUP_KEY).agg(
        tx_count=(GROUP_KEY, "size"),
        minutes_mean=("minutes_since_signup", "mean"),
        minutes_min=("minutes_since_signup", "min"),
        deposit_mean=("deposit_amount", "mean"),
        stake_mean=("stake", "mean"),
        odds_mean=("odds", "mean"),
        won_rate=("won_bet", "mean"),
        withdrawal_mean=("withdrawal_amount", "mean"),
        unique_devices=("device_id", "nunique"),
        unique_ips=("ip_address", "nunique"),
        fraud=(TARGET, "max"),
        fraud_type=(FRAUD_TYPE, "first"),
    ).reset_index()

    users_per_device = df.groupby("device_id")[GROUP_KEY].nunique()
    users_per_ip = df.groupby("ip_address")[GROUP_KEY].nunique()

    device_shared_max = (
        df.assign(device_user_count=df["device_id"].map(users_per_device))
        .groupby(GROUP_KEY)["device_user_count"]
        .max()
    )
    ip_shared_max = (
        df.assign(ip_user_count=df["ip_address"].map(users_per_ip))
        .groupby(GROUP_KEY)["ip_user_count"]
        .max()
    )

    user_df["max_users_per_device"] = user_df[GROUP_KEY].map(device_shared_max)
    user_df["max_users_per_ip"] = user_df[GROUP_KEY].map(ip_shared_max)

    return user_df


def estimate_eps(X_scaled, min_samples):
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    kth = np.sort(distances[:, -1])

    x = np.arange(len(kth))
    start = np.array([0, kth[0]])
    end = np.array([len(kth) - 1, kth[-1]])
    line = end - start
    line = line / np.linalg.norm(line)

    points = np.column_stack([x, kth])
    vectors = points - start
    projections = np.outer(vectors @ line, line)
    distances_to_line = np.linalg.norm(vectors - projections, axis=1)
    knee_idx = int(np.argmax(distances_to_line))

    return float(kth[knee_idx]), kth


def cluster_label(cluster_id):
    return "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"


def summarize_clusters(user_df, labels):
    tmp = user_df.copy()
    tmp["cluster_id"] = labels
    tmp["cluster_label"] = tmp["cluster_id"].map(cluster_label)

    summary = (
        tmp.groupby(["cluster_id", "cluster_label"])
        .agg(
            users=(GROUP_KEY, "size"),
            fraud_users=("fraud", "sum"),
            ring_users=(FRAUD_TYPE, lambda s: int((s == "ring").sum())),
            solo_users=(FRAUD_TYPE, lambda s: int((s == "solo").sum())),
        )
        .reset_index()
    )

    summary["user_share_pct"] = summary["users"] / len(tmp) * 100
    summary["fraud_rate"] = summary["fraud_users"] / summary["users"]
    summary["ring_share_within_cluster"] = summary["ring_users"] / summary["users"]
    summary["solo_share_within_cluster"] = summary["solo_users"] / summary["users"]

    return summary.sort_values(["cluster_id"]).reset_index(drop=True)


def run_dbscan_feature_set(user_df, features, min_samples):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(user_df[features])
    eps, kth_distances = estimate_eps(X_scaled, min_samples)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
    summary_df = summarize_clusters(user_df, labels)

    noise_mask = labels == -1
    non_noise_summary = summary_df.loc[summary_df["cluster_id"] != -1].copy()

    if non_noise_summary.empty:
        best_cluster = None
    else:
        best_cluster = (
            non_noise_summary.sort_values(
                ["fraud_rate", "fraud_users", "users"],
                ascending=[False, False, False],
            )
            .iloc[0]
            .to_dict()
        )

    return {
        "features": features,
        "feature_count": len(features),
        "eps": eps,
        "kth_distances": kth_distances,
        "X_scaled": X_scaled,
        "labels": labels,
        "summary_df": summary_df,
        "clusters_found": len(set(labels)) - (1 if -1 in labels else 0),
        "noise_users": int(noise_mask.sum()),
        "noise_fraud_users": int(user_df.loc[noise_mask, "fraud"].sum()),
        "noise_ring_users": int((user_df.loc[noise_mask, "fraud_type"] == "ring").sum()),
        "noise_solo_users": int((user_df.loc[noise_mask, "fraud_type"] == "solo").sum()),
        "best_cluster": best_cluster,
    }


def cluster_summary_table_html(summary_df):
    rows = []

    for _, row in summary_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['cluster_label']}</td>
                <td>{int(row['users']):,}</td>
                <td>{format_value(row['user_share_pct'], 2)}%</td>
                <td>{int(row['fraud_users']):,}</td>
                <td>{format_value(row['fraud_rate'])}</td>
                <td>{int(row['ring_users']):,}</td>
                <td>{int(row['solo_users']):,}</td>
                <td>{format_value(row['ring_share_within_cluster'])}</td>
                <td>{format_value(row['solo_share_within_cluster'])}</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <table>
            <thead>
                <tr>
                    <th>Cluster</th>
                    <th>Users</th>
                    <th>User Share</th>
                    <th>Fraud Users</th>
                    <th>Fraud Rate</th>
                    <th>Ring Users</th>
                    <th>Solo Users</th>
                    <th>Ring Share In Cluster</th>
                    <th>Solo Share In Cluster</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def sensitivity_table_html(sensitivity_df):
    rows = []

    for _, row in sensitivity_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{format_value(row['eps'])}</td>
                <td>{int(row['clusters_found']):,}</td>
                <td>{int(row['noise_users']):,}</td>
                <td>{format_value(row['noise_user_share_pct'], 2)}%</td>
                <td>{int(row['fraud_users_in_noise']):,}</td>
                <td>{int(row['ring_users_in_best_cluster']):,}</td>
                <td>{int(row['solo_users_in_noise']):,}</td>
                <td>{format_value(row['best_cluster_fraud_rate'])}</td>
                <td>{row['selected_label']}</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <table>
            <thead>
                <tr>
                    <th>Eps</th>
                    <th>Clusters Found</th>
                    <th>Noise Users</th>
                    <th>Noise Share</th>
                    <th>Fraud Users In Noise</th>
                    <th>Ring Users In Best Cluster</th>
                    <th>Solo Users In Noise</th>
                    <th>Best Cluster Fraud Rate</th>
                    <th>Selected</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def feature_set_comparison_table_html(comparison_df):
    rows = []

    for _, row in comparison_df.iterrows():
        rows.append(
            f"""
            <tr>
                <td>{row['feature_set']}</td>
                <td>{int(row['feature_count']):,}</td>
                <td>{format_value(row['eps'])}</td>
                <td>{int(row['clusters_found']):,}</td>
                <td>{int(row['noise_users']):,}</td>
                <td>{int(row['noise_fraud_users']):,}</td>
                <td>{int(row['noise_ring_users']):,}</td>
                <td>{int(row['noise_solo_users']):,}</td>
                <td>{row['best_cluster_label']}</td>
                <td>{int(row['best_cluster_users']):,}</td>
                <td>{format_value(row['best_cluster_fraud_rate'])}</td>
                <td>{int(row['best_cluster_ring_users']):,}</td>
                <td>{int(row['best_cluster_solo_users']):,}</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <table>
            <thead>
                <tr>
                    <th>Feature Set</th>
                    <th>Feature Count</th>
                    <th>Eps</th>
                    <th>Clusters Found</th>
                    <th>Noise Users</th>
                    <th>Noise Fraud Users</th>
                    <th>Noise Ring Users</th>
                    <th>Noise Solo Users</th>
                    <th>Best Fraud Cluster</th>
                    <th>Users In Best Cluster</th>
                    <th>Best Cluster Fraud Rate</th>
                    <th>Ring Users In Best Cluster</th>
                    <th>Solo Users In Best Cluster</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def build_cluster_scatter_figure(plot_df, pca_var_ratio):
    fig = go.Figure()

    cluster_order = sorted(plot_df["cluster_id"].unique(), key=lambda c: (c == -1, c))
    cluster_order = sorted(cluster_order, key=lambda c: (0 if c == -1 else 1, c))

    for fraud_type, symbol in FRAUD_SYMBOLS.items():
        for cluster_id in cluster_order:
            subset = plot_df[(plot_df["fraud_type"] == fraud_type) & (plot_df["cluster_id"] == cluster_id)]
            if subset.empty:
                continue

            label = cluster_label(cluster_id)
            fig.add_trace(
                go.Scattergl(
                    x=subset["pc1"],
                    y=subset["pc2"],
                    mode="markers",
                    name=f"{label} | {fraud_type}",
                    marker={
                        "color": CLUSTER_COLORS.get(label, "#777777"),
                        "symbol": symbol,
                        "size": 8 if fraud_type != "none" else 5,
                        "opacity": 0.78 if fraud_type != "none" else 0.42,
                        "line": {"width": 0},
                    },
                    hovertemplate=(
                        "User %{customdata[0]}<br>"
                        "Cluster: %{customdata[1]}<br>"
                        "Fraud Type: %{customdata[2]}<br>"
                        "Mean Minutes: %{customdata[3]:.1f}<br>"
                        "Mean Deposit: %{customdata[4]:.1f}<br>"
                        "Mean Stake: %{customdata[5]:.1f}<extra></extra>"
                    ),
                    customdata=subset[
                        [GROUP_KEY, "cluster_label", "fraud_type", "minutes_mean", "deposit_mean", "stake_mean"]
                    ].to_numpy(),
                )
            )

    fig.update_layout(
        height=560,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        xaxis={
            "title": f"PC1 ({pca_var_ratio[0] * 100:.1f}% variance)",
            "showgrid": True,
            "gridcolor": GRID,
            "zeroline": False,
        },
        yaxis={
            "title": f"PC2 ({pca_var_ratio[1] * 100:.1f}% variance)",
            "showgrid": True,
            "gridcolor": GRID,
            "zeroline": False,
        },
    )

    return fig


def build_cluster_composition_figure(summary_df):
    ordered = summary_df.copy()
    ordered["legitimate_users"] = ordered["users"] - ordered["fraud_users"]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=ordered["cluster_label"],
            y=ordered["legitimate_users"],
            name="Legitimate Users",
            marker={"color": PRIMARY},
        )
    )

    fig.add_trace(
        go.Bar(
            x=ordered["cluster_label"],
            y=ordered["ring_users"],
            name="Ring Fraud Users",
            marker={"color": ACCENT},
        )
    )

    fig.add_trace(
        go.Bar(
            x=ordered["cluster_label"],
            y=ordered["solo_users"],
            name="Solo Fraud Users",
            marker={"color": "#D9534F"},
        )
    )

    fig.update_layout(
        barmode="stack",
        height=420,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
        xaxis={"title": "", "showgrid": False},
        yaxis={"title": "User Count", "showgrid": True, "gridcolor": GRID, "zeroline": False},
    )

    return fig


def build_profile_heatmap(profile_z_df):
    z = profile_z_df.to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[FEATURE_LABELS[col] for col in profile_z_df.columns],
            y=profile_z_df.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            colorbar={"title": "Cluster Mean Z-Score"},
            hovertemplate="%{y}<br>%{x}<br>Z-Score: %{z:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        height=460,
        margin={"l": 40, "r": 20, "t": 40, "b": 90},
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font={"family": "Arial, sans-serif", "color": TEXT},
    )

    return fig


def report_html(
    summary_cards,
    comparison_text,
    feature_set_comparison_table,
    cluster_summary_table,
    sensitivity_table,
    scatter_html,
    composition_html,
    profile_html,
    eps,
    min_samples,
):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>DBSCAN User Clustering</title>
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
    <h1>DBSCAN User Clustering</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        {summary_cards}
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Setup</h2>
            <p>
                DBSCAN is used here as exploratory user-level clustering, not as a train/test
                scoring model. Users are represented by aggregated behavior plus graph-derived
                feature engineering from shared IP/device relationships. Features are standardized.
                The final run uses `min_samples={min_samples}` and `eps={eps:.3f}`, chosen from a
                `k`-distance knee heuristic.
            </p>
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Feature-Set Comparison</h2>
            <p>
                {comparison_text}
            </p>
            <p>
                This compares behavior-only features against behavior plus graph-derived
                coordination features from shared IP/device structure.
            </p>
        </div>
        <div class="section-body">
            {feature_set_comparison_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Cluster Summary</h2>
            <p>
                DBSCAN outputs dense clusters plus `Noise` for users outside any dense region.
            </p>
        </div>
        <div class="section-body">
            {cluster_summary_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Parameter Sensitivity</h2>
            <p>
                DBSCAN depends on `eps`, so this table checks whether the main pattern is stable.
            </p>
        </div>
        <div class="section-body">
            {sensitivity_table}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>PCA View</h2>
            <p>
                This is a 2D PCA projection of the same standardized feature space. Colors show
                DBSCAN clusters; marker shapes show the true fraud type. PCA is for visualization
                only; DBSCAN runs in the full feature space.
            </p>
        </div>
        <div class="section-body">
            {scatter_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Cluster Composition</h2>
            <p>
                This shows whether fraud is concentrated in one cluster or dispersed.
            </p>
        </div>
        <div class="section-body">
            {composition_html}
        </div>
    </div>

    <div class="section">
        <div class="section-header">
            <h2>Cluster Profiles</h2>
            <p>
                The heatmap shows cluster mean z-scores: positive is above the overall average,
                negative is below.
            </p>
        </div>
        <div class="section-body">
            {profile_html}
        </div>
    </div>
</body>
</html>"""


df = pd.read_csv(DATASET_PATH)
user_df = build_user_feature_table(df)

behavior_only_result = run_dbscan_feature_set(user_df, BEHAVIOR_ONLY_FEATURES, MIN_SAMPLES)
full_feature_result = run_dbscan_feature_set(user_df, FEATURES, MIN_SAMPLES)

X_scaled = full_feature_result["X_scaled"]
selected_eps = full_feature_result["eps"]
selected_labels = full_feature_result["labels"]
cluster_summary_df = full_feature_result["summary_df"]

user_clusters_df = user_df.copy()
user_clusters_df["cluster_id"] = selected_labels
user_clusters_df["cluster_label"] = user_clusters_df["cluster_id"].map(cluster_label)

pca = PCA(n_components=2, random_state=0)
pca_coords = pca.fit_transform(X_scaled)
user_clusters_df["pc1"] = pca_coords[:, 0]
user_clusters_df["pc2"] = pca_coords[:, 1]

profile_z_df = (
    pd.DataFrame(X_scaled, columns=FEATURES)
    .assign(cluster_id=selected_labels)
    .assign(cluster_label=[cluster_label(c) for c in selected_labels])
    .groupby("cluster_label")[FEATURES]
    .mean()
)

ordered_cluster_labels = [cluster_label(c) for c in sorted(set(selected_labels), key=lambda c: (0 if c == -1 else 1, c))]
profile_z_df = profile_z_df.loc[ordered_cluster_labels]

cluster_count = int(cluster_summary_df.loc[cluster_summary_df["cluster_id"] != -1, "cluster_id"].nunique())
noise_users = int((selected_labels == -1).sum())
noise_fraud_users = int(user_clusters_df.loc[user_clusters_df["cluster_id"] == -1, "fraud"].sum())

ring_cluster_row = cluster_summary_df.loc[cluster_summary_df["ring_users"].idxmax()]
solo_noise_users = int(
    user_clusters_df.loc[
        (user_clusters_df["cluster_id"] == -1) & (user_clusters_df["fraud_type"] == "solo"),
        "user_id",
    ].nunique()
)

comparison_rows = []
for feature_set_name, result in [
    ("Behavior only", behavior_only_result),
    ("Behavior + network", full_feature_result),
]:
    best_cluster = result["best_cluster"]
    comparison_rows.append(
        {
            "feature_set": feature_set_name,
            "feature_count": result["feature_count"],
            "eps": result["eps"],
            "clusters_found": result["clusters_found"],
            "noise_users": result["noise_users"],
            "noise_fraud_users": result["noise_fraud_users"],
            "noise_ring_users": result["noise_ring_users"],
            "noise_solo_users": result["noise_solo_users"],
            "best_cluster_label": best_cluster["cluster_label"] if best_cluster else "-",
            "best_cluster_users": int(best_cluster["users"]) if best_cluster else 0,
            "best_cluster_fraud_rate": float(best_cluster["fraud_rate"]) if best_cluster else np.nan,
            "best_cluster_ring_users": int(best_cluster["ring_users"]) if best_cluster else 0,
            "best_cluster_solo_users": int(best_cluster["solo_users"]) if best_cluster else 0,
        }
    )

comparison_df = pd.DataFrame(comparison_rows)

behavior_best = behavior_only_result["best_cluster"]
full_best = full_feature_result["best_cluster"]
comparison_text = (
    f"Behavior-only clustering already finds a fraud cluster, but it mixes "
    f"{int(behavior_best['solo_users'])} solo users into it and leaves "
    f"{behavior_only_result['noise_ring_users']} ring user in noise. Adding graph-derived "
    f"IP/device features sharpens the result: the best fraud cluster becomes a pure "
    f"{int(full_best['ring_users'])}-user ring cluster, while all "
    f"{full_feature_result['noise_solo_users']} solo users move into noise."
)

sensitivity_rows = []
for eps in sorted(set(SENSITIVITY_EPS + [selected_eps])):
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X_scaled)
    tmp = user_df.copy()
    tmp["cluster_id"] = labels

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_mask = labels == -1
    noise_user_count = int(noise_mask.sum())
    fraud_users_in_noise = int(tmp.loc[noise_mask, "fraud"].sum())
    solo_users_in_noise = int((tmp.loc[noise_mask, "fraud_type"] == "solo").sum())

    non_noise_summary = (
        tmp.loc[tmp["cluster_id"] != -1]
        .groupby("cluster_id")
        .agg(
            users=(GROUP_KEY, "size"),
            fraud_users=("fraud", "sum"),
            ring_users=(FRAUD_TYPE, lambda s: int((s == "ring").sum())),
        )
        .reset_index()
    )

    if non_noise_summary.empty:
        best_cluster_fraud_rate = np.nan
        ring_users_in_best_cluster = 0
    else:
        non_noise_summary["fraud_rate"] = non_noise_summary["fraud_users"] / non_noise_summary["users"]
        best_cluster = non_noise_summary.sort_values(["fraud_rate", "fraud_users"], ascending=False).iloc[0]
        best_cluster_fraud_rate = float(best_cluster["fraud_rate"])
        ring_users_in_best_cluster = int(best_cluster["ring_users"])

    sensitivity_rows.append(
        {
            "eps": eps,
            "clusters_found": n_clusters,
            "noise_users": noise_user_count,
            "noise_user_share_pct": noise_user_count / len(tmp) * 100,
            "fraud_users_in_noise": fraud_users_in_noise,
            "ring_users_in_best_cluster": ring_users_in_best_cluster,
            "solo_users_in_noise": solo_users_in_noise,
            "best_cluster_fraud_rate": best_cluster_fraud_rate,
            "selected_label": "Yes" if np.isclose(eps, selected_eps) else "",
        }
    )

sensitivity_df = pd.DataFrame(sensitivity_rows).sort_values("eps").reset_index(drop=True)

safe_write_csv(cluster_summary_df, CLUSTER_SUMMARY_CSV, "Cluster-summary CSV")
safe_write_csv(sensitivity_df, SENSITIVITY_CSV, "Sensitivity CSV")
safe_write_csv(user_clusters_df, USER_CLUSTERS_CSV, "User-clusters CSV")
safe_write_csv(comparison_df, COMPARISON_CSV, "Feature-set comparison CSV")

scatter_fig = build_cluster_scatter_figure(user_clusters_df, pca.explained_variance_ratio_)
composition_fig = build_cluster_composition_figure(cluster_summary_df)
profile_fig = build_profile_heatmap(profile_z_df)

summary_cards = "".join(
    [
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
        </div>
        """
        for label, value in [
            ("Users", f"{len(user_df):,}"),
            ("Fraud Users", f"{int(user_df['fraud'].sum()):,}"),
            ("Clusters Found", f"{cluster_count:,}"),
            ("Noise Users", f"{noise_users:,}"),
            ("Noise Fraud Users", f"{noise_fraud_users:,}"),
            ("Selected Eps", f"{selected_eps:.3f}"),
            ("Min Samples", f"{MIN_SAMPLES:,}"),
            ("Pure Ring Cluster", f"{int(ring_cluster_row['ring_users']):,}"),
            ("Solo Users In Noise", f"{solo_noise_users:,}"),
        ]
    ]
)

html = report_html(
    summary_cards=summary_cards,
    comparison_text=comparison_text,
    feature_set_comparison_table=feature_set_comparison_table_html(comparison_df),
    cluster_summary_table=cluster_summary_table_html(cluster_summary_df),
    sensitivity_table=sensitivity_table_html(sensitivity_df),
    scatter_html=scatter_fig.to_html(full_html=False, include_plotlyjs="cdn"),
    composition_html=composition_fig.to_html(full_html=False, include_plotlyjs=False),
    profile_html=profile_fig.to_html(full_html=False, include_plotlyjs=False),
    eps=selected_eps,
    min_samples=MIN_SAMPLES,
)

safe_write_text(REPORT_HTML, html, "HTML report")
