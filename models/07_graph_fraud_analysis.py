from datetime import datetime
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR.parent / "sportsbook_transactions_with_fraud.csv"
REPORT_HTML = BASE_DIR / "07_graph_fraud_analysis.html"
METRICS_CSV = BASE_DIR / "07_graph_fraud_metrics.csv"
COMPONENTS_CSV = BASE_DIR / "07_graph_suspicious_subgraphs.csv"

GROUP_KEY = "user_id"
BEHAVIOR_FEATURES = [
    "minutes_mean",
    "deposit_mean",
    "stake_mean",
    "odds_mean",
    "win_rate",
    "withdrawal_mean",
]
FEATURE_LABELS = {
    "minutes_mean": "Acct age",
    "deposit_mean": "Deposit",
    "stake_mean": "Stake",
    "odds_mean": "Odds",
    "win_rate": "Win rate",
    "withdrawal_mean": "Withdrawal",
}
COMPACT_CELL_MIN_USERS = 5
COMPACT_CELL_MIN_DENSITY = 0.80
BEHAVIOR_TOP_COMPONENTS = 6

INK = "#182230"
SLATE = "#5A6678"
PANEL = "#FFFFFF"
BACKGROUND = "#F5F2EB"
GRID = "#E6E0D5"
USER_COLOR = "#274C77"
DEVICE_COLOR = "#C8922E"
IP_COLOR = "#7A8CA5"
ACCENT = "#D0A85C"
SOFT = "#EEF3F8"

warnings.filterwarnings("ignore")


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
        path.write_text(content, encoding="utf-8")
        print(f"{label} generated: models/{path.name}")
    except PermissionError:
        print(f"Warning: could not write {path.name} because the file is open in another program.")


def build_user_profiles(df):
    return (
        df.groupby(GROUP_KEY)
        .agg(
            tx_count=(GROUP_KEY, "size"),
            minutes_mean=("minutes_since_signup", "mean"),
            deposit_mean=("deposit_amount", "mean"),
            stake_mean=("stake", "mean"),
            odds_mean=("odds", "mean"),
            win_rate=("won_bet", "mean"),
            withdrawal_mean=("withdrawal_amount", "mean"),
            unique_ips=("ip_address", "nunique"),
            unique_devices=("device_id", "nunique"),
        )
        .reset_index()
    )


def build_shared_identity_graph(df):
    import networkx as nx

    shared_ips = set(
        df.groupby("ip_address")[GROUP_KEY].nunique().loc[lambda values: values > 1].index
    )
    shared_devices = set(
        df.groupby("device_id")[GROUP_KEY].nunique().loc[lambda values: values > 1].index
    )

    graph = nx.Graph()
    unique_pairs = df[[GROUP_KEY, "device_id", "ip_address"]].drop_duplicates()

    for row in unique_pairs.itertuples(index=False):
        user_node = f"user:{row.user_id}"
        if row.ip_address in shared_ips:
            ip_node = f"ip:{row.ip_address}"
            graph.add_node(user_node, node_type="user", label=str(row.user_id))
            graph.add_node(ip_node, node_type="ip", label=row.ip_address)
            graph.add_edge(user_node, ip_node)

        if row.device_id in shared_devices:
            device_node = f"device:{row.device_id}"
            graph.add_node(user_node, node_type="user", label=str(row.user_id))
            graph.add_node(device_node, node_type="device", label=row.device_id)
            graph.add_edge(user_node, device_node)

    return graph


def component_maps(graph):
    import networkx as nx

    component_id_by_node = {}
    component_nodes = {}

    for component_id, nodes in enumerate(sorted(nx.connected_components(graph), key=len, reverse=True)):
        component_nodes[component_id] = sorted(nodes)
        for node in nodes:
            component_id_by_node[node] = component_id

    return component_id_by_node, component_nodes


def compute_node_metrics(graph, component_id_by_node, component_nodes):
    node_rows = []

    for node, attrs in graph.nodes(data=True):
        component_id = component_id_by_node[node]
        nodes_in_component = component_nodes[component_id]
        component_user_count = sum(1 for item in nodes_in_component if item.startswith("user:"))
        component_identifier_count = len(nodes_in_component) - component_user_count

        node_rows.append(
            {
                "node_id": node,
                "node_type": attrs["node_type"],
                "label": attrs["label"],
                "degree": int(graph.degree(node)),
                "component_id": component_id,
                "component_user_count": component_user_count,
                "component_identifier_count": component_identifier_count,
            }
        )

    return pd.DataFrame(node_rows).sort_values(["component_id", "node_type", "degree"], ascending=[True, True, False])


def component_behavior_summary(graph, component_nodes, user_profiles):
    user_indexed = user_profiles.set_index(GROUP_KEY)
    rows = []

    for component_id, nodes in component_nodes.items():
        user_nodes = [node for node in nodes if node.startswith("user:")]
        if not user_nodes:
            continue

        device_nodes = [node for node in nodes if node.startswith("device:")]
        ip_nodes = [node for node in nodes if node.startswith("ip:")]
        identifier_nodes = device_nodes + ip_nodes
        subgraph = graph.subgraph(nodes)

        user_ids = [int(node.split(":", 1)[1]) for node in user_nodes]
        user_slice = user_indexed.loc[user_ids]

        possible_edges = len(user_nodes) * max(len(identifier_nodes), 1)
        bipartite_density = subgraph.number_of_edges() / possible_edges if possible_edges else 0.0
        avg_shared_links_per_user = subgraph.number_of_edges() / len(user_nodes)
        avg_users_per_identifier = subgraph.number_of_edges() / max(len(identifier_nodes), 1)
        device_hub_size = max((subgraph.degree(node) for node in device_nodes), default=0)
        ip_hub_size = max((subgraph.degree(node) for node in ip_nodes), default=0)

        raw_priority = np.log1p(len(user_nodes)) * bipartite_density * (avg_shared_links_per_user ** 1.2)
        if len(user_nodes) >= COMPACT_CELL_MIN_USERS and bipartite_density >= COMPACT_CELL_MIN_DENSITY:
            shape_label = "Compact cell"
        elif len(user_nodes) >= 100:
            shape_label = "Diffuse basin"
        else:
            shape_label = "Small overlap"

        top_users = (
            user_slice.assign(shared_degree=[subgraph.degree(f"user:{user_id}") for user_id in user_slice.index])
            .sort_values(["shared_degree", "tx_count"], ascending=False)
            .head(6)
            .index.tolist()
        )

        rows.append(
            {
                "component_id": component_id,
                "shape_label": shape_label,
                "user_count": len(user_nodes),
                "device_count": len(device_nodes),
                "ip_count": len(ip_nodes),
                "identifier_count": len(identifier_nodes),
                "edge_count": subgraph.number_of_edges(),
                "bipartite_density": bipartite_density,
                "avg_shared_links_per_user": avg_shared_links_per_user,
                "avg_users_per_identifier": avg_users_per_identifier,
                "device_hub_size": device_hub_size,
                "ip_hub_size": ip_hub_size,
                "minutes_mean": user_slice["minutes_mean"].mean(),
                "deposit_mean": user_slice["deposit_mean"].mean(),
                "stake_mean": user_slice["stake_mean"].mean(),
                "odds_mean": user_slice["odds_mean"].mean(),
                "win_rate": user_slice["win_rate"].mean(),
                "withdrawal_mean": user_slice["withdrawal_mean"].mean(),
                "sample_users": ",".join(map(str, top_users)),
                "priority_score_raw": raw_priority,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "component_id",
                "shape_label",
                "user_count",
                "device_count",
                "ip_count",
                "identifier_count",
                "edge_count",
                "bipartite_density",
                "avg_shared_links_per_user",
                "avg_users_per_identifier",
                "device_hub_size",
                "ip_hub_size",
                "minutes_mean",
                "deposit_mean",
                "stake_mean",
                "odds_mean",
                "win_rate",
                "withdrawal_mean",
                "sample_users",
                "priority_score",
            ]
        )

    summary_df = pd.DataFrame(rows)
    max_priority = summary_df["priority_score_raw"].max()
    if max_priority > 0:
        summary_df["priority_score"] = summary_df["priority_score_raw"] / max_priority * 100
    else:
        summary_df["priority_score"] = 0.0

    summary_df = summary_df.drop(columns=["priority_score_raw"])
    return summary_df.sort_values(["priority_score", "user_count"], ascending=[False, False]).reset_index(drop=True)


def portfolio_summary(graph, component_summary_df):
    if component_summary_df.empty:
        return {
            "shared_users": 0,
            "shared_identifiers": 0,
            "components": 0,
            "compact_cells": 0,
            "largest_component_share": 0.0,
            "focus_density": 0.0,
        }

    shared_users = int(component_summary_df["user_count"].sum())
    shared_identifiers = int(component_summary_df["identifier_count"].sum())
    components = int(len(component_summary_df))
    compact_cells = int((component_summary_df["shape_label"] == "Compact cell").sum())
    largest_component_share = component_summary_df["user_count"].max() / max(shared_users, 1)
    focus_density = float(component_summary_df.iloc[0]["bipartite_density"])

    return {
        "shared_users": shared_users,
        "shared_identifiers": shared_identifiers,
        "components": components,
        "compact_cells": compact_cells,
        "largest_component_share": largest_component_share,
        "focus_density": focus_density,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
    }


def build_global_graph_view(graph, component_nodes, component_summary_df):
    if component_summary_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No shared-identity graph is available.", showarrow=False, font={"size": 16, "color": INK})
        fig.update_layout(height=520, margin={"l": 20, "r": 20, "t": 20, "b": 20}, paper_bgcolor=PANEL, plot_bgcolor=PANEL)
        return fig

    ordered_components = component_summary_df.sort_values(["user_count", "priority_score"], ascending=[False, False])
    ordered_component_ids = ordered_components["component_id"].tolist()
    summary_lookup = ordered_components.set_index("component_id").to_dict("index")

    def spread_positions(node_list, center_y, span):
        count = len(node_list)
        if count == 0:
            return {}
        if count == 1:
            return {node_list[0]: center_y}
        values = np.linspace(center_y + span / 2, center_y - span / 2, count)
        return {node: float(value) for node, value in zip(node_list, values)}

    positions = {}
    annotations = []
    edge_x = []
    edge_y = []

    user_x = []
    user_y = []
    user_text = []
    device_x = []
    device_y = []
    device_text = []
    ip_x = []
    ip_y = []
    ip_text = []

    columns = 2 if len(ordered_component_ids) > 1 else 1
    x_gap = 4.8
    y_gap = 4.4

    for index, component_id in enumerate(ordered_component_ids):
        row = index // columns
        col = index % columns
        center_x = col * x_gap
        center_y = -row * y_gap

        nodes = component_nodes[component_id]
        user_nodes = sorted(
            [node for node in nodes if node.startswith("user:")],
            key=lambda value: int(value.split(":", 1)[1]),
        )
        device_nodes = sorted([node for node in nodes if node.startswith("device:")])
        ip_nodes = sorted([node for node in nodes if node.startswith("ip:")])

        component_height = 3.0 if len(user_nodes) < 30 else 3.8
        user_positions = spread_positions(user_nodes, center_y, component_height)
        device_positions = spread_positions(device_nodes, center_y, min(component_height * 0.7, 2.2))
        ip_positions = spread_positions(ip_nodes, center_y, min(component_height * 0.7, 2.2))

        for node in user_nodes:
            positions[node] = (center_x - 0.95, user_positions[node])
            user_x.append(positions[node][0])
            user_y.append(positions[node][1])
            user_text.append(
                f"User {node.split(':', 1)[1]}<br>"
                f"Component C{component_id}<br>"
                f"Shared links: {graph.degree(node)}"
            )

        for node in device_nodes:
            positions[node] = (center_x, device_positions[node])
            device_x.append(positions[node][0])
            device_y.append(positions[node][1])
            device_text.append(
                f"{node.split(':', 1)[1]}<br>"
                f"Component C{component_id}<br>"
                f"Users attached: {graph.degree(node)}"
            )

        for node in ip_nodes:
            positions[node] = (center_x + 0.95, ip_positions[node])
            ip_x.append(positions[node][0])
            ip_y.append(positions[node][1])
            ip_text.append(
                f"{node.split(':', 1)[1]}<br>"
                f"Component C{component_id}<br>"
                f"Users attached: {graph.degree(node)}"
            )

        for node_left, node_right in graph.subgraph(nodes).edges():
            x0, y0 = positions[node_left]
            x1, y1 = positions[node_right]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        component_row = summary_lookup[component_id]
        annotations.append(
            {
                "x": center_x,
                "y": center_y + component_height / 2 + 0.45,
                "xref": "x",
                "yref": "y",
                "text": (
                    f"C{component_id}<br>"
                    f"{component_row['shape_label']}<br>"
                    f"{int(component_row['user_count'])} users"
                ),
                "showarrow": False,
                "font": {"size": 11, "color": SLATE},
                "align": "center",
            }
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        hoverinfo="none",
        line={"width": 0.8, "color": "rgba(120, 132, 148, 0.23)"},
        showlegend=False,
    )
    user_trace = go.Scatter(
        x=user_x,
        y=user_y,
        mode="markers",
        marker={"size": 5, "color": USER_COLOR, "opacity": 0.85},
        text=user_text,
        hoverinfo="text",
        name="Users",
    )
    device_trace = go.Scatter(
        x=device_x,
        y=device_y,
        mode="markers",
        marker={"size": 9, "symbol": "square", "color": DEVICE_COLOR},
        text=device_text,
        hoverinfo="text",
        name="Devices",
    )
    ip_trace = go.Scatter(
        x=ip_x,
        y=ip_y,
        mode="markers",
        marker={"size": 9, "symbol": "diamond", "color": IP_COLOR},
        text=ip_text,
        hoverinfo="text",
        name="IPs",
    )

    fig = go.Figure(data=[edge_trace, user_trace, device_trace, ip_trace])
    fig.update_layout(
        height=560,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={"family": "Segoe UI, Arial, sans-serif", "color": INK},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        annotations=annotations,
    )
    return fig


def build_topology_figure(component_summary_df):
    if component_summary_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No shared-identity components found.", showarrow=False, font={"size": 16, "color": INK})
        fig.update_layout(height=360, margin={"l": 20, "r": 20, "t": 20, "b": 20}, paper_bgcolor=PANEL, plot_bgcolor=PANEL)
        return fig

    plot_df = component_summary_df.copy()
    plot_df["component_label"] = plot_df["component_id"].map(lambda value: f"C{value}")

    fig = go.Figure(
        data=[
            go.Scatter(
                x=plot_df["user_count"],
                y=plot_df["bipartite_density"],
                mode="markers+text",
                text=plot_df["component_label"],
                textposition="top center",
                marker={
                    "size": np.clip(plot_df["avg_shared_links_per_user"] * 5, 14, 40),
                    "color": plot_df["priority_score"],
                    "colorscale": [[0, SOFT], [0.5, ACCENT], [1, USER_COLOR]],
                    "line": {"color": PANEL, "width": 1},
                    "showscale": True,
                    "colorbar": {"title": "Priority"},
                },
                customdata=np.column_stack(
                    [
                        plot_df["shape_label"],
                        plot_df["device_count"],
                        plot_df["ip_count"],
                        plot_df["avg_shared_links_per_user"].round(2),
                    ]
                ),
                hovertemplate=(
                    "%{text}<br>"
                    "%{customdata[0]}<br>"
                    "Users: %{x}<br>"
                    "Density: %{y:.3f}<br>"
                    "Devices: %{customdata[1]}<br>"
                    "IPs: %{customdata[2]}<br>"
                    "Shared links per user: %{customdata[3]}<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        height=360,
        margin={"l": 40, "r": 20, "t": 20, "b": 40},
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={"family": "Segoe UI, Arial, sans-serif", "color": INK},
        xaxis={"title": "Users in component", "showgrid": True, "gridcolor": GRID, "zeroline": False},
        yaxis={"title": "Bipartite density", "showgrid": True, "gridcolor": GRID, "zeroline": False, "range": [0, 1.05]},
        showlegend=False,
    )
    return fig


def build_behavior_heatmap(component_summary_df, user_profiles):
    if component_summary_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No component behavior to display.", showarrow=False, font={"size": 16, "color": INK})
        fig.update_layout(height=320, margin={"l": 20, "r": 20, "t": 20, "b": 20}, paper_bgcolor=PANEL, plot_bgcolor=PANEL)
        return fig

    top_components = component_summary_df.head(BEHAVIOR_TOP_COMPONENTS).copy()
    baseline_mean = user_profiles[BEHAVIOR_FEATURES].mean()
    baseline_std = user_profiles[BEHAVIOR_FEATURES].std().replace(0, 1)

    z_matrix = []
    actual_matrix = []
    row_labels = []

    for row in top_components.itertuples(index=False):
        z_row = []
        actual_row = []
        row_labels.append(f"C{row.component_id}")
        for feature in BEHAVIOR_FEATURES:
            feature_value = getattr(row, feature)
            z_value = (feature_value - baseline_mean[feature]) / baseline_std[feature]
            z_row.append(float(np.clip(z_value, -3, 3)))
            actual_row.append(feature_value)
        z_matrix.append(z_row)
        actual_matrix.append(actual_row)

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_matrix,
                x=[FEATURE_LABELS[feature] for feature in BEHAVIOR_FEATURES],
                y=row_labels,
                colorscale=[[0, "#8B2E2E"], [0.5, "#F7F2E8"], [1, "#234C77"]],
                zmid=0,
                colorbar={"title": "Std dev"},
                customdata=np.array(actual_matrix),
                hovertemplate=(
                    "Component %{y}<br>"
                    "%{x}<br>"
                    "Std dev: %{z:.2f}<br>"
                    "Actual mean: %{customdata:.3f}<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        height=320,
        margin={"l": 50, "r": 20, "t": 20, "b": 30},
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={"family": "Segoe UI, Arial, sans-serif", "color": INK},
        xaxis={"side": "bottom"},
    )
    return fig


def build_focus_component_figure(graph, component_nodes, component_summary_df):
    if component_summary_df.empty:
        return None

    focus_component_id = int(component_summary_df.iloc[0]["component_id"])
    nodes = component_nodes[focus_component_id]
    subgraph = graph.subgraph(nodes)

    user_nodes = sorted([node for node in nodes if node.startswith("user:")], key=lambda value: int(value.split(":", 1)[1]))
    device_nodes = sorted([node for node in nodes if node.startswith("device:")])
    ip_nodes = sorted([node for node in nodes if node.startswith("ip:")])

    def vertical_positions(node_list):
        count = len(node_list)
        if count == 1:
            return {node_list[0]: 0.0}
        values = np.linspace(-1.0, 1.0, count)
        return {node: float(value) for node, value in zip(node_list, values)}

    y_user = vertical_positions(user_nodes)
    y_device = vertical_positions(device_nodes)
    y_ip = vertical_positions(ip_nodes)

    positions = {}
    for node in user_nodes:
        positions[node] = (-1.0, y_user[node])
    for node in device_nodes:
        positions[node] = (0.15, y_device[node])
    for node in ip_nodes:
        positions[node] = (1.0, y_ip[node])

    edge_x = []
    edge_y = []
    for node_left, node_right in subgraph.edges():
        x0, y0 = positions[node_left]
        x1, y1 = positions[node_right]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        hoverinfo="none",
        line={"width": 1.1, "color": "#D7DDE5"},
    )

    user_trace = go.Scatter(
        x=[positions[node][0] for node in user_nodes],
        y=[positions[node][1] for node in user_nodes],
        mode="markers",
        marker={"size": 12, "color": USER_COLOR, "line": {"color": PANEL, "width": 1}},
        text=[f"User {node.split(':', 1)[1]}<br>Shared links: {subgraph.degree(node)}" for node in user_nodes],
        hoverinfo="text",
        name="Users",
    )

    device_trace = go.Scatter(
        x=[positions[node][0] for node in device_nodes],
        y=[positions[node][1] for node in device_nodes],
        mode="markers",
        marker={"size": 14, "symbol": "square", "color": DEVICE_COLOR, "line": {"color": PANEL, "width": 1}},
        text=[f"{node.split(':', 1)[1]}<br>Users attached: {subgraph.degree(node)}" for node in device_nodes],
        hoverinfo="text",
        name="Devices",
    )

    ip_trace = go.Scatter(
        x=[positions[node][0] for node in ip_nodes],
        y=[positions[node][1] for node in ip_nodes],
        mode="markers",
        marker={"size": 14, "symbol": "diamond", "color": IP_COLOR, "line": {"color": PANEL, "width": 1}},
        text=[f"{node.split(':', 1)[1]}<br>Users attached: {subgraph.degree(node)}" for node in ip_nodes],
        hoverinfo="text",
        name="IPs",
    )

    fig = go.Figure(data=[edge_trace, user_trace, device_trace, ip_trace])
    fig.update_layout(
        height=460,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={"family": "Segoe UI, Arial, sans-serif", "color": INK},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


def component_table_html(component_summary_df):
    if component_summary_df.empty:
        return "<p class=\"empty-state\">No shared-identity components were found.</p>"

    rows = []
    for row in component_summary_df.head(BEHAVIOR_TOP_COMPONENTS).itertuples(index=False):
        rows.append(
            f"""
            <tr>
                <td>C{row.component_id}</td>
                <td>{row.shape_label}</td>
                <td>{row.user_count}</td>
                <td>{row.device_count}</td>
                <td>{row.ip_count}</td>
                <td>{row.bipartite_density:.3f}</td>
                <td>{row.avg_shared_links_per_user:.2f}</td>
                <td>{row.priority_score:.1f}</td>
                <td>{row.sample_users}</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <table>
            <thead>
                <tr>
                    <th>Component</th>
                    <th>Shape</th>
                    <th>Users</th>
                    <th>Devices</th>
                    <th>IPs</th>
                    <th>Density</th>
                    <th>Links / User</th>
                    <th>Priority</th>
                    <th>Sample Users</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def summary_cards_html(summary):
    cards = [
        ("Users In Shared Graph", f"{summary['shared_users']:,}"),
        ("Reused Identifiers", f"{summary['shared_identifiers']:,}"),
        ("Connected Components", f"{summary['components']:,}"),
        ("Largest Basin Share", f"{summary['largest_component_share'] * 100:.1f}%"),
        ("Focus Cell Density", f"{summary['focus_density']:.3f}"),
    ]

    return "".join(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
        </div>
        """
        for label, value in cards
    )


def report_html(summary, overview_html, topology_html, behavior_html, focus_html, focus_note):
    summary_cards = summary_cards_html(summary)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Shared Infrastructure Graph</title>
    <style>
        body {{
            margin: 0;
            padding: 32px;
            background: {BACKGROUND};
            color: {INK};
            font-family: "Segoe UI", Arial, sans-serif;
        }}
        .page {{
            max-width: 1180px;
            margin: 0 auto;
        }}
        h1 {{
            margin: 0 0 10px 0;
            font-size: 2.3rem;
            font-weight: 680;
            letter-spacing: -0.03em;
        }}
        h2 {{
            margin: 0 0 10px 0;
            font-size: 1.12rem;
            font-weight: 650;
        }}
        p {{
            margin: 0;
            line-height: 1.6;
            color: {SLATE};
        }}
        .hero {{
            margin-bottom: 24px;
            text-align: center;
        }}
        .subtitle {{
            margin-top: 6px;
            color: #748195;
        }}
        .lead {{
            margin-top: 14px;
            max-width: 860px;
            margin-left: auto;
            margin-right: auto;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 14px;
            margin: 24px 0;
        }}
        .stat-card {{
            background: {PANEL};
            border: 1px solid {GRID};
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 10px 30px rgba(24, 34, 48, 0.04);
        }}
        .stat-label {{
            font-size: 0.77rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #7A8698;
            margin-bottom: 8px;
        }}
        .stat-value {{
            font-size: 1.55rem;
            font-weight: 680;
            color: {INK};
        }}
        .section {{
            background: {PANEL};
            border: 1px solid {GRID};
            border-radius: 22px;
            padding: 22px;
            margin-bottom: 18px;
            box-shadow: 0 10px 30px rgba(24, 34, 48, 0.04);
        }}
        .section-head {{
            margin-bottom: 16px;
            text-align: center;
        }}
        .two-column {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
            gap: 16px;
        }}
        .table-wrap {{
            overflow-x: auto;
            margin-top: 14px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
        }}
        th, td {{
            padding: 11px 12px;
            border-bottom: 1px solid {GRID};
            text-align: right;
            white-space: nowrap;
        }}
        th:first-child, td:first-child {{
            text-align: left;
        }}
        thead th {{
            background: #FBFAF6;
            color: #556172;
            font-weight: 600;
        }}
        .note {{
            margin-top: 16px;
            padding: 15px 16px;
            border-radius: 16px;
            background: #FCF8EE;
            border: 1px solid #EADCB8;
            color: #685727;
        }}
        .empty-state {{
            color: #748195;
        }}
    </style>
</head>
<body>
    <div class="page">
        <div class="hero">
            <h1>Shared Infrastructure Graph</h1>
            <p class="lead">
                This graph keeps only reused devices and IPs, then reconnects accounts through that shared operational footprint.
                In this project, that is the useful graph question: not "who looks odd alone?", but "which accounts stop looking independent once identity infrastructure is exposed?"
            </p>
        </div>

        <div class="stats-grid">
            {summary_cards}
        </div>

        <div class="section">
            <div class="section-head">
                <h2>General Graph View</h2>
                <p>The entire shared-identity graph at once: users on the left of each block, devices in the middle, IPs on the right. This is the macro picture before the component-level summary.</p>
            </div>
            <div>{overview_html}</div>
        </div>

        <div class="section">
            <div class="section-head">
                <h2>Topology</h2>
                <p>Each point is a connected component in the shared-identity graph. Dense compact cells separate cleanly from the large diffuse background basin.</p>
            </div>
            <div>{topology_html}</div>
        </div>

        <div class="section">
            <div class="section-head">
                <h2>Behavioral Overlay</h2>
                <p>Rows are graph components. Colors show how far each component's average behavior sits from the full user base in standard-deviation units.</p>
            </div>
            <div>{behavior_html}</div>
        </div>

        <div class="section">
            <div class="section-head">
                <h2>Focus Cell</h2>
                <p>{focus_note}</p>
            </div>
            <div>{focus_html}</div>
        </div>
    </div>
</body>
</html>"""


print("Loading dataset...")
df = pd.read_csv(
    DATASET_PATH,
    usecols=[
        GROUP_KEY,
        "ip_address",
        "device_id",
        "minutes_since_signup",
        "deposit_amount",
        "stake",
        "odds",
        "won_bet",
        "withdrawal_amount",
    ],
)
print(f"Loaded {len(df):,} rows")

print("Building user profiles...")
user_profiles = build_user_profiles(df)

print("Building shared-identity graph...")
graph = build_shared_identity_graph(df)
print(f"Graph has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")

print("Computing components...")
component_id_by_node, component_nodes = component_maps(graph)
node_metrics_df = compute_node_metrics(graph, component_id_by_node, component_nodes)
component_summary_df = component_behavior_summary(graph, component_nodes, user_profiles)
summary = portfolio_summary(graph, component_summary_df)

print("Building visualizations...")
overview_fig = build_global_graph_view(graph, component_nodes, component_summary_df)
topology_fig = build_topology_figure(component_summary_df)
behavior_fig = build_behavior_heatmap(component_summary_df, user_profiles)
focus_fig = build_focus_component_figure(graph, component_nodes, component_summary_df)

if focus_fig is None or component_summary_df.empty:
    focus_html = "<p class=\"empty-state\">No compact component is available for a focus view.</p>"
    focus_note = "No shared-identity component was available for a close inspection."
else:
    focus_row = component_summary_df.iloc[0]
    focus_html = focus_fig.to_html(full_html=False, include_plotlyjs=False)
    focus_note = (
        f"C{int(focus_row['component_id'])} is the highest-priority cell: "
        f"{int(focus_row['user_count'])} users linked through {int(focus_row['device_count'])} devices "
        f"and {int(focus_row['ip_count'])} IPs, with density {focus_row['bipartite_density']:.3f} "
        f"and {focus_row['avg_shared_links_per_user']:.2f} shared links per user."
    )

html = report_html(
    summary=summary,
    overview_html=overview_fig.to_html(full_html=False, include_plotlyjs="cdn"),
    topology_html=topology_fig.to_html(full_html=False, include_plotlyjs=False),
    behavior_html=behavior_fig.to_html(full_html=False, include_plotlyjs=False),
    focus_html=focus_html,
    focus_note=focus_note,
)

safe_write_csv(node_metrics_df, METRICS_CSV, "Metrics CSV")
safe_write_csv(component_summary_df, COMPONENTS_CSV, "Component CSV")
safe_write_text(REPORT_HTML, html, "HTML report")

print(f"\nDone! Report generated at models/{REPORT_HTML.name}")
