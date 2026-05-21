import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

DATASET_PATH = "../sportsbook_transactions_with_fraud.csv"
OUTPUT_HTML = "won_bet_bivariate_analysis.html"
TARGET = "won_bet"

FEATURES = [
    "minutes_since_signup",
    "deposit_amount",
    "stake",
    "odds",
    "withdrawal_amount",
]

FEATURE_LABELS = {
    "minutes_since_signup": "Minutes Since Signup",
    "deposit_amount": "Deposit Amount",
    "stake": "Stake",
    "odds": "Odds",
    "withdrawal_amount": "Withdrawal Amount",
}

LOG_DISTRIBUTION_FEATURES = {
    "minutes_since_signup",
    "deposit_amount",
    "stake",
}

LOSS_COLOR = "#E8A87C"
WIN_COLOR = "#4A90D9"
LOSS_LINE = "#C17A4B"
WIN_LINE = "#2C5F9E"
ZERO_COLOR = "#D9DEE7"
ZERO_LINE = "#B7C0CE"


def format_value(value):
    if pd.isna(value):
        return "-"
    return f"{value:,.2f}"


def build_group_stats(df, feature):
    subset = df[[TARGET, feature]].dropna()
    grouped = subset.groupby(TARGET)[feature]

    stats = pd.DataFrame(
        {
            "count": grouped.count(),
            "mean": grouped.mean(),
            "median": grouped.median(),
            "std_dev": grouped.std(),
            "q25": grouped.quantile(0.25),
            "q75": grouped.quantile(0.75),
            "min": grouped.min(),
            "max": grouped.max(),
        }
    ).reindex([0, 1])

    return subset, stats


def stats_table_html(stats, title=None):
    rows = []

    for outcome, label in [(0, "Lost (0)"), (1, "Won (1)")]:
        row = stats.loc[outcome]

        rows.append(
            f"""
            <tr>
                <td>{label}</td>
                <td>{int(row['count']):,}</td>
                <td>{format_value(row['mean'])}</td>
                <td>{format_value(row['median'])}</td>
                <td>{format_value(row['std_dev'])}</td>
                <td>{format_value(row['q25'])}</td>
                <td>{format_value(row['q75'])}</td>
                <td>{format_value(row['min'])}</td>
                <td>{format_value(row['max'])}</td>
            </tr>
            """
        )

    title_html = f'<h3 class="table-title">{title}</h3>' if title else ""

    return f"""
    <div class="table-wrap">
        {title_html}
        <table>
            <thead>
                <tr>
                    <th>Outcome</th>
                    <th>Count</th>
                    <th>Mean</th>
                    <th>Median</th>
                    <th>Std Dev</th>
                    <th>Q25</th>
                    <th>Q75</th>
                    <th>Min</th>
                    <th>Max</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def build_feature_figure(feature, subset):
    label = FEATURE_LABELS[feature]
    lost_values = subset.loc[subset[TARGET] == 0, feature]
    won_values = subset.loc[subset[TARGET] == 1, feature]

    use_log_distribution = feature in LOG_DISTRIBUTION_FEATURES
    hist_title = (
        f"<b>Distribution by Outcome (log1p transformed): {label}</b>"
        if use_log_distribution
        else f"<b>Distribution by Outcome: {label}</b>"
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"<b>Box Plot by Outcome: {label}</b>",
            hist_title,
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Box(
            y=lost_values.values,
            name="Lost (0)",
            marker_color=LOSS_COLOR,
            boxpoints="outliers",
            marker=dict(color=LOSS_COLOR, size=5),
            line=dict(color=LOSS_LINE, width=2),
            fillcolor="rgba(232, 168, 124, 0.35)",
            hovertemplate=f"<b>{label}:</b> %{{y:.2f}}<extra>Lost (0)</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Box(
            y=won_values.values,
            name="Won (1)",
            marker_color=WIN_COLOR,
            boxpoints="outliers",
            marker=dict(color=WIN_COLOR, size=5),
            line=dict(color=WIN_LINE, width=2),
            fillcolor="rgba(74, 144, 217, 0.35)",
            hovertemplate=f"<b>{label}:</b> %{{y:.2f}}<extra>Won (1)</extra>",
        ),
        row=1,
        col=1,
    )

    hist_lost = np.log1p(lost_values.values) if use_log_distribution else lost_values.values
    hist_won = np.log1p(won_values.values) if use_log_distribution else won_values.values

    fig.add_trace(
        go.Histogram(
            x=hist_lost,
            name="Lost (0)",
            marker_color=LOSS_COLOR,
            marker_line_color=LOSS_LINE,
            marker_line_width=1,
            opacity=0.65,
            histnorm="probability density",
            nbinsx=40,
            hovertemplate="<b>Density:</b> %{y:.4f}<extra>Lost (0)</extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Histogram(
            x=hist_won,
            name="Won (1)",
            marker_color=WIN_COLOR,
            marker_line_color=WIN_LINE,
            marker_line_width=1,
            opacity=0.65,
            histnorm="probability density",
            nbinsx=40,
            hovertemplate="<b>Density:</b> %{y:.4f}<extra>Won (1)</extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        showlegend=True,
        height=680,
        title_text="",
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color="#333"),
        margin=dict(l=60, r=30, t=40, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    for annotation in fig.layout.annotations:
        annotation.font = dict(
            family="Segoe UI, -apple-system, sans-serif",
            size=13,
            color="#333",
        )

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

    fig.update_xaxes(title_text="Outcome", row=1, col=1)
    fig.update_yaxes(title_text=label, row=1, col=1)
    fig.update_xaxes(
        title_text=f"log1p({label})" if use_log_distribution else label,
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Density", row=1, col=2)

    return fig


def build_withdrawal_status_stats(df):
    subset = df[[TARGET, "withdrawal_amount"]].dropna()
    grouped = subset.groupby(TARGET)["withdrawal_amount"]

    status_stats = pd.DataFrame(
        {
            "count": grouped.count(),
            "zero_count": grouped.apply(lambda series: int((series == 0).sum())),
            "nonzero_count": grouped.apply(lambda series: int((series > 0).sum())),
            "zero_rate_pct": grouped.apply(lambda series: (series == 0).mean() * 100),
            "nonzero_rate_pct": grouped.apply(lambda series: (series > 0).mean() * 100),
        }
    ).reindex([0, 1])

    positive_subset = subset[subset["withdrawal_amount"] > 0].copy()
    positive_grouped = positive_subset.groupby(TARGET)["withdrawal_amount"]
    positive_stats = pd.DataFrame(
        {
            "count": positive_grouped.count(),
            "mean": positive_grouped.mean(),
            "median": positive_grouped.median(),
            "std_dev": positive_grouped.std(),
            "q25": positive_grouped.quantile(0.25),
            "q75": positive_grouped.quantile(0.75),
            "min": positive_grouped.min(),
            "max": positive_grouped.max(),
        }
    ).reindex([0, 1])

    return subset, status_stats, positive_subset, positive_stats


def withdrawal_status_table_html(status_stats):
    rows = []

    for outcome, label in [(0, "Lost (0)"), (1, "Won (1)")]:
        row = status_stats.loc[outcome]
        rows.append(
            f"""
            <tr>
                <td>{label}</td>
                <td>{int(row['count']):,}</td>
                <td>{int(row['zero_count']):,}</td>
                <td>{int(row['nonzero_count']):,}</td>
                <td>{format_value(row['zero_rate_pct'])}%</td>
                <td>{format_value(row['nonzero_rate_pct'])}%</td>
            </tr>
            """
        )

    return f"""
    <div class="table-wrap">
        <h3 class="table-title">Withdrawal Incidence: Zero vs Non-Zero</h3>
        <table>
            <thead>
                <tr>
                    <th>Outcome</th>
                    <th>Count</th>
                    <th>Zero Count</th>
                    <th>Non-Zero Count</th>
                    <th>Zero Rate %</th>
                    <th>Non-Zero Rate %</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>
    """


def build_withdrawal_status_figure(status_stats):
    outcomes = ["Lost (0)", "Won (1)"]
    zero_rates = status_stats["zero_rate_pct"].tolist()
    nonzero_rates = status_stats["nonzero_rate_pct"].tolist()
    zero_counts = status_stats["zero_count"].astype(int).tolist()
    nonzero_counts = status_stats["nonzero_count"].astype(int).tolist()

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=zero_rates,
            y=outcomes,
            name="Zero",
            orientation="h",
            marker_color=ZERO_COLOR,
            marker_line_color=ZERO_LINE,
            marker_line_width=1,
            customdata=zero_counts,
            text=[f"{value:.1f}%" for value in zero_rates],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="<b>Zero withdrawals:</b> %{customdata:,}<br><b>Rate:</b> %{x:.1f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Bar(
            x=nonzero_rates,
            y=outcomes,
            name="Non-Zero",
            orientation="h",
            marker_color=WIN_COLOR,
            marker_line_color=WIN_LINE,
            marker_line_width=1,
            customdata=nonzero_counts,
            text=[f"{value:.1f}%" for value in nonzero_rates],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="<b>Positive withdrawals:</b> %{customdata:,}<br><b>Rate:</b> %{x:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        barmode="stack",
        showlegend=True,
        height=380,
        title_text="",
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color="#333"),
        margin=dict(l=60, r=30, t=20, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=False,
        ticks="outside",
        tickcolor="#999",
        ticklen=4,
        title_text="Share of Rows",
        range=[0, 100],
        ticksuffix="%",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=False,
        ticks="outside",
        tickcolor="#999",
        ticklen=4,
        title_text="Outcome",
        autorange="reversed",
    )

    return fig


def build_positive_withdrawal_figure(positive_subset):
    lost_positive = positive_subset.loc[positive_subset[TARGET] == 0, "withdrawal_amount"]
    won_positive = positive_subset.loc[positive_subset[TARGET] == 1, "withdrawal_amount"]

    lost_positive_log = np.log1p(lost_positive.values)
    won_positive_log = np.log1p(won_positive.values)

    combined_log = np.concatenate([lost_positive_log, won_positive_log])
    bin_edges = np.histogram_bin_edges(combined_log, bins=40)
    bin_size = bin_edges[1] - bin_edges[0]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>Positive Withdrawals: Box Plot</b>",
            "<b>Positive Withdrawals Distribution (log1p)</b>",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Box(
            y=lost_positive.values,
            name="Lost (0)",
            marker_color=LOSS_COLOR,
            boxpoints="outliers",
            marker=dict(color=LOSS_COLOR, size=5),
            line=dict(color=LOSS_LINE, width=2),
            fillcolor="rgba(232, 168, 124, 0.35)",
            hovertemplate="<b>Withdrawal Amount:</b> %{y:.2f}<extra>Lost (0)</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Box(
            y=won_positive.values,
            name="Won (1)",
            marker_color=WIN_COLOR,
            boxpoints="outliers",
            marker=dict(color=WIN_COLOR, size=5),
            line=dict(color=WIN_LINE, width=2),
            fillcolor="rgba(74, 144, 217, 0.35)",
            hovertemplate="<b>Withdrawal Amount:</b> %{y:.2f}<extra>Won (1)</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Histogram(
            x=lost_positive_log,
            name="Lost (0)",
            marker_color=LOSS_COLOR,
            marker_line_color=LOSS_LINE,
            marker_line_width=1,
            opacity=0.65,
            histnorm="probability",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_size),
            hovertemplate="<b>Share:</b> %{y:.3f}<extra>Lost (0)</extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Histogram(
            x=won_positive_log,
            name="Won (1)",
            marker_color=WIN_COLOR,
            marker_line_color=WIN_LINE,
            marker_line_width=1,
            opacity=0.65,
            histnorm="probability",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_size),
            hovertemplate="<b>Share:</b> %{y:.3f}<extra>Won (1)</extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        showlegend=True,
        height=680,
        title_text="",
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color="#333"),
        margin=dict(l=60, r=30, t=40, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    for annotation in fig.layout.annotations:
        annotation.font = dict(
            family="Segoe UI, -apple-system, sans-serif",
            size=13,
            color="#333",
        )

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

    fig.update_xaxes(title_text="Outcome", row=1, col=1)
    fig.update_yaxes(title_text="Withdrawal Amount", row=1, col=1)
    fig.update_xaxes(title_text="log1p(Withdrawal Amount)", row=1, col=2)
    fig.update_yaxes(title_text="Share of Positive Withdrawals", row=1, col=2)

    return fig


def withdrawal_section_html(idx, df):
    subset, status_stats, positive_subset, positive_stats = build_withdrawal_status_stats(df)
    status_fig = build_withdrawal_status_figure(status_stats)
    positive_fig = build_positive_withdrawal_figure(positive_subset)

    nonzero_rate_delta = (
        status_stats.loc[1, "nonzero_rate_pct"] - status_stats.loc[0, "nonzero_rate_pct"]
    )
    positive_mean_delta = positive_stats.loc[1, "mean"] - positive_stats.loc[0, "mean"]
    positive_rows = len(positive_subset)

    return f"""
    <section class="analysis-section">
        <div class="section-header">
            <h2>Withdrawal Amount vs won_bet</h2>
            <p>
                This section is split in two parts: withdrawal incidence first
                (`zero` vs `non-zero`), then positive withdrawal amounts only.
                The positive-withdrawal distribution uses common log1p bins so
                the won/lost histograms can be compared directly.
            </p>
        </div>

        <div class="section-grid">
            <div class="mini-card">
                <div class="mini-label">Non-Null Rows</div>
                <div class="mini-value">{len(subset):,}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Positive Withdrawal Rows</div>
                <div class="mini-value">{positive_rows:,}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Non-Zero Rate Delta (Won - Lost)</div>
                <div class="mini-value">{format_value(nonzero_rate_delta)}%</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Positive Mean Delta (Won - Lost)</div>
                <div class="mini-value">{format_value(positive_mean_delta)}</div>
            </div>
        </div>

        {withdrawal_status_table_html(status_stats)}
        {stats_table_html(positive_stats, title="Positive Withdrawals Only: Amount Statistics")}

        <div class="chart-container">
            <h3 class="chart-subtitle">Withdrawal Incidence by Outcome</h3>
            {status_fig.to_html(full_html=False, include_plotlyjs='cdn' if idx == 0 else False)}
        </div>

        <div class="chart-container">
            <h3 class="chart-subtitle">Positive Withdrawals Only</h3>
            {positive_fig.to_html(full_html=False, include_plotlyjs=False)}
        </div>
    </section>
    """


df = pd.read_csv(DATASET_PATH)

total_rows = len(df)
null_target = df[TARGET].isna().sum()
win_count = int((df[TARGET] == 1).sum())
loss_count = int((df[TARGET] == 0).sum())
win_rate = (win_count / total_rows) * 100
loss_rate = (loss_count / total_rows) * 100

sections_html = []

for idx, feature in enumerate(FEATURES):
    if feature == "withdrawal_amount":
        sections_html.append(withdrawal_section_html(idx, df))
        continue

    subset, stats = build_group_stats(df, feature)
    fig = build_feature_figure(feature, subset)

    mean_delta = stats.loc[1, "mean"] - stats.loc[0, "mean"]
    median_delta = stats.loc[1, "median"] - stats.loc[0, "median"]

    note = "Distribution panel uses log1p to handle skew." if feature in LOG_DISTRIBUTION_FEATURES else "Distribution panel uses raw values."
    sections_html.append(
        f"""
        <section class="analysis-section">
            <div class="section-header">
                <h2>{FEATURE_LABELS[feature]} vs won_bet</h2>
                <p>{note}</p>
            </div>

            <div class="section-grid">
                <div class="mini-card">
                    <div class="mini-label">Non-Null Rows</div>
                    <div class="mini-value">{len(subset):,}</div>
                </div>
                <div class="mini-card">
                    <div class="mini-label">Mean Delta (Won - Lost)</div>
                    <div class="mini-value">{format_value(mean_delta)}</div>
                </div>
                <div class="mini-card">
                    <div class="mini-label">Median Delta (Won - Lost)</div>
                    <div class="mini-value">{format_value(median_delta)}</div>
                </div>
            </div>

            {stats_table_html(stats)}

            <div class="chart-container">
                {fig.to_html(full_html=False, include_plotlyjs='cdn' if idx == 0 else False)}
            </div>
        </section>
        """
    )

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>won_bet Bivariate Analysis</title>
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
        .stat-card, .mini-card {{
            background: white;
            padding: 16px 18px;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            border-left: 4px solid #4A90D9;
        }}
        .stat-label, .mini-label {{
            color: #888;
            font-size: 0.75em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 4px;
        }}
        .stat-value {{
            color: #1a1a2e;
            font-size: 1.4em;
            font-weight: 600;
        }}
        .mini-value {{
            color: #1a1a2e;
            font-size: 1.2em;
            font-weight: 600;
        }}
        .analysis-section {{
            background: white;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin: 24px 0;
            overflow: hidden;
        }}
        .section-header {{
            padding: 20px 24px 10px 24px;
            border-bottom: 1px solid #eee;
        }}
        .section-header h2 {{
            margin: 0 0 6px 0;
            color: #333;
            font-size: 1.2em;
        }}
        .section-header p {{
            margin: 0;
            color: #666;
            font-size: 0.92em;
        }}
        .section-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            padding: 18px 24px 0 24px;
        }}
        .table-wrap {{
            padding: 18px 24px 10px 24px;
            overflow-x: auto;
        }}
        .table-title {{
            margin: 0 0 10px 0;
            color: #333;
            font-size: 1.0em;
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
        .chart-container {{
            padding: 6px 18px 18px 18px;
        }}
        .chart-subtitle {{
            margin: 0 0 10px 6px;
            color: #333;
            font-size: 1.0em;
        }}
    </style>
</head>
<body>
    <h1>won_bet Bivariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Lost Bets (0)</div>
            <div class="stat-value">{loss_count:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Won Bets (1)</div>
            <div class="stat-value">{win_count:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Loss Rate</div>
            <div class="stat-value">{loss_rate:.1f}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Win Rate</div>
            <div class="stat-value">{win_rate:.1f}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Null won_bet</div>
            <div class="stat-value">{null_target}</div>
        </div>
    </div>

    {''.join(sections_html)}
</body>
</html>"""

with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print("HTML report generated: bivariate_fraud/won_bet_bivariate_analysis.html")
