import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

DATASET_PATH = "../sportsbook_transactions_with_fraud.csv"
SAMPLE_LIMIT = 4500
DENSITY_BINS = 40

REPORTS = [
    {
        "title": "Minutes Since Signup Bivariate Analysis",
        "output_html": "minutes_since_signup_bivariate_analysis.html",
        "focus_label": "Minutes Since Signup",
        "pairs": [
            ("minutes_since_signup", "deposit_amount"),
            ("minutes_since_signup", "stake"),
            ("minutes_since_signup", "odds"),
            ("minutes_since_signup", "withdrawal_amount"),
        ],
    },
    {
        "title": "Deposit Amount Bivariate Analysis",
        "output_html": "deposit_amount_bivariate_analysis.html",
        "focus_label": "Deposit Amount",
        "pairs": [
            ("deposit_amount", "stake"),
            ("deposit_amount", "odds"),
            ("deposit_amount", "withdrawal_amount"),
        ],
    },
    {
        "title": "Remaining Continuous Pairs Bivariate Analysis",
        "output_html": "remaining_continuous_pairs_bivariate_analysis.html",
        "focus_label": "Remaining Pairs",
        "pairs": [
            ("stake", "odds"),
            ("stake", "withdrawal_amount"),
            ("odds", "withdrawal_amount"),
        ],
    },
]

FEATURE_LABELS = {
    "minutes_since_signup": "Minutes Since Signup",
    "deposit_amount": "Deposit Amount",
    "stake": "Stake",
    "odds": "Odds",
    "withdrawal_amount": "Withdrawal Amount",
}

LOG1P_VARS = {
    "minutes_since_signup",
    "deposit_amount",
    "stake",
    "withdrawal_amount",
}

PRIMARY = "#4A90D9"
TREND = "#D9534F"
TEXT = "#333"


def format_value(value, decimals=2):
    if pd.isna(value):
        return "-"
    return f"{value:,.{decimals}f}"


def label_for(var_name):
    return FEATURE_LABELS[var_name]


def axis_label(var_name):
    base = label_for(var_name)
    if var_name in LOG1P_VARS:
        return f"log1p({base})"
    return base


def transform_series(series, var_name):
    numeric = pd.to_numeric(series, errors="coerce")
    if var_name in LOG1P_VARS:
        return np.log1p(numeric.clip(lower=0))
    return numeric


def section_note(x_var, y_var):
    transformed = [label_for(var) for var in (x_var, y_var) if var in LOG1P_VARS]
    if transformed:
        return (
            "Scatter and density panels use log1p for skewed variables: "
            + ", ".join(transformed)
            + ". Scatter hover values remain on the raw scale."
        )
    return "Scatter and density panels use raw values."


def build_pair_data(df, x_var, y_var):
    subset = df[[x_var, y_var]].dropna().copy()
    full_count = len(subset)

    sample = subset
    if full_count > SAMPLE_LIMIT:
        sample = subset.sample(SAMPLE_LIMIT, random_state=42)

    x_full_plot = transform_series(subset[x_var], x_var)
    y_full_plot = transform_series(subset[y_var], y_var)
    x_sample_plot = transform_series(sample[x_var], x_var)
    y_sample_plot = transform_series(sample[y_var], y_var)

    pearson = pd.Series(x_full_plot).corr(pd.Series(y_full_plot), method="pearson")
    spearman = pd.Series(x_full_plot).corr(pd.Series(y_full_plot), method="spearman")

    x_zero_rate = (subset[x_var] == 0).mean() * 100
    y_zero_rate = (subset[y_var] == 0).mean() * 100

    heatmap_x = None
    heatmap_y = None
    heatmap_z = None
    if len(x_full_plot) > 1 and len(y_full_plot) > 1:
        counts, x_edges, y_edges = np.histogram2d(
            x_full_plot.values,
            y_full_plot.values,
            bins=DENSITY_BINS,
        )
        heatmap_x = (x_edges[:-1] + x_edges[1:]) / 2
        heatmap_y = (y_edges[:-1] + y_edges[1:]) / 2
        heatmap_z = counts.T

    trend_line = None
    if pd.Series(x_full_plot).nunique() > 1 and pd.Series(y_full_plot).nunique() > 1:
        slope, intercept = np.polyfit(x_full_plot.values, y_full_plot.values, 1)
        x_line = np.linspace(x_full_plot.min(), x_full_plot.max(), 200)
        y_line = slope * x_line + intercept
        trend_line = (x_line, y_line)

    return {
        "subset": subset,
        "sample": sample,
        "x_sample_plot": x_sample_plot,
        "y_sample_plot": y_sample_plot,
        "pearson": pearson,
        "spearman": spearman,
        "x_zero_rate": x_zero_rate,
        "y_zero_rate": y_zero_rate,
        "heatmap_x": heatmap_x,
        "heatmap_y": heatmap_y,
        "heatmap_z": heatmap_z,
        "trend_line": trend_line,
    }


def build_pair_figure(x_var, y_var, pair_data):
    x_raw = pair_data["sample"][x_var].values
    y_raw = pair_data["sample"][y_var].values
    x_plot = pair_data["x_sample_plot"].values
    y_plot = pair_data["y_sample_plot"].values

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"<b>Scatter + OLS Trend: {label_for(x_var)} vs {label_for(y_var)}</b>",
            f"<b>Density View: {label_for(x_var)} vs {label_for(y_var)}</b>",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=y_plot,
            mode="markers",
            customdata=np.column_stack([x_raw, y_raw]),
            marker=dict(
                color=PRIMARY,
                size=5,
                opacity=0.22,
            ),
            hovertemplate=(
                f"<b>{label_for(x_var)}:</b> %{{customdata[0]:.2f}}"
                f"<br><b>{label_for(y_var)}:</b> %{{customdata[1]:.2f}}"
                "<extra></extra>"
            ),
            name="Sampled points",
        ),
        row=1,
        col=1,
    )

    if pair_data["trend_line"] is not None:
        x_line, y_line = pair_data["trend_line"]
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line=dict(color=TREND, width=3),
                hovertemplate="<b>OLS trend</b><extra></extra>",
                name="OLS trend",
            ),
            row=1,
            col=1,
        )

    if pair_data["heatmap_z"] is not None:
        fig.add_trace(
            go.Heatmap(
                x=pair_data["heatmap_x"],
                y=pair_data["heatmap_y"],
                z=pair_data["heatmap_z"],
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Count", thickness=14),
                hovertemplate=(
                    f"<b>{axis_label(x_var)}:</b> %{{x:.2f}}"
                    f"<br><b>{axis_label(y_var)}:</b> %{{y:.2f}}"
                    "<br><b>Count:</b> %{z:.0f}<extra></extra>"
                ),
                name="Density",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        showlegend=True,
        height=620,
        title_text="",
        paper_bgcolor="#FAFAFA",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Segoe UI, -apple-system, sans-serif", size=12, color=TEXT),
        margin=dict(l=60, r=40, t=40, b=60),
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
            color=TEXT,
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

    x_label = axis_label(x_var)
    y_label = axis_label(y_var)

    fig.update_xaxes(title_text=x_label, row=1, col=1)
    fig.update_yaxes(title_text=y_label, row=1, col=1)
    fig.update_xaxes(title_text=x_label, row=1, col=2)
    fig.update_yaxes(title_text=y_label, row=1, col=2)

    return fig


def nav_html(current_output):
    links = []
    for report in REPORTS:
        if report["output_html"] == current_output:
            links.append(f'<span class="nav-current">{report["focus_label"]}</span>')
        else:
            links.append(
                f'<a class="nav-link" href="{report["output_html"]}">{report["focus_label"]}</a>'
            )
    return "".join(links)


def build_section_html(idx, x_var, y_var, pair_data):
    fig = build_pair_figure(x_var, y_var, pair_data)
    note = section_note(x_var, y_var)

    return f"""
    <section class="analysis-section">
        <div class="section-header">
            <h2>{label_for(x_var)} vs {label_for(y_var)}</h2>
            <p>{note}</p>
        </div>

        <div class="section-grid">
            <div class="mini-card">
                <div class="mini-label">Non-Null Rows</div>
                <div class="mini-value">{len(pair_data['subset']):,}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Plotted Sample</div>
                <div class="mini-value">{len(pair_data['sample']):,}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Pearson (plotted scale)</div>
                <div class="mini-value">{format_value(pair_data['pearson'], 3)}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Spearman (plotted scale)</div>
                <div class="mini-value">{format_value(pair_data['spearman'], 3)}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">{label_for(x_var)} Zero Rate</div>
                <div class="mini-value">{format_value(pair_data['x_zero_rate'], 1)}%</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">{label_for(y_var)} Zero Rate</div>
                <div class="mini-value">{format_value(pair_data['y_zero_rate'], 1)}%</div>
            </div>
        </div>

        <div class="chart-container">
            {fig.to_html(full_html=False, include_plotlyjs='cdn' if idx == 0 else False)}
        </div>
    </section>
    """


def build_report_html(report, total_rows, generated_at, sections_html):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{report['title']}</title>
    <style>
        body {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            max-width: 1500px;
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
        .nav {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin: 18px 0 24px 0;
        }}
        .nav-link, .nav-current {{
            display: inline-block;
            padding: 8px 12px;
            border-radius: 999px;
            text-decoration: none;
            font-size: 0.9em;
        }}
        .nav-link {{
            background: white;
            color: #4A90D9;
            border: 1px solid #D7E3F2;
        }}
        .nav-current {{
            background: #4A90D9;
            color: white;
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
        .chart-container {{
            padding: 10px 18px 18px 18px;
        }}
    </style>
</head>
<body>
    <h1>{report['title']}</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {generated_at}</p>

    <div class="nav">
        {nav_html(report['output_html'])}
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Pairs Covered</div>
            <div class="stat-value">{len(report['pairs'])}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Sample Limit / Pair</div>
            <div class="stat-value">{SAMPLE_LIMIT:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Density Bins</div>
            <div class="stat-value">{DENSITY_BINS} x {DENSITY_BINS}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Focus</div>
            <div class="stat-value">{report['focus_label']}</div>
        </div>
    </div>

    {''.join(sections_html)}
</body>
</html>"""


df = pd.read_csv(DATASET_PATH)
total_rows = len(df)
generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

for report in REPORTS:
    sections_html = []

    for idx, (x_var, y_var) in enumerate(report["pairs"]):
        pair_data = build_pair_data(df, x_var, y_var)
        sections_html.append(build_section_html(idx, x_var, y_var, pair_data))

    html_content = build_report_html(report, total_rows, generated_at, sections_html)

    with open(report["output_html"], "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"HTML report generated: bivariate_fraud/{report['output_html']}")
