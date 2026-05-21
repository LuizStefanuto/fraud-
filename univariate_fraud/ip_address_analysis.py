import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
unique_ips = df['ip_address'].nunique()
ip_counts = df.groupby('ip_address').size()
null_count = df['ip_address'].isna().sum()
min_rows_per_ip = ip_counts.min()
max_rows_per_ip = ip_counts.max()

# Distribution: how many IPs have N rows (exclude single-row IPs for better viz)
rows_per_ip_dist = ip_counts.value_counts().sort_index()
rows_per_ip_dist = rows_per_ip_dist[rows_per_ip_dist.index > 1]

# === Color palette ===
primary = '#4A90D9'
accent = '#E8A87C'

# === Create figure with 2 subplots ===
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        '<b>Box Plot: Rows per IP</b>',
        '<b>IP Address Count Distribution</b>'
    ),
    horizontal_spacing=0.12
)

# 1. Box plot
fig.add_trace(
    go.Box(
        y=ip_counts.values,
        marker_color=primary,
        boxpoints='outliers',
        marker=dict(color=primary, size=6),
        line=dict(color='#2C5F9E', width=2),
        fillcolor='rgba(74, 144, 217, 0.3)',
        hovertemplate='<b>Rows/IP:</b> %{y}<extra></extra>'
    ),
    row=1, col=1
)

# 2. Distribution: how many IPs have N rows
fig.add_trace(
    go.Bar(
        x=rows_per_ip_dist.index.astype(str),
        y=rows_per_ip_dist.values,
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Rows/IP:</b> %{x}<br><b>IP Count:</b> %{y}<extra></extra>'
    ),
    row=1, col=2
)

# Update layout
fig.update_layout(
    showlegend=False,
    height=700,
    title_text='',
    paper_bgcolor='#FAFAFA',
    plot_bgcolor='#FAFAFA',
    font=dict(family='Segoe UI, -apple-system, sans-serif', size=12, color='#333'),
    margin=dict(l=60, r=30, t=30, b=50)
)

for annotation in fig.layout.annotations:
    annotation.font = dict(family='Segoe UI, -apple-system, sans-serif', size=13, color='#333')

fig.update_xaxes(showgrid=True, gridcolor='rgba(0,0,0,0.06)', zeroline=False, ticks='outside', tickcolor='#999', ticklen=4)
fig.update_yaxes(showgrid=True, gridcolor='rgba(0,0,0,0.06)', zeroline=False, ticks='outside', tickcolor='#999', ticklen=4)

# Count of IPs with only 1 row
single_row_ips = (ip_counts == 1).sum()
# Count of IPs with > 1 row (shared)
shared_ips = (ip_counts > 1).sum()

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ip_address Univariate Analysis</title>
    <style>
        body {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 24px;
            background: #f0f2f5;
            color: #1a1a2e;
        }}
        h1 {{
            color: #1a1a2e;
            font-size: 1.8em;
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
            margin: 20px 0;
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
            font-size: 1.4em;
            font-weight: 600;
        }}
        .chart-container {{
            background: white;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin: 20px 0;
            overflow: hidden;
        }}
        .chart-header {{
            padding: 16px 20px;
            border-bottom: 1px solid #eee;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .chart-header::before {{
            content: '';
            width: 4px;
            height: 20px;
            background: #4A90D9;
            border-radius: 2px;
        }}
        .chart-title {{
            font-weight: 600;
            color: #333;
            font-size: 1.05em;
        }}
        .observations {{
            background: white;
            padding: 20px 24px;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            margin: 20px 0;
        }}
        .observations h2 {{
            color: #333;
            font-size: 1.1em;
            font-weight: 600;
            margin: 0 0 12px 0;
        }}
        .observations ul {{
            margin: 0;
            padding-left: 20px;
            line-height: 2;
        }}
        .badge {{
            display: inline-block;
            background: #EEF4FA;
            color: #4A90D9;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            font-weight: 500;
            margin-right: 4px;
        }}
    </style>
</head>
<body>
    <h1>ip_address Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Unique IPs</div>
            <div class="stat-value">{unique_ips:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Single-Row IPs</div>
            <div class="stat-value">{single_row_ips:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Shared IPs</div>
            <div class="stat-value">{shared_ips:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Min Rows / IP</div>
            <div class="stat-value">{min_rows_per_ip}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Max Rows / IP</div>
            <div class="stat-value">{max_rows_per_ip:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Null Values</div>
            <div class="stat-value">{null_count}</div>
        </div>
    </div>

    <div class="chart-container">
        <div class="chart-header">
            <div class="chart-title">Distribution Charts</div>
        </div>
        {fig.to_html(full_html=False, include_plotlyjs='cdn')}
    </div>

    <div class="observations">
        <h2>Key Observations</h2>
        <ul>
            <li><span class="badge">Data Quality</span> {null_count} null values in ip_address</li>
            <li><span class="badge">Unique IPs</span> {unique_ips:,} unique IP addresses across {total_rows:,} rows</li>
            <li><span class="badge">Single-Row IPs</span> {single_row_ips:,} IPs appear only once</li>
            <li><span class="badge">Shared IPs</span> {shared_ips:,} IPs appear multiple times</li>
            <li><span class="badge">Top IPs</span> Max rows per IP: {max_rows_per_ip:,} — shared infrastructure</li>
        </ul>
    </div>
</body>
</html>"""

with open('ip_address_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/ip_address_analysis.html")
