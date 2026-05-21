import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

# === Compute stats ===
total_rows = len(df)
ts_min = df['timestamp'].min()
ts_max = df['timestamp'].max()
date_range = (ts_max - ts_min).days
hour_counts = df['timestamp'].dt.hour.value_counts().sort_index()
dow_counts = df['timestamp'].dt.dayofweek.value_counts().sort_index()  # 0=Monday
month_counts = df['timestamp'].dt.month.value_counts().sort_index()
null_count = df['timestamp'].isna().sum()

# Day of week labels
dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

# === Color palette ===
primary = '#4A90D9'
secondary = '#7FB3D3'
accent = '#E8A87C'

# === Create figure with 2x2 subplots ===
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        '<b>Rows by Hour of Day</b>',
        '<b>Rows by Day of Week</b>',
        '<b>Rows by Month</b>',
        '<b>Daily Trend Over Time</b>'
    ),
    horizontal_spacing=0.12,
    vertical_spacing=0.15
)

# 1. Hour of day (0-23)
fig.add_trace(
    go.Bar(
        x=list(range(24)),
        y=[hour_counts.get(h, 0) for h in range(24)],
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Hour:</b> %{x}:00<br><b>Rows:</b> %{y}<extra></extra>'
    ),
    row=1, col=1
)

# 2. Day of week (Mon=0 to Sun=6)
fig.add_trace(
    go.Bar(
        x=dow_labels,
        y=[dow_counts.get(d, 0) for d in range(7)],
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Day:</b> %{x}<br><b>Rows:</b> %{y}<extra></extra>'
    ),
    row=1, col=2
)

# 3. Month
month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
fig.add_trace(
    go.Bar(
        x=[month_labels[m-1] for m in sorted(month_counts.index)],
        y=[month_counts[m] for m in sorted(month_counts.index)],
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Month:</b> %{x}<br><b>Rows:</b> %{y}<extra></extra>'
    ),
    row=2, col=1
)

# 4. Daily trend
daily_counts = df.groupby(df['timestamp'].dt.date).size()
fig.add_trace(
    go.Scatter(
        x=list(daily_counts.index),
        y=daily_counts.values,
        mode='lines',
        line=dict(color=primary, width=2),
        fill='tozeroy',
        fillcolor='rgba(74, 144, 217, 0.15)',
        hovertemplate='<b>Date:</b> %{x}<br><b>Rows:</b> %{y}<extra></extra>'
    ),
    row=2, col=2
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

# Peak hour
peak_hour = hour_counts.idxmax()
peak_hour_count = hour_counts.max()

# Lowest hour
lowest_hour = hour_counts.idxmin()
lowest_hour_count = hour_counts.min()

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>timestamp Univariate Analysis</title>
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
    <h1>timestamp Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Null Values</div>
            <div class="stat-value">{null_count}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Min Timestamp</div>
            <div class="stat-value" style="font-size:1.1em">{ts_min.strftime('%Y-%m-%d')}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Max Timestamp</div>
            <div class="stat-value" style="font-size:1.1em">{ts_max.strftime('%Y-%m-%d')}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Date Range (days)</div>
            <div class="stat-value">{date_range:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Peak Hour</div>
            <div class="stat-value">{peak_hour}:00</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Peak Hour Rows</div>
            <div class="stat-value">{peak_hour_count:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Lowest Hour</div>
            <div class="stat-value">{lowest_hour}:00</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Lowest Hour Rows</div>
            <div class="stat-value">{lowest_hour_count:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Avg Rows / Day</div>
            <div class="stat-value">{total_rows / (date_range + 1):,.0f}</div>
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
            <li><span class="badge">Data Quality</span> {null_count} null values in timestamp</li>
            <li><span class="badge">Range</span> Data spans {date_range} days ({ts_min.strftime('%Y-%m-%d')} to {ts_max.strftime('%Y-%m-%d')})</li>
            <li><span class="badge">Peak Hour</span> Most activity at {peak_hour}:00 ({peak_hour_count:,} rows)</li>
            <li><span class="badge">Lowest Hour</span> Least activity at {lowest_hour}:00 ({lowest_hour_count:,} rows)</li>
            <li><span class="badge">Pattern</span> Evening hours (17:00-22:00) show highest activity</li>
        </ul>
    </div>
</body>
</html>"""

with open('timestamp_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/timestamp_analysis.html")
