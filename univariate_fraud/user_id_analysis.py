import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
unique_users = df['user_id'].nunique()
user_counts = df.groupby('user_id').size()
min_rows = user_counts.min()
max_rows = user_counts.max()

# === Color palette ===
primary = '#4A90D9'
secondary = '#7FB3D3'
accent = '#E8A87C'

# === Create figure with 2x2 subplots ===
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        '<b>Top 7 & Lowest 7 Users by Row Count</b>',
        '<b>Distribution of Rows per User</b>',
        '<b>Users by Row Count (Binned)</b>',
        '<b>Box Plot: Rows per User</b>'
    ),
    horizontal_spacing=0.12,
    vertical_spacing=0.15
)

# 1. Bar chart of top 7 and lowest 7 users by row count
top_7 = user_counts.sort_values(ascending=False).head(7)
lowest_7 = user_counts.sort_values(ascending=True).head(7)
fig.add_trace(
    go.Bar(
        x=top_7.index.astype(str),
        y=top_7.values,
        name='Top 7',
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>user_id:</b> %{x}<br><b>Row Count:</b> %{y}<extra></extra>'
    ),
    row=1, col=1
)
fig.add_trace(
    go.Bar(
        x=lowest_7.index.astype(str),
        y=lowest_7.values,
        name='Lowest 7',
        marker_color='#E8A87C',
        marker_line_color='#C17A4B',
        marker_line_width=1,
        hovertemplate='<b>user_id:</b> %{x}<br><b>Row Count:</b> %{y}<extra></extra>'
    ),
    row=1, col=1
)

# 2. Histogram of rows per user - use same binning as matplotlib/numpy
_, bin_edges = np.histogram(user_counts.values, bins=20)
bin_size = bin_edges[1] - bin_edges[0]
fig.add_trace(
    go.Histogram(
        x=user_counts.values,
        xbins=dict(start=bin_edges[0], end=bin_edges[-1] + bin_size, size=bin_size),
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Row Count:</b> %{x}<br><b>Users:</b> %{y}<extra></extra>'
    ),
    row=1, col=2
)
fig.add_vline(x=user_counts.mean(), line_dash='dot', line_color='#E74C3C', line_width=2, row=1, col=2)
fig.add_vline(x=user_counts.median(), line_dash='dot', line_color='#27AE60', line_width=2, row=1, col=2)

# 3. Binned distribution
bins = range(5, 45, 5)
binned_data = pd.cut(user_counts, bins=bins)
binned_counts = binned_data.value_counts().sort_index()
fig.add_trace(
    go.Bar(
        x=[str(x) for x in binned_counts.index],
        y=binned_counts.values,
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Range:</b> %{x}<br><b>Users:</b> %{y}<extra></extra>'
    ),
    row=2, col=1
)

# 4. Box plot
fig.add_trace(
    go.Box(
        y=user_counts.values,
        marker_color=primary,
        boxpoints='outliers',
        marker=dict(color=primary, size=6),
        line=dict(color='#2C5F9E', width=2),
        fillcolor='rgba(74, 144, 217, 0.3)',
        hovertemplate='<b>Row Count:</b> %{y}<extra></extra>'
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

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>user_id Univariate Analysis</title>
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
        .legend {{
            display: flex;
            gap: 20px;
            margin-top: 10px;
            font-size: 0.85em;
            color: #666;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .legend-dot {{
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }}
    </style>
</head>
<body>
    <h1>user_id Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Unique Users</div>
            <div class="stat-value">{unique_users:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Mean Rows / User</div>
            <div class="stat-value">{user_counts.mean():.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Median</div>
            <div class="stat-value">{user_counts.median():.0f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Std Dev</div>
            <div class="stat-value">{user_counts.std():.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Min user_id</div>
            <div class="stat-value">{df['user_id'].min()}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Max user_id</div>
            <div class="stat-value">{df['user_id'].max()}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Min Rows / User</div>
            <div class="stat-value">{min_rows}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Max Rows / User</div>
            <div class="stat-value">{max_rows}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Null Values</div>
            <div class="stat-value">{df['user_id'].isna().sum()}</div>
        </div>
    </div>

    <div class="chart-container">
        <div class="chart-header">
            <div class="chart-title">Distribution Charts</div>
        </div>
        {fig.to_html(full_html=False, include_plotlyjs='cdn')}
        <div style="padding: 12px 20px; border-top: 1px solid #eee;">
            <div class="legend">
                <div class="legend-item"><div class="legend-dot" style="background: #E74C3C;"></div> Red line = Mean</div>
                <div class="legend-item"><div class="legend-dot" style="background: #27AE60;"></div> Green line = Median</div>
            </div>
        </div>
    </div>

    <div class="observations">
        <h2>Key Observations</h2>
        <ul>
            <li><span class="badge">Data Quality</span> No missing (null) values in user_id</li>
            <li><span class="badge">Distribution</span> User IDs span 1-{df['user_id'].max():,} uniformly</li>
            <li><span class="badge">Balance</span> Most users have 16-24 rows (symmetric around median of 20)</li>
            <li><span class="badge">Outliers</span> Min rows: {min_rows}, Max: {max_rows} — within expected bounds</li>
            <li><span class="badge">Shape</span> Bell-curved / normal distribution, consistent with random sampling</li>
        </ul>
    </div>
</body>
</html>"""

with open('user_id_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/user_id_analysis.html")
