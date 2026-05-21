import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from scipy import stats

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
col = 'minutes_since_signup'
data = df[col].dropna()
null_count = df[col].isna().sum()

mean_val = data.mean()
median_val = data.median()
std_val = data.std()
min_val = data.min()
max_val = data.max()
q25 = data.quantile(0.25)
q75 = data.quantile(0.75)

# === Color palette ===
primary = '#4A90D9'
accent = '#E8A87C'

# === Create figure with 2 subplots ===
fig = make_subplots(
    rows=1, cols=2,
    specs=[[{}, {"secondary_y": True}]],
    subplot_titles=(
        '<b>Box Plot: Minutes Since Signup</b>',
        '<b>Histogram + Cumulative %: Minutes Since Signup</b>'
    ),
    horizontal_spacing=0.12
)

# 1. Box plot
fig.add_trace(
    go.Box(
        y=data.values,
        marker_color=primary,
        boxpoints='outliers',
        marker=dict(color=primary, size=6),
        line=dict(color='#2C5F9E', width=2),
        fillcolor='rgba(74, 144, 217, 0.3)',
        hovertemplate='<b>Minutes:</b> %{y:.1f}<extra></extra>'
    ),
    row=1, col=1
)

# 2. Histogram with same binning as numpy
bin_edges = np.histogram(data.values, bins=30)[1]
bin_size = bin_edges[1] - bin_edges[0]
hist_counts, _ = np.histogram(data.values, bins=bin_edges)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
bin_labels = [f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}" for i in range(len(bin_edges) - 1)]
cumulative = np.cumsum(hist_counts) / len(data) * 100

fig.add_trace(
    go.Histogram(
        x=data.values,
        xbins=dict(start=bin_edges[0], end=bin_edges[-1] + bin_size, size=bin_size),
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Minutes:</b> %{x:.1f}<br><b>Count:</b> %{y}<extra></extra>'
    ),
    row=1, col=2, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=bin_centers,
        y=cumulative,
        customdata=bin_labels,
        mode='lines+markers',
        line=dict(color=accent, width=3),
        marker=dict(color=accent, size=6),
        hovertemplate='<b>Range:</b> %{customdata}<br><b>Cumulative:</b> %{y:.1f}%<extra></extra>'
    ),
    row=1, col=2, secondary_y=True
)

# Add mean and median lines to histogram
fig.add_vline(x=mean_val, line_dash='dot', line_color='#E74C3C', line_width=2, row=1, col=2)
fig.add_vline(x=median_val, line_dash='dot', line_color='#27AE60', line_width=2, row=1, col=2)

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
fig.update_xaxes(title_text='Minutes Since Signup', row=1, col=2)
fig.update_yaxes(title_text='Minutes Since Signup', row=1, col=1)
fig.update_yaxes(title_text='Count', row=1, col=2, secondary_y=False)
fig.update_yaxes(
    title_text='Cumulative %',
    range=[0, 100],
    ticksuffix='%',
    showgrid=False,
    row=1,
    col=2,
    secondary_y=True
)

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>minutes_since_signup Univariate Analysis</title>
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
            padding: 12px 20px;
            border-top: 1px solid #eee;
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
    <h1>minutes_since_signup Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Mean</div>
            <div class="stat-value">{mean_val:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Median</div>
            <div class="stat-value">{median_val:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Std Dev</div>
            <div class="stat-value">{std_val:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Q25</div>
            <div class="stat-value">{q25:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Q75</div>
            <div class="stat-value">{q75:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Min</div>
            <div class="stat-value">{min_val:,.2f}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Max</div>
            <div class="stat-value">{max_val:,.2f}</div>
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
        <div class="legend">
            <div class="legend-item"><div class="legend-dot" style="background: #E74C3C;"></div> Red line = Mean</div>
            <div class="legend-item"><div class="legend-dot" style="background: #27AE60;"></div> Green line = Median</div>
            <div class="legend-item"><div class="legend-dot" style="background: #E8A87C;"></div> Orange line = Cumulative %</div>
        </div>
    </div>

    <div class="observations">
        <h2>Key Observations</h2>
        <ul>
            <li><span class="badge">Data Quality</span> {null_count} null values in minutes_since_signup</li>
            <li><span class="badge">Distribution</span> Right-skewed exponential distribution (mean {mean_val:,.0f} > median {median_val:,.0f})</li>
            <li><span class="badge">Range</span> Values from {min_val:,.0f} to {max_val:,.0f} minutes</li>
            <li><span class="badge">Spread</span> IQR (Q25-Q75): {q25:,.0f} to {q75:,.0f} — {q75-q25:,.0f} minute spread</li>
        </ul>
    </div>
</body>
</html>"""

with open('minutes_since_signup_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/minutes_since_signup_analysis.html")

