import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
col = 'fraud_type'
data = df[col].fillna('missing')
null_count = df[col].isna().sum()

category_order = ['none', 'ring', 'solo']
counts = data.value_counts()
ordered_counts = [int(counts.get(category, 0)) for category in category_order]
percentages = [(count / total_rows) * 100 for count in ordered_counts]

fraud_rows = ordered_counts[1] + ordered_counts[2]
ring_share_of_fraud = (ordered_counts[1] / fraud_rows) * 100 if fraud_rows else 0
solo_share_of_fraud = (ordered_counts[2] / fraud_rows) * 100 if fraud_rows else 0

# === Color palette ===
primary = '#4A90D9'
accent = '#E8A87C'
danger = '#D9534F'

# === Create figure with 1 subplot ===
fig = make_subplots(
    rows=1, cols=1,
    subplot_titles=(
        '<b>Fraud Type Distribution</b>',
    )
)

fig.add_trace(
    go.Bar(
        x=['None', 'Ring', 'Solo'],
        y=ordered_counts,
        marker_color=[primary, danger, accent],
        marker_line_color=['#2C5F9E', '#A94442', '#C17A4B'],
        marker_line_width=1,
        text=[f'{pct:.1f}%<br>({count:,})' for pct, count in zip(percentages, ordered_counts)],
        textposition='outside',
        hovertemplate='<b>%{x}:</b> %{y:,}<extra></extra>'
    ),
    row=1, col=1
)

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

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>fraud_type Univariate Analysis</title>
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
    <h1>fraud_type Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">None</div>
            <div class="stat-value">{ordered_counts[0]:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Ring</div>
            <div class="stat-value">{ordered_counts[1]:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Solo</div>
            <div class="stat-value">{ordered_counts[2]:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Ring Share of Fraud</div>
            <div class="stat-value">{ring_share_of_fraud:.1f}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Solo Share of Fraud</div>
            <div class="stat-value">{solo_share_of_fraud:.1f}%</div>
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
            <li><span class="badge">Data Quality</span> {null_count} null values in fraud_type</li>
            <li><span class="badge">Fraud Mix</span> Ring fraud accounts for {ring_share_of_fraud:.1f}% of fraudulent rows, solo fraud for {solo_share_of_fraud:.1f}%</li>
            <li><span class="badge">Dominant Class</span> Most rows remain in the non-fraud category ({percentages[0]:.1f}%)</li>
            <li><span class="badge">Segmentation</span> This field distinguishes coordinated fraud from isolated fraudulent behavior</li>
        </ul>
    </div>
</body>
</html>"""

with open('fraud_type_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/fraud_type_analysis.html")
