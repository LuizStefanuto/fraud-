import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
col = 'fraud'
data = df[col].dropna()
null_count = df[col].isna().sum()

count_0 = (data == 0).sum()
count_1 = (data == 1).sum()
nonfraud_rate = (count_0 / total_rows) * 100
fraud_rate = (count_1 / total_rows) * 100

# === Color palette ===
primary = '#4A90D9'
accent = '#E8A87C'

# === Create figure with 1 subplot ===
fig = make_subplots(
    rows=1, cols=1,
    subplot_titles=(
        '<b>Fraud vs Non-Fraud Rows</b>',
    )
)

fig.add_trace(
    go.Bar(
        x=['Non-Fraud (0)', 'Fraud (1)'],
        y=[count_0, count_1],
        marker_color=[primary, accent],
        marker_line_color=['#2C5F9E', '#C17A4B'],
        marker_line_width=1,
        text=[
            f'{nonfraud_rate:.1f}%<br>({count_0:,})',
            f'{fraud_rate:.1f}%<br>({count_1:,})'
        ],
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
    <title>fraud Univariate Analysis</title>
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
    <h1>fraud Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Non-Fraud (0)</div>
            <div class="stat-value">{count_0:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Fraud (1)</div>
            <div class="stat-value">{count_1:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Fraud Rate</div>
            <div class="stat-value">{fraud_rate:.1f}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Non-Fraud Rate</div>
            <div class="stat-value">{nonfraud_rate:.1f}%</div>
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
            <li><span class="badge">Data Quality</span> {null_count} null values in fraud</li>
            <li><span class="badge">Fraud Rate</span> {fraud_rate:.1f}% of rows are labeled fraudulent ({count_1:,} out of {total_rows:,})</li>
            <li><span class="badge">Class Balance</span> The dataset remains highly imbalanced toward non-fraud rows</li>
            <li><span class="badge">Binary Target</span> This is the main modeling target for row-level fraud classification</li>
        </ul>
    </div>
</body>
</html>"""

with open('fraud_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/fraud_analysis.html")
