import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

df = pd.read_csv('../sportsbook_transactions_with_fraud.csv')

# === Compute stats ===
total_rows = len(df)
col = 'withdrawal_amount'
data = df[col].dropna()
null_count = df[col].isna().sum()

count_0 = (data == 0).sum()
count_nonzero = (data != 0).sum()
withdrawal_rate = (count_nonzero / total_rows) * 100

# For non-zero stats
data_nonzero = data[data != 0]

# === Color palette ===
primary = '#4A90D9'
accent = '#E8A87C'

# === Create figure with 2 subplots ===
fig = make_subplots(
    rows=1, cols=2,
    specs=[[{}, {"secondary_y": True}]],
    subplot_titles=(
        '<b>Box Plot: Withdrawal Amount</b>',
        '<b>Non-Zero Withdrawals + Cumulative %</b>'
    ),
    horizontal_spacing=0.16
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
        hovertemplate='<b>Amount:</b> %{y:.2f}<extra></extra>'
    ),
    row=1, col=1
)

# Compute bins for non-zero histogram (all 30 bins)
bin_edges_nz = np.histogram(data_nonzero.values, bins=30)[1]
bin_size_nz = bin_edges_nz[1] - bin_edges_nz[0]
hist_counts, _ = np.histogram(data_nonzero.values, bins=bin_edges_nz)
cumulative = np.cumsum(hist_counts) / count_nonzero * 100
bin_centers = (bin_edges_nz[:-1] + bin_edges_nz[1:]) / 2

# Build table rows — group all bins where lower bound >= 735 into one "735+"
N = len(hist_counts)
bin_labels = [f"{bin_edges_nz[i]:.0f}-{bin_edges_nz[i+1]:.0f}" for i in range(N)]

# Bar chart on a continuous x-axis for readable bin spacing
fig.add_trace(
    go.Bar(
        x=bin_centers,
        y=list(hist_counts),
        width=bin_size_nz * 0.9,
        customdata=bin_labels,
        marker_color=primary,
        marker_line_color='#2C5F9E',
        marker_line_width=1,
        hovertemplate='<b>Range:</b> %{customdata}<br><b>Count:</b> %{y}<extra></extra>'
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

fig.update_xaxes(
    title_text='Withdrawal Amount',
    tickangle=-35,
    showgrid=True,
    gridcolor='rgba(0,0,0,0.06)',
    zeroline=False,
    ticks='outside',
    tickcolor='#999',
    ticklen=4,
    row=1,
    col=2
)
fig.update_yaxes(title_text='Withdrawal Amount', row=1, col=1)
fig.update_yaxes(title_text='Bin Count', row=1, col=2, secondary_y=False)
fig.update_yaxes(
    title_text='Cumulative %',
    range=[0, 100],
    ticksuffix='%',
    showgrid=False,
    row=1,
    col=2,
    secondary_y=True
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
    <title>withdrawal_amount Univariate Analysis</title>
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
    <h1>withdrawal_amount Univariate Analysis</h1>
    <p class="subtitle"><strong>Dataset:</strong> sportsbook_transactions_with_fraud.csv &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">Total Rows</div>
            <div class="stat-value">{total_rows:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Zero Withdrawals</div>
            <div class="stat-value">{count_0:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Non-Zero Withdrawals</div>
            <div class="stat-value">{count_nonzero:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Withdrawal Rate</div>
            <div class="stat-value">{withdrawal_rate:.1f}%</div>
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
            <li><span class="badge">Data Quality</span> {null_count} null values in withdrawal_amount</li>
            <li><span class="badge">Sparse</span> {count_0:,} zeros ({100-withdrawal_rate:.1f}%) — no withdrawal made</li>
            <li><span class="badge">Withdrawal Rate</span> {withdrawal_rate:.1f}% of rows have a withdrawal ({count_nonzero:,})</li>
            <li><span class="badge">Distribution</span> Right-skewed — large spike at 0, long tail of non-zero values</li>
        </ul>
    </div>
</body>
</html>"""

with open('withdrawal_amount_analysis.html', 'w') as f:
    f.write(html_content)

print("HTML report generated: univariate_fraud/withdrawal_amount_analysis.html")

