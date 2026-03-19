import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# ------------------------------
# CREATE OUTPUT FOLDERS
# ------------------------------
eda_dir = Path('eda')
eda_dir.mkdir(exist_ok=True)

plots_dir = eda_dir / 'plots'
plots_dir.mkdir(exist_ok=True)

csv_dir = eda_dir / 'csv'
csv_dir.mkdir(exist_ok=True)

print("=" * 80)
print("EXPLORATORY DATA ANALYSIS")
print("Economic Stress Early Warning System")
print("=" * 80)

# ==============================================================================
# STEP 1: LOAD AND UNDERSTAND THE DATA
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 1: LOADING DATA")
print("=" * 80)

df = pd.read_csv('data/merged_economic_behavioral_data.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"\nDataset shape: {df.shape}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Total months: {len(df)}")

# Identify column types
economic_cols = [
    'unemployment_rate', 'participation_rate', 'employment_pop_ratio',
    'cpi_index', 'cpi_yoy', 'cpi_qoq',
    'wpi_index', 'wpi_yoy', 'wpi_qoq', 'real_wage_growth',
    'personal_loans', 'housing_loans_owner', 'housing_loans_investor',
    'business_loans', 'dwelling_approvals', 'building_approvals'
]

behavioral_cols = [col for col in df.columns 
                   if col not in economic_cols + ['date']]

print(f"\nEconomic indicators: {len(economic_cols)}")
print(f"Behavioral indicators (Google Trends): {len(behavioral_cols)}")

# Data quality check
print("\n" + "-" * 80)
print("Data Quality Check")
print("-" * 80)
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_summary = pd.DataFrame({
    'Missing': missing[missing > 0],
    'Percent': missing_pct[missing > 0]
}).sort_values('Percent', ascending=False)

if len(missing_summary) > 0:
    print("\nColumns with missing values:")
    print(missing_summary.head(10))
else:
    print("\n✓ No missing values!")

# ==============================================================================
# STEP 2: VISUALIZE TRENDS OVER TIME
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 2: VISUALIZING TRENDS OVER TIME")
print("=" * 80)
print("""
WHY THIS MATTERS:
- Time series plots show how indicators change over time
- You can spot trends, cycles, and anomalies (like COVID)
- Visual patterns often reveal relationships before statistical tests
- Helps identify leading vs lagging indicators
""")

# 2.1 Economic Indicators Over Time
print("\n2.1 Creating Economic Indicators Timeline...")

fig, axes = plt.subplots(4, 2, figsize=(16, 14))
fig.suptitle('Economic Indicators Over Time (2014-2024)', fontsize=16, fontweight='bold')

# Define COVID period for shading
covid_start = pd.Timestamp('2020-03-01')
covid_end = pd.Timestamp('2021-12-31')

# Plot key economic indicators
indicators_to_plot = [
    ('unemployment_rate', 'Unemployment Rate (%)', 'red'),
    ('participation_rate', 'Participation Rate (%)', 'green'),
    ('cpi_yoy', 'CPI Year-on-Year (%)', 'orange'),
    ('wpi_yoy', 'WPI Year-on-Year (%)', 'purple'),
    ('real_wage_growth', 'Real Wage Growth (%)', 'brown'),
    ('housing_loans_owner', 'Housing Loans - Owner ($M)', 'blue'),
    ('dwelling_approvals', 'Dwelling Approvals', 'teal'),
    ('business_loans', 'Business Loans ($M)', 'navy')
]

for idx, (col, title, color) in enumerate(indicators_to_plot):
    ax = axes[idx // 2, idx % 2]
    
    if col in df.columns:
        ax.plot(df['date'], df[col], color=color, linewidth=2)
        ax.axvspan(covid_start, covid_end, alpha=0.2, color='red', label='COVID-19')
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel(title.split('(')[0].strip())
        ax.grid(True, alpha=0.3)
        
        # Add legend only on first plot
        if idx == 0:
            ax.legend(['Value', 'COVID-19 Period'], loc='upper left')

plt.tight_layout()
plt.savefig(plots_dir / '1_economic_trends.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '1_economic_trends.png'}")
plt.close()

# 2.2 Behavioral Indicators (Google Trends) Over Time
print("\n2.2 Creating Behavioral Indicators Timeline...")

# Select top behavioral indicators
top_behavioral = behavioral_cols[:8] if len(behavioral_cols) >= 8 else behavioral_cols

fig, axes = plt.subplots(4, 2, figsize=(16, 14))
fig.suptitle('Behavioral Indicators (Google Trends) Over Time', fontsize=16, fontweight='bold')

for idx, col in enumerate(top_behavioral):
    ax = axes[idx // 2, idx % 2]
    
    ax.plot(df['date'], df[col], color='darkblue', linewidth=2)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='red')
    ax.set_title(f'Search Interest: "{col}"', fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Search Index (0-100)')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(plots_dir / '2_behavioral_trends.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '2_behavioral_trends.png'}")
plt.close()

# 2.3 Key Relationships: Unemployment vs Behavioral Signals
print("\n2.3 Creating Unemployment vs Behavioral Signals Comparison...")

fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Unemployment Rate vs Behavioral Signals', fontsize=16, fontweight='bold')

# Select key behavioral indicators related to unemployment/economic stress
unemployment_related = []
for col in behavioral_cols:
    col_lower = col.lower()
    if any(keyword in col_lower for keyword in ['unemployment', 'job', 'recession', 'hardship', 'centrelink']):
        unemployment_related.append(col)

# Plot up to 3 comparisons
for idx, behav_col in enumerate(unemployment_related[:3]):
    ax = axes[idx]
    
    # Plot unemployment rate
    ax1 = ax
    color1 = 'red'
    ax1.plot(df['date'], df['unemployment_rate'], color=color1, linewidth=2.5, label='Unemployment Rate')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Unemployment Rate (%)', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axvspan(covid_start, covid_end, alpha=0.15, color='gray')
    
    # Plot behavioral indicator on secondary axis
    ax2 = ax1.twinx()
    color2 = 'blue'
    ax2.plot(df['date'], df[behav_col], color=color2, linewidth=2, alpha=0.7, label=f'Search: {behav_col}')
    ax2.set_ylabel(f'Search Interest: "{behav_col}"', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Add title and legend
    ax1.set_title(f'Unemployment vs Google Searches for "{behav_col}"', fontweight='bold', pad=10)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.tight_layout()
plt.savefig(plots_dir / '3_unemployment_vs_behavioral.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '3_unemployment_vs_behavioral.png'}")
plt.close()

# ==============================================================================
# STEP 3: CORRELATION ANALYSIS
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 3: CORRELATION ANALYSIS")
print("=" * 80)
print("""
WHY CORRELATION MATTERS:
- Shows which behavioral signals move together with economic indicators
- Positive correlation: Both increase/decrease together (e.g., unemployment & job searches)
- Negative correlation: One increases as other decreases (e.g., employment & hardship searches)
- Strong correlations (>0.6 or <-0.6) suggest predictive relationships
- Helps identify which Google Trends terms are most useful for prediction
""")

# 3.1 Correlation: Behavioral vs Economic Indicators
print("\n3.1 Calculating Behavioral-Economic Correlations...")

# Select key economic indicators for correlation
key_economic = ['unemployment_rate', 'cpi_yoy', 'real_wage_growth', 
                'housing_loans_owner', 'dwelling_approvals']
key_economic = [col for col in key_economic if col in df.columns]

# Calculate correlations
correlation_data = []
for behav_col in behavioral_cols:
    for econ_col in key_economic:
        # Only correlate if both have data
        valid_mask = df[behav_col].notna() & df[econ_col].notna()
        if valid_mask.sum() > 10:  # Need at least 10 data points
            corr = df.loc[valid_mask, behav_col].corr(df.loc[valid_mask, econ_col])
            correlation_data.append({
                'Behavioral': behav_col,
                'Economic': econ_col,
                'Correlation': corr
            })

corr_df = pd.DataFrame(correlation_data)

# Create heatmap
print("\n3.2 Creating Correlation Heatmap...")

# Pivot for heatmap
corr_matrix = corr_df.pivot(index='Behavioral', columns='Economic', values='Correlation')

plt.figure(figsize=(12, max(8, len(behavioral_cols) * 0.3)))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlGn_r', 
            center=0, vmin=-1, vmax=1, cbar_kws={'label': 'Correlation'})
plt.title('Correlation: Behavioral Signals vs Economic Indicators', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Economic Indicators', fontweight='bold')
plt.ylabel('Behavioral Signals (Google Trends)', fontweight='bold')
plt.tight_layout()
plt.savefig(plots_dir / '4_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '4_correlation_heatmap.png'}")
plt.close()

# 3.3 Top Correlations Summary
print("\n3.3 Top Correlations Summary")
print("-" * 80)

# Strongest positive correlations (behavioral increases with economic stress)
top_positive = corr_df.nlargest(10, 'Correlation')
print("\nStrongest POSITIVE correlations (behavioral ↑ when economic stress ↑):")
print(top_positive[['Behavioral', 'Economic', 'Correlation']].to_string(index=False))

# Strongest negative correlations (behavioral decreases when economy weakens)
top_negative = corr_df.nsmallest(10, 'Correlation')
print("\nStrongest NEGATIVE correlations (behavioral ↓ when economic stress ↑):")
print(top_negative[['Behavioral', 'Economic', 'Correlation']].to_string(index=False))

# Save correlation results
corr_df.to_csv(csv_dir / 'correlations_full.csv', index=False)
print(f"\n   ✓ Full correlation table saved to: {csv_dir / 'correlations_full.csv'}")

# 3.4 Economic Indicators Inter-Correlation
print("\n3.4 Creating Economic Indicators Inter-Correlation...")

# Calculate correlation matrix for economic indicators
econ_corr = df[key_economic].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(econ_corr, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, vmin=-1, vmax=1)
plt.title('Economic Indicators: Inter-Correlation Matrix', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(plots_dir / '5_economic_intercorrelation.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '5_economic_intercorrelation.png'}")
plt.close()

# ==============================================================================
# STEP 4: COVID-19 IMPACT ANALYSIS
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 4: COVID-19 IMPACT ANALYSIS")
print("=" * 80)
print("""
WHY ANALYZE COVID SEPARATELY:
- COVID-19 was an unprecedented economic shock
- Behavioral signals likely spiked dramatically
- Helps validate if your system can detect extreme stress
- Shows which signals are most sensitive to economic shocks
- Provides a "stress test" for your early warning system
""")

# Define periods
df['period'] = 'Normal'
df.loc[(df['date'] >= '2020-03-01') & (df['date'] <= '2021-12-31'), 'period'] = 'COVID-19'
df.loc[df['date'] > '2021-12-31', 'period'] = 'Post-COVID'

# 4.1 Compare Periods - Economic Indicators
print("\n4.1 Economic Indicators by Period...")

period_comparison = []
for col in key_economic:
    if col in df.columns:
        for period in ['Normal', 'COVID-19', 'Post-COVID']:
            period_data = df[df['period'] == period][col]
            if len(period_data) > 0:
                period_comparison.append({
                    'Indicator': col,
                    'Period': period,
                    'Mean': period_data.mean(),
                    'Median': period_data.median(),
                    'Std': period_data.std(),
                    'Min': period_data.min(),
                    'Max': period_data.max()
                })

period_df = pd.DataFrame(period_comparison)

# Print unemployment rate comparison
print("\nUnemployment Rate by Period:")
unemp_by_period = period_df[period_df['Indicator'] == 'unemployment_rate']
print(unemp_by_period[['Period', 'Mean', 'Min', 'Max']].to_string(index=False))

# Print CPI comparison
print("\nCPI Year-on-Year by Period:")
cpi_by_period = period_df[period_df['Indicator'] == 'cpi_yoy']
if len(cpi_by_period) > 0:
    print(cpi_by_period[['Period', 'Mean', 'Min', 'Max']].to_string(index=False))

# 4.2 Behavioral Signals During COVID
print("\n4.2 Behavioral Signals During COVID...")

# Calculate average search interest by period for top behavioral indicators
behav_period_comparison = []
for col in behavioral_cols[:10]:  # Top 10
    for period in ['Normal', 'COVID-19', 'Post-COVID']:
        period_data = df[df['period'] == period][col]
        if len(period_data) > 0:
            behav_period_comparison.append({
                'Search Term': col,
                'Period': period,
                'Avg_Search_Interest': period_data.mean()
            })

behav_period_df = pd.DataFrame(behav_period_comparison)
behav_pivot = behav_period_df.pivot(index='Search Term', columns='Period', 
                                     values='Avg_Search_Interest')

# Calculate COVID spike (COVID avg / Normal avg)
behav_pivot['COVID_Spike'] = behav_pivot['COVID-19'] / behav_pivot['Normal']
behav_pivot = behav_pivot.sort_values('COVID_Spike', ascending=False)

print("\nBehavioral Signals - COVID Spike Analysis:")
print("(Shows how much search interest increased during COVID vs normal)")
print(behav_pivot[['Normal', 'COVID-19', 'COVID_Spike']].head(10).to_string())

# 4.3 Visualize COVID Impact
print("\n4.3 Creating COVID Impact Visualization...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('COVID-19 Impact Analysis', fontsize=16, fontweight='bold')

# Plot 1: Unemployment by period (box plot)
ax = axes[0, 0]
period_order = ['Normal', 'COVID-19', 'Post-COVID']
sns.boxplot(data=df, x='period', y='unemployment_rate', order=period_order, 
            palette='Set2', ax=ax)
ax.set_title('Unemployment Rate Distribution by Period', fontweight='bold')
ax.set_xlabel('Period')
ax.set_ylabel('Unemployment Rate (%)')

# Plot 2: CPI by period
ax = axes[0, 1]
if 'cpi_yoy' in df.columns:
    sns.boxplot(data=df, x='period', y='cpi_yoy', order=period_order,
                palette='Set2', ax=ax)
    ax.set_title('CPI Year-on-Year by Period', fontweight='bold')
    ax.set_xlabel('Period')
    ax.set_ylabel('CPI YOY (%)')

# Plot 3: Top behavioral signal during COVID
ax = axes[1, 0]
top_covid_signal = behav_pivot.index[0]  # Highest COVID spike
for period in period_order:
    period_data = df[df['period'] == period]
    ax.plot(period_data['date'], period_data[top_covid_signal], 
            label=period, linewidth=2)
ax.set_title(f'Search Interest: "{top_covid_signal}"', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Search Interest')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Multiple behavioral signals COVID timeline
ax = axes[1, 1]
top_3_covid = behav_pivot.index[:3]
for col in top_3_covid:
    ax.plot(df['date'], df[col], label=col, linewidth=2, alpha=0.7)
ax.axvspan(covid_start, covid_end, alpha=0.2, color='red', label='COVID Period')
ax.set_title('Top 3 COVID-Sensitive Search Terms', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Search Interest')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(plots_dir / '6_covid_impact.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {plots_dir / '6_covid_impact.png'}")
plt.close()

# Save COVID analysis
period_df.to_csv(csv_dir / 'covid_period_comparison.csv', index=False)
behav_pivot.to_csv(csv_dir / 'behavioral_covid_spike.csv')

# ==============================================================================
# STEP 5: SUMMARY REPORT
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 5: GENERATING SUMMARY REPORT")
print("=" * 80)

summary_report = f"""
EXPLORATORY DATA ANALYSIS - SUMMARY REPORT
{'=' * 80}

DATASET OVERVIEW
{'=' * 80}
Total Observations: {len(df)}
Date Range: {df['date'].min().date()} to {df['date'].max().date()}
Economic Indicators: {len(key_economic)}
Behavioral Indicators: {len(behavioral_cols)}

PERIOD BREAKDOWN
{'=' * 80}
Normal Period (pre-COVID): {len(df[df['period'] == 'Normal'])} months
COVID-19 Period: {len(df[df['period'] == 'COVID-19'])} months
Post-COVID Period: {len(df[df['period'] == 'Post-COVID'])} months

KEY FINDINGS
{'=' * 80}

1. UNEMPLOYMENT RATE CHANGES
   Pre-COVID Average: {df[df['period'] == 'Normal']['unemployment_rate'].mean():.2f}%
   COVID Peak: {df[df['period'] == 'COVID-19']['unemployment_rate'].max():.2f}%
   Post-COVID Average: {df[df['period'] == 'Post-COVID']['unemployment_rate'].mean():.2f}%

2. STRONGEST BEHAVIORAL-ECONOMIC CORRELATIONS
   Top 5 Positive Correlations (search increases with economic stress):
"""

for idx, row in top_positive.head(5).iterrows():
    summary_report += f"   - {row['Behavioral']} vs {row['Economic']}: {row['Correlation']:.3f}\n"

summary_report += f"""
3. COVID-19 BEHAVIORAL SPIKES
   Search terms with biggest COVID spike:
"""

for idx, (term, spike) in enumerate(behav_pivot['COVID_Spike'].head(5).items(), 1):
    summary_report += f"   {idx}. {term}: {spike:.1f}x increase\n"

summary_report += f"""
4. MISSING DATA SUMMARY
   Economic indicators with missing data: {len([c for c in key_economic if df[c].isnull().sum() > 0])}
   Behavioral indicators with missing data: {len([c for c in behavioral_cols if df[c].isnull().sum() > 0])}

FILES GENERATED
{'=' * 80}
1. 1_economic_trends.png - Economic indicators timeline
2. 2_behavioral_trends.png - Behavioral indicators timeline
3. 3_unemployment_vs_behavioral.png - Comparison plots
4. 4_correlation_heatmap.png - Correlation matrix
5. 5_economic_intercorrelation.png - Economic indicators correlation
6. 6_covid_impact.png - COVID-19 impact analysis
7. correlations_full.csv - Complete correlation table
8. covid_period_comparison.csv - Statistics by period
9. behavioral_covid_spike.csv - COVID spike analysis

NEXT STEPS
{'=' * 80}
1. Review all generated visualizations in the 'analysis_output' folder
2. Identify which behavioral signals correlate strongest with unemployment
3. Note the lag (if any) between behavioral spikes and economic changes
4. Use these insights to build your Behavioral Stress Index (BSI)
5. Focus on indicators that:
   - Show strong correlation (>0.5 or <-0.5)
   - Spiked during COVID (validates sensitivity)
   - Lead economic indicators (early warning capability)
"""

# Save summary report
report_path = eda_dir / 'EDA_Summary_Report.txt'
with open(report_path, 'w') as f:
    f.write(summary_report)

print(summary_report)
print(f"\n✓ Summary report saved to: {report_path}")