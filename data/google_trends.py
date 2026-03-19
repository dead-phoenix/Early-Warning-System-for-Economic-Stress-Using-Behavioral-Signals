"""
Google Trends Data Collection for Economic Stress Early Warning System
Collects behavioral search data for Australia (2014-2024)
"""

import pandas as pd
from pytrends.request import TrendReq
import time
from datetime import datetime
from pathlib import Path

# Create output directory
output_dir = Path('data/google_trends')
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("GOOGLE TRENDS DATA COLLECTION")
print("Economic Stress Behavioral Signals - Australia")
print("=" * 70)

# Initialize pytrends
pytrends = TrendReq(hl='en-AU', tz=660)  # Australian English, Sydney timezone

# Define keywords related to economic stress
keywords_groups = {
    'group_1_unemployment': [
        'unemployment',
        'job loss',
        'redundancy',
        'centrelink',  # Australian welfare
        'jobseeker'    # Australian unemployment benefit
    ],
    
    'group_2_financial_hardship': [
        'financial hardship',
        'hardship letter',
        'debt help',
        'financial counselling',
        'bankruptcy'
    ],
    
    'group_3_credit_debt': [
        'credit card debt',
        'payday loan',
        'buy now pay later',
        'afterpay',  # Popular BNPL in Australia
        'debt consolidation'
    ],
    
    'group_4_economic_sentiment': [
        'recession',
        'inflation',
        'cost of living',
        'mortgage stress',
        'rent increase'
    ],
    
    'group_5_assistance': [
        'emergency relief',
        'food bank',
        'salvation army',
        'st vincent de paul',  # Australian charity
        'government assistance'
    ]
}

# Time parameters
timeframe = '2014-01-01 2025-12-31'
geo = 'AU'  # Australia

def fetch_trends_data(keywords, group_name):
    """Fetch Google Trends data for a group of keywords"""
    print(f"\n{'=' * 70}")
    print(f"Fetching: {group_name}")
    print(f"Keywords: {', '.join(keywords)}")
    print('=' * 70)
    
    try:
        # Build payload (max 5 keywords at a time)
        pytrends.build_payload(
            keywords,
            cat=0,
            timeframe=timeframe,
            geo=geo,
            gprop=''
        )
        
        # Get interest over time
        df = pytrends.interest_over_time()
        
        if df is not None and not df.empty:
            # Remove 'isPartial' column if it exists
            if 'isPartial' in df.columns:
                df = df.drop(columns=['isPartial'])
            
            print(f"✓ Retrieved {len(df)} data points")
            print(f"  Date range: {df.index.min().date()} to {df.index.max().date()}")
            print(f"  Columns: {', '.join(df.columns)}")
            
            # Show sample statistics
            print(f"\n  Sample statistics:")
            for col in df.columns:
                mean_val = df[col].mean()
                max_val = df[col].max()
                print(f"    {col}: mean={mean_val:.1f}, max={max_val:.1f}")
            
            return df
        else:
            print(f"✗ No data returned")
            return None
            
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

# Collect all data
all_trends_data = {}

for group_name, keywords in keywords_groups.items():
    df = fetch_trends_data(keywords, group_name)
    
    if df is not None:
        all_trends_data[group_name] = df
        
        # Save individual group
        group_file = output_dir / f"{group_name}.csv"
        df.to_csv(group_file)
        print(f"  Saved to: {group_file}")
    
    # Rate limiting - be respectful to Google
    print("  Waiting 15 seconds before next request...")
    time.sleep(15)

# Combine all trends data
print("\n" + "=" * 70)
print("COMBINING ALL TRENDS DATA")
print("=" * 70)

if all_trends_data:
    # Merge all dataframes
    combined_trends = pd.DataFrame()
    
    for group_name, df in all_trends_data.items():
        if combined_trends.empty:
            combined_trends = df
        else:
            # Merge on date index
            combined_trends = combined_trends.join(df, how='outer')
    
    print(f"\n✓ Combined dataset created")
    print(f"  Shape: {combined_trends.shape}")
    print(f"  Date range: {combined_trends.index.min().date()} to {combined_trends.index.max().date()}")
    print(f"  Keywords: {len(combined_trends.columns)}")
    
    # Save combined file
    combined_file = output_dir / 'google_trends_combined.csv'
    combined_trends.to_csv(combined_file)
    print(f"\n✓ Saved combined file: {combined_file}")
    
    # Create summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    stats = combined_trends.describe().round(2)
    print(stats)
    
    # Find peak search interest periods
    print("\n" + "=" * 70)
    print("PEAK SEARCH INTEREST PERIODS")
    print("=" * 70)
    
    for col in combined_trends.columns[:10]:  # Show first 10 keywords
        max_idx = combined_trends[col].idxmax()
        max_val = combined_trends[col].max()
        print(f"  {col}: {max_val:.0f} ({max_idx.strftime('%B %Y')})")
    
    # Save summary report
    summary_file = output_dir / 'collection_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("GOOGLE TRENDS DATA COLLECTION SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Collection Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Time Period: {timeframe}\n")
        f.write(f"Geographic Scope: Australia\n\n")
        f.write(f"Total Keywords Collected: {len(combined_trends.columns)}\n")
        f.write(f"Data Points per Keyword: {len(combined_trends)}\n")
        f.write(f"Date Range: {combined_trends.index.min().date()} to {combined_trends.index.max().date()}\n\n")
        f.write("Keywords Collected:\n")
        for i, col in enumerate(combined_trends.columns, 1):
            f.write(f"  {i}. {col}\n")
    
    print(f"\n✓ Summary saved to: {summary_file}")
    
else:
    print("\n✗ No data collected. Check your internet connection and try again.")

print("\n" + "=" * 70)
print("COLLECTION COMPLETE")
print("=" * 70)
print(f"\nData saved to: {output_dir.absolute()}")
print("\nNext steps:")
print("  1. Review the collected Google Trends data")
print("  2. Merge with economic indicators (Step 2)")
print("  3. Begin exploratory data analysis (Step 3)")
print("\nNote: If you get rate-limited, wait a few minutes and re-run.")