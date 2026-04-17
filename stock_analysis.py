# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def generate_stock_data(days=500):
    start_date = datetime(2023, 1, 1)
    dates = []
    current_date = start_date
    while len(dates) < days:
        if current_date.weekday() < 5:
            dates.append(current_date)
        current_date += timedelta(days=1)
    
    dates = dates[:days]
    
    initial_price = 50.0
    prices = [initial_price]
    
    for i in range(1, days):
        daily_return = np.random.normal(0.0005, 0.02)
        new_price = prices[-1] * np.exp(daily_return)
        prices.append(new_price)
    
    close_prices = np.array(prices)
    
    high_ratio = np.random.uniform(1.005, 1.03, days)
    low_ratio = np.random.uniform(0.97, 0.995, days)
    open_ratio = np.random.uniform(0.98, 1.02, days)
    
    high_prices = close_prices * high_ratio
    low_prices = close_prices * low_ratio
    open_prices = close_prices * open_ratio
    
    low_prices = np.minimum(low_prices, np.minimum(open_prices, close_prices))
    high_prices = np.maximum(high_prices, np.maximum(open_prices, close_prices))
    
    base_volume = 1000000
    volumes = np.random.lognormal(mean=np.log(base_volume), sigma=0.5, size=days).astype(int)
    
    turnover_rates = np.random.uniform(0.5, 5.0, days)
    
    suspension_days = np.random.choice(days, size=int(days * 0.02), replace=False)
    for day in suspension_days:
        volumes[day] = 0
        turnover_rates[day] = 0
    
    df = pd.DataFrame({
        '日期': dates,
        '开盘价': np.round(open_prices, 2),
        '收盘价': np.round(close_prices, 2),
        '最高价': np.round(high_prices, 2),
        '最低价': np.round(low_prices, 2),
        '成交量': volumes,
        '换手率': np.round(turnover_rates, 2)
    })
    
    return df

def clean_data(df):
    df_clean = df.copy()
    
    suspension_mask = df_clean['成交量'] == 0
    print(f"停牌天数: {suspension_mask.sum()} 天")
    
    df_clean = df_clean[~suspension_mask].reset_index(drop=True)
    
    for col in ['开盘价', '收盘价', '最高价', '最低价']:
        q1 = df_clean[col].quantile(0.01)
        q99 = df_clean[col].quantile(0.99)
        df_clean = df_clean[(df_clean[col] >= q1) & (df_clean[col] <= q99)]
    
    df_clean = df_clean.reset_index(drop=True)
    print(f"清洗后数据: {len(df_clean)} 条")
    
    return df_clean

def calculate_statistics(df):
    stats = {}
    
    df['收益率'] = np.log(df['收盘价'] / df['收盘价'].shift(1))
    df['累计收益率'] = (1 + df['收益率']).cumprod() - 1
    
    df['波动率'] = df['收益率'].rolling(window=20, min_periods=1).std() * np.sqrt(252)
    
    corr_high_close = df['最高价'].corr(df['收盘价'])
    corr_low_close = df['最低价'].corr(df['收盘价'])
    stats['最高价与收盘价相关性'] = corr_high_close
    stats['最低价与收盘价相关性'] = corr_low_close
    
    up_days = (df['收益率'] > 0).sum()
    down_days = (df['收益率'] < 0).sum()
    flat_days = (df['收益率'] == 0).sum()
    total_valid = len(df) - 1
    
    stats['上涨天数'] = up_days
    stats['下跌天数'] = down_days
    stats['平盘天数'] = flat_days
    stats['上涨占比'] = f"{up_days / total_valid * 100:.2f}%"
    stats['下跌占比'] = f"{down_days / total_valid * 100:.2f}%"
    
    stats['平均收益率'] = f"{df['收益率'].mean() * 100:.4f}%"
    stats['收益率标准差'] = f"{df['收益率'].std() * 100:.4f}%"
    stats['最大收益率'] = f"{df['收益率'].max() * 100:.2f}%"
    stats['最小收益率'] = f"{df['收益率'].min() * 100:.2f}%"
    stats['平均波动率'] = f"{df['波动率'].mean() * 100:.2f}%"
    
    return df, stats

def plot_price_trend(df):
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(df['日期'], df['收盘价'], label='收盘价', color='#1E90FF', linewidth=1.5, alpha=0.8)
    
    df['MA20'] = df['收盘价'].rolling(window=20, min_periods=1).mean()
    ax.plot(df['日期'], df['MA20'], label='20日移动平均线', color='#FF6347', linewidth=2, linestyle='--')
    
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('价格(元)', fontsize=12)
    ax.set_title('股价走势图 - 收盘价与20日移动平均线', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('price_trend.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: price_trend.png")

def plot_daily_returns(df):
    fig, ax = plt.subplots(figsize=(14, 6))
    
    colors = ['#FF4444' if r > 0 else '#00AA00' if r < 0 else '#888888' for r in df['收益率'].fillna(0)]
    
    ax.bar(df['日期'], df['收益率'].fillna(0) * 100, color=colors, width=1.0, alpha=0.7)
    
    ax.axhline(y=0, color='black', linewidth=0.5)
    
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('收益率(%)', fontsize=12)
    ax.set_title('每日收益率分布 (红涨绿跌)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('daily_returns.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: daily_returns.png")

def plot_return_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    returns = df['收益率'].dropna() * 100
    
    n, bins, patches = ax.hist(returns, bins=50, density=True, alpha=0.7, color='#4169E1', edgecolor='white', linewidth=0.5)
    
    mu = returns.mean()
    sigma = returns.std()
    x = np.linspace(returns.min(), returns.max(), 100)
    normal_curve = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    ax.plot(x, normal_curve, 'r-', linewidth=2, label=f'正态分布曲线\nμ={mu:.2f}%, σ={sigma:.2f}%')
    
    ax.set_xlabel('收益率(%)', fontsize=12)
    ax.set_ylabel('概率密度', fontsize=12)
    ax.set_title('收益率概率分布', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('return_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: return_distribution.png")

def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    corr_cols = ['开盘价', '收盘价', '最高价', '最低价', '成交量']
    corr_matrix = df[corr_cols].corr()
    
    im = ax.imshow(corr_matrix, cmap='RdYlGn', aspect='auto', vmin=-1, vmax=1)
    
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, fontsize=11)
    ax.set_yticklabels(corr_cols, fontsize=11)
    
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                          ha='center', va='center', fontsize=10,
                          color='white' if abs(corr_matrix.iloc[i, j]) > 0.5 else 'black')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('相关系数', fontsize=11)
    
    ax.set_title('价格与成交量相关性热力图', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: correlation_heatmap.png")

def print_statistics(stats):
    print("\n" + "="*50)
    print("股票统计分析报告")
    print("="*50)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print("="*50)

def main():
    print("开始生成股票数据...")
    df = generate_stock_data(500)
    print(f"生成数据: {len(df)} 条")
    
    print("\n开始数据清洗...")
    df_clean = clean_data(df)
    
    print("\n开始统计分析...")
    df_analysis, stats = calculate_statistics(df_clean)
    
    print_statistics(stats)
    
    print("\n开始生成可视化图表...")
    plot_price_trend(df_analysis)
    plot_daily_returns(df_analysis)
    plot_return_distribution(df_analysis)
    plot_correlation_heatmap(df_analysis)
    
    print("\n分析完成！已生成以下文件:")
    print("1. price_trend.png - 股价走势图")
    print("2. daily_returns.png - 每日收益率分布图")
    print("3. return_distribution.png - 收益率概率分布图")
    print("4. correlation_heatmap.png - 相关性热力图")

if __name__ == "__main__":
    main()
