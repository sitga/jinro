import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
import warnings

warnings.filterwarnings('ignore')

def get_chinese_font():
    system_font_paths = [
        r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\simsun.ttc',
        r'C:\Windows\Fonts\simkai.ttf'
    ]
    
    for font_path in system_font_paths:
        if os.path.exists(font_path):
            try:
                font_prop = font_manager.FontProperties(fname=font_path)
                print(f"已加载字体文件: {font_path}")
                return font_prop
            except:
                continue
    
    font_names = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
    for font_name in font_names:
        try:
            font_prop = font_manager.FontProperties(family=font_name)
            return font_prop
        except:
            continue
    return font_manager.FontProperties()

cn_font = get_chinese_font()

plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

COLOR_UP = '#FF4757'
COLOR_DOWN = '#2ED573'
COLOR_MA = '#3742FA'


def generate_stock_data(days=500, start_date='2024-01-01', seed=42):
    np.random.seed(seed)
    dates = pd.bdate_range(start=start_date, periods=days)
    
    returns = np.random.normal(0.0005, 0.025, days)
    prices = 100 * np.exp(np.cumsum(returns))
    
    open_prices = prices * (1 + np.random.normal(0, 0.01, days))
    high_prices = np.maximum(open_prices, prices) * (1 + np.abs(np.random.normal(0, 0.015, days)))
    low_prices = np.minimum(open_prices, prices) * (1 - np.abs(np.random.normal(0, 0.015, days)))
    close_prices = prices
    
    volume_base = 10000000
    volumes = volume_base * (1 + np.random.normal(0, 0.5, days))
    volumes = np.abs(volumes).astype(int)
    
    turnover = (volumes / volume_base) * np.random.uniform(0.5, 5, days) * 0.01
    
    suspend_days = np.random.choice(days, size=int(days * 0.02), replace=False)
    volumes[suspend_days] = 0
    turnover[suspend_days] = 0
    
    anomaly_days = np.random.choice(days, size=int(days * 0.01), replace=False)
    close_prices[anomaly_days] *= np.random.choice([0.5, 1.5], size=len(anomaly_days))
    
    df = pd.DataFrame({
        '日期': dates,
        '开盘价': open_prices.round(2),
        '收盘价': close_prices.round(2),
        '最高价': high_prices.round(2),
        '最低价': low_prices.round(2),
        '成交量': volumes,
        '换手率': turnover.round(4)
    })
    
    return df


def clean_stock_data(df):
    df_clean = df.copy()
    
    df_clean.loc[df_clean['成交量'] == 0, ['开盘价', '收盘价', '最高价', '最低价']] = np.nan
    df_clean[['开盘价', '收盘价', '最高价', '最低价']] = df_clean[['开盘价', '收盘价', '最高价', '最低价']].interpolate(method='linear')
    
    price_change = np.abs(df_clean['收盘价'].pct_change())
    anomaly_mask = price_change > 0.15
    df_clean.loc[anomaly_mask, '收盘价'] = df_clean['收盘价'].shift(1) * (1 + np.sign(df_clean['收盘价'].pct_change()) * 0.1)
    df_clean.loc[anomaly_mask, '最高价'] = df_clean['收盘价'] * 1.01
    df_clean.loc[anomaly_mask, '最低价'] = df_clean['收盘价'] * 0.99
    df_clean.loc[anomaly_mask, '开盘价'] = df_clean['收盘价'].shift(1)
    
    for col in ['开盘价', '收盘价', '最高价', '最低价']:
        df_clean[col] = df_clean[col].round(2)
    
    return df_clean


def analyze_stock_data(df):
    results = {}
    
    df['对数收益率'] = np.log(df['收盘价'] / df['收盘价'].shift(1))
    df['累计收益率'] = (1 + df['对数收益率']).cumprod() - 1
    
    df['MA20'] = df['收盘价'].rolling(window=20).mean()
    df['波动率'] = df['对数收益率'].rolling(window=20).std() * np.sqrt(252)
    
    corr_high_close = df['最高价'].corr(df['收盘价'])
    corr_low_close = df['最低价'].corr(df['收盘价'])
    results['相关性_最高价_收盘价'] = corr_high_close
    results['相关性_最低价_收盘价'] = corr_low_close
    
    up_days = (df['对数收益率'] > 0).sum()
    down_days = (df['对数收益率'] < 0).sum()
    total_days = len(df.dropna())
    results['上涨天数占比'] = up_days / total_days
    results['下跌天数占比'] = down_days / total_days
    
    results['年均波动率'] = df['波动率'].mean()
    results['累计收益率最终'] = df['累计收益率'].iloc[-1]
    
    return df, results


def plot_analysis(df, results):
    fig = plt.figure(figsize=(16, 12))
    
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(df['日期'], df['收盘价'], label='收盘价', color=COLOR_UP, alpha=0.8, linewidth=1.5)
    ax1.plot(df['日期'], df['MA20'], label='20日均线', color=COLOR_MA, linewidth=2)
    ax1.set_title('收盘价与20日移动平均线', fontproperties=cn_font, fontsize=14, pad=15)
    ax1.set_ylabel('价格 (元)', fontproperties=cn_font, fontsize=12)
    ax1.legend(prop=cn_font, fontsize=10)
    plt.xticks(rotation=45)
    
    ax2 = plt.subplot(2, 2, 2)
    colors = np.where(df['对数收益率'] > 0, COLOR_UP, COLOR_DOWN)
    ax2.bar(df['日期'], df['对数收益率'], color=colors, alpha=0.7, width=1)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax2.set_title('每日对数收益率分布（红涨绿跌）', fontproperties=cn_font, fontsize=14, pad=15)
    ax2.set_ylabel('收益率', fontproperties=cn_font, fontsize=12)
    plt.xticks(rotation=45)
    
    ax3 = plt.subplot(2, 2, 3)
    returns_clean = df['对数收益率'].dropna()
    n, bins, patches = ax3.hist(returns_clean, bins=50, density=True, alpha=0.6, color=COLOR_MA, edgecolor='white')
    
    mu, sigma = returns_clean.mean(), returns_clean.std()
    x = np.linspace(bins[0], bins[-1], 100)
    p = 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
    ax3.plot(x, p, 'r', linewidth=2, label=f'正态拟合\nμ={mu:.4f}, σ={sigma:.4f}')
    ax3.set_title('收益率概率分布与正态拟合', fontproperties=cn_font, fontsize=14, pad=15)
    ax3.set_xlabel('对数收益率', fontproperties=cn_font, fontsize=12)
    ax3.set_ylabel('概率密度', fontproperties=cn_font, fontsize=12)
    ax3.legend(prop=cn_font, fontsize=10)
    
    ax4 = plt.subplot(2, 2, 4)
    corr_cols = ['开盘价', '收盘价', '最高价', '最低价', '成交量']
    corr_matrix = df[corr_cols].corr()
    im = ax4.imshow(corr_matrix, cmap='RdYlGn', vmin=-1, vmax=1)
    
    ax4.set_xticks(np.arange(len(corr_cols)))
    ax4.set_yticks(np.arange(len(corr_cols)))
    ax4.set_xticklabels(corr_cols, fontproperties=cn_font, fontsize=10)
    ax4.set_yticklabels(corr_cols, fontproperties=cn_font, fontsize=10)
    
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax4.text(j, i, f'{corr_matrix.iloc[i, j]:.3f}',
                    ha='center', va='center', color='black', fontsize=10)
    
    ax4.set_title('价格与成交量相关性矩阵热力图', fontproperties=cn_font, fontsize=14, pad=15)
    plt.colorbar(im, ax=ax4, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig('stock_analysis_result.png', dpi=150, bbox_inches='tight')
    plt.show()


def print_summary(results):
    print("=" * 50)
    print("股票数据分析结果汇总")
    print("=" * 50)
    print(f"累计收益率: {results['累计收益率最终']:.2%}")
    print(f"年均波动率: {results['年均波动率']:.2%}")
    print(f"上涨天数占比: {results['上涨天数占比']:.2%}")
    print(f"下跌天数占比: {results['下跌天数占比']:.2%}")
    print(f"最高价与收盘价相关性: {results['相关性_最高价_收盘价']:.4f}")
    print(f"最低价与收盘价相关性: {results['相关性_最低价_收盘价']:.4f}")
    print("=" * 50)


def main():
    print("正在生成股票模拟数据...")
    raw_data = generate_stock_data()
    print(f"生成数据行数: {len(raw_data)}")
    
    print("正在进行数据清洗...")
    clean_data = clean_stock_data(raw_data)
    
    print("正在进行统计分析...")
    analyzed_data, results = analyze_stock_data(clean_data)
    
    print("正在生成可视化图表...")
    plot_analysis(analyzed_data, results)
    
    print_summary(results)
    print("\n分析完成！结果图表已保存为 stock_analysis_result.png")


if __name__ == '__main__':
    main()
