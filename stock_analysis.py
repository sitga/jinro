import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import matplotlib.dates as mdates
from scipy import stats

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子以保证结果可复现
np.random.seed(42)


def generate_stock_data(n_days=500):
    """
    生成模拟股票交易数据
    包含：日期、开盘价、收盘价、最高价、最低价、成交量、换手率
    """
    # 生成交易日日期（排除周末）
    dates = []
    current_date = datetime(2023, 1, 1)
    while len(dates) < n_days:
        if current_date.weekday() < 5:  # 周一到周五
            dates.append(current_date)
        current_date += timedelta(days=1)
    
    # 初始股价
    initial_price = 100.0
    prices = [initial_price]
    
    # 生成股价走势（使用几何布朗运动模拟）
    mu = 0.0002  # 日收益率均值
    sigma = 0.02  # 日波动率
    
    for i in range(1, n_days):
        # 随机游走
        daily_return = np.random.normal(mu, sigma)
        new_price = prices[-1] * (1 + daily_return)
        # 确保价格为正
        new_price = max(new_price, 1.0)
        prices.append(new_price)
    
    # 构建OHLC数据
    data = []
    for i, (date, close_price) in enumerate(zip(dates, prices)):
        # 基于收盘价生成开盘价（前一天的收盘价附近）
        if i == 0:
            open_price = close_price * (1 + np.random.normal(0, 0.005))
        else:
            open_price = prices[i-1] * (1 + np.random.normal(0, 0.003))
        
        # 生成最高价和最低价
        high_price = max(open_price, close_price) * (1 + abs(np.random.normal(0, 0.008)))
        low_price = min(open_price, close_price) * (1 - abs(np.random.normal(0, 0.008)))
        
        # 生成成交量（与价格波动相关）
        price_change = abs(close_price - open_price) / open_price
        base_volume = np.random.normal(1000000, 300000)
        volume = int(base_volume * (1 + price_change * 10))
        volume = max(volume, 100000)
        
        # 生成换手率（通常在1%-10%之间）
        turnover_rate = np.random.normal(0.03, 0.015)
        turnover_rate = max(0.005, min(turnover_rate, 0.15))
        
        data.append({
            '日期': date,
            '开盘价': round(open_price, 2),
            '收盘价': round(close_price, 2),
            '最高价': round(high_price, 2),
            '最低价': round(low_price, 2),
            '成交量': volume,
            '换手率': round(turnover_rate, 4)
        })
    
    df = pd.DataFrame(data)
    return df


def add_suspension_days(df, suspension_ratio=0.05):
    """
    模拟停牌日（成交量=0）
    suspension_ratio: 停牌日占比
    """
    df = df.copy()
    n_suspension = int(len(df) * suspension_ratio)
    suspension_indices = np.random.choice(df.index, size=n_suspension, replace=False)
    
    df.loc[suspension_indices, '成交量'] = 0
    df.loc[suspension_indices, '换手率'] = 0
    
    return df


def add_anomalies(df, anomaly_ratio=0.02):
    """
    添加异常价格波动
    anomaly_ratio: 异常日占比
    """
    df = df.copy()
    n_anomalies = int(len(df) * anomaly_ratio)
    anomaly_indices = np.random.choice(df.index, size=n_anomalies, replace=False)
    
    for idx in anomaly_indices:
        # 随机选择异常类型
        anomaly_type = np.random.choice(['limit_up', 'limit_down', 'spike'])
        base_price = df.loc[idx, '收盘价']
        
        if anomaly_type == 'limit_up':
            # 涨停（+10%）
            df.loc[idx, '收盘价'] = round(base_price * 1.10, 2)
            df.loc[idx, '最高价'] = round(base_price * 1.10, 2)
        elif anomaly_type == 'limit_down':
            # 跌停（-10%）
            df.loc[idx, '收盘价'] = round(base_price * 0.90, 2)
            df.loc[idx, '最低价'] = round(base_price * 0.90, 2)
        else:
            # 价格尖峰
            spike_factor = np.random.choice([1.15, 0.85])
            df.loc[idx, '收盘价'] = round(base_price * spike_factor, 2)
    
    return df


def clean_data(df):
    """
    数据清洗：处理停牌日和异常价格
    """
    df = df.copy()
    original_count = len(df)
    
    # 1. 处理停牌日（成交量=0）- 删除这些行
    df = df[df['成交量'] > 0].reset_index(drop=True)
    suspension_removed = original_count - len(df)
    
    # 2. 处理异常价格（使用3-sigma原则）
    # 计算价格变动率
    df['价格变动率'] = (df['收盘价'] - df['开盘价']) / df['开盘价']
    mean_change = df['价格变动率'].mean()
    std_change = df['价格变动率'].std()
    
    # 标记异常值（超过3个标准差）
    anomaly_mask = abs(df['价格变动率'] - mean_change) > 3 * std_change
    anomaly_count = anomaly_mask.sum()
    
    # 对异常值进行平滑处理（用前后均值替代）
    for idx in df[anomaly_mask].index:
        if idx > 0 and idx < len(df) - 1:
            df.loc[idx, '收盘价'] = round((df.loc[idx-1, '收盘价'] + df.loc[idx+1, '收盘价']) / 2, 2)
    
    # 删除临时列
    df = df.drop(columns=['价格变动率'])
    
    print(f"数据清洗完成:")
    print(f"  - 删除停牌日: {suspension_removed} 条")
    print(f"  - 处理异常价格: {anomaly_count} 条")
    print(f"  - 剩余数据: {len(df)} 条")
    
    return df


def calculate_statistics(df):
    """
    计算统计分析指标
    """
    df = df.copy()
    
    # 1. 计算每日对数收益率
    df['收益率'] = np.log(df['收盘价'] / df['收盘价'].shift(1))
    df['收益率'] = df['收益率'].fillna(0)
    
    # 2. 计算累计收益率
    df['累计收益率'] = df['收益率'].cumsum()
    
    # 3. 计算20日滚动波动率（标准差）
    df['波动率'] = df['收益率'].rolling(window=20).std()
    
    # 4. 计算20日移动平均线
    df['MA20'] = df['收盘价'].rolling(window=20).mean()
    
    # 5. 计算最高价/最低价与收盘价的相关性
    corr_high_close = df['最高价'].corr(df['收盘价'])
    corr_low_close = df['最低价'].corr(df['收盘价'])
    
    # 6. 统计上涨/下跌天数占比
    up_days = (df['收益率'] > 0).sum()
    down_days = (df['收益率'] < 0).sum()
    flat_days = (df['收益率'] == 0).sum()
    total_days = len(df)
    
    up_ratio = up_days / total_days * 100
    down_ratio = down_days / total_days * 100
    flat_ratio = flat_days / total_days * 100
    
    # 7. 其他统计指标
    total_return = (df['收盘价'].iloc[-1] / df['收盘价'].iloc[0] - 1) * 100
    annualized_return = (df['收盘价'].iloc[-1] / df['收盘价'].iloc[0]) ** (252 / total_days) - 1
    annualized_volatility = df['收益率'].std() * np.sqrt(252)
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else 0
    max_drawdown = ((df['收盘价'] / df['收盘价'].cummax()) - 1).min() * 100
    
    stats_summary = {
        'corr_high_close': corr_high_close,
        'corr_low_close': corr_low_close,
        'up_days': up_days,
        'down_days': down_days,
        'flat_days': flat_days,
        'up_ratio': up_ratio,
        'down_ratio': down_ratio,
        'flat_ratio': flat_ratio,
        'total_return': total_return,
        'annualized_return': annualized_return * 100,
        'annualized_volatility': annualized_volatility * 100,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'avg_daily_return': df['收益率'].mean() * 100,
        'avg_volume': df['成交量'].mean()
    }
    
    return df, stats_summary


def print_statistics(stats_summary):
    """
    打印统计结果
    """
    print("\n" + "="*60)
    print("股票数据分析统计报告")
    print("="*60)
    
    print("\n【相关性分析】")
    print(f"  最高价与收盘价相关性: {stats_summary['corr_high_close']:.4f}")
    print(f"  最低价与收盘价相关性: {stats_summary['corr_low_close']:.4f}")
    
    print("\n【涨跌天数统计】")
    print(f"  上涨天数: {stats_summary['up_days']} ({stats_summary['up_ratio']:.2f}%)")
    print(f"  下跌天数: {stats_summary['down_days']} ({stats_summary['down_ratio']:.2f}%)")
    print(f"  平盘天数: {stats_summary['flat_days']} ({stats_summary['flat_ratio']:.2f}%)")
    
    print("\n【收益风险指标】")
    print(f"  总收益率: {stats_summary['total_return']:.2f}%")
    print(f"  年化收益率: {stats_summary['annualized_return']:.2f}%")
    print(f"  年化波动率: {stats_summary['annualized_volatility']:.2f}%")
    print(f"  夏普比率: {stats_summary['sharpe_ratio']:.4f}")
    print(f"  最大回撤: {stats_summary['max_drawdown']:.2f}%")
    print(f"  日均收益率: {stats_summary['avg_daily_return']:.4f}%")
    print(f"  平均成交量: {stats_summary['avg_volume']:,.0f}")
    print("="*60)


def plot_analysis(df, stats_summary):
    """
    绘制分析图表
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 收盘价+20日移动平均线双趋势图
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(df['日期'], df['收盘价'], label='收盘价', color='#1f77b4', linewidth=1.2)
    ax1.plot(df['日期'], df['MA20'], label='20日均线', color='orange', linewidth=1.5)
    ax1.set_title('股价走势与20日均线', fontsize=14, fontweight='bold')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('价格 (元)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # 2. 每日收益率柱状图（红涨绿跌）
    ax2 = plt.subplot(2, 2, 2)
    colors = ['#e74c3c' if r > 0 else '#27ae60' for r in df['收益率']]
    ax2.bar(df['日期'], df['收益率'] * 100, color=colors, width=1.5, alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_title('每日收益率分布 (%)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('收益率 (%)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    # 3. 收益率概率分布直方图（拟合正态曲线）
    ax3 = plt.subplot(2, 2, 3)
    returns_pct = df['收益率'] * 100
    returns_clean = returns_pct.dropna()
    
    # 绘制直方图
    n, bins, patches = ax3.hist(returns_clean, bins=50, density=True, 
                                 alpha=0.7, color='#3498db', edgecolor='white')
    
    # 拟合正态分布曲线
    mu, std = stats.norm.fit(returns_clean)
    xmin, xmax = ax3.get_xlim()
    x = np.linspace(xmin, xmax, 100)
    p = stats.norm.pdf(x, mu, std)
    ax3.plot(x, p, 'r-', linewidth=2, label=f'正态拟合 (μ={mu:.3f}, σ={std:.3f})')
    
    ax3.set_title('收益率概率分布', fontsize=14, fontweight='bold')
    ax3.set_xlabel('收益率 (%)')
    ax3.set_ylabel('概率密度')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 相关性矩阵热力图
    ax4 = plt.subplot(2, 2, 4)
    
    # 选择需要计算相关性的列
    corr_cols = ['开盘价', '收盘价', '最高价', '最低价', '成交量']
    corr_matrix = df[corr_cols].corr()
    
    # 绘制热力图
    im = ax4.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
    
    # 添加数值标签
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            text = ax4.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                           ha="center", va="center", color="black", fontsize=10)
    
    ax4.set_xticks(range(len(corr_cols)))
    ax4.set_yticks(range(len(corr_cols)))
    ax4.set_xticklabels(corr_cols, rotation=45, ha='right')
    ax4.set_yticklabels(corr_cols)
    ax4.set_title('价格与成交量相关性矩阵', fontsize=14, fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax4, shrink=0.8)
    cbar.set_label('相关系数', rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.savefig('stock_analysis.png', dpi=150, bbox_inches='tight')
    print("\n图表已保存至: stock_analysis.png")
    plt.show()


def main():
    """
    主函数
    """
    print("="*60)
    print("股票数据分析系统")
    print("="*60)
    
    # 1. 生成数据
    print("\n[1/4] 生成模拟股票数据...")
    df = generate_stock_data(n_days=500)
    print(f"  生成原始数据: {len(df)} 条")
    
    # 2. 添加停牌日和异常价格（模拟真实场景）
    print("\n[2/4] 添加停牌日和异常价格波动...")
    df = add_suspension_days(df, suspension_ratio=0.05)
    df = add_anomalies(df, anomaly_ratio=0.02)
    
    # 3. 数据清洗
    print("\n[3/4] 数据清洗...")
    df = clean_data(df)
    
    # 4. 统计分析
    print("\n[4/4] 计算统计指标...")
    df, stats_summary = calculate_statistics(df)
    
    # 打印统计结果
    print_statistics(stats_summary)
    
    # 保存数据到CSV
    df.to_csv('stock_data.csv', index=False, encoding='utf-8-sig')
    print("\n数据已保存至: stock_data.csv")
    
    # 显示部分数据
    print("\n【数据预览 - 前10行】")
    print(df[['日期', '开盘价', '收盘价', '最高价', '最低价', '成交量', '收益率']].head(10).to_string())
    
    # 5. 可视化
    print("\n生成可视化图表...")
    plot_analysis(df, stats_summary)
    
    print("\n分析完成!")
    return df, stats_summary


if __name__ == "__main__":
    df, stats = main()
