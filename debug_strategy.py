#!/usr/bin/env python3
"""
策略调试脚本
"""
import pandas as pd
import talib.abstract as ta

def debug_strategy():
    """调试策略逻辑"""
    
    # 读取数据
    data_file = "/Users/xielk/webdata/python/freqtrade/user_data/data/gate/futures/BTC_USDT_USDT-15m-futures.feather"
    df = pd.read_feather(data_file)
    
    print(f"数据形状: {df.shape}")
    print(f"时间范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算指标
    df['rsi'] = ta.RSI(df, timeperiod=14)
    
    # 计算斐波那契
    period = 20
    df['highest'] = df['high'].rolling(window=period).max()
    df['lowest'] = df['low'].rolling(window=period).min()
    df['price_range'] = df['highest'] - df['lowest']
    df['fib_0.618'] = df['highest'] - 0.618 * df['price_range']
    df['fib_0.382'] = df['highest'] - 0.382 * df['price_range']
    
    # 检查条件
    print(f"\n=== 条件检查 ===")
    
    # 基础条件
    base_cond = (df['volume'] > 0) & (df['price_range'] > 0) & (df['highest'].notna()) & (df['lowest'].notna())
    print(f"基础条件满足: {base_cond.sum()}")
    
    # RSI条件
    rsi_cond = (df['rsi'] < 60)
    print(f"RSI < 60: {rsi_cond.sum()}")
    
    # 斐波那契条件
    fib_cond = (
        (df['close'] <= df['fib_0.618'] * 1.15) & 
        (df['close'] >= df['fib_0.618'] * 0.85)
    )
    print(f"斐波那契0.618条件: {fib_cond.sum()}")
    
    # 综合条件
    total_cond = base_cond & rsi_cond & fib_cond
    print(f"综合买入条件: {total_cond.sum()}")
    
    if total_cond.sum() > 0:
        print(f"\n买入信号日期:")
        buy_dates = df[total_cond]['date']
        print(buy_dates.head(10).tolist())
    
    # 显示最近的数据
    print(f"\n=== 最近数据 ===")
    recent = df.tail(5)[['date', 'close', 'rsi', 'fib_0.618', 'fib_0.382']]
    print(recent)
    
    # 检查时间范围
    print(f"\n=== 时间范围检查 ===")
    target_start = pd.Timestamp('2025-08-09')
    target_end = pd.Timestamp('2025-09-09')
    
    data_start = df['date'].min()
    data_end = df['date'].max()
    
    print(f"目标时间范围: {target_start} 到 {target_end}")
    print(f"数据时间范围: {data_start} 到 {data_end}")
    print(f"时间范围匹配: {data_start <= target_start and data_end >= target_end}")

if __name__ == "__main__":
    debug_strategy()
