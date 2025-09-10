#!/usr/bin/env python3
"""
数据检查脚本 - 检查Freqtrade数据文件
"""
import pandas as pd
import os
from pathlib import Path

def check_data_files():
    """检查数据文件"""
    data_dir = Path("/Users/xielk/webdata/python/freqtrade/user_data/data/gate/futures")
    
    # 检查BTC数据文件
    btc_files = [
        "BTC_USDT_USDT-15m-futures.feather",
        "BTC_USDT_USDT-1h-futures.feather", 
        "BTC_USDT_USDT-4h-futures.feather",
        "BTC_USDT_USDT-8h-futures.feather"
    ]
    
    print("=== 数据文件检查 ===")
    for file in btc_files:
        file_path = data_dir / file
        if file_path.exists():
            try:
                df = pd.read_feather(file_path)
                print(f"\n{file}:")
                print(f"  行数: {len(df)}")
                print(f"  列数: {len(df.columns)}")
                print(f"  列名: {list(df.columns)}")
                print(f"  时间范围: {df.index[0] if len(df) > 0 else 'N/A'} 到 {df.index[-1] if len(df) > 0 else 'N/A'}")
                if len(df) > 0:
                    print(f"  最新数据: {df.iloc[-1].to_dict()}")
            except Exception as e:
                print(f"  错误: {e}")
        else:
            print(f"{file}: 文件不存在")

def check_strategy_indicators():
    """检查策略指标计算"""
    print("\n=== 策略指标检查 ===")
    
    # 读取BTC 15分钟数据
    data_file = "/Users/xielk/webdata/python/freqtrade/user_data/data/gate/futures/BTC_USDT_USDT-15m-futures.feather"
    
    try:
        df = pd.read_feather(data_file)
        print(f"原始数据形状: {df.shape}")
        print(f"原始数据列: {list(df.columns)}")
        
        # 检查数据质量
        print(f"\n数据质量检查:")
        print(f"  空值数量: {df.isnull().sum().sum()}")
        print(f"  价格范围: {df['close'].min():.2f} - {df['close'].max():.2f}")
        print(f"  成交量范围: {df['volume'].min():.2f} - {df['volume'].max():.2f}")
        
        # 计算基础指标
        import talib.abstract as ta
        
        # RSI
        df['rsi'] = ta.RSI(df, timeperiod=14)
        
        # 斐波那契
        period = 30
        df['highest'] = df['high'].rolling(window=period).max()
        df['lowest'] = df['low'].rolling(window=period).min()
        df['price_range'] = df['highest'] - df['lowest']
        df['fib_0.618'] = df['highest'] - 0.618 * df['price_range']
        df['fib_0.382'] = df['highest'] - 0.382 * df['price_range']
        
        # EMA
        df['ema_20'] = ta.EMA(df, timeperiod=20)
        
        print(f"\n指标计算后:")
        print(f"  数据形状: {df.shape}")
        print(f"  RSI范围: {df['rsi'].min():.2f} - {df['rsi'].max():.2f}")
        print(f"  斐波那契0.618范围: {df['fib_0.618'].min():.2f} - {df['fib_0.618'].max():.2f}")
        
        # 检查交易条件
        tolerance = 0.10
        rsi_oversold = 45
        
        # 买入条件
        buy_conditions = (
            (df['volume'] > 0) &
            (df['price_range'] > 0) &
            (df['highest'].notna()) &
            (df['lowest'].notna()) &
            (
                ((df['close'] <= df['fib_0.618'] * (1 + tolerance)) & 
                 (df['close'] >= df['fib_0.618'] * (1 - tolerance))) |
                ((df['close'] <= df['fib_0.786'] * (1 + tolerance)) & 
                 (df['close'] >= df['fib_0.786'] * (1 - tolerance)))
            ) &
            (df['rsi'] <= rsi_oversold) &
            (df['close'] > df['ema_20'])
        )
        
        buy_signals = buy_conditions.sum()
        print(f"\n交易信号检查:")
        print(f"  买入信号数量: {buy_signals}")
        
        if buy_signals > 0:
            buy_dates = df[buy_conditions].index
            print(f"  买入信号日期: {buy_dates[:5].tolist()}")
        
        # 显示最近的数据
        print(f"\n最近5条数据:")
        print(df[['close', 'rsi', 'fib_0.618', 'ema_20']].tail())
        
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    check_data_files()
    check_strategy_indicators()
