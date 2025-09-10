#!/usr/bin/env python3
"""
详细数据分析脚本 - 深入理解数据特征
"""
import pandas as pd
import numpy as np
import talib.abstract as ta
from pathlib import Path

def analyze_data_detailed():
    """详细分析数据特征"""
    data_file = "/Users/xielk/webdata/python/freqtrade/user_data/data/gate/futures/DOGE_USDT_USDT-15m-futures.feather"
    
    try:
        # 读取数据
        df = pd.read_feather(data_file)
        print(f"=== 数据基本信息 ===")
        print(f"数据形状: {df.shape}")
        print(f"时间范围: {df['date'].min()} 到 {df['date'].max()}")
        print(f"数据列: {list(df.columns)}")
        
        # 设置日期为索引
        df.set_index('date', inplace=True)
        
        print(f"\n=== 价格分析 ===")
        print(f"价格范围: {df['close'].min():.2f} - {df['close'].max():.2f}")
        print(f"价格波动: {df['close'].std():.2f}")
        print(f"平均价格: {df['close'].mean():.2f}")
        
        # 计算价格变化
        df['price_change'] = df['close'].pct_change()
        df['price_change_abs'] = df['price_change'].abs()
        
        print(f"\n价格变化统计:")
        print(f"  平均变化: {df['price_change'].mean()*100:.3f}%")
        print(f"  最大涨幅: {df['price_change'].max()*100:.3f}%")
        print(f"  最大跌幅: {df['price_change'].min()*100:.3f}%")
        print(f"  变化标准差: {df['price_change'].std()*100:.3f}%")
        
        print(f"\n=== 成交量分析 ===")
        print(f"成交量范围: {df['volume'].min():.0f} - {df['volume'].max():.0f}")
        print(f"平均成交量: {df['volume'].mean():.0f}")
        print(f"成交量标准差: {df['volume'].std():.0f}")
        
        # 计算成交量比率
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        print(f"\n成交量比率统计:")
        print(f"  平均比率: {df['volume_ratio'].mean():.2f}")
        print(f"  比率范围: {df['volume_ratio'].min():.2f} - {df['volume_ratio'].max():.2f}")
        
        print(f"\n=== 技术指标分析 ===")
        
        # 计算RSI
        df['rsi'] = ta.RSI(df, timeperiod=14)
        print(f"RSI统计:")
        print(f"  RSI范围: {df['rsi'].min():.2f} - {df['rsi'].max():.2f}")
        print(f"  RSI平均: {df['rsi'].mean():.2f}")
        print(f"  RSI标准差: {df['rsi'].std():.2f}")
        
        # RSI分布
        rsi_oversold = (df['rsi'] < 30).sum()
        rsi_overbought = (df['rsi'] > 70).sum()
        rsi_normal = ((df['rsi'] >= 30) & (df['rsi'] <= 70)).sum()
        
        print(f"  RSI分布:")
        print(f"    超卖(<30): {rsi_oversold} ({rsi_oversold/len(df)*100:.1f}%)")
        print(f"    正常(30-70): {rsi_normal} ({rsi_normal/len(df)*100:.1f}%)")
        print(f"    超买(>70): {rsi_overbought} ({rsi_overbought/len(df)*100:.1f}%)")
        
        # 计算EMA
        df['ema_20'] = ta.EMA(df, timeperiod=20)
        df['ema_50'] = ta.EMA(df, timeperiod=50)
        
        # 价格与EMA关系
        above_ema20 = (df['close'] > df['ema_20']).sum()
        below_ema20 = (df['close'] < df['ema_20']).sum()
        
        print(f"\n价格与EMA20关系:")
        print(f"  价格在EMA20之上: {above_ema20} ({above_ema20/len(df)*100:.1f}%)")
        print(f"  价格在EMA20之下: {below_ema20} ({below_ema20/len(df)*100:.1f}%)")
        
        # 计算MACD
        macd = ta.MACD(df)
        df['macd'] = macd['macd']
        df['macdsignal'] = macd['macdsignal']
        df['macdhist'] = macd['macdhist']
        
        # MACD金叉死叉
        macd_golden = (df['macd'] > df['macdsignal']) & (df['macd'].shift(1) <= df['macdsignal'].shift(1))
        macd_death = (df['macd'] < df['macdsignal']) & (df['macd'].shift(1) >= df['macdsignal'].shift(1))
        
        print(f"\nMACD信号:")
        print(f"  金叉次数: {macd_golden.sum()}")
        print(f"  死叉次数: {macd_death.sum()}")
        
        print(f"\n=== 交易信号分析 ===")
        
        # 分析不同的交易条件
        conditions = {
            "基础条件": (df['volume'] > 0) & (df['rsi'].notna()),
            "RSI<60": (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 60),
            "RSI<50": (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 50),
            "RSI<40": (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 40),
            "RSI上升": (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] > df['rsi'].shift(1)),
            "价格>EMA20": (df['volume'] > 0) & (df['rsi'].notna()) & (df['close'] > df['ema_20']),
            "成交量>平均": (df['volume'] > 0) & (df['rsi'].notna()) & (df['volume_ratio'] > 1.0),
            "成交量>0.5倍": (df['volume'] > 0) & (df['rsi'].notna()) & (df['volume_ratio'] > 0.5),
        }
        
        for name, condition in conditions.items():
            count = condition.sum()
            percentage = count / len(df) * 100
            print(f"  {name}: {count} ({percentage:.1f}%)")
        
        # 组合条件分析
        print(f"\n组合条件分析:")
        combo1 = (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 60) & (df['rsi'] > df['rsi'].shift(1))
        combo2 = (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 50) & (df['rsi'] > df['rsi'].shift(1))
        combo3 = (df['volume'] > 0) & (df['rsi'].notna()) & (df['rsi'] < 60) & (df['rsi'] > df['rsi'].shift(1)) & (df['close'] > df['ema_20'] * 0.95)
        
        print(f"  RSI<60且上升: {combo1.sum()} ({combo1.sum()/len(df)*100:.1f}%)")
        print(f"  RSI<50且上升: {combo2.sum()} ({combo2.sum()/len(df)*100:.1f}%)")
        print(f"  RSI<60且上升且价格>EMA20*0.95: {combo3.sum()} ({combo3.sum()/len(df)*100:.1f}%)")
        
        # 显示最近的数据
        print(f"\n=== 最近数据样本 ===")
        recent_cols = ['close', 'rsi', 'ema_20', 'volume_ratio', 'price_change']
        print(df[recent_cols].tail(10))
        
        # 显示有信号的数据
        if combo3.sum() > 0:
            print(f"\n=== 交易信号样本 ===")
            signal_data = df[combo3][recent_cols].head(10)
            print(signal_data)
        
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    analyze_data_detailed()
