import pandas as pd

# 检查BTC 15分钟数据
data_file = "/Users/xielk/webdata/python/freqtrade/user_data/data/gate/futures/BTC_USDT_USDT-15m-futures.feather"

try:
    df = pd.read_feather(data_file)
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")
    print(f"最新数据:")
    print(df.tail(3))
    
    # 检查数据质量
    print(f"\n数据质量:")
    print(f"空值: {df.isnull().sum()}")
    print(f"价格范围: {df['close'].min():.2f} - {df['close'].max():.2f}")
    
except Exception as e:
    print(f"错误: {e}")
