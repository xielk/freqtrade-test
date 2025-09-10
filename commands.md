# AdvancedFibonacciStrategy 修复版执行命令

## 问题修复说明
原策略中使用了5分钟作为informative timeframe，但策略主timeframe是15分钟，这违反了Freqtrade的规则。
已修复为使用1小时、4小时和8小时作为informative timeframes。

## 1. 数据下载命令（修复版）

### 下载多时间框架数据
```bash
freqtrade download-data \
    --exchange gate \
    --pairs BTC/USDT:USDT ETH/USDT:USDT DOGE/USDT:USDT LTC/USDT:USDT \
    --timeframes 15m 1h 4h 8h \
    --trading-mode futures \
    --days 30
```

### 下载完整数据集
```bash
freqtrade download-data \
    --exchange gate \
    --pairs BTC/USDT:USDT ETH/USDT:USDT DOGE/USDT:USDT LTC/USDT:USDT \
    --timeframes 15m 1h 4h 8h \
    --trading-mode futures \
    --days 60
```

## 2. 回测命令

### 基础回测
```bash
freqtrade backtesting \
    --strategy AdvancedFibonacciStrategy \
    --timerange 20250809-20250909 \
    --config user_data/config.json
```

### 详细回测
```bash
freqtrade backtesting \
    --strategy AdvancedFibonacciStrategy \
    --timerange 20250809-20250909 \
    --config user_data/config.json \
    --export trades \
    --export-filename user_data/backtest_results/advanced_fib_backtest
```

## 3. 超参数优化命令

### 基础超参数优化
```bash
freqtrade hyperopt \
    --strategy AdvancedFibonacciStrategy \
    --hyperopt-loss SharpeHyperOptLoss \
    --epochs 100 \
    --spaces buy sell \
    --timerange 20250809-20250909 \
    --config user_data/config.json
```

### 完整超参数优化
```bash
freqtrade hyperopt \
    --strategy AdvancedFibonacciStrategy \
    --hyperopt-loss SharpeHyperOptLoss \
    --epochs 300 \
    --spaces buy sell \
    --timerange 20250809-20250909 \
    --config user_data/config.json \
    --jobs 4
```

## 4. 策略验证命令

### 验证策略语法
```bash
freqtrade list-strategies --strategy-path user_data/strategies/
```

### 验证配置文件
```bash
freqtrade validate-config --config user_data/config.json
```

## 5. 快速测试命令

### 一键测试流程
```bash
# 下载数据
freqtrade download-data --exchange gate --pairs BTC/USDT:USDT ETH/USDT:USDT --timeframes 15m 1h 4h 8h --trading-mode futures --days 30

# 运行回测
freqtrade backtesting --strategy AdvancedFibonacciStrategy --timerange 20250809-20250909 --config user_data/config.json
```

## 6. 策略分析命令

### 生成交易图表
```bash
freqtrade plot-dataframe \
    --strategy AdvancedFibonacciStrategy \
    --pairs BTC/USDT:USDT \
    --timerange 20250809-20250909 \
    --indicators1 fib_0.618,fib_0.382,fib_0.5 \
    --indicators2 rsi,volume_ratio
```

### 分析交易结果
```bash
freqtrade backtesting-analysis \
    --analysis-groups 0 1 2 \
    --enter-reason-list fib_support \
    --exit-reason-list fib_resistance_exit rsi_extreme_exit
```

## 修复的主要变化

1. **Informative Timeframes**: 
   - 从 5m 改为 1h, 4h, 8h
   - 符合Freqtrade规则（informative timeframe >= strategy timeframe）

2. **多时间框架分析**:
   - 1小时：短期趋势确认
   - 4小时：长期趋势分析
   - 8小时：资金费率分析

3. **策略逻辑优化**:
   - 保持原有的斐波那契分析逻辑
   - 增强多时间框架确认
   - 改进风险控制

## 使用建议

1. **首次使用**: 先运行基础回测验证策略
2. **参数优化**: 使用hyperopt命令优化参数
3. **实盘测试**: 在模拟环境中充分测试
4. **监控调整**: 根据市场变化调整参数

现在策略应该可以正常运行了！
