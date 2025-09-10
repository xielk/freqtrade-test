# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these imports ---
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from pandas import DataFrame
from typing import Dict, Optional, Union, Tuple

from freqtrade.strategy import (
    IStrategy,
    Trade,
    Order,
    PairLocks,
    informative,  # @informative decorator
    # Hyperopt Parameters
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
    RealParameter,
    # timeframe helpers
    timeframe_to_minutes,
    timeframe_to_next_date,
    timeframe_to_prev_date,
    # Strategy helper functions
    merge_informative_pair,
    stoploss_from_absolute,
    stoploss_from_open,
    AnnotationType,
)

# --------------------------------
# Add your lib to import here
import talib.abstract as ta
from technical import qtpylib


class SimpleTestFibonacci(IStrategy):
    """
    简单测试斐波那契策略 - 基于数据检查结果优化
    """
    
    # Strategy interface version
    INTERFACE_VERSION = 3

    # 策略时间框架
    timeframe = "15m"

    # 是否支持做空
    can_short: bool = False

    # 最小ROI设置
    minimal_roi = {
        "0": 0.01
    }

    # 止损设置
    stoploss = -0.10

    # 只处理新K线
    process_only_new_candles = True

    # 策略参数
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # 策略启动所需的K线数量
    startup_candle_count: int = 50

    # 订单类型
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False
    }

    # 订单时间
    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC"
    }

    def informative_pairs(self):
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        计算基础指标
        """
        # 计算RSI
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        
        # 计算斐波那契 - 使用更短的周期
        period = 20
        dataframe["highest"] = dataframe["high"].rolling(window=period).max()
        dataframe["lowest"] = dataframe["low"].rolling(window=period).min()
        dataframe["price_range"] = dataframe["highest"] - dataframe["lowest"]
        
        # 计算斐波那契水平
        dataframe["fib_0.618"] = dataframe["highest"] - 0.618 * dataframe["price_range"]
        dataframe["fib_0.382"] = dataframe["highest"] - 0.382 * dataframe["price_range"]
        dataframe["fib_0.5"] = dataframe["highest"] - 0.5 * dataframe["price_range"]
        
        # 计算EMA
        dataframe["ema_20"] = ta.EMA(dataframe, timeperiod=20)
        
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        极简买入信号 - 基于实际数据调整
        """
        # 极宽松的条件
        dataframe.loc[
            (
                # 价格接近斐波那契位（大容忍度）
                (
                    (dataframe["close"] <= dataframe["fib_0.618"] * 1.15) & 
                    (dataframe["close"] >= dataframe["fib_0.618"] * 0.85)
                ) &
                # RSI不太高（基于实际RSI范围16-87）
                (dataframe["rsi"] < 70) &
                # 有成交量
                (dataframe["volume"] > 0) &
                # 有价格区间
                (dataframe["price_range"] > 0) &
                # 确保指标已计算
                (dataframe["fib_0.618"].notna())
            ),
            "enter_long"
        ] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        极简卖出信号 - 基于实际数据调整
        """
        # 极宽松的条件
        dataframe.loc[
            (
                # 价格接近斐波那契位（大容忍度）
                (
                    (dataframe["close"] >= dataframe["fib_0.382"] * 0.85) & 
                    (dataframe["close"] <= dataframe["fib_0.382"] * 1.15)
                ) &
                # RSI不太低（基于实际RSI范围16-87）
                (dataframe["rsi"] > 30) &
                # 有成交量
                (dataframe["volume"] > 0) &
                # 有价格区间
                (dataframe["price_range"] > 0) &
                # 确保指标已计算
                (dataframe["fib_0.382"].notna())
            ),
            "exit_long"
        ] = 1

        return dataframe
