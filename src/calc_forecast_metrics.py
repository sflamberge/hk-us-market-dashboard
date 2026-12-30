#!/usr/bin/env python3
"""
Objective Forecast Metrics Pre-Calculator (src/calc_forecast_metrics.py)
------------------------------------------------------------------------
Fetches 60+ trading days of daily OHLCV via yfinance for HK/US indices,
pre-market futures/macro indicators, and all watchlist stocks, then computes
exact technical indicators (MA10/20/50, RSI-14, MACD, Volume Ratio, 20D H/L,
Unfilled Gaps, Psychological Round Levels, and strictly ordered S2<S1<P<R1<R2
candidate landmarks) to eliminate AI price hallucination.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("calc_forecast_metrics")

HKT = ZoneInfo("Asia/Hong_Kong")
ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
WATCHLIST_PATH = CONFIG_DIR / "watchlist.json"
METRICS_CACHE_PATH = DATA_DIR / "metrics_cache.json"

FETCH_TIMEOUT_SEC = 10

DEFAULT_WATCHLIST: Dict[str, List[Dict[str, Any]]] = {
    "hk": [
        {"symbol": "0700.HK", "name": "騰訊控股", "sector": "互聯網科技"},
        {"symbol": "9988.HK", "name": "阿里巴巴-W", "sector": "電商雲端"},
        {"symbol": "3690.HK", "name": "美團-W", "sector": "本地生活"},
        {"symbol": "1810.HK", "name": "小米集團-W", "sector": "智能硬件與汽車"},
        {"symbol": "992.HK", "name": "聯想集團", "sector": "AI PC 與伺服器", "fallbacks": ["0992.HK"]},
    ],
    "us": [
        {"symbol": "NVDA", "name": "NVIDIA", "sector": "AI 算力晶片"},
        {"symbol": "SKHY", "name": "SK Hynix", "sector": "HBM 儲存晶片", "fallbacks": ["000660.KS", "HXSCL"]},
        {"symbol": "MU", "name": "Micron Technology", "sector": "記憶體半導體"},
        {"symbol": "TSLA", "name": "Tesla", "sector": "電動車與自動駕駛"},
        {"symbol": "SPCX", "name": "SPAC ETF (SPCX)", "sector": "美股主題 ETF"},
    ],
}

MAJOR_INDICES: List[Dict[str, Any]] = [
    {"symbol": "^HSI", "name": "恒生指數", "market": "hk", "fallbacks": [], "decimals": 0},
    {"symbol": "^HSTECH", "name": "恒生科技指數", "market": "hk", "fallbacks": ["3033.HK"], "decimals": 2},
    {"symbol": "^GSPC", "name": "標普 500 指數", "market": "us", "fallbacks": [], "decimals": 2},
    {"symbol": "^NDX", "name": "納斯達克 100 指數", "market": "us", "fallbacks": [], "decimals": 2},
]

MACRO_BENCHMARKS: List[Dict[str, Any]] = [
    {"symbol": "ES=F", "name": "標普期貨", "market": "us", "unit": "pts", "decimals": 2},
    {"symbol": "NQ=F", "name": "納指期貨", "market": "us", "unit": "pts", "decimals": 2},
    {"symbol": "^VIX", "name": "VIX 恐慌指數", "market": "us", "unit": "", "decimals": 2},
    {"symbol": "^TNX", "name": "美國 10Y 債息", "market": "us", "unit": "%", "decimals": 3},
    {"symbol": "CNH=X", "name": "離岸人民幣 (USD/CNH)", "market": "hk", "fallbacks": ["USDCNH=X", "CNY=X"], "unit": "", "decimals": 4},
]


def ensure_watchlist() -> Dict[str, List[Dict[str, Any]]]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not WATCHLIST_PATH.exists():
        WATCHLIST_PATH.write_text(
            json.dumps(DEFAULT_WATCHLIST, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Created default watchlist at %s", WATCHLIST_PATH)
        return DEFAULT_WATCHLIST
    return json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    for col in ("Open", "High", "Low", "Close"):
        if col not in df.columns:
            return pd.DataFrame()
    clean = df.dropna(subset=["Close"]).copy()
    clean = clean[clean["Close"] > 0]
    return clean.sort_index()


def _auto_hk_fallbacks(symbol: str, explicit_fallbacks: List[str]) -> List[str]:
    candidates = [symbol]
    # Handle 3-digit HK tickers like 992.HK -> 0992.HK automatically
    if symbol.upper().endswith(".HK"):
        code = symbol[:-3]
        if code.isdigit() and len(code) < 4:
            padded = f"{code.zfill(4)}.HK"
            if padded not in candidates:
                candidates.append(padded)
    for fb in explicit_fallbacks:
        if fb not in candidates:
            candidates.append(fb)
    return candidates


def fetch_history(
    symbol: str,
    fallbacks: Optional[List[str]] = None,
    retries: int = 2,
) -> Tuple[Optional[str], pd.DataFrame]:
    import time

    candidates = _auto_hk_fallbacks(symbol, fallbacks or [])
    for sym in candidates:
        for attempt in range(1, retries + 1):
            try:
                df = yf.Ticker(sym).history(
                    period="6mo",
                    interval="1d",
                    auto_adjust=False,
                    timeout=FETCH_TIMEOUT_SEC,
                )
                clean = _normalize_df(df)
                if len(clean) >= 20:
                    return sym, clean.tail(80)
                logger.warning("Symbol %s attempt %d/%d returned only %d rows.", sym, attempt, retries, len(clean))
            except Exception as exc:
                logger.warning("Error fetching %s attempt %d/%d: %s", sym, attempt, retries, exc)
            if attempt < retries:
                time.sleep(1.2)
    return None, pd.DataFrame()


def compute_rsi14(closes: pd.Series) -> float:
    if len(closes) < 15:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    lg = float(avg_gain.iloc[-1])
    ll = float(avg_loss.iloc[-1])
    if ll == 0.0:
        return 100.0 if lg > 0 else 50.0
    return round(float(100.0 - 100.0 / (1.0 + lg / ll)), 2)


def compute_macd(closes: pd.Series) -> Dict[str, Any]:
    if len(closes) < 30:
        return {"dif": 0.0, "dea": 0.0, "histogram": 0.0, "prev_histogram": 0.0, "state": "數據不足"}
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = (dif - dea) * 2.0

    d_now, e_now, h_now = float(dif.iloc[-1]), float(dea.iloc[-1]), float(hist.iloc[-1])
    d_prev, e_prev, h_prev = float(dif.iloc[-2]), float(dea.iloc[-2]), float(hist.iloc[-2])

    if d_prev <= e_prev and d_now > e_now:
        state = "剛現多頭金叉"
    elif d_prev >= e_prev and d_now < e_now:
        state = "剛現空頭死叉"
    elif h_now >= 0 and h_now >= h_prev:
        state = "紅柱放大（多頭動能增強）"
    elif h_now >= 0:
        state = "紅柱收斂（多頭動能放緩）"
    elif h_now < 0 and h_now > h_prev:
        state = "綠柱收窄（空頭壓力減弱）"
    else:
        state = "綠柱擴大（空頭動能加劇）"

    return {
        "dif": round(d_now, 3),
        "dea": round(e_now, 3),
        "histogram": round(h_now, 3),
        "prev_histogram": round(h_prev, 3),
        "state": state,
    }


def compute_atr14(df: pd.DataFrame) -> float:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=5).mean().iloc[-1]
    return float(atr) if pd.notna(atr) else float(close.iloc[-1] * 0.02)


def detect_unfilled_gaps(df: pd.DataFrame, decimals: int, lookback: int = 30) -> List[Dict[str, Any]]:
    """Detect unfilled daily price gaps over the recent `lookback` trading days."""
    sub = df.tail(lookback + 1)
    if len(sub) < 3:
        return []

    highs = sub["High"].astype(float).values
    lows = sub["Low"].astype(float).values
    dates = [idx.strftime("%Y-%m-%d") for idx in sub.index]
    gaps: List[Dict[str, Any]] = []

    for i in range(1, len(sub)):
        # Upward gap (potential support below current price)
        if lows[i] > highs[i - 1] * 1.002:
            subsequent_min = float(np.min(lows[i:]))
            if subsequent_min > highs[i - 1]:
                gaps.append(
                    {
                        "type": "up_gap",
                        "label": "未補向上裂口（支撐帶）",
                        "date": dates[i],
                        "lower": round(float(highs[i - 1]), decimals),
                        "upper": round(float(subsequent_min), decimals),
                    }
                )
        # Downward gap (potential resistance above current price)
        elif highs[i] < lows[i - 1] * 0.998:
            subsequent_max = float(np.max(highs[i:]))
            if subsequent_max < lows[i - 1]:
                gaps.append(
                    {
                        "type": "down_gap",
                        "label": "未補向下裂口（阻力帶）",
                        "date": dates[i],
                        "lower": round(float(subsequent_max), decimals),
                        "upper": round(float(lows[i - 1]), decimals),
                    }
                )

    # Keep up to 3 most recent unfilled gaps
    return gaps[-3:]


def compute_psychological_levels(price: float, decimals: int) -> Dict[str, Any]:
    """Compute objective nearest round psychological levels below & above price."""
    if price >= 10000:
        step = 500.0
    elif price >= 3000:
        step = 100.0
    elif price >= 1000:
        step = 50.0
    elif price >= 200:
        step = 10.0
    elif price >= 50:
        step = 5.0
    elif price >= 10:
        step = 1.0
    else:
        step = 0.5

    below_1 = math.floor((price * 0.998) / step) * step
    if below_1 >= price:
        below_1 -= step
    below_2 = max(step * 0.1, below_1 - step)

    above_1 = math.ceil((price * 1.002) / step) * step
    if above_1 <= price:
        above_1 += step
    above_2 = above_1 + step

    return {
        "step": step,
        "below": [round(below_1, decimals), round(below_2, decimals)],
        "above": [round(above_1, decimals), round(above_2, decimals)],
    }


def _round_level(val: float, decimals: int) -> float:
    return round(float(val), decimals)


def build_candidate_levels(
    price: float,
    ma10: float,
    ma20: float,
    ma50: float,
    high_10d: float,
    low_10d: float,
    high_20d: float,
    low_20d: float,
    atr14: float,
    gaps: List[Dict[str, Any]],
    psych: Dict[str, Any],
    decimals: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Build strictly ordered objective landmarks: S2 < S1 < price < R1 < R2.
    Every level is anchored to real moving averages, swing highs/lows,
    unfilled gaps, psychological round levels, or ATR envelopes.
    """
    min_sep = max(atr14 * 0.45, price * 0.008)
    supports: List[Tuple[float, str]] = []
    resistances: List[Tuple[float, str]] = []

    raw_landmarks = [
        (ma10, f"MA10 均線 ({_round_level(ma10, decimals)})"),
        (ma20, f"MA20 月線 ({_round_level(ma20, decimals)})"),
        (ma50, f"MA50 季線 ({_round_level(ma50, decimals)})"),
        (low_10d, f"近 10 日低位 ({_round_level(low_10d, decimals)})"),
        (low_20d, f"近 20 日波段低點 ({_round_level(low_20d, decimals)})"),
        (high_10d, f"近 10 日高位 ({_round_level(high_10d, decimals)})"),
        (high_20d, f"近 20 日波段高點 ({_round_level(high_20d, decimals)})"),
    ]

    for g in gaps:
        if g["type"] == "up_gap":
            raw_landmarks.append((g["upper"], f"{g['date']} 未補裂口上沿"))
            raw_landmarks.append((g["lower"], f"{g['date']} 未補裂口下沿"))
        else:
            raw_landmarks.append((g["lower"], f"{g['date']} 向下裂口下沿"))
            raw_landmarks.append((g["upper"], f"{g['date']} 向下裂口上沿"))

    for lvl in psych["below"]:
        raw_landmarks.append((lvl, f"心理整數關口 ({_round_level(lvl, decimals)})"))
    for lvl in psych["above"]:
        raw_landmarks.append((lvl, f"心理整數關口 ({_round_level(lvl, decimals)})"))

    for val, reason in raw_landmarks:
        if val <= 0 or math.isnan(val):
            continue
        if val < price - min_sep * 0.5:
            supports.append((val, reason))
        elif val > price + min_sep * 0.5:
            resistances.append((val, reason))

    # Sort supports descending (closest to price first), resistances ascending
    supports.sort(key=lambda x: x[0], reverse=True)
    resistances.sort(key=lambda x: x[0])

    # Pick S1 (closest meaningful support) and S2 (deeper support separated by min_sep)
    if supports:
        s1_val, s1_reason = supports[0]
    else:
        s1_val = price - max(atr14 * 1.1, price * 0.02)
        s1_reason = "1.1x ATR14 動態支撐測算"

    s2_choice = next((x for x in supports if x[0] <= s1_val - min_sep), None)
    if s2_choice:
        s2_val, s2_reason = s2_choice
    else:
        s2_val = s1_val - max(atr14 * 1.3, price * 0.025)
        s2_reason = "2.4x ATR14 深層緩衝支撐"

    # Pick R1 (closest meaningful resistance) and R2 (higher resistance separated by min_sep)
    if resistances:
        r1_val, r1_reason = resistances[0]
    else:
        r1_val = price + max(atr14 * 1.1, price * 0.02)
        r1_reason = "1.1x ATR14 動態阻力測算"

    r2_choice = next((x for x in resistances if x[0] >= r1_val + min_sep), None)
    if r2_choice:
        r2_val, r2_reason = r2_choice
    else:
        r2_val = r1_val + max(atr14 * 1.3, price * 0.025)
        r2_reason = "2.4x ATR14 延伸阻力測算"

    # Final strict ordering guard after rounding
    p_r = _round_level(price, decimals)
    s1_r = _round_level(s1_val, decimals)
    s2_r = _round_level(s2_val, decimals)
    r1_r = _round_level(r1_val, decimals)
    r2_r = _round_level(r2_val, decimals)
    eps = 10 ** (-decimals) if decimals > 0 else 1.0

    if s1_r >= p_r:
        s1_r = _round_level(p_r - max(eps * 2, p_r * 0.015), decimals)
    if s2_r >= s1_r:
        s2_r = _round_level(s1_r - max(eps * 2, p_r * 0.02), decimals)
    if r1_r <= p_r:
        r1_r = _round_level(p_r + max(eps * 2, p_r * 0.015), decimals)
    if r2_r <= r1_r:
        r2_r = _round_level(r1_r + max(eps * 2, p_r * 0.02), decimals)

    return {
        "s2": {"price": s2_r, "reason": s2_reason},
        "s1": {"price": s1_r, "reason": s1_reason},
        "r1": {"price": r1_r, "reason": r1_reason},
        "r2": {"price": r2_r, "reason": r2_reason},
    }


def compute_asset_metrics(
    meta: Dict[str, Any],
    df: pd.DataFrame,
    resolved_symbol: str,
) -> Dict[str, Any]:
    closes = df["Close"].astype(float)
    highs = df["High"].astype(float)
    lows = df["Low"].astype(float)
    volumes = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(dtype=float)

    close = float(closes.iloc[-1])
    decimals = meta.get("decimals")
    if decimals is None:
        decimals = 0 if close >= 10000 else 2

    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else close
    chg_1d = round(((close / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0
    chg_5d = round(((close / float(closes.iloc[-6])) - 1.0) * 100.0, 2) if len(closes) >= 6 else None
    chg_20d = round(((close / float(closes.iloc[-21])) - 1.0) * 100.0, 2) if len(closes) >= 21 else None

    ma10 = float(closes.tail(10).mean())
    ma20 = float(closes.tail(20).mean())
    ma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else float(closes.mean())
    rsi14 = compute_rsi14(closes)
    macd = compute_macd(closes)
    atr14 = compute_atr14(df)

    high_10d = float(highs.tail(10).max())
    low_10d = float(lows.tail(10).min())
    high_20d = float(highs.tail(20).max())
    low_20d = float(lows.tail(20).min())
    span_20d = max(high_20d - low_20d, 1e-6)
    range_pos_20d = round(float(np.clip((close - low_20d) / span_20d * 100.0, 0.0, 100.0)), 1)

    vol_ratio: Optional[float] = None
    last_vol = float(volumes.iloc[-1]) if len(volumes) > 0 and pd.notna(volumes.iloc[-1]) else 0.0
    if len(volumes) >= 5 and last_vol > 0:
        avg_vol_20 = float(volumes.tail(21).iloc[:-1].mean()) if len(volumes) >= 21 else float(volumes.mean())
        if avg_vol_20 > 0:
            vol_ratio = round(last_vol / avg_vol_20, 2)

    gaps = detect_unfilled_gaps(df, decimals)
    psych = compute_psychological_levels(close, decimals)
    candidate_levels = build_candidate_levels(
        price=close,
        ma10=ma10,
        ma20=ma20,
        ma50=ma50,
        high_10d=high_10d,
        low_10d=low_10d,
        high_20d=high_20d,
        low_20d=low_20d,
        atr14=atr14,
        gaps=gaps,
        psych=psych,
        decimals=decimals,
    )

    # Trend structure summary
    if close > ma10 > ma20 > ma50:
        ma_structure = "標準多頭排列 (現價 > MA10 > MA20 > MA50)"
    elif close > ma20 and close > ma50:
        ma_structure = "站穩月季線上方（偏多結構）"
    elif close < ma10 < ma20 < ma50:
        ma_structure = "標準空頭排列 (現價 < MA10 < MA20 < MA50)"
    elif close < ma20 and close < ma50:
        ma_structure = "承壓月季線下方（偏弱結構）"
    else:
        ma_structure = "均線交織震盪"

    return {
        "symbol": meta["symbol"],
        "resolved_symbol": resolved_symbol,
        "fallback_used": resolved_symbol != meta["symbol"],
        "name": meta["name"],
        "market": meta.get("market", ""),
        "sector": meta.get("sector", ""),
        "unit": meta.get("unit", ""),
        "decimals": decimals,
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "current_price": _round_level(close, decimals),
        "prev_close": _round_level(prev_close, decimals),
        "change_pct_1d": chg_1d,
        "change_pct_5d": chg_5d,
        "change_pct_20d": chg_20d,
        "ma10": _round_level(ma10, decimals),
        "ma20": _round_level(ma20, decimals),
        "ma50": _round_level(ma50, decimals),
        "ma_structure": ma_structure,
        "rsi14": rsi14,
        "macd": macd,
        "volume_ratio": vol_ratio,
        "atr14": _round_level(atr14, decimals),
        "high_20d": _round_level(high_20d, decimals),
        "low_20d": _round_level(low_20d, decimals),
        "range_pos_20d_pct": range_pos_20d,
        "unfilled_gaps": gaps,
        "psychological_levels": psych,
        "candidate_levels": candidate_levels,
    }


def run_metrics_calculation(market_scope: str = "all") -> Dict[str, Any]:
    watchlist = ensure_watchlist()
    now_hkt = datetime.now(HKT)

    # Load existing cache to preserve untouched market when scope is hk or us
    existing: Dict[str, Any] = {}
    if market_scope != "all" and METRICS_CACHE_PATH.exists():
        try:
            existing = json.loads(METRICS_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    def _should_fetch(mkt: str) -> bool:
        return market_scope == "all" or market_scope == mkt

    # 1. Macro & pre-market futures
    existing_macro = {m["symbol"]: m for m in existing.get("macro", [])}
    macro_out: List[Dict[str, Any]] = []
    for meta in MACRO_BENCHMARKS:
        if _should_fetch(meta["market"]) or meta["symbol"] not in existing_macro:
            resolved, df = fetch_history(meta["symbol"], meta.get("fallbacks"))
            if not df.empty and resolved:
                item = compute_asset_metrics(meta, df, resolved)
                macro_out.append(item)
                logger.info("Macro %-8s (%s): %s (%+.2f%%)", meta["symbol"], resolved, item["current_price"], item["change_pct_1d"])
            elif meta["symbol"] in existing_macro:
                macro_out.append(existing_macro[meta["symbol"]])
        else:
            macro_out.append(existing_macro[meta["symbol"]])

    # 2. Major 4 indices
    existing_idx = {m["symbol"]: m for m in existing.get("indices", [])}
    indices_out: List[Dict[str, Any]] = []
    for meta in MAJOR_INDICES:
        if _should_fetch(meta["market"]) or meta["symbol"] not in existing_idx:
            resolved, df = fetch_history(meta["symbol"], meta.get("fallbacks"))
            if not df.empty and resolved:
                item = compute_asset_metrics(meta, df, resolved)
                indices_out.append(item)
                logger.info("Index %-8s (%s): %s (%+.2f%%) RSI=%.1f", meta["symbol"], resolved, item["current_price"], item["change_pct_1d"], item["rsi14"])
            elif meta["symbol"] in existing_idx:
                indices_out.append(existing_idx[meta["symbol"]])
        else:
            indices_out.append(existing_idx[meta["symbol"]])

    # 3. Watchlist stocks (HK + US)
    existing_stocks = {m["symbol"]: m for m in existing.get("stocks", [])}
    stocks_out: List[Dict[str, Any]] = []
    for mkt in ("hk", "us"):
        for entry in watchlist.get(mkt, []):
            meta = {**entry, "market": mkt}
            if _should_fetch(mkt) or meta["symbol"] not in existing_stocks:
                resolved, df = fetch_history(meta["symbol"], meta.get("fallbacks"))
                if not df.empty and resolved:
                    item = compute_asset_metrics(meta, df, resolved)
                    stocks_out.append(item)
                    logger.info(
                        "Stock %-8s (%s): %s (%+.2f%%) RSI=%.1f VolR=%s",
                        meta["symbol"],
                        resolved,
                        item["current_price"],
                        item["change_pct_1d"],
                        item["rsi14"],
                        item["volume_ratio"],
                    )
                elif meta["symbol"] in existing_stocks:
                    stocks_out.append(existing_stocks[meta["symbol"]])
                else:
                    logger.warning("Skipping stock %s: no Yahoo Finance data found.", meta["symbol"])
            else:
                stocks_out.append(existing_stocks[meta["symbol"]])

    payload = {
        "schema_version": "1.0",
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "updated_at_iso": now_hkt.isoformat(),
        "market_scope": market_scope,
        "macro": macro_out,
        "indices": indices_out,
        "stocks": stocks_out,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_CACHE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Wrote %s | macro=%d | indices=%d | stocks=%d",
        METRICS_CACHE_PATH,
        len(macro_out),
        len(indices_out),
        len(stocks_out),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-calculate HK/US technical metrics for AI forecast.")
    parser.add_argument(
        "--market",
        choices=["all", "hk", "us"],
        default=os.environ.get("MARKET_SCOPE", "all").lower() or "all",
        help="Market scope to refresh (all, hk, us).",
    )
    args = parser.parse_args()
    run_metrics_calculation(args.market)


if __name__ == "__main__":
    main()
