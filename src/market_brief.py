#!/usr/bin/env python3
"""
Market Brief Engine (src/market_brief.py)
-----------------------------------------
Fetches 60-trading-day daily OHLCV data for 8 cross-market assets via yfinance,
computes 1D / 5D / 20D performance rankings, calculates an objective 0-100 HSI
Daily Strength Score, links HSI S1-R1 spot boundaries from data/ai_forecast.json,
and writes data/market_brief.json for zero-latency static rendering.
"""

from __future__ import annotations

import json
import logging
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
logger = logging.getLogger("market_brief")

HKT = ZoneInfo("Asia/Hong_Kong")
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MARKET_BRIEF_PATH = DATA_DIR / "market_brief.json"
AI_FORECAST_PATH = DATA_DIR / "ai_forecast.json"

FETCH_TIMEOUT_SEC = 10
TARGET_TRADING_DAYS = 60

# 8 cross-market benchmark assets (strictly matching specification)
CROSS_MARKET_ASSETS: List[Dict[str, Any]] = [
    {
        "id": "HSI",
        "name": "恒指",
        "en_name": "Hang Seng Index",
        "category": "港股",
        "symbols": ["^HSI"],
        "decimals": 0,
    },
    {
        "id": "HSTECH",
        "name": "恒生科指",
        "en_name": "Hang Seng TECH",
        "category": "港股",
        "symbols": ["^HSTECH", "3033.HK"],
        "decimals": 2,
    },
    {
        "id": "SPX",
        "name": "標普 500",
        "en_name": "S&P 500",
        "category": "美股",
        "symbols": ["^GSPC"],
        "decimals": 2,
    },
    {
        "id": "IXIC",
        "name": "納斯達克綜合",
        "en_name": "Nasdaq Composite",
        "category": "美股",
        "symbols": ["^IXIC"],
        "decimals": 2,
    },
    {
        "id": "DJI",
        "name": "道瓊斯指數",
        "en_name": "Dow Jones",
        "category": "美股",
        "symbols": ["^DJI"],
        "decimals": 2,
    },
    {
        "id": "GOLD",
        "name": "黃金期貨",
        "en_name": "Gold Futures",
        "category": "商品",
        "symbols": ["GC=F"],
        "decimals": 2,
    },
    {
        "id": "WTI",
        "name": "WTI 原油期貨",
        "en_name": "WTI Crude Oil",
        "category": "商品",
        "symbols": ["CL=F"],
        "decimals": 2,
    },
    {
        "id": "BTC",
        "name": "比特幣",
        "en_name": "Bitcoin",
        "category": "加密",
        "symbols": ["BTC-USD"],
        "decimals": 0,
    },
]


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance DataFrame columns and drop incomplete close rows."""
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]

    required = ["Open", "High", "Low", "Close"]
    for col in required:
        if col not in df.columns:
            return pd.DataFrame()

    clean = df.dropna(subset=["Close"]).copy()
    clean = clean[clean["Close"] > 0]
    return clean.sort_index()


def fetch_daily_history(symbols: List[str], timeout: int = FETCH_TIMEOUT_SEC, retries: int = 2) -> Tuple[Optional[str], pd.DataFrame]:
    """Fetch recent ~60 trading days of daily OHLCV with retry and fallback tickers."""
    import time

    for sym in symbols:
        for attempt in range(1, retries + 1):
            try:
                ticker = yf.Ticker(sym)
                df = ticker.history(period="6mo", interval="1d", auto_adjust=False, timeout=timeout)
                clean = _normalize_ohlcv(df)
                if len(clean) >= 22:
                    return sym, clean.tail(max(TARGET_TRADING_DAYS, 70))
                logger.warning(
                    "Ticker %s attempt %d/%d returned insufficient rows (%d).",
                    sym,
                    attempt,
                    retries,
                    len(clean),
                )
            except Exception as exc:
                logger.warning("Failed fetching %s attempt %d/%d (timeout=%ds): %s", sym, attempt, retries, timeout, exc)
            if attempt < retries:
                time.sleep(1.2)
    return None, pd.DataFrame()


def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    """Compute Wilder's 14-day RSI."""
    if len(closes) < period + 1:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    last_gain = float(avg_gain.iloc[-1])
    last_loss = float(avg_loss.iloc[-1])
    if last_loss == 0.0:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def compute_macd(closes: pd.Series) -> Tuple[float, float, float, float]:
    """Compute MACD(12, 26, 9): returns (dif, dea, hist, prev_hist)."""
    if len(closes) < 30:
        return 0.0, 0.0, 0.0, 0.0
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = (dif - dea) * 2.0  # standard Asian/HK MACD histogram scale
    prev_hist = float(hist.iloc[-2]) if len(hist) >= 2 else float(hist.iloc[-1])
    return float(dif.iloc[-1]), float(dea.iloc[-1]), float(hist.iloc[-1]), prev_hist


def classify_hsi_strength(score: int) -> Dict[str, Any]:
    """Map 0-100 score into the 5-tier HSI strength specification."""
    if score >= 80:
        return {
            "tier": "strong",
            "label": "強勢",
            "bar_color": "#047857",
            "gradient": "linear-gradient(90deg, #10B981 0%, #047857 100%)",
            "badge_bg": "#ECFDF5",
            "badge_text": "#047857",
        }
    if score >= 60:
        return {
            "tier": "moderately_strong",
            "label": "偏強",
            "bar_color": "#0D9488",
            "gradient": "linear-gradient(90deg, #2DD4BF 0%, #0D9488 100%)",
            "badge_bg": "#F0FDFA",
            "badge_text": "#0F766E",
        }
    if score >= 40:
        return {
            "tier": "neutral",
            "label": "中性震盪",
            "bar_color": "#D97706",
            "gradient": "linear-gradient(90deg, #FBBF24 0%, #D97706 100%)",
            "badge_bg": "#FFFBEB",
            "badge_text": "#B45309",
        }
    if score >= 20:
        return {
            "tier": "moderately_weak",
            "label": "偏弱",
            "bar_color": "#EA580C",
            "gradient": "linear-gradient(90deg, #FB923C 0%, #EA580C 100%)",
            "badge_bg": "#FFF7ED",
            "badge_text": "#C2410C",
        }
    return {
        "tier": "weak",
        "label": "弱勢",
        "bar_color": "#B91C1C",
        "gradient": "linear-gradient(90deg, #F87171 0%, #B91C1C 100%)",
        "badge_bg": "#FEF2F2",
        "badge_text": "#B91C1C",
    }


def calculate_hsi_strength(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Objective 0-100 daily quantitative strength score for ^HSI based on:
      1. MA alignment (Close vs MA10/MA20/MA50 & MA ordering): 0-30 pts
      2. 14-day RSI level: 0-25 pts
      3. MACD histogram momentum & expansion: 0-25 pts
      4. 20-day High/Low range percentile position: 0-20 pts
    """
    closes = df["Close"].astype(float)
    highs = df["High"].astype(float)
    lows = df["Low"].astype(float)

    close = float(closes.iloc[-1])
    ma10 = float(closes.tail(10).mean())
    ma20 = float(closes.tail(20).mean())
    ma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else float(closes.mean())
    rsi14 = compute_rsi(closes, 14)
    dif, dea, macd_hist, prev_hist = compute_macd(closes)

    high_20d = float(highs.tail(20).max())
    low_20d = float(lows.tail(20).min())
    range_span = max(high_20d - low_20d, 1e-6)
    pos_20d = float(np.clip((close - low_20d) / range_span, 0.0, 1.0))

    # 1. Moving average alignment (0 - 30 pts)
    ma_score = 0.0
    if close > ma10:
        ma_score += 7.0
    if close > ma20:
        ma_score += 8.0
    if close > ma50:
        ma_score += 6.0
    if ma10 > ma20:
        ma_score += 4.5
    if ma20 > ma50:
        ma_score += 4.5

    # 2. RSI-14 level (0 - 25 pts), mapped smoothly over RSI [20, 80]
    rsi_score = float(np.clip((rsi14 - 20.0) / 60.0, 0.0, 1.0) * 25.0)

    # 3. MACD histogram momentum (0 - 25 pts)
    # Normalize histogram relative to close price (typical HSI hist ~ +/- 0.8% of price)
    norm_hist = (macd_hist / close) * 100.0
    expanding_up = macd_hist > prev_hist
    if macd_hist >= 0:
        base_macd = 13.0 + float(np.clip(norm_hist / 0.6, 0.0, 1.0) * 9.0)
        macd_score = min(25.0, base_macd + (3.0 if expanding_up else 0.0))
    else:
        base_macd = 10.0 - float(np.clip(abs(norm_hist) / 0.6, 0.0, 1.0) * 10.0)
        macd_score = max(0.0, min(12.0, base_macd + (2.5 if expanding_up else 0.0)))

    # 4. 20-day range position (0 - 20 pts)
    range_score = pos_20d * 20.0

    total_score = int(np.clip(round(ma_score + rsi_score + macd_score + range_score), 0, 100))
    tier_info = classify_hsi_strength(total_score)

    return {
        "score": total_score,
        "ratio_pct": total_score,
        **tier_info,
        "factors": {
            "ma_alignment": {
                "score": round(ma_score, 1),
                "max": 30,
                "close": round(close, 2),
                "ma10": round(ma10, 2),
                "ma20": round(ma20, 2),
                "ma50": round(ma50, 2),
            },
            "rsi14": {
                "score": round(rsi_score, 1),
                "max": 25,
                "value": round(rsi14, 1),
            },
            "macd_momentum": {
                "score": round(macd_score, 1),
                "max": 25,
                "dif": round(dif, 2),
                "dea": round(dea, 2),
                "histogram": round(macd_hist, 2),
                "prev_histogram": round(prev_hist, 2),
                "improving": expanding_up,
            },
            "range_20d": {
                "score": round(range_score, 1),
                "max": 20,
                "high_20d": round(high_20d, 2),
                "low_20d": round(low_20d, 2),
                "position_pct": round(pos_20d * 100.0, 1),
            },
        },
    }


def _pct_return(closes: pd.Series, lookback: int) -> Optional[float]:
    if len(closes) <= lookback:
        return None
    base = float(closes.iloc[-(lookback + 1)])
    latest = float(closes.iloc[-1])
    if base <= 0:
        return None
    return round(((latest / base) - 1.0) * 100.0, 2)


def load_hsi_boundary_from_forecast(hsi_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Read ^HSI S1 and R1 from data/ai_forecast.json to populate Spot Boundary.
    Falls back to objective MA/20D support-resistance if ai_forecast.json is absent.
    """
    if AI_FORECAST_PATH.exists():
        try:
            forecast = json.loads(AI_FORECAST_PATH.read_text(encoding="utf-8"))
            indices = forecast.get("indices", [])
            for item in indices:
                sym = str(item.get("symbol", "")).upper()
                if sym in ("^HSI", "HSI"):
                    levels = item.get("key_levels", {})
                    s1_obj = levels.get("s1", {})
                    r1_obj = levels.get("r1", {})
                    s1 = s1_obj.get("price") if isinstance(s1_obj, dict) else s1_obj
                    r1 = r1_obj.get("price") if isinstance(r1_obj, dict) else r1_obj
                    if s1 is not None and r1 is not None:
                        s1_num = float(s1)
                        r1_num = float(r1)
                        return {
                            "s1": round(s1_num, 0),
                            "r1": round(r1_num, 0),
                            "s1_reason": s1_obj.get("reason", "") if isinstance(s1_obj, dict) else "",
                            "r1_reason": r1_obj.get("reason", "") if isinstance(r1_obj, dict) else "",
                            "formatted_range": f"{s1_num:,.0f}–{r1_num:,.0f}",
                            "source": "ai_forecast.json",
                            "outlook_label": item.get("outlook_5_10d", {}).get("bias", ""),
                            "as_of_date": item.get("last_date", ""),
                        }
        except Exception as exc:
            logger.warning("Could not parse %s for HSI boundary: %s", AI_FORECAST_PATH, exc)

    # Fallback if ai_forecast.json has not been generated yet
    if hsi_df is not None and not hsi_df.empty:
        closes = hsi_df["Close"].astype(float)
        close = float(closes.iloc[-1])
        s1 = round(min(float(hsi_df["Low"].tail(10).min()), close * 0.985), 0)
        r1 = round(max(float(hsi_df["High"].tail(10).max()), close * 1.015), 0)
        last_date = hsi_df.index[-1].strftime("%Y-%m-%d")
        return {
            "s1": s1,
            "r1": r1,
            "s1_reason": "近 10 日低位參考支撐",
            "r1_reason": "近 10 日高位參考阻力",
            "formatted_range": f"{s1:,.0f}–{r1:,.0f}",
            "source": "hsi_daily_fallback",
            "outlook_label": "待 AI 推演更新",
            "as_of_date": last_date,
        }

    return {
        "s1": None,
        "r1": None,
        "s1_reason": "",
        "r1_reason": "",
        "formatted_range": "待更新",
        "source": "unavailable",
        "outlook_label": "",
        "as_of_date": "",
    }


def _pick_extremes(assets: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    valid = [a for a in assets if a.get("returns", {}).get(key) is not None]
    if not valid:
        return {"strongest": None, "weakest": None, "valid_count": 0}
    ordered = sorted(valid, key=lambda x: x["returns"][key], reverse=True)
    return {
        "strongest": ordered[0],
        "weakest": ordered[-1],
        "valid_count": len(valid),
    }


def build_market_brief() -> Dict[str, Any]:
    now_hkt = datetime.now(HKT)
    assets_out: List[Dict[str, Any]] = []
    hsi_df: Optional[pd.DataFrame] = None

    for cfg in CROSS_MARKET_ASSETS:
        resolved_sym, df = fetch_daily_history(cfg["symbols"], timeout=FETCH_TIMEOUT_SEC)
        if df.empty or resolved_sym is None:
            logger.error("No data retrieved for asset %s (%s)", cfg["name"], cfg["symbols"])
            continue

        if cfg["id"] == "HSI":
            hsi_df = df

        closes = df["Close"].astype(float)
        last_close = float(closes.iloc[-1])
        last_date = df.index[-1].strftime("%Y-%m-%d")
        ret_1d = _pct_return(closes, 1)
        ret_5d = _pct_return(closes, 5)
        ret_20d = _pct_return(closes, 20)

        wave_status = None
        if ret_20d is not None:
            wave_status = "回升段 · 20 交易日" if ret_20d >= 0 else "回調段 · 20 交易日"

        assets_out.append(
            {
                "id": cfg["id"],
                "name": cfg["name"],
                "en_name": cfg["en_name"],
                "category": cfg["category"],
                "symbol": resolved_sym,
                "fallback_used": resolved_sym != cfg["symbols"][0],
                "close": round(last_close, cfg["decimals"]),
                "decimals": cfg["decimals"],
                "last_date": last_date,
                "bars_loaded": min(len(df), TARGET_TRADING_DAYS),
                "returns": {
                    "1d": ret_1d,
                    "5d": ret_5d,
                    "20d": ret_20d,
                },
                "wave_tag": wave_status,
            }
        )
        logger.info(
            "Fetched %-10s (%s) close=%s | 1D=%s%% | 5D=%s%% | 20D=%s%%",
            cfg["name"],
            resolved_sym,
            round(last_close, cfg["decimals"]),
            ret_1d,
            ret_5d,
            ret_20d,
        )

    short_term = _pick_extremes(assets_out, "5d")
    medium_term = _pick_extremes(assets_out, "20d")
    one_day = _pick_extremes(assets_out, "1d")

    hsi_strength = (
        calculate_hsi_strength(hsi_df)
        if hsi_df is not None and not hsi_df.empty
        else {
            "score": 50,
            "ratio_pct": 50,
            **classify_hsi_strength(50),
            "factors": {},
        }
    )

    hsi_boundary = load_hsi_boundary_from_forecast(hsi_df)
    hsi_asset = next((a for a in assets_out if a["id"] == "HSI"), None)

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "updated_at_iso": now_hkt.isoformat(),
        "total_assets": len(CROSS_MARKET_ASSETS),
        "valid_counts": {
            "1d": one_day["valid_count"],
            "5d": short_term["valid_count"],
            "20d": medium_term["valid_count"],
        },
        "summary_cards": {
            "short_term_5d": {
                "title": "短線強弱",
                "subtitle": "近 5 根日線",
                "strongest": short_term["strongest"],
                "weakest": short_term["weakest"],
            },
            "medium_term_20d": {
                "title": "中期強弱",
                "subtitle": "各自當前波段",
                "strongest": medium_term["strongest"],
                "weakest": medium_term["weakest"],
            },
            "hsi_focus": {
                "title": "恒指焦點",
                "close": hsi_asset["close"] if hsi_asset else None,
                "change_1d": hsi_asset["returns"]["1d"] if hsi_asset else None,
                "last_date": hsi_asset["last_date"] if hsi_asset else hsi_boundary.get("as_of_date", ""),
                "spot_boundary": hsi_boundary,
                "strength": hsi_strength,
                "snapshot_note": f"現貨 · 延遲快照 {now_hkt.strftime('%Y-%m-%d %H:%M HKT')}",
            },
        },
        "rankings": {
            "1d": sorted(
                [a for a in assets_out if a["returns"]["1d"] is not None],
                key=lambda x: x["returns"]["1d"],
                reverse=True,
            ),
            "5d": sorted(
                [a for a in assets_out if a["returns"]["5d"] is not None],
                key=lambda x: x["returns"]["5d"],
                reverse=True,
            ),
            "20d": sorted(
                [a for a in assets_out if a["returns"]["20d"] is not None],
                key=lambda x: x["returns"]["20d"],
                reverse=True,
            ),
        },
        "assets": assets_out,
    }
    return payload


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_market_brief()
    MARKET_BRIEF_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    hsi_focus = payload["summary_cards"]["hsi_focus"]
    logger.info(
        "Wrote %s | HSI Score=%s (%s) | Spot Boundary=%s | Assets=%d/%d",
        MARKET_BRIEF_PATH,
        hsi_focus["strength"]["score"],
        hsi_focus["strength"]["label"],
        hsi_focus["spot_boundary"]["formatted_range"],
        len(payload["assets"]),
        payload["total_assets"],
    )


if __name__ == "__main__":
    main()
