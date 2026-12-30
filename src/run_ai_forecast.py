#!/usr/bin/env python3
"""
Structured AI Forecast Engine (src/run_ai_forecast.py)
------------------------------------------------------
Reads objective technical metrics from data/metrics_cache.json, invokes an LLM
using the LLM_API_KEY environment variable (never hardcoded) with strict JSON
output and anti-hallucination guardrails (S2 < S1 < current_price < R1 < R2),
or falls back deterministically to the quantitative synthesis engine when
LLM_API_KEY is unset or unavailable. Writes data/ai_forecast.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("run_ai_forecast")

HKT = ZoneInfo("Asia/Hong_Kong")
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
METRICS_CACHE_PATH = DATA_DIR / "metrics_cache.json"
AI_FORECAST_PATH = DATA_DIR / "ai_forecast.json"

LLM_TIMEOUT_SEC = 45


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    if decimals == 0:
        return f"{val:,.0f}"
    return f"{val:,.{decimals}f}"


def _build_macro_weather(macro_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute objective pre-market futures & macro wind-vane status."""
    by_sym = {m["symbol"]: m for m in macro_items}
    es = by_sym.get("ES=F")
    nq = by_sym.get("NQ=F")
    vix = by_sym.get("^VIX")
    tnx = by_sym.get("^TNX")
    cnh = by_sym.get("CNH=X")

    score = 0
    notes: List[str] = []

    if es:
        chg = es["change_pct_1d"]
        score += 1 if chg >= 0.25 else (-1 if chg <= -0.25 else 0)
        notes.append(f"標普期貨 {chg:+.2f}%")
    if nq:
        chg = nq["change_pct_1d"]
        score += 1 if chg >= 0.35 else (-1 if chg <= -0.35 else 0)
        notes.append(f"納指期貨 {chg:+.2f}%")
    if vix:
        v_val = vix["current_price"]
        score += 1 if v_val < 16 else (-1 if v_val >= 22 else 0)
        notes.append(f"VIX 報 {v_val:.2f}")
    if tnx:
        chg = tnx["change_pct_1d"]
        score += 1 if chg <= -1.0 else (-1 if chg >= 1.5 else 0)
        notes.append(f"10Y 美債息 {tnx['current_price']:.2f}%")
    if cnh:
        chg = cnh["change_pct_1d"]
        notes.append(f"離岸人民幣 {cnh['current_price']:.4f} ({chg:+.2f}%)")

    if score >= 2:
        status, label = "bullish", "風險偏好偏多"
    elif score <= -2:
        status, label = "bearish", "避險情緒升溫"
    else:
        status, label = "neutral", "多空拉鋸觀望"

    return {
        "status": status,
        "label": label,
        "summary": "；".join(notes) if notes else "等待最新宏觀期貨數據",
        "indicators": [
            {
                "symbol": m["symbol"],
                "name": m["name"],
                "price": m["current_price"],
                "change_pct_1d": m["change_pct_1d"],
                "decimals": m.get("decimals", 2),
                "unit": m.get("unit", ""),
                "last_date": m["last_date"],
            }
            for m in macro_items
        ],
    }


def _quant_synthesize_item(item: Dict[str, Any], macro_weather: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic, zero-hallucination quantitative 5-10D forecast generator.
    Used both as the ground-truth baseline and as the fallback when LLM_API_KEY
    is not provided.
    """
    dec = item.get("decimals", 2)
    price = float(item["current_price"])
    ma10 = float(item["ma10"])
    ma20 = float(item["ma20"])
    ma50 = float(item["ma50"])
    rsi = float(item["rsi14"])
    macd = item["macd"]
    hist = float(macd["histogram"])
    prev_hist = float(macd["prev_histogram"])
    vol_r = item.get("volume_ratio")
    pos_20d = float(item["range_pos_20d_pct"])
    levels = item["candidate_levels"]

    # Score directional structure objectively (-4 to +4)
    pts = 0
    pts += 1 if price > ma20 else -1
    pts += 1 if price > ma50 else -1
    pts += 1 if ma10 > ma20 else -1
    pts += 1 if hist > 0 else -1
    if rsi >= 62:
        pts += 1
    elif rsi <= 38:
        pts -= 1

    if pts >= 3:
        bias, tone = "偏多延續", "bullish"
        headline = f"多頭結構完整，留意測試 R1 ({_fmt_num(levels['r1']['price'], dec)}) 附近動能承接"
    elif pts >= 1:
        bias, tone = "偏多震盪", "bullish"
        headline = f"站穩關鍵均線之上，短期以 S1 ({_fmt_num(levels['s1']['price'], dec)}) 至 R1 ({_fmt_num(levels['r1']['price'], dec)}) 震盪偏強推演"
    elif pts <= -3:
        bias, tone = "弱勢承壓", "bearish"
        headline = f"均線與動能雙雙偏弱，防範回測 S1 ({_fmt_num(levels['s1']['price'], dec)}) 支撐強度"
    elif pts <= -1:
        bias, tone = "偏空整理", "bearish"
        headline = f"受制中期均線壓力，反彈先看 R1 ({_fmt_num(levels['r1']['price'], dec)}) 消化情況"
    else:
        bias, tone = "區間整理", "neutral"
        headline = f"均線交織方向待明，觀察 S1 ({_fmt_num(levels['s1']['price'], dec)}) 與 R1 ({_fmt_num(levels['r1']['price'], dec)}) 突破方向"

    # Rationale bullets citing exact precomputed numbers
    rationale: List[str] = [
        f"均線結構：{item['ma_structure']}，現價 {_fmt_num(price, dec)} 對比 MA10({_fmt_num(ma10, dec)}) / MA20({_fmt_num(ma20, dec)}) / MA50({_fmt_num(ma50, dec)})。",
        f"動能指標：14日 RSI 報 {rsi:.1f}，MACD 柱狀圖 {hist:+.3f}（前值 {prev_hist:+.3f}，{macd['state']}），處於近 20 日區間 {pos_20d:.1f}% 分位。",
    ]

    extra_parts: List[str] = []
    if vol_r is not None:
        vol_desc = "量能放大" if vol_r >= 1.3 else ("量能萎縮" if vol_r <= 0.75 else "量能平穩")
        extra_parts.append(f"量比 {vol_r:.2f}x（{vol_desc}）")
    if item.get("unfilled_gaps"):
        g = item["unfilled_gaps"][-1]
        extra_parts.append(f"存在 {g['date']} {g['label']}（{_fmt_num(g['lower'], dec)}–{_fmt_num(g['upper'], dec)}）")
    if item.get("market") in ("hk", "us") and not extra_parts:
        extra_parts.append(f"宏觀環境：{macro_weather['label']}（{macro_weather['summary']}）")

    if extra_parts:
        rationale.append("量價與關鍵位：" + "；".join(extra_parts) + "。")

    # Objective falsifiable invalidation condition
    if tone == "bullish":
        invalidation = (
            f"若日線收盤有效跌破 S1（{_fmt_num(levels['s1']['price'], dec)}，{levels['s1']['reason']}）"
            f"且 RSI(14) 跌穿 45，偏多推演即告失效，需下修評估至 S2（{_fmt_num(levels['s2']['price'], dec)}）。"
        )
    elif tone == "bearish":
        invalidation = (
            f"若放量收盤重上 R1（{_fmt_num(levels['r1']['price'], dec)}，{levels['r1']['reason']}）"
            f"並伴隨 MACD 柱體轉強，偏空結構即告失效，上行空間重估至 R2（{_fmt_num(levels['r2']['price'], dec)}）。"
        )
    else:
        invalidation = (
            f"若日線收盤向上突破 R1（{_fmt_num(levels['r1']['price'], dec)}）或向下跌破 S1（{_fmt_num(levels['s1']['price'], dec)}）"
            f"且量比大於 1.3x，原區間震盪假設失效，切換至趨勢跟隨推演。"
        )

    return {
        "symbol": item["symbol"],
        "display_symbol": item["resolved_symbol"],
        "fallback_used": item.get("fallback_used", False),
        "name": item["name"],
        "market": item.get("market", ""),
        "sector": item.get("sector", ""),
        "decimals": dec,
        "last_date": item["last_date"],
        "current_price": item["current_price"],
        "change_pct_1d": item["change_pct_1d"],
        "change_pct_5d": item.get("change_pct_5d"),
        "change_pct_20d": item.get("change_pct_20d"),
        "outlook_5_10d": {
            "bias": bias,
            "tone": tone,
            "headline": headline,
        },
        "key_levels": levels,
        "rationale": rationale,
        "invalidation_condition": invalidation,
        "metrics": {
            "ma10": item["ma10"],
            "ma20": item["ma20"],
            "ma50": item["ma50"],
            "rsi14": item["rsi14"],
            "macd_hist": item["macd"]["histogram"],
            "macd_state": item["macd"]["state"],
            "volume_ratio": item.get("volume_ratio"),
            "high_20d": item["high_20d"],
            "low_20d": item["low_20d"],
            "range_pos_20d_pct": item["range_pos_20d_pct"],
            "unfilled_gaps": item.get("unfilled_gaps", []),
        },
    }


def _validate_and_merge_llm_item(
    baseline: Dict[str, Any],
    llm_item: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Merge LLM-generated structured forecast onto baseline while strictly
    enforcing S2 < S1 < current_price < R1 < R2 and required fields.
    """
    if not isinstance(llm_item, dict):
        return baseline

    merged = dict(baseline)
    price = float(baseline["current_price"])

    outlook = llm_item.get("outlook_5_10d")
    if isinstance(outlook, dict) and outlook.get("bias") and outlook.get("headline"):
        tone = outlook.get("tone", baseline["outlook_5_10d"]["tone"])
        if tone not in ("bullish", "neutral", "bearish"):
            tone = baseline["outlook_5_10d"]["tone"]
        merged["outlook_5_10d"] = {
            "bias": str(outlook["bias"])[:16],
            "tone": tone,
            "headline": str(outlook["headline"])[:160],
        }

    # Validate key_levels strictly: S2 < S1 < current_price < R1 < R2
    raw_levels = llm_item.get("key_levels")
    if isinstance(raw_levels, dict):
        try:
            s2 = float(raw_levels["s2"]["price"])
            s1 = float(raw_levels["s1"]["price"])
            r1 = float(raw_levels["r1"]["price"])
            r2 = float(raw_levels["r2"]["price"])
            if 0 < s2 < s1 < price < r1 < r2:
                dec = baseline["decimals"]
                merged["key_levels"] = {
                    "s2": {"price": round(s2, dec), "reason": str(raw_levels["s2"].get("reason", baseline["key_levels"]["s2"]["reason"]))},
                    "s1": {"price": round(s1, dec), "reason": str(raw_levels["s1"].get("reason", baseline["key_levels"]["s1"]["reason"]))},
                    "r1": {"price": round(r1, dec), "reason": str(raw_levels["r1"].get("reason", baseline["key_levels"]["r1"]["reason"]))},
                    "r2": {"price": round(r2, dec), "reason": str(raw_levels["r2"].get("reason", baseline["key_levels"]["r2"]["reason"]))},
                }
            else:
                logger.warning(
                    "LLM key_levels violated ordering for %s (s2=%s, s1=%s, p=%s, r1=%s, r2=%s); keeping objective levels.",
                    baseline["symbol"], s2, s1, price, r1, r2,
                )
        except Exception:
            pass

    rationale = llm_item.get("rationale")
    if isinstance(rationale, list) and len(rationale) >= 2:
        cleaned = [str(r).strip() for r in rationale if str(r).strip()][:3]
        if cleaned:
            merged["rationale"] = cleaned

    inv = llm_item.get("invalidation_condition")
    if isinstance(inv, str) and len(inv.strip()) >= 10:
        merged["invalidation_condition"] = inv.strip()

    return merged


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass
    return None


def _call_llm_for_forecasts(
    metrics: Dict[str, Any],
    macro_weather: Dict[str, Any],
    api_key: str,
) -> Optional[Dict[str, Any]]:
    """
    Invoke LLM (supports Gemini API if key starts with AIza or LLM_PROVIDER=gemini,
    otherwise OpenAI-compatible chat completions endpoint via LLM_BASE_URL).
    """
    compact_items = []
    for group_key in ("indices", "stocks"):
        for item in metrics.get(group_key, []):
            compact_items.append(
                {
                    "symbol": item["symbol"],
                    "name": item["name"],
                    "market": item["market"],
                    "current_price": item["current_price"],
                    "chg_1d": item["change_pct_1d"],
                    "chg_5d": item.get("change_pct_5d"),
                    "chg_20d": item.get("change_pct_20d"),
                    "ma10": item["ma10"],
                    "ma20": item["ma20"],
                    "ma50": item["ma50"],
                    "rsi14": item["rsi14"],
                    "macd_hist": item["macd"]["histogram"],
                    "macd_state": item["macd"]["state"],
                    "vol_ratio": item.get("volume_ratio"),
                    "high_20d": item["high_20d"],
                    "low_20d": item["low_20d"],
                    "unfilled_gaps": item.get("unfilled_gaps", []),
                    "candidate_levels": item["candidate_levels"],
                }
            )

    system_prompt = (
        "你是客觀量化的港美股技術分析研究引擎（繁體中文）。"
        "嚴禁喊單、嚴禁給出買賣投資建議、嚴禁編造未提供的價位數字。"
        "你必須只引用輸入 JSON 中的真實指標與 candidate_levels，為每個標的輸出未來 5–10 個交易日推演。"
        "所有關鍵價位必須嚴格滿足 S2 < S1 < current_price < R1 < R2。"
        "請輸出純 JSON 物件，鍵為 `items`，其值為以 symbol 為鍵的字典，每個標的包含：\n"
        "- outlook_5_10d: {bias (4字內如偏多震盪/區間整理/偏空承壓), tone (bullish|neutral|bearish), headline (1句簡潔定調)}\n"
        "- key_levels: {s2:{price,reason}, s1:{price,reason}, r1:{price,reason}, r2:{price,reason}}\n"
        "- rationale: [2~3條客觀宏觀與技術依據，必須引用具體數字]\n"
        "- invalidation_condition: 1句明確且可驗證的推演失效條件"
    )

    user_payload = {
        "macro_weather": macro_weather["summary"],
        "assets": compact_items,
    }
    user_prompt = json.dumps(user_payload, ensure_ascii=False)

    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        provider = "gemini" if api_key.startswith("AIza") else "openai"

    try:
        if provider == "gemini":
            model = os.environ.get("LLM_MODEL", "gemini-2.5-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            }
            resp = requests.post(url, json=body, timeout=LLM_TIMEOUT_SEC)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_block(text)

        base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions").strip()
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(base_url, headers=headers, json=body, timeout=LLM_TIMEOUT_SEC)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return _extract_json_block(text)
    except Exception as exc:
        logger.warning("LLM invocation failed (%s); falling back to deterministic quant engine.", exc)
        return None


def generate_ai_forecast() -> Dict[str, Any]:
    if not METRICS_CACHE_PATH.exists():
        logger.info("metrics_cache.json not found; invoking calc_forecast_metrics first.")
        from calc_forecast_metrics import run_metrics_calculation

        metrics = run_metrics_calculation("all")
    else:
        metrics = json.loads(METRICS_CACHE_PATH.read_text(encoding="utf-8"))

    now_hkt = datetime.now(HKT)
    macro_weather = _build_macro_weather(metrics.get("macro", []))

    # Build deterministic baseline for every index and stock
    idx_baselines = [_quant_synthesize_item(item, macro_weather) for item in metrics.get("indices", [])]
    stock_baselines = [_quant_synthesize_item(item, macro_weather) for item in metrics.get("stocks", [])]

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    engine_mode = "quant_fallback"
    llm_items: Dict[str, Any] = {}

    if api_key:
        logger.info("LLM_API_KEY detected; requesting structured AI forecast synthesis.")
        llm_resp = _call_llm_for_forecasts(metrics, macro_weather, api_key)
        if llm_resp and isinstance(llm_resp.get("items"), dict):
            llm_items = llm_resp["items"]
            engine_mode = "llm"
            logger.info("LLM synthesis succeeded for %d items.", len(llm_items))
    else:
        logger.info("LLM_API_KEY not set; using objective quantitative forecast synthesis engine.")

    indices_final = [
        _validate_and_merge_llm_item(b, llm_items.get(b["symbol"]))
        for b in idx_baselines
    ]
    stocks_final = [
        _validate_and_merge_llm_item(b, llm_items.get(b["symbol"]))
        for b in stock_baselines
    ]

    payload = {
        "schema_version": "1.0",
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "updated_at_iso": now_hkt.isoformat(),
        "engine_mode": engine_mode,
        "engine_label": "AI 量化大模型推演" if engine_mode == "llm" else "客觀量化規則引擎（未配置 LLM_API_KEY）",
        "disclaimer": "本系統僅基於客觀歷史價量與技術指標進行情境推演，不構成任何投資建議或買賣依據。",
        "macro_weather": macro_weather,
        "indices": indices_final,
        "stocks": stocks_final,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AI_FORECAST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Wrote %s | mode=%s | indices=%d | stocks=%d",
        AI_FORECAST_PATH,
        engine_mode,
        len(indices_final),
        len(stocks_final),
    )
    return payload


if __name__ == "__main__":
    generate_ai_forecast()
