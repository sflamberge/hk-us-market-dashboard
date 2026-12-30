# 港美股自動化看盤系統（Market Brief & AI 推演）

基於 **GitHub Actions（一日 5 次自動精算更新）＋ GitHub Pages（純靜態零延遲秒開）** 的免開電腦前後端解耦看盤系統。

## 專案結構

```text
.
├── index.html                           # 純靜態看盤入口（預設首頁：市場總結）
├── requirements.txt                     # Python 精算引擎相依套件
├── assets/
│   ├── style.css                        # 現代金融視覺樣式（#F5F7FA + 青綠/珊瑚紅）
│   └── app.js                           # 純靜態 JSON 快取讀取與圖表渲染
├── config/
│   └── watchlist.json                   # 港美股自選股清單
├── data/
│   ├── market_brief.json                # 市場總結 8 資產對比與恒指強度快取
│   ├── ai_forecast.json                 # 大盤與個股 AI 5–10 日推演快取
│   └── metrics_cache.json               # 客觀技術指標預計算快取
├── src/
│   ├── calc_forecast_metrics.py         # Step 1：yfinance 60 日價量與客觀指標精算
│   ├── run_ai_forecast.py               # Step 2：結構化 AI 推演（支援 LLM_API_KEY）
│   └── market_brief.py                  # Step 3：8 資產跨市場對比、恒指強度與 S1–R1 連動
└── .github/workflows/
    └── update_dashboard.yml             # 一日 5 次 HKT 排程＋手動觸發自動提交
```

## 快速啟用（GitHub Pages ＋ Actions）

1. **開啟 GitHub Pages**：前往儲存庫 `Settings → Pages`，將 Source 設為 `Deploy from a branch`，Branch 選 `main`（`/ (root)`）。
2. **設定大模型金鑰（選填）**：前往 `Settings → Secrets and variables → Actions`，新增 Secret `LLM_API_KEY`（支援 Gemini API Key 或 OpenAI 相容金鑰；未設定時會自動啟用內建客觀量化規則引擎，不會報錯）。
   - 如使用自訂相容端點，可在 Variables 設定 `LLM_PROVIDER`（`gemini` / `openai`）、`LLM_MODEL`、`LLM_BASE_URL`。
3. **每日自動排程（週一至週五 HKT）**：
   - `08:30` 港股盤前 · `12:15` 港股午盤休市 · `16:30` 港股收盤後 · `21:00` 美股盤前 · `00:00` 美股盤中
   - 亦可隨時於 `Actions → Update HK/US Market Dashboard → Run workflow` 手動選擇 `all / hk / us` 遠端觸發。

## 本機執行順序

```bash
pip install -r requirements.txt
python src/calc_forecast_metrics.py
python src/run_ai_forecast.py
python src/market_brief.py
```
