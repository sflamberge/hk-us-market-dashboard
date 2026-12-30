/**
 * Pure Static Frontend Controller (assets/app.js)
 * -----------------------------------------------
 * Zero backend crawlers or runtime calculations: reads only ./data/market_brief.json
 * and ./data/ai_forecast.json via relative paths for instant GitHub Pages rendering.
 */

(function () {
  "use strict";

  const BRIEF_URL = "./data/market_brief.json";
  const FORECAST_URL = "./data/ai_forecast.json";

  const TIMEFRAME_META = {
    "1d": {
      subtitle: "最新交易日收盤相較前一日漲跌幅",
      showWaveTag: false,
    },
    "5d": {
      subtitle: "近 5 根完整日線，收市累計變幅",
      showWaveTag: false,
    },
    "20d": {
      subtitle: "近 20 個交易日波段累計變幅（含波段狀態標籤）",
      showWaveTag: true,
    },
  };

  const state = {
    activeTab: "brief",
    activeTimeframe: "5d",
    stockMarketFilter: "all",
    stockSearch: "",
    briefData: null,
    forecastData: null,
  };

  // ---------- Utilities ----------
  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatPct(num) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "--";
    const n = Number(num);
    const sign = n > 0 ? "+" : "";
    return `${sign}${n.toFixed(2)}%`;
  }

  function formatPrice(num, decimals = 2) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "--";
    const n = Number(num);
    const d = Number.isInteger(decimals) ? decimals : 2;
    return n.toLocaleString("en-US", {
      minimumFractionDigits: d,
      maximumFractionDigits: d,
    });
  }

  function valClass(num) {
    if (num === null || num === undefined) return "val-flat";
    if (Number(num) > 0) return "val-pos";
    if (Number(num) < 0) return "val-neg";
    return "val-flat";
  }

  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("is-visible");
    window.clearTimeout(showToast._timer);
    showToast._timer = window.setTimeout(() => {
      el.classList.remove("is-visible");
    }, 2600);
  }

  /**
   * Auto-detect GitHub Actions workflow URL when hosted on GitHub Pages
   * (https://<owner>.github.io/<repo>/). Falls back cleanly if opened locally.
   */
  function resolveGitHubActionsUrl() {
    const host = window.location.hostname || "";
    const pathParts = (window.location.pathname || "/").split("/").filter(Boolean);
    if (host.endsWith(".github.io")) {
      const owner = host.replace(".github.io", "");
      const repo = pathParts[0] || `${owner}.github.io`;
      return `https://github.com/${owner}/${repo}/actions/workflows/update_dashboard.yml`;
    }
    return "https://github.com/sflamberge/hk-us-market-dashboard/actions/workflows/update_dashboard.yml";
  }

  async function fetchJsonSafely(url, bustCache = false) {
    const target = bustCache ? `${url}?t=${Date.now()}` : url;
    try {
      const resp = await fetch(target, { cache: bustCache ? "no-store" : "default" });
      if (!resp.ok) return null;
      return await resp.json();
    } catch (_err) {
      return null;
    }
  }

  // ---------- Tab Navigation ----------
  function switchTab(tabName, scrollTargetId = null) {
    const target = tabName === "forecast" ? "forecast" : "brief";
    state.activeTab = target;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      const active = btn.dataset.tab === target;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    const panelBrief = $("panel-brief");
    const panelForecast = $("panel-forecast");
    if (panelBrief && panelForecast) {
      panelBrief.hidden = target !== "brief";
      panelBrief.classList.toggle("is-active", target === "brief");
      panelForecast.hidden = target !== "forecast";
      panelForecast.classList.toggle("is-active", target === "forecast");
    }

    // Close mobile sidebar if open
    closeSidebar();

    if (window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }

    if (scrollTargetId) {
      window.requestAnimationFrame(() => {
        const el = $(scrollTargetId);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function openSidebar() {
    $("sidebar")?.classList.add("is-open");
    $("sidebar-backdrop")?.classList.add("is-visible");
  }

  function closeSidebar() {
    $("sidebar")?.classList.remove("is-open");
    $("sidebar-backdrop")?.classList.remove("is-visible");
  }

  // ---------- TAB 1: MARKET BRIEF RENDERING ----------
  function renderExtremeCard(containerId, cardObj, returnKey, includeWaveTag) {
    const el = $(containerId);
    if (!el) return;
    if (!cardObj || (!cardObj.strongest && !cardObj.weakest)) {
      el.innerHTML = `<div class="hsi-sub-note">暫無足夠交易日數據</div>`;
      return;
    }

    const rows = [
      { label: "最強", dotClass: "dot-pos", asset: cardObj.strongest },
      { label: "最弱", dotClass: "dot-neg", asset: cardObj.weakest },
    ];

    el.innerHTML = rows
      .map(({ label, dotClass, asset }) => {
        if (!asset) return "";
        const val = asset.returns ? asset.returns[returnKey] : null;
        const waveHtml =
          includeWaveTag && asset.wave_tag
            ? `<span class="wave-pill">${escapeHtml(asset.wave_tag)}</span>`
            : "";
        return `
          <div class="extreme-row">
            <div class="extreme-meta">
              <span class="extreme-kicker"><span class="dot ${dotClass}"></span>${label}</span>
              <span class="extreme-name">${escapeHtml(asset.name)}</span>
              ${waveHtml}
            </div>
            <div class="extreme-val ${valClass(val)}">${formatPct(val)}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderHsiFocus(focus) {
    if (!focus) return;
    const boundary = focus.spot_boundary || {};
    const strength = focus.strength || {};

    $("hsi-trade-date").textContent = focus.last_date || boundary.as_of_date || "--";
    $("hsi-spot-boundary").textContent = boundary.formatted_range || "待更新";

    const closeStr =
      focus.close !== null && focus.close !== undefined
        ? `現貨收盤 ${formatPrice(focus.close, 0)}（${formatPct(focus.change_1d)}）`
        : "恒指現貨待更新";
    const srcStr =
      boundary.source === "ai_forecast.json"
        ? "已連動 AI 推演 S1–R1"
        : "日線區間參考值";
    $("hsi-boundary-note").textContent = `${closeStr} · ${srcStr}`;

    const score = Math.max(0, Math.min(100, Number(strength.score ?? 0)));
    $("hsi-strength-score").textContent = `${score} / 100`;

    const badge = $("hsi-strength-badge");
    badge.textContent = strength.label || "--";
    badge.style.backgroundColor = strength.badge_bg || "#F1F5F9";
    badge.style.color = strength.badge_text || "#0F172A";

    const meter = $("hsi-strength-meter");
    meter.setAttribute("aria-valuenow", String(score));
    const fill = $("hsi-strength-fill");
    fill.style.width = `${score}%`;
    fill.style.background = strength.gradient || strength.bar_color || "#0D9488";

    // Transparent 4-factor breakdown chips
    const factors = strength.factors || {};
    const chips = [];
    if (factors.ma_alignment) {
      chips.push(`均線 ${factors.ma_alignment.score}/${factors.ma_alignment.max}`);
    }
    if (factors.rsi14) {
      chips.push(`RSI14: ${factors.rsi14.value}`);
    }
    if (factors.macd_momentum) {
      const h = Number(factors.macd_momentum.histogram);
      chips.push(`MACD ${h >= 0 ? "+" : ""}${h.toFixed(1)}`);
    }
    if (factors.range_20d) {
      chips.push(`20日分位 ${factors.range_20d.position_pct}%`);
    }
    $("hsi-factor-chips").innerHTML = chips
      .map((c) => `<span class="factor-chip">${escapeHtml(c)}</span>`)
      .join("");

    $("hsi-snapshot-note").textContent = focus.snapshot_note || "";
  }

  function renderDivergingChart(tf) {
    const data = state.briefData;
    const chartEl = $("diverging-chart");
    if (!data || !chartEl) return;

    state.activeTimeframe = tf;
    const meta = TIMEFRAME_META[tf] || TIMEFRAME_META["5d"];
    $("comparison-subtitle").textContent = meta.subtitle;

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.tf === tf;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    const list = (data.rankings && data.rankings[tf]) || [];
    if (!list.length) {
      chartEl.innerHTML = `<div class="hsi-sub-note">暫無該時間維度比較數據</div>`;
      return;
    }

    const maxAbs = Math.max(
      0.5,
      ...list.map((a) => Math.abs(Number(a.returns?.[tf] ?? 0)))
    );

    chartEl.innerHTML = list
      .map((asset) => {
        const val = Number(asset.returns?.[tf] ?? 0);
        const isPos = val >= 0;
        const pctWidth = val === 0 ? 0 : Math.max(3, (Math.abs(val) / maxAbs) * 100);
        const waveHtml =
          meta.showWaveTag && asset.wave_tag
            ? `<span class="wave-pill">${escapeHtml(asset.wave_tag)}</span>`
            : "";

        return `
          <div class="div-row">
            <div class="div-label-wrap">
              <div class="div-name-line">
                <span class="div-name">${escapeHtml(asset.name)}</span>
                <span class="div-date">${escapeHtml(asset.last_date || "")}</span>
              </div>
              ${waveHtml}
            </div>
            <div class="div-track" aria-label="${escapeHtml(asset.name)} ${formatPct(val)}">
              <div class="div-half-left">
                ${
                  !isPos
                    ? `<div class="div-bar div-bar-neg" style="width:${pctWidth.toFixed(1)}%"></div>`
                    : ""
                }
              </div>
              <div class="div-half-right">
                ${
                  isPos
                    ? `<div class="div-bar div-bar-pos" style="width:${pctWidth.toFixed(1)}%"></div>`
                    : ""
                }
              </div>
            </div>
            <div class="div-val ${valClass(val)}">${formatPct(val)}</div>
          </div>
        `;
      })
      .join("");

    const vc = data.valid_counts || {};
    const total = data.total_assets || 8;
    $("comparison-footer").textContent = `有效比較：一日 ${vc["1d"] ?? 0}/${total} · 短線 ${vc["5d"] ?? 0}/${total} · 中期 ${vc["20d"] ?? 0}/${total} · 數據源：Yahoo Finance 日線收盤`;
  }

  function renderBriefAiPreview() {
    const el = $("brief-ai-preview");
    if (!el) return;
    const fc = state.forecastData;
    if (!fc || !Array.isArray(fc.indices) || !fc.indices.length) {
      el.innerHTML = `<div class="hsi-sub-note">AI 推演數據載入後將同步顯示 4 大指數 5–10 日定調。</div>`;
      return;
    }

    el.innerHTML = fc.indices
      .map((idx) => {
        const tone = idx.outlook_5_10d?.tone || "neutral";
        const bias = idx.outlook_5_10d?.bias || "區間整理";
        const s1 = idx.key_levels?.s1?.price;
        const r1 = idx.key_levels?.r1?.price;
        const dec = idx.decimals ?? 2;
        return `
          <div class="ai-preview-item" data-jump-tab="forecast">
            <div class="ai-preview-top">
              <span class="ai-preview-name">${escapeHtml(idx.name)}</span>
              <span class="tone-pill tone-${escapeHtml(tone)}">${escapeHtml(bias)}</span>
            </div>
            <div class="ai-preview-range">
              現價 ${formatPrice(idx.current_price, dec)} · 分界 ${formatPrice(s1, dec)}–${formatPrice(r1, dec)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderMarketBrief() {
    const data = state.briefData;
    const emptyEl = $("brief-empty-state");
    const contentEl = $("brief-content");

    if (!data || !data.summary_cards) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      $("brief-updated-label").textContent = "等待首次數據更新";
      return;
    }

    emptyEl.hidden = true;
    contentEl.hidden = false;

    const updated = data.updated_at_hkt || "--";
    $("brief-updated-label").textContent = `快照 ${updated}`;
    $("sidebar-updated-at").textContent = updated;
    $("topbar-updated-at").textContent = `更新時間：${updated}`;

    const cards = data.summary_cards;
    renderExtremeCard("card-short-term", cards.short_term_5d, "5d", false);
    renderExtremeCard("card-medium-term", cards.medium_term_20d, "20d", true);
    renderHsiFocus(cards.hsi_focus);
    renderDivergingChart(state.activeTimeframe);
    renderBriefAiPreview();
  }

  // ---------- TAB 2: AI FORECAST RENDERING ----------
  function computePriceMarkerPct(s2, r2, price) {
    const span = Number(r2) - Number(s2);
    if (!Number.isFinite(span) || span <= 0) return 50;
    const raw = ((Number(price) - Number(s2)) / span) * 100;
    return Math.max(8, Math.min(92, raw));
  }

  function renderForecastCard(item, showMarketTag) {
    const dec = item.decimals ?? 2;
    const outlook = item.outlook_5_10d || {};
    const tone = outlook.tone || "neutral";
    const lv = item.key_levels || {};
    const s2 = lv.s2 || {};
    const s1 = lv.s1 || {};
    const r1 = lv.r1 || {};
    const r2 = lv.r2 || {};
    const m = item.metrics || {};

    const markerPct = computePriceMarkerPct(s2.price, r2.price, item.current_price);
    const marketTagHtml = showMarketTag
      ? `<span class="mkt-badge ${item.market === "hk" ? "mkt-hk" : "mkt-us"}">${item.market === "hk" ? "HK" : "US"}</span>`
      : "";
    const fallbackNote =
      item.fallback_used && item.display_symbol
        ? `<span class="fc-symbol" title="行情來源已自動切換">${escapeHtml(item.display_symbol)}</span>`
        : "";

    const gapChips = (m.unfilled_gaps || [])
      .slice(-1)
      .map(
        (g) =>
          `<span class="m-chip m-chip-gap">未補裂口 ${formatPrice(g.lower, dec)}–${formatPrice(g.upper, dec)}</span>`
      )
      .join("");

    const volChip =
      m.volume_ratio !== null && m.volume_ratio !== undefined
        ? `<span class="m-chip">量比 ${Number(m.volume_ratio).toFixed(2)}x</span>`
        : "";

    const rationaleHtml = (item.rationale || [])
      .map((line) => `<li>${escapeHtml(line)}</li>`)
      .join("");

    return `
      <article class="card fc-card">
        <div class="fc-head">
          <div class="fc-identity">
            <div class="fc-title-row">
              <span class="fc-name">${escapeHtml(item.name)}</span>
              ${marketTagHtml}
              <span class="fc-symbol">${escapeHtml(item.symbol)}</span>
              ${fallbackNote}
            </div>
            <div class="fc-title-row">
              <span class="tone-pill tone-${escapeHtml(tone)}">5–10 日：${escapeHtml(outlook.bias || "區間整理")}</span>
              <span class="div-date">${escapeHtml(item.sector ? `${item.sector} · ` : "")}${escapeHtml(item.last_date || "")}</span>
            </div>
          </div>
          <div class="fc-price-block">
            <div class="fc-price">${formatPrice(item.current_price, dec)}</div>
            <div class="fc-chg ${valClass(item.change_pct_1d)}">${formatPct(item.change_pct_1d)}</div>
          </div>
        </div>

        <div class="fc-headline">${escapeHtml(outlook.headline || "")}</div>

        <!-- Horizontal S2 ◄ S1 ◄ [現價] ► R1 ► R2 Ladder -->
        <div class="ladder-box">
          <div class="ladder-header">
            <span>關鍵位階區間條</span>
            <span>S2 ◄ S1 ◄ [現價] ► R1 ► R2</span>
          </div>
          <div class="ladder-visual">
            <div class="ladder-marker" style="left:${markerPct.toFixed(1)}%">
              <span class="ladder-marker-tag">${formatPrice(item.current_price, dec)}</span>
            </div>
          </div>
          <div class="ladder-grid">
            <div class="ladder-cell" title="${escapeHtml(s2.reason || "")}">
              <div class="ladder-k ladder-k-s">S2 強支撐</div>
              <div class="ladder-p">${formatPrice(s2.price, dec)}</div>
              <div class="ladder-reason">${escapeHtml(s2.reason || "")}</div>
            </div>
            <div class="ladder-cell" title="${escapeHtml(s1.reason || "")}">
              <div class="ladder-k ladder-k-s">S1 支撐</div>
              <div class="ladder-p">${formatPrice(s1.price, dec)}</div>
              <div class="ladder-reason">${escapeHtml(s1.reason || "")}</div>
            </div>
            <div class="ladder-cell ladder-cell-now">
              <div class="ladder-k ladder-k-now">[現價]</div>
              <div class="ladder-p">${formatPrice(item.current_price, dec)}</div>
              <div class="ladder-reason">20日 ${m.range_pos_20d_pct ?? "--"}% 分位</div>
            </div>
            <div class="ladder-cell" title="${escapeHtml(r1.reason || "")}">
              <div class="ladder-k ladder-k-r">R1 阻力</div>
              <div class="ladder-p">${formatPrice(r1.price, dec)}</div>
              <div class="ladder-reason">${escapeHtml(r1.reason || "")}</div>
            </div>
            <div class="ladder-cell" title="${escapeHtml(r2.reason || "")}">
              <div class="ladder-k ladder-k-r">R2 強阻力</div>
              <div class="ladder-p">${formatPrice(r2.price, dec)}</div>
              <div class="ladder-reason">${escapeHtml(r2.reason || "")}</div>
            </div>
          </div>
        </div>

        <div class="metrics-strip">
          <span class="m-chip">MA10 ${formatPrice(m.ma10, dec)}</span>
          <span class="m-chip">MA20 ${formatPrice(m.ma20, dec)}</span>
          <span class="m-chip">MA50 ${formatPrice(m.ma50, dec)}</span>
          <span class="m-chip">RSI(14) ${m.rsi14 ?? "--"}</span>
          <span class="m-chip">MACD ${Number(m.macd_hist ?? 0) >= 0 ? "+" : ""}${Number(m.macd_hist ?? 0).toFixed(2)}</span>
          ${volChip}
          ${gapChips}
        </div>

        <ul class="rationale-list">${rationaleHtml}</ul>

        <div class="invalidation-box">
          <span class="invalidation-label">推演失效條件：</span>${escapeHtml(item.invalidation_condition || "")}
        </div>
      </article>
    `;
  }

  function renderStocksGrid() {
    const grid = $("stocks-grid");
    const fc = state.forecastData;
    if (!grid || !fc) return;

    const query = state.stockSearch.trim().toLowerCase();
    const filtered = (fc.stocks || []).filter((s) => {
      if (state.stockMarketFilter !== "all" && s.market !== state.stockMarketFilter) {
        return false;
      }
      if (query) {
        const hay = `${s.symbol} ${s.display_symbol || ""} ${s.name} ${s.sector || ""}`.toLowerCase();
        return hay.includes(query);
      }
      return true;
    });

    if (!filtered.length) {
      grid.innerHTML = `<div class="card fc-card"><div class="hsi-sub-note">沒有符合篩選條件的自選股標的。</div></div>`;
      return;
    }

    grid.innerHTML = filtered.map((s) => renderForecastCard(s, true)).join("");
  }

  function renderAiForecast() {
    const fc = state.forecastData;
    const emptyEl = $("forecast-empty-state");
    const contentEl = $("forecast-content");

    if (!fc || (!fc.indices?.length && !fc.stocks?.length)) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      $("forecast-updated-label").textContent = "等待首次數據更新";
      $("nav-forecast-count").textContent = "--";
      return;
    }

    emptyEl.hidden = true;
    contentEl.hidden = false;

    const totalCount = (fc.indices?.length || 0) + (fc.stocks?.length || 0);
    $("nav-forecast-count").textContent = String(totalCount);
    $("forecast-updated-label").textContent = `推演時間 ${fc.updated_at_hkt || "--"}`;
    $("forecast-engine-badge").textContent = fc.engine_label || "客觀量化推演";
    if (fc.disclaimer) {
      $("forecast-disclaimer").textContent = fc.disclaimer;
    }

    // Macro weather bar
    const weather = fc.macro_weather || {};
    const light = $("weather-light");
    light.className = `weather-light ${weather.status || "neutral"}`;
    $("weather-title").textContent = weather.label || "多空拉鋸觀望";

    $("weather-indicators").innerHTML = (weather.indicators || [])
      .map((ind) => {
        const unit = ind.unit === "%" ? "%" : "";
        return `
          <div class="weather-pill" title="${escapeHtml(ind.symbol)} (${escapeHtml(ind.last_date || "")})">
            <span class="weather-pill-name">${escapeHtml(ind.name)}</span>
            <span class="weather-pill-val">${formatPrice(ind.price, ind.decimals ?? 2)}${unit}</span>
            <span class="weather-pill-chg ${valClass(ind.change_pct_1d)}">${formatPct(ind.change_pct_1d)}</span>
          </div>
        `;
      })
      .join("");

    // 4 Major Indices
    $("indices-grid").innerHTML = (fc.indices || [])
      .map((idx) => renderForecastCard(idx, false))
      .join("");

    // Watchlist Stocks
    renderStocksGrid();
  }

  // ---------- Data Loader ----------
  async function loadAllData(bustCache = false) {
    const refreshBtn = $("btn-refresh-cache");
    if (bustCache && refreshBtn) {
      refreshBtn.classList.add("is-spinning");
      refreshBtn.disabled = true;
    }

    const [brief, forecast] = await Promise.all([
      fetchJsonSafely(BRIEF_URL, bustCache),
      fetchJsonSafely(FORECAST_URL, bustCache),
    ]);

    state.briefData = brief;
    state.forecastData = forecast;

    renderMarketBrief();
    renderAiForecast();

    // Update sidebar timestamp fallback if only forecast is present
    if (!brief && forecast?.updated_at_hkt) {
      $("sidebar-updated-at").textContent = forecast.updated_at_hkt;
      $("topbar-updated-at").textContent = `更新時間：${forecast.updated_at_hkt}`;
    } else if (!brief && !forecast) {
      $("sidebar-updated-at").textContent = "等待首次更新";
    }

    if (bustCache && refreshBtn) {
      refreshBtn.classList.remove("is-spinning");
      refreshBtn.disabled = false;
      showToast(brief || forecast ? "已重新讀取最新靜態快取數據" : "尚未偵測到快取 JSON 檔案");
    }
  }

  // ---------- Event Wiring ----------
  function bindEvents() {
    // Configure GitHub Actions links dynamically
    const actionsUrl = resolveGitHubActionsUrl();
    ["btn-github-actions", "empty-brief-actions-link", "empty-forecast-actions-link"].forEach((id) => {
      const link = $(id);
      if (link) link.href = actionsUrl;
    });

    // Sidebar tab buttons
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Delegated jump links (e.g. hero pills & AI preview cards)
    document.addEventListener("click", (evt) => {
      const jumpEl = evt.target.closest("[data-jump-tab]");
      if (jumpEl) {
        switchTab(jumpEl.dataset.jumpTab, jumpEl.dataset.jumpTarget || null);
        return;
      }
      const refreshEl = evt.target.closest('[data-action="refresh"]');
      if (refreshEl) {
        loadAllData(true);
      }
    });

    // Diverging bar chart timeframe toggle
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => renderDivergingChart(btn.dataset.tf));
    });

    // Top refresh button
    $("btn-refresh-cache")?.addEventListener("click", () => loadAllData(true));

    // Stock filter buttons
    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.stockMarketFilter = btn.dataset.market || "all";
        document.querySelectorAll(".filter-btn").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        renderStocksGrid();
      });
    });

    // Stock search box
    $("stock-search")?.addEventListener("input", (evt) => {
      state.stockSearch = evt.target.value || "";
      renderStocksGrid();
    });

    // Mobile drawer controls
    $("open-sidebar-btn")?.addEventListener("click", openSidebar);
    $("close-sidebar-btn")?.addEventListener("click", closeSidebar);
    $("sidebar-backdrop")?.addEventListener("click", closeSidebar);
  }

  // ---------- Init ----------
  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    // Always default to Market Brief on initial load unless explicit #forecast hash was opened
    if (window.location.hash === "#forecast") {
      switchTab("forecast");
    } else {
      switchTab("brief");
    }
    loadAllData(false);
  });
})();
