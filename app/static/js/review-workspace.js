(() => {
  "use strict";

  let reviewLastChapterId = null;
  let aiSettingsInstance = null;

  function syncAIProviderSelects() {
    const providers = window.aiProviderSettings || {};
    const configured = Object.values(providers).filter((info) => !info.builtin || info.configured);
    document.querySelectorAll(".ai-active-provider, .ai-mode-provider").forEach((select) => {
      const selected = select.value;
      const capability = select.classList.contains("ai-mode-provider") ? "visual_qc" : null;
      const available = configured.filter((info) => !capability || info.capabilities?.[capability]);
      const options = available.map((info) => new Option(info.label || info.id, info.id));
      select.replaceChildren(...options);
      const savedActive = localStorage.getItem("manga_ai_active_provider");
      if ([...select.options].some((option) => option.value === selected)) select.value = selected;
      else if (savedActive && [...select.options].some((option) => option.value === savedActive)) select.value = savedActive;
      else if (select.options.length) select.value = select.options[0].value;
      select.dispatchEvent(new Event("ai-providers-updated"));
    });
    document.dispatchEvent(new Event("ai-providers-updated"));
  }
  window.syncAIProviderSelects = syncAIProviderSelects;

  function createAIProviderSettings() {
    if (aiSettingsInstance?.config?.isConnected) return aiSettingsInstance.status;

    const SVG_NS = "http://www.w3.org/2000/svg";
    const builtinProviders = ["gemini", "deepseek", "openai", "openrouter"];

    const el = (tag, className, text) => {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const svgIcon = (paths) => {
      const node = document.createElementNS(SVG_NS, "svg");
      node.setAttribute("viewBox", "0 0 24 24");
      node.setAttribute("aria-hidden", "true");
      paths.forEach((d) => {
        const p = document.createElementNS(SVG_NS, "path");
        p.setAttribute("d", d);
        node.append(p);
      });
      return node;
    };
    const button = (text, className = "ui-btn ui-btn-ghost ui-btn-compact") => {
      const node = el("button", className, text);
      node.type = "button";
      return node;
    };
    const input = (placeholder, label, type = "text", className = "ui-input") => {
      const node = el("input", className);
      node.type = type;
      node.placeholder = placeholder;
      node.setAttribute("aria-label", label);
      return node;
    };
    const fieldBlock = (labelText, control, helpText) => {
      const wrap = el("div", "settings-field");
      const label = el("label", "settings-field-label", labelText);
      wrap.append(label, control);
      if (helpText) wrap.append(el("p", "settings-field-help", helpText));
      return wrap;
    };
    const settingRow = (titleText, descText, control) => {
      const row = el("div", "settings-row");
      const copy = el("div", "settings-row-copy");
      copy.append(el("strong", "settings-row-title", titleText));
      if (descText) copy.append(el("p", "settings-row-desc", descText));
      row.append(copy, control);
      return row;
    };

    const config = el("div", "settings-layout ai-provider-config");
    const nav = el("nav", "settings-nav");
    nav.setAttribute("aria-label", "Danh mục cài đặt");
    const contentHost = el("div", "settings-content");

    const makeNavItem = (paths, title, sub, active = false) => {
      const btn = button("", `settings-nav-item${active ? " is-active" : ""}`);
      const copy = el("span", "settings-nav-item-copy");
      copy.append(el("span", "", title), el("span", "settings-nav-item-sub", sub));
      btn.append(svgIcon(paths), copy);
      return btn;
    };

    const tabGeneralBtn = makeNavItem(
      ["M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z", "M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"],
      "Chung",
      "Ngôn ngữ & Giao diện",
    );
    const tabPipelineBtn = makeNavItem(
      ["M4 6h16M4 12h16M4 18h10", "M17 15l3 3-3 3"],
      "Pipeline & Clean",
      "Manhwa / Manga · Hybrid API",
    );
    const tabModelsBtn = makeNavItem(
      ["M4 6c0 1.66 3.58 3 8 3s8-1.34 8-3-3.58-3-8-3-8 1.34-8 3Z", "M4 6v6c0 1.66 3.58 3 8 3s8-1.34 8-3V6", "M4 12v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"],
      "Mô hình AI",
      "Provider & Danh sách model",
      true,
    );
    const tabProxyBtn = makeNavItem(
      ["M12 3l7 4v5c0 5-3.5 8.5-7 9-3.5-.5-7-4-7-9V7l7-4Z", "M9 12l2 2 4-4"],
      "Proxy & Xoay key",
      "Cứu lỗi 429 & Multi-key",
    );
    const tabAgentBtn = makeNavItem(
      ["M4 6h16v12H4V6Z", "M8 10l3 2-3 2", "M13 14h3"],
      "Chaos Agent",
      "Chaos",
    );
    nav.append(tabGeneralBtn, tabPipelineBtn, tabModelsBtn, tabProxyBtn, tabAgentBtn);

    const generalPanel = el("section", "settings-panel");
    generalPanel.hidden = true;
    const pipelinePanel = el("section", "settings-panel");
    pipelinePanel.hidden = true;
    const modelsPanel = el("section", "settings-panel");
    const proxyPanel = el("section", "settings-panel");
    proxyPanel.hidden = true;
    const proxyMonitorHost = el("div", "proxy-monitor-host");
    proxyMonitorHost.id = "proxy-monitor-host";
    const rotatePanel = el("div", "key-rotate-panel");
    proxyPanel.append(proxyMonitorHost, rotatePanel);
    const agentPanel = el("section", "settings-panel");
    agentPanel.hidden = true;

    let refreshKeyRotation = async () => {};
    const switchSettingsTab = (tab) => {
      const resolved = ["general", "pipeline", "models", "proxy", "agent"].includes(tab) ? tab : "models";
      tabGeneralBtn.classList.toggle("is-active", resolved === "general");
      tabPipelineBtn.classList.toggle("is-active", resolved === "pipeline");
      tabModelsBtn.classList.toggle("is-active", resolved === "models");
      tabProxyBtn.classList.toggle("is-active", resolved === "proxy");
      tabAgentBtn.classList.toggle("is-active", resolved === "agent");
      generalPanel.hidden = resolved !== "general";
      pipelinePanel.hidden = resolved !== "pipeline";
      modelsPanel.hidden = resolved !== "models";
      proxyPanel.hidden = resolved !== "proxy";
      agentPanel.hidden = resolved !== "agent";
      if (resolved === "pipeline") void loadInpaintSettingsUI();
      if (resolved === "proxy") {
        window.refreshProxyMonitor?.(true);
        void refreshKeyRotation();
      }
    };
    tabGeneralBtn.addEventListener("click", () => switchSettingsTab("general"));
    tabPipelineBtn.addEventListener("click", () => switchSettingsTab("pipeline"));
    tabModelsBtn.addEventListener("click", () => switchSettingsTab("models"));
    tabProxyBtn.addEventListener("click", () => switchSettingsTab("proxy"));
    tabAgentBtn.addEventListener("click", () => switchSettingsTab("agent"));
    document.addEventListener("settings-opened", (e) => {
      if (e.detail?.tab) switchSettingsTab(e.detail.tab);
    });

    const themeSection = el("div", "settings-block");
    themeSection.append(el("strong", "settings-row-title", "Giao diện"));
    const themeGrid = el("div", "settings-theme-grid");
    const themeCards = {};
    const themeDefs = [
      ["light", "Sáng", false, ["M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z", "M12 2v2m0 16v2M2 12h2m16 0h2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"]],
      ["dark", "Tối", false, ["M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"]],
      ["system", "Hệ thống", true, ["M3 4h18a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1Z", "M8 20h8m-4-3v3"]],
    ];
    const syncThemeCards = (mode) => {
      const current = mode || document.documentElement.dataset.theme || "system";
      Object.entries(themeCards).forEach(([key, card]) => {
        card.classList.toggle("is-active", key === current);
        card.setAttribute("aria-pressed", String(key === current));
      });
    };
    themeDefs.forEach(([key, label, wide, paths]) => {
      const card = button("", `settings-theme-card${wide ? " settings-theme-card-wide" : ""}`);
      card.append(svgIcon(paths), el("span", "", label));
      card.addEventListener("click", () => {
        window.setAppTheme?.(key);
        syncThemeCards(key);
      });
      themeCards[key] = card;
      themeGrid.append(card);
    });
    window.addEventListener("app-theme-change", (e) => syncThemeCards(e.detail?.mode));
    syncThemeCards();
    themeSection.append(themeGrid);

    const collapseSelect = el("select", "ui-select settings-row-select");
    [["on_complete", "Khi hoàn tất"], ["keep_open", "Giữ nguyên"]].forEach(([v, l]) => collapseSelect.add(new Option(l, v)));
    collapseSelect.value = localStorage.getItem("manga_agent_collapse_tools") || "on_complete";
    collapseSelect.addEventListener("change", () => localStorage.setItem("manga_agent_collapse_tools", collapseSelect.value));

    const perfSelect = el("select", "ui-select settings-row-select");
    [["detailed", "Chi tiết"], ["compact", "Gọn"]].forEach(([v, l]) => perfSelect.add(new Option(l, v)));
    perfSelect.value = localStorage.getItem("manga_agent_perf_detail") || "detailed";
    perfSelect.addEventListener("change", () => localStorage.setItem("manga_agent_perf_detail", perfSelect.value));

    const langSelect = el("select", "ui-select settings-row-select");
    langSelect.setAttribute("data-ui-lang-select", "1");
    [["vi", "Tiếng Việt (VI)"], ["en", "English (EN)"]].forEach(([v, l]) => langSelect.add(new Option(l, v)));
    langSelect.value = window.getUiLang?.() || localStorage.getItem("manga_ui_lang") || "vi";
    langSelect.addEventListener("change", () => window.setUiLang?.(langSelect.value));
    window.addEventListener("app-lang-change", (e) => {
      if (e.detail?.lang && langSelect.value !== e.detail.lang) langSelect.value = e.detail.lang;
    });

    const inpaintSection = el("div", "settings-block settings-inpaint-block");
    const inpaintHead = el("div", "settings-inpaint-head");
    inpaintHead.append(
      el("strong", "settings-row-title", "Tẩy nền bằng AI (Hybrid API)"),
      el("span", "settings-inpaint-status", ""),
    );
    const inpaintStatusEl = inpaintHead.lastChild;
    const inpaintDesc = el(
      "p",
      "settings-row-desc",
      "Giữ ~85% khung thoại phẳng chạy Smart Fill cục bộ miễn phí (<2ms); chỉ gom các vùng SFX/tranh phức tạp xuyên cả chương thành lưới động 3×4 (tối đa 12 vùng nhỏ), 3×3 (9 vùng vừa) hoặc 2×2 (4 vùng lớn) gửi tới nhà cung cấp AI bạn đã cấu hình.",
    );

    const inpaintMasterRow = el("div", "settings-inpaint-master");
    const inpaintMasterCopy = el("div", "settings-inpaint-master-copy");
    const inpaintMasterTitle = el("strong", "settings-field-label", "Tẩy nền tự động qua API");
    const inpaintMasterHint = el("span", "settings-row-desc", "Đang tắt — chỉ chạy cục bộ (Smart Fill + LaMa, không gọi API).");
    inpaintMasterCopy.append(inpaintMasterTitle, inpaintMasterHint);
    const inpaintMasterBtn = button("", "settings-inpaint-switch");
    inpaintMasterBtn.type = "button";
    inpaintMasterBtn.setAttribute("role", "switch");
    inpaintMasterBtn.setAttribute("aria-checked", "false");
    const inpaintSwitchTrack = el("span", "settings-inpaint-switch-track");
    const inpaintSwitchThumb = el("span", "settings-inpaint-switch-thumb");
    inpaintSwitchTrack.append(inpaintSwitchThumb);
    const inpaintSwitchLabel = el("span", "settings-inpaint-switch-label", "Tắt");
    inpaintMasterBtn.append(inpaintSwitchTrack, inpaintSwitchLabel);
    inpaintMasterRow.append(inpaintMasterCopy, inpaintMasterBtn);

    const inpaintDetails = el("div", "settings-inpaint-details");
    inpaintDetails.hidden = true;

    const inpaintProvider = el("select", "ui-select");
    inpaintProvider.setAttribute("aria-label", "Nhà cung cấp tẩy nền AI");
    const inpaintModelSelect = el("select", "ui-select");
    inpaintModelSelect.setAttribute("aria-label", "Mô hình tẩy nền AI");
    const inpaintModel = input("Nhập ID mô hình ảnh…", "Mô hình tẩy nền AI tùy chỉnh");
    const inpaintQuality = el("select", "ui-select");
    inpaintQuality.setAttribute("aria-label", "Chất lượng tẩy nền AI");
    [
      ["low", "Tiết kiệm (low — khuyến nghị)"],
      ["medium", "Cân bằng (medium)"],
      ["high", "Chi tiết cao (high)"],
    ].forEach(([v, l]) => inpaintQuality.add(new Option(l, v)));

    const inpaintMaxCalls = input("3", "Giới hạn lượt API mỗi chương", "number", "ui-input");
    inpaintMaxCalls.min = "1";
    inpaintMaxCalls.max = "20";
    inpaintMaxCalls.step = "1";

    const makeCheckbox = (labelText) => {
      const wrap = el("label", "settings-inpaint-check");
      const box = document.createElement("input");
      box.type = "checkbox";
      wrap.append(box, el("span", "", labelText));
      return { wrap, box };
    };
    const rescueToggle = makeCheckbox("Chỉ cứu vùng LaMa làm chưa sạch (AI Rescue — chạy LaMa cục bộ trước, giảm 70–85% chi phí API)");
    const atlasToggle = makeCheckbox("Gom lưới động 3×4 / 3×3 / 2×2 (tối đa 12 vùng nhỏ hoặc 9 vùng vừa trong 1 ảnh 1024×1024)");

    const inpaintGrid = el("div", "settings-inpaint-grid");
    const miniField = (labelText, control) => {
      const f = el("label", "settings-inpaint-field");
      f.append(el("span", "settings-field-label", labelText), control);
      return f;
    };
    inpaintGrid.append(
      miniField("Nhà cung cấp AI", inpaintProvider),
      miniField("Mô hình ảnh", inpaintModelSelect),
      miniField("Chất lượng", inpaintQuality),
      miniField("Tối đa lượt API / chương", inpaintMaxCalls),
    );
    const inpaintCustomModelRow = miniField("ID mô hình ảnh tùy chỉnh", inpaintModel);
    inpaintCustomModelRow.hidden = true;
    inpaintDetails.append(inpaintGrid, inpaintCustomModelRow, rescueToggle.wrap, atlasToggle.wrap);
    inpaintSection.append(inpaintHead, inpaintDesc, inpaintMasterRow, inpaintDetails);

    let inpaintHybridOn = false;
    const syncInpaintMasterUI = (on) => {
      inpaintHybridOn = Boolean(on);
      inpaintMasterBtn.classList.toggle("is-on", inpaintHybridOn);
      inpaintMasterBtn.setAttribute("aria-checked", String(inpaintHybridOn));
      inpaintSwitchLabel.textContent = inpaintHybridOn ? "Đang bật" : "Đang tắt";
      inpaintMasterHint.textContent = inpaintHybridOn
        ? "Đang bật — tự động gom vùng khó xuyên chương gửi tới API đã chọn."
        : "Đang tắt — chỉ chạy cục bộ (Smart Fill + LaMa, không gọi API).";
      inpaintDetails.hidden = !inpaintHybridOn;
    };
    syncInpaintMasterUI(false);

    let inpaintReady = false;
    let inpaintLoad = null;
    let inpaintSaveQueue = Promise.resolve();
    let inpaintEditVersion = 0;
    let inpaintModelFetchSeq = 0;
    const CUSTOM_MODEL_OPT = "__custom__";
    const DEFAULT_INPAINT_MODEL = "openai/gpt-image-2.5-flare";
    const getEffectiveInpaintModel = () => (
      inpaintModelSelect.value === CUSTOM_MODEL_OPT
        ? inpaintModel.value.trim()
        : inpaintModelSelect.value.trim()
    );
    const syncInpaintModelOptions = (models, preferredModel, autoSwitch = false) => {
      const unique = [...new Set((Array.isArray(models) ? models : []).map((m) => String(m || "").trim()).filter(Boolean))];
      const wanted = String(preferredModel || "").trim();
      const shouldAutoPick = Boolean(unique.length && (autoSwitch || !wanted || (wanted === DEFAULT_INPAINT_MODEL && !unique.includes(wanted))));
      const effectiveList = (!shouldAutoPick && wanted && !unique.includes(wanted)) ? [wanted, ...unique] : unique;

      inpaintModelSelect.replaceChildren();
      effectiveList.forEach((m) => inpaintModelSelect.add(new Option(m, m)));
      inpaintModelSelect.add(new Option("Nhập ID mô hình khác…", CUSTOM_MODEL_OPT));

      if (effectiveList.length) {
        const chosen = (!shouldAutoPick && wanted && effectiveList.includes(wanted)) ? wanted : effectiveList[0];
        inpaintModelSelect.value = chosen;
        inpaintModel.value = chosen;
        inpaintCustomModelRow.hidden = true;
      } else {
        inpaintModelSelect.value = CUSTOM_MODEL_OPT;
        inpaintModel.value = wanted || DEFAULT_INPAINT_MODEL;
        inpaintCustomModelRow.hidden = false;
      }
    };
    const refreshInpaintModelHints = async (pid, { autoSwitch = false } = {}) => {
      const seq = ++inpaintModelFetchSeq;
      const currentVal = getEffectiveInpaintModel() || inpaintModel.value.trim();
      if (!pid) {
        syncInpaintModelOptions([], currentVal, false);
        return;
      }
      try {
        const res = await fetch(`/api/visual_qc/providers/${encodeURIComponent(pid)}/models`);
        const data = await res.json().catch(() => ({}));
        if (seq !== inpaintModelFetchSeq) return;
        const all = Array.isArray(data.models) ? data.models : [];
        const imgModels = all.filter((m) => /image|imagen|flux|kontext|dall-e|gpt-image/i.test(String(m)));
        const list = (imgModels.length ? imgModels : all.slice(0, 30)).slice(0, 40).reverse();
        const prev = currentVal;
        syncInpaintModelOptions(list, currentVal, autoSwitch);
        if (inpaintReady && getEffectiveInpaintModel() !== prev) void persistInpaintSettings();
      } catch (_err) {
        if (seq !== inpaintModelFetchSeq) return;
        syncInpaintModelOptions([], currentVal, false);
      }
    };

    const loadInpaintSettingsUI = async () => {
      if (inpaintLoad) return inpaintLoad;
      const version = inpaintEditVersion;
      inpaintLoad = (async () => {
      try {
        const res = await fetch("/api/inpaint/settings");
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error("Không đọc được cấu hình AI inpaint");
        if (version !== inpaintEditVersion) return;
        const providers = Array.isArray(data.providers) ? data.providers : [];
        inpaintProvider.replaceChildren();
        if (!providers.length) {
          inpaintProvider.add(new Option("Chưa có nhà cung cấp OpenAI nào có khóa API", ""));
        } else {
          inpaintProvider.add(new Option(`Tự động (${providers[0].label})`, ""));
          for (const p of providers) {
            inpaintProvider.add(new Option(p.label || p.id, p.id));
          }
          if (data.provider_id && providers.some((p) => p.id === data.provider_id)) {
            inpaintProvider.value = data.provider_id;
          }
        }
        const savedModel = data.model || DEFAULT_INPAINT_MODEL;
        syncInpaintModelOptions([savedModel], savedModel, false);
        inpaintQuality.value = ["low", "medium", "high"].includes(data.quality) ? data.quality : "low";
        inpaintMaxCalls.value = String(data.max_api_calls_per_chapter ?? 3);
        syncInpaintMasterUI(Boolean(data.enabled && data.hybrid_auto));
        rescueToggle.box.checked = data.rescue_only !== false;
        atlasToggle.box.checked = data.pack_atlas !== false;
        inpaintReady = true;
        void refreshInpaintModelHints(inpaintProvider.value || providers[0]?.id || "", { autoSwitch: false });
      } catch (_err) {
        inpaintStatusEl.textContent = "Không đọc được cấu hình. Mở lại mục này để thử lại.";
      } finally {
        inpaintLoad = null;
      }
      })();
      return inpaintLoad;
    };

    let saveInpaintTimer = null;
    const persistInpaintSettings = async () => {
      if (!inpaintReady) {
        inpaintStatusEl.textContent = "Không thể lưu khi chưa tải được cấu hình. Mở lại mục này để thử lại.";
        return;
      }
      ++inpaintEditVersion;
      inpaintStatusEl.textContent = "Đang lưu…";
      const hybridOn = Boolean(inpaintHybridOn);
      const cap = Math.max(1, Math.min(20, Number(inpaintMaxCalls.value) || 3));
      inpaintMaxCalls.value = String(cap);
      const payload = {
        enabled: hybridOn,
        hybrid_auto: hybridOn,
        rescue_only: Boolean(rescueToggle.box.checked),
        provider_id: inpaintProvider.value || "",
        model: getEffectiveInpaintModel() || DEFAULT_INPAINT_MODEL,
        quality: ["low", "medium", "high"].includes(inpaintQuality.value) ? inpaintQuality.value : "low",
        max_api_calls_per_chapter: cap,
        pack_atlas: Boolean(atlasToggle.box.checked),
      };
      const version = inpaintEditVersion;
      inpaintSaveQueue = inpaintSaveQueue.then(async () => {
        try {
          const res = await fetch("/api/inpaint/settings", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (version === inpaintEditVersion) inpaintStatusEl.textContent = res.ok ? "Đã lưu" : "Lỗi lưu";
          if (res.ok) document.dispatchEvent(new Event("inpaint-settings-updated"));
        } catch (_err) {
          if (version === inpaintEditVersion) inpaintStatusEl.textContent = "Lỗi kết nối";
        }
      });
      return inpaintSaveQueue;
    };
    const scheduleSaveInpaint = () => {
      clearTimeout(saveInpaintTimer);
      saveInpaintTimer = setTimeout(() => { void persistInpaintSettings(); }, 250);
    };
    inpaintMasterBtn.addEventListener("click", () => {
      syncInpaintMasterUI(!inpaintHybridOn);
      void persistInpaintSettings();
    });
    inpaintProvider.addEventListener("change", () => {
      void refreshInpaintModelHints(inpaintProvider.value, { autoSwitch: true });
      void persistInpaintSettings();
    });
    inpaintModelSelect.addEventListener("change", () => {
      const isCustom = inpaintModelSelect.value === CUSTOM_MODEL_OPT;
      inpaintCustomModelRow.hidden = !isCustom;
      if (!isCustom) {
        inpaintModel.value = inpaintModelSelect.value;
        void persistInpaintSettings();
      } else {
        inpaintModel.focus();
      }
    });
    inpaintQuality.addEventListener("change", () => { void persistInpaintSettings(); });
    rescueToggle.box.addEventListener("change", () => { void persistInpaintSettings(); });
    atlasToggle.box.addEventListener("change", () => { void persistInpaintSettings(); });
    inpaintMaxCalls.addEventListener("change", () => { void persistInpaintSettings(); });
    inpaintModel.addEventListener("input", scheduleSaveInpaint);
    inpaintModel.addEventListener("change", () => { void persistInpaintSettings(); });
    document.addEventListener("ai-providers-updated", () => { void loadInpaintSettingsUI(); });
    tabGeneralBtn.addEventListener("click", () => { void loadInpaintSettingsUI(); });
    void loadInpaintSettingsUI();

    // Selectable Pipeline Mode cards (Manhwa / Manga — blue active state)
    const pipelineModeBlock = el("div", "settings-block");
    pipelineModeBlock.append(el("strong", "settings-row-title", "Chế độ Pipeline mặc định"));
    const pipelineCardsGrid = el("div", "pipeline-cards-grid");
    pipelineCardsGrid.setAttribute("role", "radiogroup");
    pipelineCardsGrid.setAttribute("aria-label", "Chế độ Pipeline mặc định");
    const pipelineCardDefs = [
      {
        id: "manhwa",
        title: "Pipeline Manhwa",
        desc: "Cuộn dọc webtoon: tự cắt lát, ghép Global Seam, đọc trên xuống dưới và tối ưu tẩy nền màu.",
        paths: ["M7 4h10a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z", "M9 9h6M9 13h6M9 17h4"],
      },
      {
        id: "manga",
        title: "Pipeline Manga",
        desc: "Trang đơn / tách spread đôi, đọc phải sang trái (RTL), tối ưu chữ dọc JP/CN và tẩy screentone.",
        paths: ["M4 5a2 2 0 0 1 2-2h5v18H6a2 2 0 0 1-2-2V5Z", "M20 5a2 2 0 0 0-2-2h-5v18h5a2 2 0 0 0 2-2V5Z"],
      },
    ];
    const pipelineCardEls = {};
    const syncPipelineCards = (fmt) => {
      const current = fmt || localStorage.getItem("manga_default_comic_format") || "manhwa";
      Object.entries(pipelineCardEls).forEach(([key, card]) => {
        const selected = key === current;
        card.classList.toggle("is-selected", selected);
        card.setAttribute("aria-checked", String(selected));
      });
    };
    pipelineCardDefs.forEach((def) => {
      const card = button("", "pipeline-card");
      card.setAttribute("role", "radio");
      const icon = svgIcon(def.paths);
      icon.setAttribute("class", "pipeline-card-icon");
      card.append(icon, el("span", "pipeline-card-title", def.title), el("p", "pipeline-card-desc", def.desc));
      card.addEventListener("click", () => {
        localStorage.setItem("manga_default_comic_format", def.id);
        syncPipelineCards(def.id);
        document.dispatchEvent(new CustomEvent("pipeline-settings-updated", { detail: { comic_format: def.id } }));
      });
      pipelineCardEls[def.id] = card;
      pipelineCardsGrid.append(card);
    });
    document.addEventListener("pipeline-settings-updated", (e) => {
      if (e.detail?.comic_format) syncPipelineCards(e.detail.comic_format);
    });
    syncPipelineCards();
    pipelineModeBlock.append(pipelineCardsGrid);

    generalPanel.append(
      settingRow("Ngôn ngữ ứng dụng", "Chọn ngôn ngữ hiển thị toàn bộ giao diện ứng dụng", langSelect),
      themeSection,
    );
    pipelinePanel.append(
      pipelineModeBlock,
      inpaintSection,
    );
    agentPanel.append(
      settingRow("Tự động thu gọn bước chạy", "Chọn thời điểm tự đóng chi tiết công cụ trong Chaos", collapseSelect),
      settingRow("Hiệu năng và mức sử dụng", "Mức độ hiển thị thông tin token, bộ nhớ đệm và thời gian thực thi", perfSelect),
    );

    const status = el("span", "ai-provider-status ai-settings-summary", "Đang kiểm tra cấu hình…");
    const active = el("select", "ui-select ai-active-provider");
    active.setAttribute("aria-label", "Nhà cung cấp AI mặc định");
    active.addEventListener("change", () => {
      localStorage.setItem("manga_ai_active_provider", active.value);
      window.syncAIProviderSelects?.();
    });
    const defaultRow = el("label", "ai-default-row");
    defaultRow.append(el("span", "", "Mặc định"), active);

    const modelsTopBar = el("div", "settings-models-topbar dsh-models-topbar");
    modelsTopBar.append(
      el("p", "settings-intro-note", "Nhập khóa API để dùng các mô hình từ những nhà cung cấp bên dưới."),
      defaultRow,
    );

    const providerListWrap = el("div", "dsh-provider-list");
    const addProviderCardBtn = button("+ Thêm nhà cung cấp", "dsh-add-provider-btn");
    const inlineEditorWrap = el("div", "dsh-provider-editor-shell");

    // Preserve hidden compatibility references for existing element wiring
    const customNote = el("p", "settings-intro-note");
    customNote.hidden = true;
    const customId = input("acme-gateway", "Mã định danh nhà cung cấp");
    customId.pattern = "[a-z0-9][a-z0-9_\\-]{0,63}";
    const customLabel = input("Tên hiển thị (VD: MiniRouter)", "Tên hiển thị");
    const customBase = input("https://gateway.example/v1", "URL gốc (Base URL)");
    const customProtocol = el("select", "ui-select");
    customProtocol.setAttribute("aria-label", "Giao thức API");
    customProtocol.add(new Option("OpenAI Chat Completions", "openai"));
    customProtocol.add(new Option("Gemini API", "gemini"));
    const customKey = input("Nhập khóa API của bạn", "Khóa API", "password", "ui-input api-key-input");
    customKey.autocomplete = "new-password";

    const customStatus = el("span", "ai-provider-status");
    const customSave = button("Áp dụng", "ui-btn ui-btn-primary ui-btn-compact");
    const customCancel = button("Hủy", "ui-btn ui-btn-ghost ui-btn-compact");
    const customAdd = button("Thêm khóa", "ui-btn ui-btn-ghost ui-btn-compact");
    customAdd.title = "Giữ lại các khóa đã lưu và bổ sung thêm khóa này";
    const customClear = button("Xóa", "dsh-danger-link");
    customClear.hidden = true;
    const customActions = el("div", "dsh-editor-footer");
    const leftActions = el("div", "settings-action-group");
    leftActions.append(customAdd, customClear, customStatus);
    const rightActions = el("div", "settings-action-group");
    rightActions.append(customCancel, customSave);
    customActions.append(leftActions, rightActions);

    const modelsHeader = el("div", "dsh-models-section-head");
    const modelsTitleGroup = el("div", "dsh-models-title-group");
    const modelsTitle = el("strong", "settings-field-label", "Models");
    const modelsMetaHint = el("span", "dsh-models-subhint", "Đã cấu hình");
    modelsTitleGroup.append(modelsTitle, modelsMetaHint);
    const fetchModelsBtn = button("Tải danh sách mô hình", "settings-fetch-btn");
    modelsHeader.append(modelsTitleGroup, fetchModelsBtn);

    const modelsFilter = input("Tìm nhanh mô hình…", "Tìm mô hình trong danh sách");
    modelsFilter.className = "ui-input settings-models-filter";
    modelsFilter.hidden = true;
    const modelsBox = el("div", "settings-models-box dsh-models-list");
    const addModelBtn = button("+ Add model", "ui-btn ui-btn-ghost ui-btn-compact dsh-add-model-btn");

    const editorHeader = el("div", "dsh-editor-header");
    const editorTitleWrap = el("div", "dsh-provider-identity");
    const editorNameEl = el("strong", "dsh-provider-name", "Nhà cung cấp mới");
    const editorIdEl = el("span", "dsh-provider-slug", "");
    const editorBadgeEl = el("span", "dsh-custom-badge", "Custom");
    const editorDotEl = el("span", "dsh-status-dot");
    editorTitleWrap.append(editorNameEl, editorIdEl, editorBadgeEl, editorDotEl);
    const editorTopDel = button("Xóa", "dsh-danger-link");
    editorHeader.append(editorTitleWrap, editorTopDel);

    const metaGrid = el("div", "dsh-field-grid-2");
    metaGrid.append(
      fieldBlock("Mã định danh nhà cung cấp", customId, "Viết thường (a-z, 0-9, -)."),
      fieldBlock("Tên hiển thị", customLabel),
    );
    const connGrid = el("div", "dsh-field-grid-2");
    connGrid.append(
      fieldBlock("API protocol", customProtocol),
      fieldBlock("Base URL", customBase),
    );

    const apiKeySection = el("div", "dsh-apikey-section");
    const apiKeyLabel = el("span", "settings-field-label", "API key");
    const apiKeyRow = el("div", "dsh-apikey-row");
    const apiKeyHint = el("span", "dsh-apikey-mask", "");
    apiKeyHint.hidden = true;
    apiKeyRow.append(apiKeyHint, customKey);
    apiKeySection.append(apiKeyLabel, apiKeyRow);

    const editorDivider = el("hr", "dsh-divider");
    inlineEditorWrap.append(
      editorHeader,
      metaGrid,
      connGrid,
      apiKeySection,
      editorDivider,
      modelsHeader,
      modelsFilter,
      modelsBox,
      addModelBtn,
      customActions,
    );

    modelsPanel.append(
      modelsTopBar,
      providerListWrap,
      addProviderCardBtn,
    );

    const rotateCard = el("div", "key-rotate-card");
    const rotateHead = el("div", "key-rotate-head");
    rotateHead.append(
      el("h3", "key-rotate-title", "Xoay vòng nhiều khóa API"),
      el("span", "key-rotate-pill", "Mỗi dòng 1 khóa · tự nhận diện"),
    );
    const rotateIntro = el(
      "p",
      "settings-row-desc",
      "Nhập URL gốc (Base URL) của nhà cung cấp ở dòng đầu, rồi dán toàn bộ danh sách khóa API vào khung bên dưới (mỗi dòng một khóa). Ứng dụng sẽ tự tách từng dòng và xoay vòng khi gửi yêu cầu.",
    );
    const rotateQuickBar = el("div", "key-rotate-quick");
    const rotateBaseInput = input("https://apihub.agnes-ai.com/v1", "URL gốc (Base URL)");
    rotateBaseInput.autocomplete = "off";
    rotateBaseInput.spellcheck = false;

    const rotateTextarea = el("textarea", "key-rotate-textarea");
    rotateTextarea.rows = 10;
    rotateTextarea.spellcheck = false;
    rotateTextarea.autocomplete = "off";
    rotateTextarea.placeholder = "sk-...\nsk-...\nsk-...";
    rotateTextarea.setAttribute("aria-label", "Danh sách khóa API (mỗi dòng một khóa)");

    const rotateMeta = el("div", "key-rotate-meta");
    const rotateDetected = el("span", "key-rotate-detected", "Chưa nhập khóa nào");
    const rotateHint = el("span", "", "Tự bỏ dòng trống, dấu phẩy cuối dòng và khóa trùng lặp");
    rotateMeta.append(rotateDetected, rotateHint);

    const parseKeyLinesClient = (raw) => {
      const seen = new Set();
      const keys = [];
      let duplicates = 0;
      for (const line of String(raw || "").split(/\r?\n/)) {
        let token = line.trim();
        if (!token || token.startsWith("#") || token.startsWith("//")) continue;
        token = token.replace(/[,;]+$/, "").trim();
        if (token.length >= 2 && ((token.startsWith('"') && token.endsWith('"')) || (token.startsWith("'") && token.endsWith("'")))) {
          token = token.slice(1, -1).trim();
        }
        if (!token) continue;
        if (seen.has(token)) {
          duplicates += 1;
          continue;
        }
        seen.add(token);
        keys.push(token);
      }
      return { keys, duplicates };
    };

    const updateRotateCounter = () => {
      const { keys, duplicates } = parseKeyLinesClient(rotateTextarea.value);
      if (!keys.length) {
        rotateDetected.textContent = "Chưa nhập khóa nào";
      } else if (duplicates > 0) {
        rotateDetected.textContent = `Đã nhận diện ${keys.length} khóa hợp lệ (bỏ qua ${duplicates} dòng trùng)`;
      } else {
        rotateDetected.textContent = `Đã nhận diện ${keys.length} khóa hợp lệ`;
      }
    };
    rotateTextarea.addEventListener("input", updateRotateCounter);

    const rotateSaveBtn = button("Lưu & thay thế", "ui-btn ui-btn-primary ui-btn-compact");
    const rotateAppendBtn = button("Bổ sung vào danh sách", "ui-btn ui-btn-ghost ui-btn-compact");
    const rotateClearInputBtn = button("Xóa ô nhập", "ui-btn ui-btn-ghost ui-btn-compact");
    rotateClearInputBtn.addEventListener("click", () => {
      rotateTextarea.value = "";
      updateRotateCounter();
      rotateTextarea.focus();
    });
    const rotateActions = el("div", "key-rotate-actions");
    rotateActions.append(rotateSaveBtn, rotateAppendBtn, rotateClearInputBtn);

    rotateCard.append(
      rotateHead,
      rotateIntro,
      rotateQuickBar,
      fieldBlock("URL gốc (Base URL)", rotateBaseInput),
      fieldBlock("Danh sách khóa API (mỗi dòng một khóa)", rotateTextarea),
      rotateMeta,
      rotateActions,
    );

    const rotatePoolsCard = el("div", "key-rotate-card");
    rotatePoolsCard.append(el("h3", "key-rotate-title", "Danh sách xoay key đang lưu"));
    const rotatePoolsList = el("div", "key-rotate-pools");
    rotatePoolsCard.append(rotatePoolsList);

    rotatePanel.append(rotateCard, rotatePoolsCard);

    const renderKeyRotationPools = (pools) => {
      const list = Array.isArray(pools) ? pools : [];
      rotateQuickBar.replaceChildren();
      list.forEach((pool) => {
        const pill = button(
          pool.count > 1 ? `${pool.label} (${pool.count})` : pool.label,
          "settings-provider-pill",
        );
        pill.title = pool.api_base || "";
        pill.addEventListener("click", () => {
          rotateBaseInput.value = pool.api_base || "";
          rotateTextarea.focus();
        });
        rotateQuickBar.append(pill);
      });

      if (!list.length) {
        rotatePoolsList.replaceChildren(
          el("p", "proxy-monitor-empty", "Chưa có nhóm khóa xoay vòng nào được lưu."),
        );
        return;
      }

      const rows = list.map((pool) => {
        const row = el("div", "key-rotate-pool-row");
        const top = el("div", "key-rotate-pool-top");
        const info = el("div", "key-rotate-pool-info");
        info.append(
          el("strong", "key-rotate-pool-name", `${pool.label} · ${pool.count} khóa${pool.count > 1 ? " · đang xoay" : ""}`),
          el("span", "key-rotate-pool-url", pool.api_base || ""),
        );
        const rowActions = el("div", "key-rotate-actions");
        const pickBtn = button("Chọn sửa", "ui-btn ui-btn-ghost ui-btn-compact");
        pickBtn.addEventListener("click", () => {
          rotateBaseInput.value = pool.api_base || "";
          rotateTextarea.focus();
        });
        const delBtn = button("Xóa hết khóa", "ai-link-btn");
        delBtn.addEventListener("click", async () => {
          delBtn.disabled = true;
          try {
            const resp = await fetch(`/api/visual_qc/key-rotation/${encodeURIComponent(pool.id)}`, { method: "DELETE" });
            const body = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(body.detail || `HTTP ${resp.status}`);
            window.showToast?.(`Đã xóa toàn bộ khóa của ${pool.label}.`, "success");
            await Promise.all([refresh(), refreshKeyRotation()]);
          } catch (err) {
            window.showToast?.("Không thể xóa khóa: " + err.message, "error");
          } finally {
            delBtn.disabled = false;
          }
        });
        rowActions.append(pickBtn, delBtn);
        top.append(info, rowActions);
        row.append(top);

        const hints = Array.isArray(pool.key_hints) ? pool.key_hints : [];
        if (hints.length) {
          const chips = el("div", "key-rotate-chips");
          hints.forEach((hint, idx) => {
            chips.append(el("span", "key-rotate-chip", `#${idx + 1} ${hint}`));
          });
          row.append(chips);
        }
        return row;
      });
      rotatePoolsList.replaceChildren(...rows);
    };

    refreshKeyRotation = async () => {
      try {
        const resp = await fetch("/api/visual_qc/key-rotation");
        if (!resp.ok) return;
        const data = await resp.json();
        renderKeyRotationPools(data.pools || []);
      } catch (_) {}
    };

    const saveKeyRotation = async (append) => {
      const baseUrl = rotateBaseInput.value.trim();
      const { keys } = parseKeyLinesClient(rotateTextarea.value);
      if (!baseUrl) {
        return window.showToast?.("Vui lòng nhập URL gốc (Base URL) ở dòng đầu.", "error");
      }
      if (!keys.length) {
        return window.showToast?.("Vui lòng nhập ít nhất 1 khóa API (mỗi dòng một khóa).", "error");
      }
      rotateSaveBtn.disabled = rotateAppendBtn.disabled = true;
      try {
        const resp = await fetch("/api/visual_qc/key-rotation", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base_url: baseUrl,
            keys_text: rotateTextarea.value,
            append,
          }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
        rotateBaseInput.value = data.api_base || baseUrl;
        rotateTextarea.value = "";
        updateRotateCounter();
        window.showToast?.(
          `Đã lưu ${data.count} khóa xoay vòng cho ${data.label} (${data.api_base}).`,
          "success",
        );
        await Promise.all([refresh(), refreshKeyRotation()]);
      } catch (err) {
        window.showToast?.("Không thể lưu danh sách khóa: " + err.message, "error");
      } finally {
        rotateSaveBtn.disabled = rotateAppendBtn.disabled = false;
      }
    };
    rotateSaveBtn.addEventListener("click", () => saveKeyRotation(false));
    rotateAppendBtn.addEventListener("click", () => saveKeyRotation(true));

    contentHost.append(generalPanel, pipelinePanel, modelsPanel, proxyPanel, agentPanel);
    config.append(nav, contentHost);

    let selectedProviderId = "";
    let idManuallyEdited = false;
    let currentModelsList = [];
    let modelFetchSeq = 0;

    const slugifyId = (text) => text
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[đĐ]/g, "d")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 56);

    customId.addEventListener("input", () => {
      idManuallyEdited = Boolean(customId.value.trim());
    });
    customLabel.addEventListener("input", () => {
      if (!selectedProviderId && !idManuallyEdited) {
        let derived = slugifyId(customLabel.value.trim());
        if (builtinProviders.includes(derived)) derived = `${derived}-custom`;
        customId.value = derived;
      }
    });

    const customProviderId = () => {
      if (selectedProviderId) return selectedProviderId;
      let id = customId.value.trim().toLowerCase() || slugifyId(customLabel.value.trim());
      if (builtinProviders.includes(id)) id = `${id}-custom`;
      return id;
    };

    let expandedKey = "";
    let cachedUserInfos = [];

    const loadModelMeta = (providerId, modelId) => {
      try {
        const raw = localStorage.getItem(`manga_model_meta_${providerId}_${modelId}`);
        if (raw) return JSON.parse(raw);
      } catch (_) {}
      return {
        displayName: "",
        contextWindow: "",
        maxOutputTokens: "",
        inputText: true,
        inputImage: true,
        reasoningEnabled: true,
        reasoningLevels: [
          { level: "low", apiValue: "low" },
          { level: "medium", apiValue: "medium" },
          { level: "high", apiValue: "high" },
        ],
      };
    };

    const saveModelMeta = (providerId, modelId, meta) => {
      try {
        localStorage.setItem(`manga_model_meta_${providerId}_${modelId}`, JSON.stringify(meta));
      } catch (_) {}
    };

    const fmtTokCap = (n) => {
      const v = Number(n);
      if (!Number.isFinite(v) || v <= 0) return "";
      if (v >= 1_000_000) return `${Math.round((v / 1_000_000) * 10) / 10}M`;
      if (v >= 1_000) return `${Math.round(v / 1_000)}K`;
      return String(v);
    };

    const renderModelsBox = (providerId, models) => {
      currentModelsList = Array.isArray(models) ? models : [];
      const detailsMap = window.aiModelCache?.getModelDetails?.(providerId) || {};
      modelsFilter.hidden = currentModelsList.length <= 6;
      modelsMetaHint.textContent = currentModelsList.length ? `${currentModelsList.length} model` : "Chưa tải";
      const query = modelsFilter.value.trim().toLowerCase();
      const filtered = query
        ? currentModelsList.filter((m) => {
            const det = detailsMap[m];
            const disp = (det?.name || "").toLowerCase();
            return m.toLowerCase().includes(query) || (disp && disp.includes(query));
          })
        : currentModelsList;
      if (!filtered.length) {
        modelsBox.className = "settings-models-box dsh-models-list is-empty";
        modelsBox.replaceChildren(
          el("p", "settings-models-empty", currentModelsList.length ? "Không tìm thấy mô hình phù hợp." : "Chưa có mô hình nào được tải. Lưu nhà cung cấp hoặc nhấn 'Tải danh sách mô hình'."),
        );
        return;
      }
      modelsBox.className = "settings-models-box dsh-models-list";
      const activeModel = localStorage.getItem(`manga_agent_model_${providerId}`) || localStorage.getItem(`manga_ai_model_${providerId}`) || currentModelsList[0];
      const items = filtered.slice(0, 500).map((modelId) => {
        const isDraft = modelId.startsWith("__new_model_");
        const metaKey = modelId;
        const meta = loadModelMeta(providerId, metaKey);
        const det = !isDraft ? detailsMap[modelId] : null;
        if (det) {
          if (!meta.displayName && det.name) meta.displayName = det.name;
          if (!meta.contextWindow && det.context_window) meta.contextWindow = fmtTokCap(det.context_window);
          if (!meta.maxOutputTokens && det.max_output_tokens) meta.maxOutputTokens = fmtTokCap(det.max_output_tokens);
          if (typeof det.input_image === "boolean" && localStorage.getItem(`manga_model_meta_${providerId}_${metaKey}`) === null) {
            meta.inputImage = det.input_image;
          }
        }
        const item = el("details", "settings-model-item dsh-model-item");
        if (isDraft) item.open = true;
        const sum = el("summary", "settings-model-summary dsh-model-summary");
        const left = el("div", "dsh-model-title");
        const idCode = el("code", "settings-model-id", isDraft ? (meta.draftId || "New model") : modelId);
        left.append(idCode);
        const shownName = meta.displayName && meta.displayName !== modelId ? meta.displayName : "";
        const subName = el("span", "dsh-model-display", shownName);
        left.append(subName);
        const isDefault = !isDraft && modelId === activeModel;
        const pickBtn = button(isDefault ? "Mặc định" : "Chọn", `ui-btn ui-btn-compact ${isDefault ? "is-active" : "ui-btn-ghost"}`);
        pickBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          const finalId = isDraft ? (meta.draftId || "").trim() : modelId;
          if (!finalId) return;
          localStorage.setItem(`manga_ai_model_${providerId}`, finalId);
          localStorage.setItem(`manga_agent_model_${providerId}`, finalId);
          localStorage.setItem(`manga_translation_vision_model_${providerId}`, finalId);
          renderModelsBox(providerId, currentModelsList);
          window.syncAIProviderSelects?.();
        });
        const delModelBtn = button("×", "dsh-icon-del");
        delModelBtn.title = "Xóa model";
        delModelBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          currentModelsList = currentModelsList.filter((m) => m !== modelId);
          renderModelsBox(providerId, currentModelsList);
        });
        sum.append(left, pickBtn, el("span", "dsh-chevron", "›"), delModelBtn);

        // Layer 3: Expanded model metadata editor
        const body = el("div", "settings-model-body dsh-model-body");
        const topRow = el("div", "dsh-field-grid-2");
        const idRead = input("Model ID", "Model ID");
        idRead.value = isDraft ? (meta.draftId || "") : modelId;
        idRead.readOnly = !isDraft;
        if (isDraft) {
          idRead.addEventListener("input", () => {
            meta.draftId = idRead.value;
            idCode.textContent = idRead.value.trim() || "New model";
            saveModelMeta(providerId, metaKey, meta);
          });
        }
        const dispInput = input("Display name", "Display name");
        dispInput.value = meta.displayName || "";
        dispInput.addEventListener("input", () => {
          meta.displayName = dispInput.value;
          subName.textContent = dispInput.value;
          saveModelMeta(providerId, metaKey, meta);
        });
        topRow.append(idRead, dispInput);

        const capRow = el("div", "dsh-field-grid-2");
        const ctxInput = input("1M", "Context window");
        ctxInput.value = meta.contextWindow || "";
        ctxInput.addEventListener("input", () => { meta.contextWindow = ctxInput.value; saveModelMeta(providerId, modelId, meta); });
        const maxOutInput = input("128K", "Max output tokens");
        maxOutInput.value = meta.maxOutputTokens || "";
        maxOutInput.addEventListener("input", () => { meta.maxOutputTokens = maxOutInput.value; saveModelMeta(providerId, modelId, meta); });
        capRow.append(fieldBlock("Context window", ctxInput), fieldBlock("Max output tokens", maxOutInput));

        const ioWrap = el("div", "dsh-input-types");
        ioWrap.append(el("span", "settings-field-help", "Input types"));
        const ioRow = el("div", "dsh-checkbox-row");
        const mkChk = (label, key) => {
          const l = el("label", "dsh-check-label");
          const c = document.createElement("input");
          c.type = "checkbox";
          c.checked = meta[key] !== false;
          c.addEventListener("change", () => { meta[key] = c.checked; saveModelMeta(providerId, modelId, meta); });
          l.append(c, document.createTextNode(label));
          return l;
        };
        ioRow.append(mkChk("Text", "inputText"), mkChk("Image", "inputImage"));
        ioWrap.append(ioRow);

        const rsWrap = el("div", "dsh-reasoning-section");
        const rsHead = el("div", "dsh-reasoning-head");
        rsHead.append(el("span", "settings-field-help", "Reasoning levels"));
        const rsToggle = document.createElement("input");
        rsToggle.type = "checkbox";
        rsToggle.className = "dsh-toggle";
        rsToggle.checked = meta.reasoningEnabled !== false;
        const rsList = el("div", "dsh-reasoning-list");
        rsList.hidden = !rsToggle.checked;
        rsToggle.addEventListener("change", () => {
          meta.reasoningEnabled = rsToggle.checked;
          rsList.hidden = !rsToggle.checked;
          saveModelMeta(providerId, modelId, meta);
        });
        rsHead.append(rsToggle);

        const LEVEL_ORDER = ["low", "medium", "high", "xhigh", "max"];
        const ALL_LEVELS = ["off", "low", "medium", "high", "xhigh", "max"];
        const renderLevels = () => {
          rsList.replaceChildren();
          const levels = meta.reasoningLevels || [];
          const hdr = el("div", "dsh-reasoning-row is-hdr");
          hdr.append(el("span", "", "Level"), el("span", "", "API value"), el("span", "", ""));
          rsList.append(hdr);
          levels.forEach((lv, idx) => {
            const row = el("div", "dsh-reasoning-row");
            const sel = el("select", "ui-select");
            ALL_LEVELS.forEach((o) => sel.add(new Option(o, o)));
            sel.value = lv.level || "medium";
            sel.addEventListener("change", () => {
              const prev = lv.level;
              lv.level = sel.value;
              if (!lv.apiValue || lv.apiValue === prev) {
                lv.apiValue = sel.value === "off" ? "" : sel.value;
                valIn.value = lv.apiValue;
              }
              valIn.placeholder = lv.level === "off" ? "Turns reasoning off" : lv.level;
              saveModelMeta(providerId, modelId, meta);
            });
            const valIn = input(lv.level === "off" ? "Turns reasoning off" : lv.level, "API value");
            valIn.value = lv.apiValue || "";
            valIn.addEventListener("input", () => { lv.apiValue = valIn.value; saveModelMeta(providerId, modelId, meta); });
            const delBtn = button("×", "dsh-icon-del");
            delBtn.title = "Xóa mức";
            delBtn.addEventListener("click", () => {
              meta.reasoningLevels.splice(idx, 1);
              saveModelMeta(providerId, modelId, meta);
              renderLevels();
            });
            row.append(sel, valIn, delBtn);
            rsList.append(row);
          });
          const used = new Set(levels.map((l) => l.level));
          const nextLevel = LEVEL_ORDER.find((o) => !used.has(o)) || ALL_LEVELS.find((o) => !used.has(o));
          const addLvBtn = button("+ Add level", "ui-btn ui-btn-ghost ui-btn-compact");
          addLvBtn.disabled = !nextLevel;
          addLvBtn.addEventListener("click", () => {
            if (!nextLevel) return;
            meta.reasoningLevels = meta.reasoningLevels || [];
            meta.reasoningLevels.push({
              level: nextLevel,
              apiValue: nextLevel === "off" ? "" : nextLevel,
            });
            saveModelMeta(providerId, modelId, meta);
            renderLevels();
          });
          rsList.append(addLvBtn);
        };
        renderLevels();
        rsWrap.append(rsHead, rsList);

        body.append(topRow, capRow, ioWrap, rsWrap);
        item.append(sum, body);
        return item;
      });
      modelsBox.replaceChildren(...items);
    };

    modelsFilter.addEventListener("input", () => {
      renderModelsBox(customProviderId(), currentModelsList);
    });

    const fetchProviderModels = async (providerId, silent = false) => {
      if (!providerId) return window.showToast?.("Hãy chọn hoặc lưu nhà cung cấp trước.", "error");
      const seq = ++modelFetchSeq;
      fetchModelsBtn.disabled = true;
      fetchModelsBtn.textContent = "Đang tải…";
      try {
        const cacheApi = window.aiModelCache;
        let models;
        if (cacheApi?.fetchModels) {
          models = await cacheApi.fetchModels(providerId, {
            force: !silent,
            onFresh: (fresh) => {
              if (seq === modelFetchSeq && selectedProviderId === providerId) {
                renderModelsBox(providerId, fresh);
              }
            },
          });
        } else {
          const res = await fetch(`/api/visual_qc/providers/${encodeURIComponent(providerId)}/models${silent ? "" : "?refresh=1"}`);
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
          models = data.models || [];
        }
        if (seq !== modelFetchSeq || selectedProviderId !== providerId) return;
        const list = Array.isArray(models) ? models : [];
        if (list.length && !localStorage.getItem(`manga_ai_model_${providerId}`)) {
          localStorage.setItem(`manga_ai_model_${providerId}`, list[0]);
          localStorage.setItem(`manga_agent_model_${providerId}`, list[0]);
          localStorage.setItem(`manga_translation_vision_model_${providerId}`, list[0]);
        }
        renderModelsBox(providerId, list);
        if (!silent) window.showToast?.(`Đã tải ${list.length} mô hình.`, "success");
      } catch (err) {
        if (seq === modelFetchSeq && selectedProviderId === providerId) renderModelsBox(providerId, []);
        if (!silent) window.showToast?.("Không thể tải danh sách mô hình: " + err.message, "error");
      } finally {
        if (seq === modelFetchSeq) {
          fetchModelsBtn.disabled = false;
          fetchModelsBtn.textContent = "Tải danh sách mô hình";
        }
      }
    };
    fetchModelsBtn.addEventListener("click", () => fetchProviderModels(customProviderId(), false));

    const deleteProvider = async (id, label) => {
      if (!id) return;
      customClear.disabled = editorTopDel.disabled = true;
      try {
        const response = await fetch(`/api/visual_qc/providers/${encodeURIComponent(id)}/key?remove_config=true&provider_label=${encodeURIComponent(label || id)}`, { method: "DELETE" });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        window.aiModelCache?.invalidate?.(id);
        localStorage.removeItem(`manga_ai_model_${id}`);
        localStorage.removeItem(`manga_agent_model_${id}`);
        localStorage.removeItem(`manga_translation_vision_model_${id}`);
        window.showToast?.(`Đã xóa nhà cung cấp ${label || id}.`, "success");
        selectedProviderId = "";
        expandedKey = "";
        await refresh();
      } catch (err) {
        window.showToast?.("Không thể xóa nhà cung cấp: " + err.message, "error");
      } finally {
        customClear.disabled = editorTopDel.disabled = false;
      }
    };

    const renderProviderCards = () => {
      providerListWrap.replaceChildren();
      cachedUserInfos.forEach((info) => {
        const isEditing = expandedKey === info.id;
        if (isEditing) {
          inlineEditorWrap.className = "dsh-provider-editor-shell is-open";
          providerListWrap.append(inlineEditorWrap);
          return;
        }
        const card = el("div", "dsh-provider-card");
        const identity = el("div", "dsh-provider-identity");
        identity.append(el("strong", "dsh-provider-name", info.label || info.id));
        if (!info.builtin) identity.append(el("span", "dsh-custom-badge", "Custom"));
        const dot = el("span", `dsh-status-dot${info.configured ? " is-ok" : ""}`);
        dot.title = info.configured ? (info.count > 1 ? `Đã kết nối · ${info.count} khóa` : "Đã kết nối") : "Chưa có khóa";
        identity.append(dot);
        if (info.configured && info.count > 1) {
          identity.append(el("span", "dsh-provider-slug", `${info.count} keys`));
        }
        const actions = el("div", "dsh-provider-actions");
        const editBtn = button("Edit", "ui-btn ui-btn-ghost ui-btn-compact");
        editBtn.addEventListener("click", () => selectProviderTab(info));
        actions.append(editBtn);
        if (!info.builtin || info.configured) {
          const delBtn = button("Delete", "dsh-danger-link");
          delBtn.addEventListener("click", () => deleteProvider(info.id, info.label || info.id));
          actions.append(delBtn);
        }
        card.append(identity, actions);
        providerListWrap.append(card);
      });
      if (expandedKey === "__new__") {
        inlineEditorWrap.className = "dsh-provider-editor-shell is-open";
        providerListWrap.append(inlineEditorWrap);
      }
      addProviderCardBtn.hidden = expandedKey === "__new__";
    };

    const selectProviderTab = (info, collapse = false) => {
      modelFetchSeq += 1;
      fetchModelsBtn.disabled = false;
      fetchModelsBtn.textContent = "Tải danh sách mô hình";
      if (collapse) {
        expandedKey = "";
        selectedProviderId = "";
        renderProviderCards();
        return;
      }
      const geminiOpt = [...customProtocol.options].find((o) => o.value === "gemini");
      const allowGemini = Boolean(info?.builtin && info?.protocol === "gemini");
      if (geminiOpt) {
        geminiOpt.disabled = !allowGemini;
        geminiOpt.hidden = !allowGemini;
      }
      if (!info) {
        expandedKey = "__new__";
        selectedProviderId = "";
        idManuallyEdited = false;
        editorNameEl.textContent = "Add model provider";
        editorIdEl.textContent = "";
        editorBadgeEl.hidden = false;
        editorDotEl.className = "dsh-status-dot";
        editorTopDel.hidden = true;
        customSave.textContent = "Create provider";
        customId.disabled = false;
        customId.value = "";
        customLabel.value = "";
        customBase.value = "";
        customProtocol.value = "openai";
        customKey.value = "";
        customKey.placeholder = "Nhập khóa API của bạn";
        apiKeyHint.hidden = true;
        customStatus.textContent = "";
        customClear.hidden = true;
        modelsFilter.value = "";
        renderModelsBox("", []);
      } else {
        expandedKey = info.id;
        selectedProviderId = info.id;
        idManuallyEdited = true;
        editorNameEl.textContent = info.label || info.id || "";
        editorIdEl.textContent = info.id || "";
        editorBadgeEl.hidden = Boolean(info.builtin);
        editorDotEl.className = `dsh-status-dot${info.configured ? " is-ok" : ""}`;
        editorTopDel.hidden = false;
        customSave.textContent = "Apply";
        customId.disabled = true;
        customId.value = info.id || "";
        customLabel.value = info.label || info.id || "";
        customBase.value = info.api_base || "";
        customProtocol.value = allowGemini ? "gemini" : (info.protocol || "openai");
        if (!allowGemini && customProtocol.value === "gemini") customProtocol.value = "openai";
        customKey.value = "";
        customKey.placeholder = info.configured ? "Nhập khóa mới để thay thế hoặc bổ sung" : "Nhập khóa API của bạn";
        apiKeyHint.hidden = !info.configured;
        apiKeyHint.textContent = info.key_hint || "••••••••••••••••";
        customStatus.textContent = info.configured ? (info.count > 1 ? `${info.count} keys` : "Đã kết nối") : "Chưa có khóa";
        customStatus.classList.toggle("configured", Boolean(info.configured));
        customClear.hidden = true;
        modelsFilter.value = "";
        void fetchProviderModels(info.id, true);
      }
      renderProviderCards();
    };

    customCancel.addEventListener("click", () => selectProviderTab(null, true));
    editorTopDel.addEventListener("click", () => deleteProvider(customProviderId(), customLabel.value.trim() || customProviderId()));
    addProviderCardBtn.addEventListener("click", () => selectProviderTab(null));
    addModelBtn.addEventListener("click", () => {
      const pid = customProviderId() || "__new__";
      const draftKey = `__new_model_${Date.now()}`;
      currentModelsList = [draftKey, ...currentModelsList];
      renderModelsBox(pid, currentModelsList);
      const firstInput = modelsBox.querySelector("details.dsh-model-item input");
      firstInput?.focus();
    });

    const saveCustom = async (append) => {
      const id = customProviderId();
      if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)) return window.showToast?.("Mã định danh nhà cung cấp chỉ gồm chữ thường, số, dấu gạch ngang hoặc gạch dưới.", "error");
      const curInfo = cachedUserInfos.find((info) => info.id === id);
      const keyVal = customKey.value.trim();
      const canReuseKey = !append && Boolean(curInfo?.configured);
      if (!customLabel.value.trim() || !customBase.value.trim() || (!keyVal && !canReuseKey)) {
        return window.showToast?.("Vui lòng nhập Tên hiển thị, URL gốc và Khóa API.", "error");
      }
      customSave.disabled = customAdd.disabled = true;
      try {
        const response = await fetch(`/api/visual_qc/providers/${encodeURIComponent(id)}/key`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            api_key: keyVal, provider_label: customLabel.value.trim(),
            provider_protocol: customProtocol.value || "openai", provider_api_base: customBase.value.trim(), append,
          }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        window.aiModelCache?.invalidate?.(id);
        selectedProviderId = id;
        expandedKey = "";
        window.showToast?.(`Đã lưu nhà cung cấp ${customLabel.value.trim()} (${data.api_base || ""}, ${data.count || 1} khóa).`, "success");
        await refresh();
      } catch (err) {
        window.showToast?.("Không thể lưu nhà cung cấp: " + err.message, "error");
      } finally {
        customSave.disabled = customAdd.disabled = false;
      }
    };
    customSave.addEventListener("click", () => saveCustom(false));
    customAdd.addEventListener("click", () => saveCustom(true));
    customClear.addEventListener("click", () => deleteProvider(customProviderId(), customLabel.value.trim() || customProviderId()));

    const setStatus = (node, configured, text) => {
      node.textContent = text;
      node.classList.toggle("configured", configured);
    };

    async function refresh() {
      try {
        const response = await fetch("/api/visual_qc/settings");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        window.aiProviderSettings = data.providers || {};
        const userInfos = Object.values(data.providers || {}).filter((info) => !info.builtin || info.configured);
        const ready = userInfos.filter((info) => info.configured).length;
        cachedUserInfos = userInfos;

        defaultRow.hidden = !userInfos.length;
        active.replaceChildren(...userInfos.map((info) => new Option(info.label || info.id, info.id)));
        const savedDefault = localStorage.getItem("manga_ai_active_provider");
        if (savedDefault && [...active.options].some((option) => option.value === savedDefault)) {
          active.value = savedDefault;
        } else if (active.options.length) {
          active.value = active.options[0].value;
          localStorage.setItem("manga_ai_active_provider", active.value);
        }

        if (expandedKey && expandedKey !== "__new__" && !userInfos.some((info) => info.id === expandedKey)) {
          expandedKey = "";
          selectedProviderId = "";
        }
        renderProviderCards();

        window.syncAIProviderSelects?.();
        setStatus(status, ready > 0, ready ? `${ready} nhà cung cấp sẵn sàng` : "Chưa có nhà cung cấp nào");
      } catch (_) {
        setStatus(status, false, "Không đọc được cấu hình AI");
      }
    }

    void refresh();
    window.mountAISettings?.(config);
    aiSettingsInstance = { config, status };
    return status;
  }
  window.createAIProviderSettings = createAIProviderSettings;

  function captureReviewWorkspaceState() {
    const workspace = document.querySelector("#page-view .review-workspace-shell");
    if (!workspace) return null;
    const viewport = workspace.querySelector(".review-document-viewport");
    const active = document.activeElement;
    let draft = null;
    if (active instanceof HTMLTextAreaElement) {
      const overlay = active.closest?.(".review-text-object-overlay");
      const objectId = overlay?.dataset?.objectId || active.dataset?.textObjectId || window.editorState?.selectedTextObjectId || null;
      const pageIndex = Number.parseInt(overlay?.dataset?.pageIndex || active.dataset?.pageIndex || window.editorState?.activePageIndex, 10);
      if (objectId && Number.isInteger(pageIndex)) {
        const field = active.classList.contains("ocr-textarea") ? "ocr_text" : "translation";
        const surface = (active.classList.contains("review-inline-editor") || active.classList.contains("review-inline-translation"))
          ? "inline"
          : active.classList.contains("ocr-textarea")
            ? "panel-ocr"
            : "panel-translation";
        draft = {
          pageIndex,
          objectId: String(objectId),
          field,
          surface,
          value: active.value,
          selectionStart: active.selectionStart,
          selectionEnd: active.selectionEnd,
        };
      }
    }
    return {
      chapterId: window.currentChapterId || "",
      scrollLeft: viewport?.scrollLeft || 0,
      scrollTop: viewport?.scrollTop || 0,
      selectedTextObjectId: window.editorState?.selectedTextObjectId || null,
      activePageIndex: Number(window.editorState?.activePageIndex || 0),
      draft,
    };
  }

  function reapplyFocusedDraft(state) {
    const draft = state?.draft;
    if (!draft || state.chapterId !== (window.currentChapterId || "")) return;
    const page = window.currentManifest?.pages?.[draft.pageIndex];
    const obj = (page?.text_objects || []).find((item) => String(item?.id) === draft.objectId);
    if (!obj) return;
    const field = draft.field === "ocr_text" ? "ocr_text" : "translation";
    if (obj[field] === draft.value) return;
    obj[field] = draft.value;
    window.scheduleTextObjectPersist?.(draft.pageIndex, draft.objectId);
  }

  function setupReviewWorkspace() {
    const previousState = captureReviewWorkspaceState();
    const requestedPageIndex = window.initialReviewCanonicalPageIndex;
    window.initialReviewCanonicalPageIndex = null;
    window.cleanupReviewWorkspace?.();

    const container = document.getElementById("page-view");
    if (!container) return;
    window.setAppStage?.("review");

    container.replaceChildren();
    container.className = "review-mode review-canvas-mode";

    const chapterId = window.currentChapterId || "";
    if (reviewLastChapterId !== chapterId) reviewLastChapterId = chapterId;

    const slices = (window.currentManifest?.pages || []).filter(Boolean);
    if (!slices.length) return;

    reapplyFocusedDraft(previousState);

    const workspace = document.createElement("div");
    workspace.className = "review-workspace-shell review-canvas-only review-canvas-fullbleed";
    workspace._initialCanonicalPageIndex = requestedPageIndex;
    if (previousState?.chapterId === chapterId) {
      workspace._reviewRestoreState = previousState;
    }

    const layout = document.createElement("div");
    layout.className = "review-workbench-grid review-canvas-only-layout";

    const canvasHost = document.createElement("div");
    canvasHost.className = "review-canvas-host review-canvas-only-host";
    layout.appendChild(canvasHost);

    workspace.appendChild(layout);
    container.appendChild(workspace);

    createAIProviderSettings();

    window.cleanupReviewWorkspace = () => {
      window._reviewStitchAbort?.abort();
    };

    window.mountStitchInspector?.();
  }

  window.renderReview = setupReviewWorkspace;
})();
