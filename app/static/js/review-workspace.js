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
      "Quyền hạn & Sandbox",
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

    const permSelect = el("select", "ui-select settings-row-select");
    [["ask", "Hỏi trước"], ["edits", "Tự sửa và chạy"], ["bypass", "Tự động"]].forEach(([v, l]) => permSelect.add(new Option(l, v)));
    permSelect.value = localStorage.getItem("manga_agent_default_mode") || document.getElementById("agent-mode")?.value || "edits";
    permSelect.addEventListener("change", () => {
      localStorage.setItem("manga_agent_default_mode", permSelect.value);
      document.dispatchEvent(new Event("agent-defaults-updated"));
    });

    const sandboxSelect = el("select", "ui-select settings-row-select");
    [["read-only", "Chỉ đọc"], ["workspace-write", "Ghi trong thư mục"], ["full-access", "Không giới hạn cô lập"]].forEach(([v, l]) => sandboxSelect.add(new Option(l, v)));
    sandboxSelect.value = localStorage.getItem("manga_agent_default_sandbox") || document.getElementById("agent-sandbox")?.value || "workspace-write";
    sandboxSelect.addEventListener("change", () => {
      localStorage.setItem("manga_agent_default_sandbox", sandboxSelect.value);
      document.dispatchEvent(new Event("agent-defaults-updated"));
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
      settingRow("Quyền hạn thực thi", "Chọn chế độ phê duyệt mặc định cho phiên làm việc mới", permSelect),
      settingRow("Phạm vi truy cập tệp (Sandbox)", "Giới hạn thư mục mà các lệnh được phép ghi", sandboxSelect),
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

    const providerTabsBar = el("div", "settings-provider-tabs");
    const topBar = el("div", "settings-models-topbar");
    topBar.append(providerTabsBar, defaultRow);

    const customNote = el("p", "settings-intro-note", "Kết nối dịch vụ trung gian, máy chủ tự lưu trữ hoặc điểm cuối tương thích OpenAI / Gemini thông qua URL gốc, giao thức và danh sách mô hình.");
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
    const customSave = button("Lưu nhà cung cấp", "ui-btn ui-btn-primary ui-btn-compact");
    const customAdd = button("Thêm khóa");
    customAdd.title = "Giữ lại các khóa đã lưu và bổ sung thêm khóa này";
    const customClear = button("Xóa nhà cung cấp", "ai-link-btn");
    customClear.hidden = true;
    const customActions = el("div", "ai-provider-actions");
    const leftActions = el("div", "settings-action-group");
    leftActions.append(customSave, customAdd, customClear);
    customActions.append(leftActions, customStatus);

    const modelsHeader = el("div", "settings-models-head");
    const modelsTitle = el("strong", "settings-field-label", "Danh sách mô hình");
    const fetchModelsBtn = button("Tải danh sách mô hình", "settings-fetch-btn");
    modelsHeader.append(modelsTitle, fetchModelsBtn);

    const modelsFilter = input("Tìm nhanh mô hình…", "Tìm mô hình trong danh sách");
    modelsFilter.className = "ui-input settings-models-filter";
    modelsFilter.hidden = true;
    const modelsBox = el("div", "settings-models-box");

    modelsPanel.append(
      topBar,
      customNote,
      fieldBlock("Mã định danh nhà cung cấp", customId, "Định danh viết thường (a-z, 0-9, -), dùng để phân biệt nhà cung cấp trong yêu cầu và kho khóa bảo mật."),
      fieldBlock("Tên hiển thị", customLabel),
      fieldBlock("URL gốc (Base URL)", customBase),
      fieldBlock("Giao thức API", customProtocol),
      fieldBlock("Khóa API", customKey),
      customActions,
      modelsHeader,
      modelsFilter,
      modelsBox,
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

    const renderModelsBox = (providerId, models) => {
      currentModelsList = Array.isArray(models) ? models : [];
      modelsFilter.hidden = currentModelsList.length <= 6;
      const query = modelsFilter.value.trim().toLowerCase();
      const filtered = query ? currentModelsList.filter((m) => m.toLowerCase().includes(query)) : currentModelsList;
      if (!filtered.length) {
        modelsBox.className = "settings-models-box is-empty";
        modelsBox.replaceChildren(
          el("p", "settings-models-empty", currentModelsList.length ? "Không tìm thấy mô hình phù hợp." : "Chưa có mô hình nào được tải. Lưu nhà cung cấp hoặc chọn 'Tải danh sách mô hình' để lấy danh sách từ máy chủ."),
        );
        return;
      }
      modelsBox.className = "settings-models-box";
      const activeModel = localStorage.getItem(`manga_agent_model_${providerId}`) || localStorage.getItem(`manga_ai_model_${providerId}`) || currentModelsList[0];
      const items = filtered.slice(0, 120).map((modelId) => {
        const item = el("details", "settings-model-item");
        const sum = el("summary", "settings-model-summary");
        const nameCode = el("code", "settings-model-id", modelId);
        const isDefault = modelId === activeModel;
        const pickBtn = button(isDefault ? "Đang chọn" : "Chọn mặc định", `ui-btn ui-btn-compact ${isDefault ? "ui-btn-primary" : "ui-btn-ghost"}`);
        pickBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          localStorage.setItem(`manga_ai_model_${providerId}`, modelId);
          localStorage.setItem(`manga_agent_model_${providerId}`, modelId);
          localStorage.setItem(`manga_translation_vision_model_${providerId}`, modelId);
          renderModelsBox(providerId, currentModelsList);
          window.syncAIProviderSelects?.();
        });
        sum.append(nameCode, pickBtn);

        const body = el("div", "settings-model-body");
        const effortRow = el("div", "settings-model-row");
        effortRow.append(el("span", "settings-field-help", "Mức độ suy luận:"));
        const effortSelect = el("select", "ui-select settings-row-select");
        [
          ["", "Mặc định của mô hình"],
          ["low", "Thấp (low)"],
          ["medium", "Vừa (medium)"],
          ["high", "Cao (high)"],
          ["xhigh", "Tối đa (xhigh)"],
        ].forEach(([val, text]) => effortSelect.add(new Option(text, val)));
        const effortKey = `manga_agent_effort_${providerId}_${modelId}`;
        effortSelect.value = localStorage.getItem(effortKey) || "";
        effortSelect.addEventListener("change", () => {
          localStorage.setItem(effortKey, effortSelect.value);
          window.syncAIProviderSelects?.();
        });
        effortRow.append(effortSelect);

        body.append(effortRow);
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

    const selectProviderTab = (info) => {
      modelFetchSeq += 1;
      fetchModelsBtn.disabled = false;
      fetchModelsBtn.textContent = "Tải danh sách mô hình";
      const geminiOpt = [...customProtocol.options].find((o) => o.value === "gemini");
      const allowGemini = Boolean(info?.builtin && info?.protocol === "gemini");
      if (geminiOpt) {
        geminiOpt.disabled = !allowGemini;
        geminiOpt.hidden = !allowGemini;
      }
      if (!info) {
        selectedProviderId = "";
        idManuallyEdited = false;
        customId.disabled = false;
        customId.value = "";
        customLabel.value = "";
        customBase.value = "";
        customProtocol.value = "openai";
        customKey.value = "";
        customKey.placeholder = "Nhập khóa API của bạn";
        customStatus.textContent = "";
        customClear.hidden = true;
        modelsFilter.value = "";
        renderModelsBox("", []);
      } else {
        selectedProviderId = info.id;
        idManuallyEdited = true;
        customId.disabled = true;
        customId.value = info.id || "";
        customLabel.value = info.label || info.id || "";
        customBase.value = info.api_base || "";
        customProtocol.value = allowGemini ? "gemini" : (info.protocol || "openai");
        if (!allowGemini && customProtocol.value === "gemini") customProtocol.value = "openai";
        customKey.value = "";
        customKey.placeholder = info.configured ? "Đã lưu khóa — nhập khóa mới nếu muốn thay thế hoặc bổ sung" : "Nhập khóa API của bạn";
        customStatus.textContent = info.configured ? (info.count > 1 ? `Đã kết nối · ${info.count} khóa` : "Đã kết nối") : "Chưa có khóa";
        customStatus.classList.toggle("configured", Boolean(info.configured));
        customClear.hidden = false;
        modelsFilter.value = "";
        void fetchProviderModels(info.id, true);
      }
      providerTabsBar.querySelectorAll(".settings-provider-pill").forEach((pill) => {
        pill.classList.toggle("is-active", pill.dataset.providerId === (info ? info.id : "__new__"));
      });
    };

    const saveCustom = async (append) => {
      const id = customProviderId();
      if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)) return window.showToast?.("Mã định danh nhà cung cấp chỉ gồm chữ thường, số, dấu gạch ngang hoặc gạch dưới.", "error");
      if (!customLabel.value.trim() || !customBase.value.trim() || !customKey.value.trim()) {
        return window.showToast?.("Vui lòng nhập Tên hiển thị, URL gốc và Khóa API.", "error");
      }
      customSave.disabled = customAdd.disabled = true;
      try {
        const response = await fetch(`/api/visual_qc/providers/${encodeURIComponent(id)}/key`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            api_key: customKey.value.trim(), provider_label: customLabel.value.trim(),
            provider_protocol: customProtocol.value || "openai", provider_api_base: customBase.value.trim(), append,
          }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        window.aiModelCache?.invalidate?.(id);
        selectedProviderId = id;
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
    customClear.addEventListener("click", async () => {
      const id = customProviderId();
      if (!id) return;
      customClear.disabled = true;
      try {
        const response = await fetch(`/api/visual_qc/providers/${encodeURIComponent(id)}/key?remove_config=true&provider_label=${encodeURIComponent(customLabel.value.trim() || id)}`, { method: "DELETE" });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        window.aiModelCache?.invalidate?.(id);
        localStorage.removeItem(`manga_ai_model_${id}`);
        localStorage.removeItem(`manga_agent_model_${id}`);
        localStorage.removeItem(`manga_translation_vision_model_${id}`);
        window.showToast?.(`Đã xóa nhà cung cấp ${customLabel.value.trim() || id}.`, "success");
        selectedProviderId = "";
        await refresh();
      } catch (err) {
        window.showToast?.("Không thể xóa nhà cung cấp: " + err.message, "error");
      } finally {
        customClear.disabled = false;
      }
    });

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

        providerTabsBar.replaceChildren();
        userInfos.forEach((info) => {
          const pill = button(info.label || info.id, "settings-provider-pill");
          pill.dataset.providerId = info.id;
          pill.addEventListener("click", () => selectProviderTab(info));
          providerTabsBar.append(pill);
        });
        const addPill = button("+ Thêm nhà cung cấp", "settings-provider-pill settings-provider-pill-add");
        addPill.dataset.providerId = "__new__";
        addPill.addEventListener("click", () => selectProviderTab(null));
        providerTabsBar.append(addPill);

        defaultRow.hidden = !userInfos.length;
        active.replaceChildren(...userInfos.map((info) => new Option(info.label || info.id, info.id)));
        const savedDefault = localStorage.getItem("manga_ai_active_provider");
        if (savedDefault && [...active.options].some((option) => option.value === savedDefault)) {
          active.value = savedDefault;
        } else if (active.options.length) {
          active.value = active.options[0].value;
          localStorage.setItem("manga_ai_active_provider", active.value);
        }

        const currentInfo = userInfos.find((info) => info.id === selectedProviderId) || userInfos[0] || null;
        selectProviderTab(currentInfo);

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
