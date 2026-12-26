(() => {
  const POLL_MS = 700;
  const UI = window._AgentUI;
  const {
    VERBS, TALLY, $, store, call, post, el, button,
    nearBottom, follow, prose, isMcp, target, rowTarget, toolBadge, editPairs, diffStats, stats, formatTokens,
    SKILL_TEMPLATE, showMcpKind, saveMcp, installSkills, uploadSkills,
    saveSkill, draftSkill, selectHubTab, showHub,
  } = UI;
  let session = null;
  let sessionEpoch = 0;
  let stopRequested = false;
  let hydratePromise = null;
  let lastSeq = 0;
  let pollTimer = null;
  let pollGeneration = 0;
  let loaded = false;
  let commands = [];
  let allSessions = [];
  let infoRev = "";
  let group = null;
  let soloStep = null;

  function clearStepGroup() {
    group = null;
    soloStep = null;
  }

  function newGroup(anchor, targetLog) {
    const box = el("details", "agent-group");
    if (store("get", "manga_agent_collapse_tools") === "keep_open") box.open = true;
    const summary = el("summary");
    const countBadge = el("span", "agent-group-count", "0");
    const label = el("span", "agent-group-label");
    summary.append(label, countBadge);
    const list = el("div", "agent-group-list");
    box.append(summary, list);
    if (anchor) anchor.replaceWith(box);
    else (targetLog || $("agent-log")).append(box);
    group = { box, summary, countBadge, label, list, tally: {}, count: 0, thinks: 0, added: 0, removed: 0, failed: 0 };
    return group;
  }

  function refreshGroup() {
    // Tools that read the same way (search, glob, symbols) add up into one phrase.
    const merged = new Map();
    Object.entries(group.tally).forEach(([key, n]) => {
      const words = TALLY[key] || ["dùng", key];
      const id = words.join("|");
      merged.set(id, { words, n: (merged.get(id)?.n || 0) + n });
    });
    const parts = [...merged.values()].map(({ words: [verb, noun], n }) => `${verb} ${n} ${noun}`);
    const text = parts.join(", ") || (group.thinks ? "Quá trình suy luận" : "Cập nhật kế hoạch");
    const countText = group.count ? `${group.count} bước` : `${group.thinks} lượt`;
    group.countBadge.textContent = countText;
    group.label.textContent = text.charAt(0).toUpperCase() + text.slice(1);
    group.summary.querySelector(".agent-stats")?.remove();
    group.summary.querySelector(".agent-fail")?.remove();
    if (group.added || group.removed) group.summary.append(stats(group.added, group.removed));
    if (group.failed) group.summary.append(el("span", "agent-fail", `${group.failed} lỗi`));
  }

  function buildRow(c) {
    const row = el("details", "agent-row");
    row.dataset.callId = c.id;
    const head = el("summary");
    const verb = isMcp(c.name) ? "MCP" : VERBS[c.name] || c.name;
    const fullTarget = target(c);
    const displayTarget = el("span", "agent-target", rowTarget(c));
    displayTarget.title = fullTarget;
    head.append(toolBadge(c), el("span", "agent-verb", verb), displayTarget);
    const diff = diffStats(c);
    if (diff) head.append(stats(diff[0], diff[1]));
    row.append(head);
    const a = c.args || {};
    const body = el("div", "agent-row-body");
    if (c.name === "edit_file") editPairs(a).forEach((e) => body.append(el("pre", "agent-pre agent-old", (e && e.old_text) || ""), el("pre", "agent-pre agent-new", (e && e.new_text) || "")));
    else if (c.name === "write_file") body.append(el("pre", "agent-pre agent-new", a.content || ""));
    else if (c.name === "run_command") {
      const cmdText = String(a.command || "").trim();
      const card = el("div", "agent-cmd-card");
      const cmdHead = el("div", "agent-cmd-head");
      const dot = el("span", "agent-cmd-dot");
      const cmdCode = el("code", "agent-cmd-text", cmdText);
      const copyBtn = button("Copy", "agent-cmd-copy", (e) => {
        e.stopPropagation();
        navigator.clipboard?.writeText(cmdText).then(() => {
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        }).catch(() => {});
      });
      cmdHead.append(dot, cmdCode, copyBtn);
      card.append(cmdHead);
      body.append(card);
    }
    else if (c.name === "create") body.append(el("pre", "agent-pre", a.code || ""));
    else if (c.name === "task") body.append(el("pre", "agent-pre", a.prompt || ""));
    else if (c.name === "run_script") body.append(el("pre", "agent-pre", a.code || ""));
    else if (c.name === "fan_out") body.append(el("pre", "agent-pre", (Array.isArray(a.jobs) ? a.jobs : []).map((j, n) => `${n + 1}. ${j.description || ""}\n${j.prompt || ""}`).join("\n\n") + (a.schema ? `\n\nschema: ${JSON.stringify(a.schema)}` : "")));
    else if (c.name === "spawn_agent" || c.name === "send_input") body.append(el("pre", "agent-pre", a.message || ""));
    else if (isMcp(c.name)) body.append(el("pre", "agent-pre", JSON.stringify(a, null, 2)));
    row.append(body);
    return { row, diff };
  }

  function recordStep(g, meta) {
    if (!meta) return;
    if (meta.kind === "think") {
      g.thinks += 1;
      return;
    }
    if (!meta.call) return;
    const c = meta.call;
    g.count += 1;
    const key = isMcp(c.name) ? "mcp" : c.name;
    if (TALLY[key]) g.tally[key] = (g.tally[key] || 0) + 1;
    if (meta.diff) {
      g.added += meta.diff[0];
      g.removed += meta.diff[1];
    }
    if (meta.failed) g.failed += 1;
  }

  function pushStep(node, meta, targetLog) {
    if (!group && !soloStep) {
      (targetLog || $("agent-log")).append(node);
      soloStep = { node, meta };
      return;
    }
    if (!group && soloStep) {
      const first = soloStep;
      soloStep = null;
      const g = newGroup(first.node, targetLog);
      g.list.append(first.node);
      const firstMeta = first.meta ? { ...first.meta, failed: first.node.classList?.contains("agent-row-failed") } : null;
      recordStep(g, firstMeta);
    }
    group.list.append(node);
    recordStep(group, meta);
    refreshGroup();
  }

  function addRow(c, targetLog) {
    if (c.name === "ask_user") return;
    const { row, diff } = buildRow(c);
    pushStep(row, { kind: "tool", call: c, diff }, targetLog);
  }

  function render(event, targetLog) {
    const log = targetLog || $("agent-log");
    log.querySelector(".agent-empty")?.remove();
    if (event.type === "user") {
      clearStepGroup();
      const bubble = el("div", "agent-user", event.text);
      if (event.refs?.length) bubble.append(el("span", "agent-refs", `Đính kèm: ${event.refs.join(", ")}`));
      if (event.queued) bubble.append(el("span", "agent-refs", "Đã xếp hàng, đọc ở bước sau"));
      log.append(bubble);
    } else if (event.type === "assistant") {
      if (event.reasoning) {
        const container = group ? group.list : log;
        const prev = container.lastElementChild;
        if (prev?.classList?.contains("agent-think")) {
          prev.querySelector(".agent-think-body")?.append(prose(event.reasoning));
        } else {
          const think = el("details", "agent-think");
          const body = el("div", "agent-think-body");
          body.append(prose(event.reasoning));
          think.append(el("summary", "", "Suy luận"), body);
          pushStep(think, { kind: "think" }, targetLog);
        }
      }
      if (event.text) {
        clearStepGroup();
        log.append(prose(event.text));
      }
      (event.calls || []).forEach((c) => addRow(c, targetLog));
    } else if (event.type === "tool") {
      const row = log.querySelector(`.agent-row[data-call-id="${CSS.escape(event.id)}"]`);
      if (row) {
        row.classList.add(event.ok ? "agent-row-ok" : "agent-row-failed");
        const body = row.querySelector(".agent-row-body");
        const cmdCard = body?.querySelector(".agent-cmd-card");
        if (cmdCard) {
          cmdCard.querySelector(".agent-cmd-dot")?.classList.add(event.ok ? "is-ok" : "is-fail");
          const outText = String(event.output || "").trimEnd();
          if (outText) cmdCard.append(el("pre", "agent-cmd-out", outText));
        } else {
          body?.append(el("pre", "agent-pre agent-out", event.output));
        }
        if (!event.ok) {
          const sum = row.querySelector(":scope > summary");
          if (sum && !sum.querySelector(".agent-exit-pill")) {
            const m = /exit\s+code\s+(-?\d+)/i.exec(String(event.output || ""));
            const pillText = m ? `• exit code ${m[1]}` : "• failed";
            const pill = el("span", "agent-exit-pill", pillText);
            const targetEl = sum.querySelector(".agent-target");
            if (targetEl) targetEl.after(pill);
            else sum.append(pill);
          }
          if (group && row.closest(".agent-group") === group.box) {
            group.failed += 1;
            refreshGroup();
          }
        }
      }
    } else if (event.type === "approval") {
      // The change waiting for approval is shown open, so it is read before it is allowed.
      const row = log.querySelector(`.agent-row[data-call-id="${CSS.escape(event.call.id)}"]`);
      if (row) {
        row.open = true;
        const parentGroup = row.closest(".agent-group");
        if (parentGroup) parentGroup.open = true;
      }
      const card = approvalCard(event.call);
      if (card) log.append(card);
    } else if (event.type === "subagent" && event.state === "done") {
      const note = el("p", "agent-note", `Tác vụ con ${event.agent || ""} hoàn tất: ${event.description} · ${event.tools} lệnh gọi`);
      if (group || soloStep) pushStep(note, { kind: "note" }, targetLog);
      else log.append(note);
    } else if (event.type === "notice") {
      const note = el("p", "agent-note", event.text);
      if (group || soloStep) pushStep(note, { kind: "note" }, targetLog);
      else log.append(note);
    } else if (event.type === "error") {
      clearStepGroup();
      log.append(el("p", "agent-note agent-error", event.text));
    }
  }

  function decide(card, decision, note, doneText) {
    const sid = session?.id;
    const epoch = sessionEpoch;
    if (!sid) return;
    const buttons = card.querySelectorAll("button");
    buttons.forEach((b) => { b.disabled = true; });
    post(`/api/agent/sessions/${sid}/approval`, { decision, note }).then(() => {
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      if (doneText) card.replaceWith(el("p", "agent-note", doneText));
      else card.remove();
      poll();
    }).catch((error) => {
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      window.showToast?.(error.message, "error");
      buttons.forEach((b) => { b.disabled = false; });
    });
  }

  // A question for the user: answer choices as buttons, or a typed answer.
  function questionCard(c) {
    const card = el("div", "agent-approval");
    card.append(el("p", "agent-approval-title", c.args.question || ""));
    const actions = el("div", "agent-approval-actions");
    (c.args.options || []).forEach((option) => actions.append(button(option, "agent-btn", () => decide(card, "allow", option, `Bạn trả lời: ${option}`))));
    const answer = el("input", "agent-approval-note");
    answer.placeholder = "Câu trả lời của bạn";
    answer.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && answer.value.trim() && !event.isComposing) decide(card, "allow", answer.value.trim(), `Bạn trả lời: ${answer.value.trim()}`);
    });
    actions.append(answer, button("Gửi", "agent-btn agent-btn-primary", () => answer.value.trim() && decide(card, "allow", answer.value.trim(), `Bạn trả lời: ${answer.value.trim()}`)),
      button("Bỏ qua", "agent-btn", () => decide(card, "deny", "", "Đã bỏ qua câu hỏi.")));
    card.append(actions);
    return card;
  }

  function approvalCard(c) {
    if (c.name === "ask_user") return questionCard(c);
    return null;
  }

  function showTodos(items) {
    const list = items || [];
    const done = list.filter((i) => i.status === "completed").length;
    $("agent-todos").hidden = !list.length || done === list.length;
    const head = $("agent-todos-head");
    if (head) head.textContent = `Tiến độ kế hoạch · ${done}/${list.length} hoàn tất`;
    const progress = $("agent-todos-progress");
    if (progress) {
      progress.max = Math.max(1, list.length);
      progress.value = Math.min(list.length, done);
    }
    $("agent-todo-list").replaceChildren(...list.map((item) => el("li", `agent-todo agent-todo-${item.status}`, item.content)));
  }

  async function trust(path) {
    const sid = session?.id;
    const epoch = sessionEpoch;
    if (!sid) return;
    try {
      const snap = await post(`/api/agent/sessions/${sid}/trust/${path}`);
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      showInfo(snap);
    } catch (error) {
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      window.showToast?.(error.message, "error");
    }
  }

  function showInfo(snap) {
    // A poll whose info has not changed carries only its revision; the panel is left as it is.
    if (!("skills" in snap)) return;
    infoRev = snap.info_rev || "";
    const box = el("div", "agent-info");
    const named = snap.agents || [];
    if (named.length) box.append(el("p", "agent-muted", `Tác vụ con: ${named.map((a) => a.name).join(", ")}. Lệnh: /rules, /memory, /undo, /goal.`));
    const skills = snap.skills || [];
    box.append(el("p", "agent-muted", skills.length ? `Kỹ năng: ${skills.map((s) => s.name).join(", ")}` : "Chưa có kỹ năng nào."));
    (snap.mcp || []).forEach((server) => {
      const state = { running: `${server.tools} công cụ`, untrusted: "chưa cho phép", failed: `lỗi: ${server.error}`, disabled: "tắt", stopped: "đã dừng" }[server.state] || server.state;
      const row = el("p", "agent-muted agent-info-row", `MCP ${server.name} · ${state}`);
      if (server.state === "untrusted") row.append(button("Cho phép", "agent-btn", () => trust(`mcp/${encodeURIComponent(server.name)}`)));
      box.append(row);
    });
    Object.entries(snap.replaced || {}).forEach(([name, target]) => box.append(el("p", "agent-muted", `${name} thay bằng ${target.replace(/^mcp__/, "MCP ").replace("__", ": ")}`)));
    const plug = snap.plugins || {};
    (plug.rows || []).forEach((row) => {
      const state = { loaded: "đã nạp", untrusted: "chưa cho phép", failed: `lỗi: ${row.error}` }[row.state] || row.state;
      const line = el("p", "agent-muted agent-info-row", `Phần mở rộng ${row.name} (${row.scope}) · ${state}`);
      if (row.state === "untrusted" && !box.querySelector(".agent-plugin-trust")) line.append(button("Cho phép", "agent-btn agent-plugin-trust", () => trust("plugins")));
      box.append(line);
    });
    const made = snap.created || [];
    if (made.length) box.append(el("p", "agent-muted", `Công cụ đã tạo: ${made.map((t) => `${t.name}${t.kind === "read" ? " (chỉ đọc)" : ""}${t.scope === "workspace" ? " · dự án" : ""}`).join(", ")}. Xem: /tools.`));
    if ((snap.untrusted_tools || []).length) {
      const line = el("p", "agent-muted agent-info-row", `Công cụ dự án chưa cho phép: ${snap.untrusted_tools.join(", ")}`);
      line.append(button("Cho phép", "agent-btn", () => trust("tools")));
      box.append(line);
    }
    if (snap.disabled?.length) box.append(el("p", "agent-muted", `Đã tắt: ${snap.disabled.join(", ")}`));
    const hooks = snap.hooks || {};
    if (hooks.user || hooks.workspace) {
      const row = el("p", "agent-muted agent-info-row", `Hook: ${hooks.user} của bạn, ${hooks.workspace} của dự án${hooks.workspace && !hooks.workspace_trusted ? " (chưa cho phép)" : ""}`);
      if (hooks.workspace && !hooks.workspace_trusted) row.append(button("Cho phép", "agent-btn", () => trust("hooks")));
      box.append(row);
    }
    $("agent-tools-info").replaceChildren(box);
    commands = snap.commands || commands;
  }

  function metricSvg(pathD) {
    const ns = "http://www.w3.org/2000/svg";
    const s = document.createElementNS(ns, "svg");
    s.setAttribute("class", "agent-metric-svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("aria-hidden", "true");
    pathD.forEach((d) => {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      s.append(p);
    });
    return s;
  }

  function ctxRingSvg(pct) {
    const ns = "http://www.w3.org/2000/svg";
    const r = 5.2;
    const c = 2 * Math.PI * r;
    const clamped = Math.max(0, Math.min(100, pct));
    const s = document.createElementNS(ns, "svg");
    s.setAttribute("class", "agent-ctx-ring");
    s.setAttribute("viewBox", "0 0 14 14");
    s.setAttribute("aria-hidden", "true");
    const bg = document.createElementNS(ns, "circle");
    bg.setAttribute("class", "ring-bg");
    bg.setAttribute("cx", "7"); bg.setAttribute("cy", "7"); bg.setAttribute("r", String(r));
    const fg = document.createElementNS(ns, "circle");
    fg.setAttribute("class", "ring-fg");
    fg.setAttribute("cx", "7"); fg.setAttribute("cy", "7"); fg.setAttribute("r", String(r));
    fg.setAttribute("stroke-dasharray", `${c.toFixed(2)}`);
    fg.setAttribute("stroke-dashoffset", `${(c * (1 - clamped / 100)).toFixed(2)}`);
    s.append(bg, fg);
    return s;
  }

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    if (m < 60) return `${m}m${String(s % 60).padStart(2, "0")}s`;
    return `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}m`;
  }

  function metricRow(label, value, dotCls) {
    const row = el("div", "agent-metric-row");
    const lbl = el("span", "lbl");
    if (dotCls) lbl.append(el("span", `agent-metric-dot ${dotCls}`));
    lbl.append(document.createTextNode(label));
    row.append(lbl, el("span", "val", value));
    return row;
  }

  let tpsTrack = { sid: "", output: 0, modelS: 0, tps: 0 };

  function renderMetricsBar(snap, usage, statsData) {
    const host = $("agent-metrics-bar");
    if (!host) return;
    const prompt = Number(usage.prompt_tokens || 0);
    const cached = Number(usage.cached_tokens || 0);
    const output = Number(usage.completion_tokens || 0);
    const total = prompt + output;
    if (!total && !statsData.model_seconds && !(snap.events || []).length) {
      host.hidden = true;
      return;
    }
    host.hidden = false;
    // Preserve which popover is open across live SSE updates.
    const openKey = host.querySelector("details[open]")?.dataset.metric || "";
    const logEl = $("agent-log");
    const turns = logEl ? logEl.querySelectorAll(".agent-user").length : 0;
    const steps = logEl ? logEl.querySelectorAll(".agent-row").length : 0;
    const modelS = Number(statsData.model_seconds || 0);
    const toolS = Number(statsData.tool_seconds || 0);
    const sid = String(snap.id || session?.id || "");
    if (tpsTrack.sid !== sid || output < tpsTrack.output || modelS < tpsTrack.modelS) {
      tpsTrack = { sid, output, modelS, tps: 0 };
    } else {
      const dOut = output - tpsTrack.output;
      const dSec = modelS - tpsTrack.modelS;
      if (dOut > 0 && dSec >= 0.5) {
        tpsTrack.tps = Math.round(dOut / dSec);
        tpsTrack.output = output;
        tpsTrack.modelS = modelS;
      }
    }
    const tps = tpsTrack.tps;
    const cachePct = prompt > 0 ? Math.round((100 * cached) / prompt) : 0;
    const uncached = Math.max(0, prompt - cached);

    // Estimate active context usage vs compact_at limit.
    const limit = Number(snap.compact_at || 400000);
    const lastEst = (() => {
      const textLen = logEl ? (logEl.textContent || "").length : JSON.stringify(snap.events || []).length;
      const msgTok = Math.round(textLen / 3.5);
      const sysTok = 2200;
      const toolTok = 4500;
      return { sysTok, toolTok, msgTok, sum: sysTok + toolTok + msgTok };
    })();
    const ctxPct = Math.min(100, Math.round((100 * lastEst.sum) / Math.max(1, limit)));

    const makeMenu = (key, cls, summaryChildren, popChildren) => {
      const d = el("details", `agent-metric-menu${cls ? ` ${cls}` : ""}`);
      d.dataset.metric = key;
      if (openKey === key) d.open = true;
      const sm = el("summary");
      summaryChildren.forEach((c) => sm.append(c));
      const pop = el("div", "agent-metric-pop");
      popChildren.forEach((c) => pop.append(c));
      d.addEventListener("toggle", () => {
        if (d.open) {
          host.querySelectorAll("details[open]").forEach((o) => { if (o !== d) o.open = false; });
        }
      });
      d.append(sm, pop);
      return d;
    };

    // 1. Session statistics
    const mStats = makeMenu(
      "stats",
      "",
      [
        metricSvg(["M12 12l4-4", "M20.5 14A9 9 0 1 0 3.5 14"]),
        document.createTextNode(`${turns} turns ${steps} steps${tps ? ` · ${tps} tok/s` : ""}`),
      ],
      [
        (() => { const h = el("div", "agent-metric-head"); h.append(el("span", "", "Session statistics"), el("span", "", `${turns} turns ${steps} steps`)); return h; })(),
        metricRow("LLM time", fmtDur(modelS)),
        metricRow("Tool time", fmtDur(toolS)),
        metricRow("Tokens / sec (TPS)", tps ? `${tps} tok/s` : "—"),
      ],
    );

    // 2. Token usage & Cache hit
    const mTok = makeMenu(
      "tokens",
      "",
      [
        metricSvg(["M4 6c0 1.7 3.6 3 8 3s8-1.3 8-3-3.6-3-8-3-8 1.3-8 3Z", "M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3", "M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"]),
        document.createTextNode(`${formatTokens(total)} tok${prompt ? ` · Cache hit ${cachePct}%` : ""}`),
      ],
      [
        (() => { const h = el("div", "agent-metric-head"); h.append(el("span", "", "Token usage"), el("span", "", `${total.toLocaleString("en-US")} tok`)); return h; })(),
        metricRow("Cache hit", `${cachePct}%`),
        metricRow("Uncached input", `${uncached.toLocaleString("en-US")} tok`),
        metricRow("Cached input", `${cached.toLocaleString("en-US")} tok`),
        metricRow("Output", `${output.toLocaleString("en-US")} tok`),
      ],
    );

    // 3. Context ring & breakdown
    const stack = el("div", "agent-ctx-stack");
    const denom = Math.max(1, limit);
    const seg = (cls, tok) => { const sp = el("span", cls); sp.style.width = `${Math.max(tok > 0 ? 1 : 0, (100 * tok) / denom).toFixed(1)}%`; return sp; };
    stack.append(seg("seg-sys", lastEst.sysTok), seg("seg-tools", lastEst.toolTok), seg("seg-msg", lastEst.msgTok));

    const mCtx = makeMenu(
      "ctx",
      "is-right",
      [ctxRingSvg(ctxPct), document.createTextNode(`${ctxPct}%`)],
      [
        (() => { const h = el("div", "agent-metric-head"); h.append(el("span", "", `${ctxPct}% of context used`), el("span", "", `~${formatTokens(lastEst.sum)} / ${formatTokens(limit)}`)); return h; })(),
        stack,
        metricRow("System prompt", `~${formatTokens(lastEst.sysTok)}`, "is-sys"),
        metricRow("Tool definitions", `~${formatTokens(lastEst.toolTok)}`, "is-tools"),
        metricRow("Messages", `~${formatTokens(lastEst.msgTok)}`, "is-msg"),
      ],
    );

    host.replaceChildren(mStats, mTok, mCtx);
  }

  function showStatus(snap) {
    const busy = snap.status === "running" || snap.status === "waiting";
    const stopBtn = $("agent-stop");
    stopBtn.hidden = !busy;
    if (!busy) {
      stopBtn.disabled = false;
      stopRequested = false;
    }
    $("agent-send").hidden = false;
    const usage = snap.usage || {};
    const state = { running: stopRequested ? "Đang dừng…" : "Đang chạy", waiting: "Chờ duyệt" }[snap.status];
    const statsData = snap.stats || {};
    const bar = el("div", "agent-telemetry");

    const statePill = el("span", `agent-badge ${busy ? "agent-badge-active" : "agent-badge-idle"}`);
    statePill.append(el("span", "agent-dot"), el("span", "", state || "Sẵn sàng"));
    bar.append(statePill);

    const titlePill = el("span", "agent-badge agent-badge-title", snap.title || "Phiên mới");
    bar.append(titlePill);

    if (statsData.cost != null) {
      bar.append(el("span", "agent-badge agent-badge-mono", `$${statsData.cost}`));
    }
    if (snap.goal) bar.append(el("span", "agent-badge agent-badge-mode", `Mục tiêu: ${snap.goal}`));
    if (snap.text_tools) bar.append(el("span", "agent-badge", "Công cụ văn bản"));

    $("agent-status").replaceChildren(bar);
    renderMetricsBar(snap, usage, statsData);
    // A /effort typed in the chat moves the picker too.
    if (typeof snap.effort === "string" && $("agent-effort").value !== snap.effort) {
      $("agent-effort").value = snap.effort;
      showPicks();
    }
    const log = $("agent-log");
    log.querySelector(".agent-working")?.remove();
    log.querySelector(".agent-live")?.remove();
    log.querySelector(".agent-live-think")?.remove();
    const live = snap.live;
    if (live && live.reasoning) {
      const think = el("details", "agent-think agent-live-think");
      think.open = true;
      const body = el("div", "agent-think-body");
      body.append(el("p", "agent-live-think-text", live.reasoning));
      think.append(el("summary", "", "Suy luận…"), body);
      log.append(think);
    }
    if (live && (live.text || live.tools?.length)) {
      const tools = live.tools?.length ? `\nĐang gọi: ${live.tools.join(", ")}` : "";
      log.append(el("pre", "agent-live", (live.text || "") + tools));
    }
    if (state) {
      const working = el("p", "agent-working");
      working.append(el("span", "agent-dot"), el("span", "", `${state}…`));
      log.append(working);
    }
    updateScrollBtn();
    showTodos(snap.todos);
    showInfo(snap);
    showKeyPrompt(snap.key_prompt);
    showPicks();
  }

  // The composer's menu names what is picked inside it.
  const EFFORT_PILL = { low: "Thấp", medium: "Vừa", high: "Cao", xhigh: "Tối đa" };
  const EFFORT_CHOICES = [
    { value: "", label: "Mặc định", sub: "Theo thiết lập gốc của mô hình" },
    { value: "low", label: "Thấp" },
    { value: "medium", label: "Vừa", tag: "Khuyên dùng" },
    { value: "high", label: "Cao" },
    { value: "xhigh", label: "Tối đa" },
  ];

  function splitModelId(id) {
    const raw = String(id || "").trim();
    const slash = raw.indexOf("/");
    return slash > 0 ? { name: raw.slice(slash + 1), org: raw.slice(0, slash) } : { name: raw, org: "" };
  }

  function svgCheck() {
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("class", "agent-opt-check");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M3.5 8.5L6.5 11.5L12.5 4.5");
    icon.append(path);
    return icon;
  }

  function buildMenuOption({ title, sub, tag, selected, disabled, onClick }) {
    const btn = el("button", `agent-model-opt${selected ? " is-selected" : ""}`);
    btn.type = "button";
    btn.role = "menuitemradio";
    btn.setAttribute("aria-checked", String(Boolean(selected)));
    if (disabled) btn.disabled = true;
    const copy = el("span", "agent-model-opt-copy");
    const head = el("span", "agent-model-opt-head");
    head.append(el("span", "agent-model-opt-title", title));
    if (tag) head.append(el("span", "agent-opt-tag", tag));
    copy.append(head);
    if (sub) copy.append(el("span", "agent-model-opt-sub", sub));
    btn.append(copy);
    if (selected) btn.append(svgCheck());
    if (onClick) btn.addEventListener("click", (event) => { event.stopPropagation(); onClick(event); });
    return btn;
  }

  function buildSubmenu({ title, valueText, buildPanel }) {
    const wrap = el("div", "agent-submenu-wrap");
    const trigger = el("button", "agent-submenu-trigger");
    trigger.type = "button";
    trigger.setAttribute("aria-haspopup", "menu");
    const right = el("span", "agent-submenu-meta");
    right.append(
      el("span", "agent-submenu-val", valueText || ""),
      window.createUiIcon ? window.createUiIcon("chevron-right", "agent-row-svg") : el("span", "agent-submenu-arrow", ">"),
    );
    trigger.append(el("span", "agent-submenu-label", title), right);
    const panel = el("div", "agent-subpop");
    panel.role = "menu";
    buildPanel(panel);
    const openThis = () => {
      wrap.parentElement?.querySelectorAll(".agent-submenu-wrap.is-open").forEach((other) => {
        if (other !== wrap) other.classList.remove("is-open");
      });
      wrap.classList.add("is-open");
    };
    wrap.addEventListener("mouseenter", openThis);
    trigger.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      const willOpen = !wrap.classList.contains("is-open");
      wrap.parentElement?.querySelectorAll(".agent-submenu-wrap.is-open").forEach((other) => other.classList.remove("is-open"));
      if (willOpen) wrap.classList.add("is-open");
    });
    wrap.append(trigger, panel);
    return wrap;
  }

  function selectControlValue(control, value, closeMenu = true) {
    control.value = value;
    control.dispatchEvent(new Event("change", { bubbles: true }));
    if (closeMenu) $("agent-model-menu").open = false;
  }

  function renderModelMenu() {
    const sheet = $("agent-model-sheet");
    if (!sheet) return;
    const providerSelect = $("agent-provider");
    const modelSelect = $("agent-model");
    const effortSelect = $("agent-effort");
    const currentProvider = providerSelect.value;
    const providerLabel = providerSelect.selectedOptions[0]?.textContent || "Chưa chọn";
    const currentModel = modelSelect.value.trim();
    const currentEffort = effortSelect.value;
    const models = [...modelSelect.options]
      .filter((o) => o.value.trim())
      .map((o) => ({ value: o.value, ...splitModelId(o.value) }));

    let featured = models;
    let extra = [];
    if (models.length > 6) {
      const picked = models.find((m) => m.value === currentModel);
      featured = (picked ? [picked] : []).concat(models.filter((m) => m.value !== currentModel).slice(0, 4));
      const shown = new Set(featured.map((m) => m.value));
      extra = models.filter((m) => !shown.has(m.value));
    }

    const list = el("div", "agent-model-list");
    if (featured.length) {
      featured.forEach((m) => {
        list.append(buildMenuOption({
          title: m.name,
          sub: m.org || providerLabel,
          selected: m.value === currentModel,
          onClick: () => selectControlValue(modelSelect, m.value, true),
        }));
      });
    } else {
      const fallback = modelSelect.options[0]?.textContent || "Chưa có mô hình";
      list.append(buildMenuOption({ title: fallback, disabled: true }));
    }

    const nodes = [list, el("div", "agent-menu-sep")];

    nodes.push(buildSubmenu({
      title: "Mức độ suy luận",
      valueText: EFFORT_PILL[currentEffort] || "Mặc định",
      buildPanel: (panel) => {
        panel.append(el("p", "agent-subpop-note", "Suy luận càng sâu, câu trả lời càng kỹ nhưng thời gian chờ và mức tiêu hao sẽ cao hơn."));
        const choices = el("div", "agent-subpop-list");
        EFFORT_CHOICES.forEach((opt) => {
          choices.append(buildMenuOption({
            title: opt.label,
            sub: opt.sub,
            tag: opt.tag,
            selected: opt.value === currentEffort,
            onClick: () => selectControlValue(effortSelect, opt.value, true),
          }));
        });
        panel.append(choices);
      },
    }));

    if (extra.length) {
      nodes.push(buildSubmenu({
        title: "Thêm mô hình",
        valueText: `${extra.length}`,
        buildPanel: (panel) => {
          const itemsBox = el("div", "agent-subpop-list");
          const renderItems = (query = "") => {
            const q = query.trim().toLowerCase();
            const filtered = q ? extra.filter((m) => m.value.toLowerCase().includes(q)) : extra;
            itemsBox.replaceChildren(...(filtered.length
              ? filtered.map((m) => buildMenuOption({
                  title: m.name,
                  sub: m.org,
                  selected: m.value === currentModel,
                  onClick: () => selectControlValue(modelSelect, m.value, true),
                }))
              : [el("p", "agent-subpop-empty", "Không tìm thấy mô hình phù hợp.")]));
          };
          if (extra.length > 8) {
            const search = el("input", "agent-subpop-search");
            search.type = "search";
            search.placeholder = "Tìm mô hình…";
            search.addEventListener("click", (e) => e.stopPropagation());
            search.addEventListener("input", () => renderItems(search.value));
            panel.append(search);
          }
          renderItems();
          panel.append(itemsBox);
        },
      }));
    }

    const providers = [...providerSelect.options].map((o) => ({ value: o.value, label: o.textContent }));
    nodes.push(buildSubmenu({
      title: "Nhà cung cấp",
      valueText: providerLabel,
      buildPanel: (panel) => {
        const itemsBox = el("div", "agent-subpop-list");
        if (providers.length) {
          providers.forEach((p) => {
            itemsBox.append(buildMenuOption({
              title: p.label,
              selected: p.value === currentProvider,
              onClick: () => selectControlValue(providerSelect, p.value, false),
            }));
          });
        } else {
          itemsBox.append(el("p", "agent-subpop-empty", "Chưa có nhà cung cấp nào được cấu hình."));
        }
        panel.append(itemsBox);
      },
    }));

    sheet.replaceChildren(...nodes);
  }

  function showPicks() {
    const provider = $("agent-provider").selectedOptions[0]?.textContent || "";
    const model = $("agent-model").value.trim();
    const effortText = EFFORT_PILL[$("agent-effort").value] || "";
    const shortModel = model ? splitModelId(model).name : "";
    const labelEl = $("agent-model-label");
    if (labelEl) {
      const parts = [el("span", "agent-model-name", shortModel || (provider ? `${provider} · chọn mô hình` : "Chọn mô hình"))];
      if (effortText) parts.push(el("span", "agent-model-effort", effortText));
      labelEl.replaceChildren(...parts);
    }
    const summary = $("agent-model-menu")?.querySelector("summary");
    if (summary) {
      summary.title = [provider, model || "Chọn mô hình", effortText ? `Suy luận: ${effortText}` : ""].filter(Boolean).join(" · ");
    }
    renderModelMenu();
  }

  // The effort picked for a model comes back when that model is chosen again.
  const effortKey = () => `manga_agent_effort_${$("agent-provider").value}_${$("agent-model").value.trim()}`;
  function loadEffort() {
    $("agent-effort").value = store("get", effortKey()) || "";
  }

  // The session list sits in a side column that folds away; on a narrow screen it opens over the chat.
  const narrow = () => window.matchMedia("(max-width: 900px)").matches;
  function showSide(open) {
    $("agent-view").classList.toggle("agent-side-closed", !open);
    $("agent-side-toggle").setAttribute("aria-expanded", String(open));
    if (!narrow()) store("set", "manga_agent_side", open ? "open" : "closed");
  }

  // A key that hit a limit with no wait named: ask in the middle of the screen whether to move on to the next stored key.
  let keyDialog = null;
  function showKeyPrompt(prompt) {
    if (!prompt) {
      if (keyDialog?.open) keyDialog.close();
      return;
    }
    const shown = `${prompt.index}>${prompt.next}`;
    if (keyDialog?.open && keyDialog.dataset.shown === shown) return;
    if (!keyDialog) {
      keyDialog = el("dialog", "agent-key-dialog");
      keyDialog.addEventListener("cancel", (event) => event.preventDefault());
      document.body.append(keyDialog);
    }
    keyDialog.dataset.shown = shown;
    const answer = (decision) => {
      const sid = session?.id;
      const epoch = sessionEpoch;
      if (!sid) {
        keyDialog.close();
        return;
      }
      keyDialog.querySelectorAll("button").forEach((b) => { b.disabled = true; });
      post(`/api/agent/sessions/${sid}/key`, { decision })
        .then(() => { keyDialog.close(); })
        .catch((error) => {
          if (epoch !== sessionEpoch || !session || session.id !== sid) {
            keyDialog.close();
            return;
          }
          keyDialog.querySelectorAll("button").forEach((b) => { b.disabled = false; });
          window.showToast?.(error.message, "error");
        });
    };
    const next = el("button", "agent-btn agent-btn-primary", `Đổi sang khóa API ${prompt.next}`);
    next.type = "button";
    next.addEventListener("click", () => answer("next"));
    const stop = el("button", "agent-btn", "Dừng");
    stop.type = "button";
    stop.addEventListener("click", () => answer("stop"));
    const actions = el("div", "agent-approval-actions");
    actions.append(stop, next);
    keyDialog.replaceChildren(
      el("p", "agent-key-title", `Khóa API ${prompt.index}/${prompt.count} (${prompt.provider}) bị giới hạn`),
      el("p", "agent-key-detail", prompt.detail || "Không rõ thời gian chờ."),
      el("p", "agent-key-ask", `Chuyển sang khóa API ${prompt.next}/${prompt.count} và tiếp tục?`),
      actions,
    );
    if (!keyDialog.open) keyDialog.showModal();
    next.focus();
  }

  async function poll(generation) {
    clearTimeout(pollTimer);
    if (!session || session.saved_only) return;
    // Only the latest poll loop may apply responses; a fresh poll() (send,
    // approval, session open) supersedes any loop still awaiting a reply.
    if (generation === undefined) generation = ++pollGeneration;
    try {
      const stick = nearBottom();
      const sid = session.id;
      const snap = await call(`/api/agent/sessions/${session.id}?after=${lastSeq}&rev=${encodeURIComponent(infoRev)}`);
      if (!session || session.id !== sid || generation !== pollGeneration) return;
      snap.events.forEach((event) => { render(event); lastSeq = Math.max(lastSeq, event.seq); });
      showStatus(snap);
      follow(stick && snap.events.length > 0);
      if (snap.status !== "idle") pollTimer = setTimeout(() => poll(generation), snap.live ? POLL_MS / 2 : POLL_MS);
      else loadSessions();
    } catch (error) {
      if (generation !== pollGeneration) return;
      $("agent-status").textContent = error.message;
      pollTimer = setTimeout(() => poll(generation), POLL_MS * 4);
    }
  }

  let providerModels = {};

  function applyModelOptions(select, models, saved) {
    const list = Array.isArray(models) ? [...models] : [];
    if (saved && !list.includes(saved)) list.unshift(saved);
    if (list.length) {
      select.replaceChildren(...list.map((id) => new Option(id, id)));
      select.value = saved && list.includes(saved) ? saved : list[0];
      store("set", `manga_agent_model_${$("agent-provider").value}`, select.value);
    } else {
      select.replaceChildren(new Option("Không có mô hình", ""));
    }
  }

  async function loadModels() {
    const provider = $("agent-provider").value;
    const select = $("agent-model");
    const saved = store("get", `manga_agent_model_${provider}`) || store("get", `manga_ai_model_${provider}`) || providerModels[provider] || "";
    const cacheApi = window.aiModelCache;
    const cached = provider ? cacheApi?.getCached?.(provider) : null;
    if (cached) {
      applyModelOptions(select, cached.models, saved);
    } else {
      select.replaceChildren(new Option(saved || "Đang tải mô hình…", saved));
      if (saved) select.value = saved;
    }
    loadEffort();
    showPicks();
    if (!provider) {
      select.replaceChildren(new Option("Chưa có nhà cung cấp", ""));
      showPicks();
      return;
    }
    if (cached?.fresh) return;
    try {
      const models = cacheApi?.fetchModels
        ? await cacheApi.fetchModels(provider, {
            onFresh: (freshModels) => {
              if ($("agent-provider").value !== provider) return;
              const currentSaved = store("get", `manga_agent_model_${provider}`) || saved;
              applyModelOptions(select, freshModels, currentSaved);
              loadEffort();
              showPicks();
            },
          })
        : ((await call(`/api/visual_qc/providers/${encodeURIComponent(provider)}/models`)).models || []);
      if ($("agent-provider").value !== provider) return;
      applyModelOptions(select, models, saved);
    } catch (_) {
      if ($("agent-provider").value !== provider) return;
      if (!cached && !saved) select.replaceChildren(new Option("Không tải được mô hình", ""));
    }
    if ($("agent-provider").value !== provider) return;
    loadEffort();
    showPicks();
  }

  async function loadProviders(prefetchedSettings) {
    let data = prefetchedSettings;
    if (!data || typeof data !== "object") {
      const response = await fetch("/api/visual_qc/settings");
      data = await window.parseApiResponse(response);
    }
    const ready = Object.values(data.providers || {}).filter((p) => p.configured);
    providerModels = Object.fromEntries(ready.map((p) => [p.id, p.model || ""]));
    $("agent-provider").replaceChildren(...ready.map((p) => new Option(p.label || p.id, p.id)));
    if (!ready.length) {
      $("agent-model").replaceChildren(new Option("Chưa có mô hình", ""));
      showPicks();
      $("agent-status").textContent = "Chưa có nhà cung cấp nào. Thêm trong Cài đặt, mục Nhà cung cấp AI.";
      return;
    }
    const saved = store("get", "manga_agent_provider");
    if (ready.some((p) => p.id === saved)) $("agent-provider").value = saved;
    await loadModels();
  }

  const WS_STATE_KEY = "manga_agent_ws_ui_v1";
  const loadWsState = () => {
    try {
      const parsed = JSON.parse(store("get", WS_STATE_KEY) || "{}");
      return {
        groupBy: parsed.groupBy || "workspace",
        orderBy: parsed.orderBy || "updated",
        filter: parsed.filter || "active",
        pinned: Array.isArray(parsed.pinned) ? parsed.pinned : [],
        archived: Array.isArray(parsed.archived) ? parsed.archived : [],
        collapsed: Array.isArray(parsed.collapsed) ? parsed.collapsed : [],
        folders: Array.isArray(parsed.folders) ? parsed.folders : [],
        limits: parsed.limits && typeof parsed.limits === "object" ? parsed.limits : {},
      };
    } catch (_) {
      return { groupBy: "workspace", orderBy: "updated", filter: "active", pinned: [], archived: [], collapsed: [], folders: [], limits: {} };
    }
  };
  let wsState = loadWsState();
  const saveWsState = () => store("set", WS_STATE_KEY, JSON.stringify(wsState));

  function relAge(tsSec) {
    const t = Number(tsSec || 0);
    if (!t) return "";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - t));
    if (diff < 60) return "now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
    if (diff < 2592000) return `${Math.floor(diff / 86400)}d`;
    return `${Math.floor(diff / 2592000)}mo`;
  }

  function wsSvg(d) {
    const ns = "http://www.w3.org/2000/svg";
    const s = document.createElementNS(ns, "svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("aria-hidden", "true");
    d.forEach((pd) => {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", pd);
      s.append(p);
    });
    return s;
  }

  function renderViewOptionsPop() {
    const pop = $("agent-ws-view-pop");
    if (!pop) return;
    const mkSection = (title, items, cur, onPick) => {
      const sec = el("div", "agent-ws-pop-sec");
      sec.append(el("div", "agent-ws-pop-title", title));
      items.forEach(([val, label]) => {
        const b = el("button", `agent-ws-pop-opt${cur === val ? " is-active" : ""}`);
        b.type = "button";
        b.append(el("span", "", label), el("span", "agent-ws-pop-chk", cur === val ? "✓" : ""));
        b.addEventListener("click", (e) => {
          e.stopPropagation();
          onPick(val);
          saveWsState();
          renderViewOptionsPop();
          renderSessions();
        });
        sec.append(b);
      });
      return sec;
    };
    pop.replaceChildren(
      mkSection("Group by", [["workspace", "Workspace"], ["flat", "In one list"]], wsState.groupBy, (v) => { wsState.groupBy = v; }),
      mkSection("Order by", [["manual", "Manual"], ["updated", "Last updated"]], wsState.orderBy, (v) => { wsState.orderBy = v; }),
      mkSection("Filter sessions", [["active", "Hide archived"], ["all", "All conversations"], ["archived", "Archived only"]], wsState.filter, (v) => { wsState.filter = v; }),
    );
  }

  function buildSessionItem(row) {
    const pinnedSet = new Set(wsState.pinned);
    const archivedSet = new Set(wsState.archived);
    const isPinned = pinnedSet.has(row.id);
    const isArchived = archivedSet.has(row.id);
    const item = el("li", `agent-ws-session${row.id === session?.id ? " agent-session-current" : ""}${isPinned ? " is-pinned" : ""}`);
    const open = button("", "agent-session-open", () => {
      if (narrow()) showSide(false);
      resume(row.id);
    });
    const titleSpan = el("span", "agent-session-title", row.title || "(chưa có tin nhắn)");
    open.append(titleSpan);
    open.title = `${row.title || ""}\n${row.model || ""} · ${row.workspace || ""}`.trim();

    const age = el("span", "agent-ws-age", isPinned ? "📌" : relAge(row.updated_at));
    const hoverActs = el("div", "agent-ws-row-acts");
    const delBtn = button("", "agent-ws-row-btn is-danger", async (e) => {
      e.stopPropagation();
      await call(`/api/agent/sessions/${row.id}`, { method: "DELETE" }).catch(() => {});
      wsState.pinned = wsState.pinned.filter((x) => x !== row.id);
      wsState.archived = wsState.archived.filter((x) => x !== row.id);
      saveWsState();
      if (row.id === session?.id) resetLog();
      loadSessions();
    });
    delBtn.title = "Delete";
    delBtn.append(wsSvg(["M3 6h18", "M8 6V4h8v2", "M6 6l1 14h10l1-14"]));

    const archBtn = button("", "agent-ws-row-btn", (e) => {
      e.stopPropagation();
      wsState.archived = isArchived
        ? wsState.archived.filter((x) => x !== row.id)
        : [...new Set([...wsState.archived, row.id])];
      saveWsState();
      renderSessions();
    });
    archBtn.title = isArchived ? "Unarchive" : "Archive";
    archBtn.append(wsSvg(["M3 5h18v4H3z", "M5 9v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9", "M10 13h4"]));

    const pinBtn = button("", `agent-ws-row-btn${isPinned ? " is-on" : ""}`, (e) => {
      e.stopPropagation();
      wsState.pinned = isPinned
        ? wsState.pinned.filter((x) => x !== row.id)
        : [...new Set([...wsState.pinned, row.id])];
      saveWsState();
      renderSessions();
    });
    pinBtn.title = isPinned ? "Unpin" : "Pin";
    pinBtn.append(wsSvg(["M12 17v5", "M9 3h6l-1 7 3 3v2H7v-2l3-3z"]));

    hoverActs.append(delBtn, archBtn, pinBtn);
    item.append(open, age, hoverActs);
    return item;
  }

  function renderSessions() {
    const list = $("agent-sessions");
    if (!list) return;
    const query = ($("agent-session-filter")?.value || "").trim().toLowerCase();
    const pinnedSet = new Set(wsState.pinned);
    const archivedSet = new Set(wsState.archived);

    let filtered = allSessions.filter((row) => {
      const isArch = archivedSet.has(row.id);
      if (wsState.filter === "active" && isArch) return false;
      if (wsState.filter === "archived" && !isArch) return false;
      if (!query) return true;
      const hay = `${row.title || ""} ${row.model || ""} ${row.workspace || ""}`.toLowerCase();
      return hay.includes(query);
    });

    filtered = [...filtered].sort((a, b) => {
      const pa = pinnedSet.has(a.id) ? 1 : 0;
      const pb = pinnedSet.has(b.id) ? 1 : 0;
      if (pa !== pb) return pb - pa;
      if (wsState.orderBy === "manual") return 0;
      return Number(b.updated_at || 0) - Number(a.updated_at || 0);
    });

    const out = [];
    if (wsState.groupBy === "flat") {
      filtered.slice(0, 60).forEach((row) => out.push(buildSessionItem(row)));
    } else {
      const groups = new Map();
      wsState.folders.forEach((p) => groups.set(p, []));
      filtered.forEach((row) => {
        const key = (row.workspace || "").trim() || "__ungrouped__";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(row);
      });
      groups.forEach((rows, key) => {
        const isUngrouped = key === "__ungrouped__";
        const label = isUngrouped ? "Ungrouped" : (key.split(/[\\/]/).filter(Boolean).pop() || key);
        const collapsed = wsState.collapsed.includes(key);
        const head = el("li", `agent-ws-folder${collapsed ? " is-collapsed" : ""}`);
        const headBtn = button("", "agent-ws-folder-btn", () => {
          wsState.collapsed = collapsed
            ? wsState.collapsed.filter((k) => k !== key)
            : [...wsState.collapsed, key];
          saveWsState();
          renderSessions();
        });
        headBtn.append(
          wsSvg(["M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"]),
          el("span", "agent-ws-folder-name", label),
        );
        headBtn.title = isUngrouped ? "Ungrouped" : key;
        head.append(headBtn);
        if (!isUngrouped) {
          const addBtn = button("", "agent-ws-folder-add", (e) => {
            e.stopPropagation();
            if (collapsed) {
              wsState.collapsed = wsState.collapsed.filter((k) => k !== key);
              saveWsState();
            }
            $("agent-workspace").value = key;
            showFolder();
            resetLog();
            if (narrow()) showSide(false);
            $("agent-input")?.focus();
          });
          addBtn.title = `New session in ${label}`;
          addBtn.setAttribute("aria-label", `New session in ${label}`);
          addBtn.append(wsSvg(["M12 5v14", "M5 12h14"]));
          head.append(addBtn);
        }
        out.push(head);
        if (collapsed) return;
        const limit = wsState.limits[key] || 5;
        rows.slice(0, limit).forEach((r) => out.push(buildSessionItem(r)));
        if (rows.length > limit) {
          const remain = rows.length - limit;
          const moreLi = el("li", "agent-ws-more-li");
          const moreBtn = button(`Show ${remain} more sessions`, "agent-ws-more-btn", () => {
            wsState.limits[key] = limit + 10;
            saveWsState();
            renderSessions();
          });
          moreLi.append(moreBtn);
          out.push(moreLi);
        }
      });
    }
    const emptyMsg = query ? "No matching sessions." : "No sessions yet.";
    list.replaceChildren(...(out.length ? out : [el("li", "agent-muted", emptyMsg)]));
  }

  async function loadSessions() {
    try {
      const data = await call("/api/agent/sessions");
      allSessions = data.sessions || [];
      renderSessions();
    } catch (_) {}
  }

  async function resume(id) {
    const reqEpoch = ++sessionEpoch;
    try {
      const snap = await call(`/api/agent/sessions/${encodeURIComponent(id)}/view`);
      if (reqEpoch !== sessionEpoch) return;
      resetLog();
      const activeEpoch = sessionEpoch;
      session = snap;
      $("agent-workspace").value = snap.workspace;
      showFolder();
      if (snap.provider && [...$("agent-provider").options].some((o) => o.value === snap.provider)) {
        const providerChanged = $("agent-provider").value !== snap.provider;
        $("agent-provider").value = snap.provider;
        if (providerChanged) {
          await loadModels();
          if (activeEpoch !== sessionEpoch || !session || session.id !== snap.id) return;
        }
      }
      if (snap.model && ![...$("agent-model").options].some((o) => o.value === snap.model)) {
        $("agent-model").append(new Option(snap.model, snap.model));
      }
      $("agent-model").value = snap.model;
      $("agent-effort").value = snap.effort || "";
      showPicks();
      const frag = document.createDocumentFragment();
      snap.events.forEach((event) => { if (event.type !== "approval") render(event, frag); lastSeq = Math.max(lastSeq, event.seq); });
      if (!snap.saved_only && snap.status === "waiting" && snap.pending) {
        const card = approvalCard(snap.pending);
        if (card) frag.append(card);
      }
      $("agent-log").replaceChildren(frag);
      showStatus(snap);
      showHub(false);
      document.querySelectorAll(".agent-menu[open]").forEach((menu) => { menu.open = false; });
      follow(true);
      renderSessions();
      if (!allSessions.some((row) => row.id === snap.id)) loadSessions();
      if (!snap.saved_only && snap.status !== "idle") poll();
    } catch (error) {
      if (reqEpoch !== sessionEpoch) return;
      window.showToast?.(error.message, "error");
    }
  }

  // The Chaos title drawn like a webtoon logo: blade-tipped letters, a magic circle and a red eye for the O (the one colour, kept in the art, not the layout CSS).
  const SVG_NS = "http://www.w3.org/2000/svg";
  const GLYPHS = [
    "M152 58L148 76L96 80L84 98L80 148L94 162L146 160L140 174L82 178L64 152L68 94L86 68Z",
    "M168 72L186 64L185 178L176 204L167 176Z", "M226 62L244 68L242 180L224 174Z", "M186 114L226 108L226 122L186 128Z",
    "M252 182L270 182L304 96L350 2L292 70Z", "M306 84L322 72L354 180L336 184Z", "M282 136L336 132L338 144L280 148Z",
    "M562 58L556 74L500 80L492 94L498 104L546 116L558 138L544 170L452 184L470 166L528 160L538 144L530 132L480 122L468 102L478 78L498 66Z",
  ];
  const EYE = "M370 104L392 72L428 70L448 102L440 146L414 170L380 166L366 136Z";

  function svg(tag, attrs = {}, children = []) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
    node.append(...children);
    return node;
  }

  function chaosMark() {
    const at = (r, a) => `${(300 + Math.cos(a) * r).toFixed(1)} ${(130 + Math.sin(a) * r).toFixed(1)}`;
    const ticks = Array.from({ length: 72 }, (_, i) => {
      const a = (i / 72) * Math.PI * 2;
      return svg("path", { d: `M${at(i % 6 ? 122 : 114, a)}L${at(128, a)}` });
    });
    const star = Array.from({ length: 7 }, (_, i) => `${i ? "L" : "M"}${at(104, -Math.PI / 2 + (i * 6 * Math.PI) / 7)}`).join("") + "Z";
    const runes = svg("textPath", { href: "#chaos-ring" });
    runes.textContent = "· CHAOS · カオス · 混沌 · CHAOS · カオス · 混沌 · CHAOS · カオス ·";
    const kana = [..."カオス"].map((ch, i) => { const t = svg("text", { x: 572, y: 60 + i * 26, class: "chaos-kana" }); t.textContent = ch; return t; });
    return svg("svg", { class: "chaos-mark", viewBox: "0 0 600 260", role: "img", "aria-label": "Chaos" }, [
      svg("defs", {}, [
        svg("filter", { id: "chaos-glow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, [svg("feGaussianBlur", { stdDeviation: 5 })]),
        svg("path", { id: "chaos-ring", d: "M300 130m-138 0a138 138 0 1 1 276 0a138 138 0 1 1 -276 0" }),
        svg("g", { id: "chaos-glyphs" }, GLYPHS.map((d) => svg("path", { d }))),
      ]),
      svg("g", { class: "chaos-circle" }, [
        ...[128, 112, 60].map((r) => svg("circle", { cx: 300, cy: 130, r })),
        svg("g", { class: "chaos-ticks" }, ticks), svg("path", { d: star }), svg("text", { class: "chaos-runes" }, [runes]),
      ]),
      svg("g", { transform: "skewX(-6) translate(14 0)" }, [
        svg("use", { href: "#chaos-glyphs", class: "chaos-shade", x: 3, y: 4 }),
        svg("use", { href: "#chaos-glyphs", class: "chaos-letters" }),
        svg("g", { class: "chaos-eye" }, [
          svg("path", { d: EYE, class: "chaos-eye-glow", stroke: "#ff2a36", filter: "url(#chaos-glow)" }),
          svg("path", { d: EYE, class: "chaos-eye-lid", stroke: "#d0121b" }),
          svg("path", { d: "M408 88L418 120L408 152L398 120Z", class: "chaos-pupil", fill: "#d0121b" }),
        ]),
      ]),
      ...kana,
    ]);
  }

  function fillPrompt(text) {
    const input = $("agent-input");
    if (!input) return;
    input.value = text;
    autosize();
    showHints();
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
  }

  function emptyState() {
    const box = el("div", "agent-empty");
    const startersData = [
      {
        title: "Khảo sát dự án",
        tag: "",
        desc: "Đọc kiến trúc & đề xuất từng bước",
        prompt: "Khảo sát cấu trúc dự án và đề xuất kế hoạch thực hiện: ",
        icon: ["M3 6l6-3 6 3 6-3v15l-6 3-6-3-6 3V6z", "M9 3v15", "M15 6v15"],
      },
      {
        title: "Kiểm toán & Sửa lỗi",
        tag: "/tools",
        desc: "Rà soát lỗi, luồng dữ liệu & đề xuất bản vá",
        prompt: "Kiểm toán các mô-đun chính trong thư mục làm việc, liệt kê lỗi tiềm ẩn và đề xuất bản vá chi tiết.",
        icon: ["M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16z", "M21 21l-4.35-4.35", "M11 8v6", "M8 11h6"],
      },
      {
        title: "Mục tiêu tự hành",
        tag: "/goal",
        desc: "Tự động thực thi & kiểm thử đến khi hoàn tất",
        prompt: "/goal Hoàn thành mục tiêu sau và chạy kiểm thử xác nhận: ",
        icon: ["M13 2L3 14h9l-1 8 10-12h-9l1-8z"],
      },
      {
        title: "Tạo Kỹ năng & Công cụ",
        tag: "/rules",
        desc: "Mở rộng khả năng chuyên biệt cho Chaos",
        prompt: "Hãy hỗ trợ thiết kế một tệp SKILL.md hoặc công cụ mở rộng mới cho dự án này: ",
        icon: ["M12 2L2 7l10 5 10-5-10-5z", "M2 17l10 5 10-5", "M2 12l10 5 10-5"],
      },
    ];
    const starters = el("div", "agent-starters");
    startersData.forEach((item) => {
      const card = button("", "agent-starter-card", () => fillPrompt(item.prompt));
      const iconWrap = el("span", "agent-starter-icon");
      iconWrap.append(svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, item.icon.map((d) => svg("path", { d }))));
      const copy = el("span", "agent-starter-copy");
      const headRow = el("span", "agent-starter-head");
      headRow.append(el("span", "agent-starter-title", item.title), el("span", "agent-starter-tag", item.tag));
      copy.append(headRow, el("span", "agent-starter-desc", item.desc));
      card.append(iconWrap, copy);
      starters.append(card);
    });
    box.append(starters);
    return box;
  }

  function resetLog() {
    sessionEpoch += 1;
    hydratePromise = null;
    clearTimeout(pollTimer);
    pollGeneration++;
    session = null;
    lastSeq = 0;
    infoRev = "";
    if (keyDialog?.open) keyDialog.close();
    clearStepGroup();
    $("agent-log").replaceChildren(emptyState());
    $("agent-tools-info")?.replaceChildren();
    $("agent-stop").hidden = true;
    $("agent-stop").disabled = false;
    stopRequested = false;
    $("agent-send").hidden = false;
    $("agent-status").textContent = "";
    showTodos([]);
  }

  async function hydrateSession() {
    if (!session?.saved_only) return session;
    if (hydratePromise) return hydratePromise;
    const targetId = session.id;
    const epoch = sessionEpoch;
    hydratePromise = (async () => {
      const hydrated = await post(`/api/agent/sessions/${encodeURIComponent(targetId)}/resume`);
      if (epoch !== sessionEpoch || !session || session.id !== targetId) return null;
      hydrated.saved_only = false;
      session = hydrated;
      showInfo(hydrated);
      return session;
    })();
    try {
      return await hydratePromise;
    } finally {
      if (epoch === sessionEpoch) hydratePromise = null;
    }
  }

  async function ensureSession() {
    if (session) return hydrateSession();
    const epoch = sessionEpoch;
    const body = {
      provider: $("agent-provider").value, model: $("agent-model").value.trim(), effort: $("agent-effort").value,
      workspace: $("agent-workspace").value.trim(),
    };
    const created = await post("/api/agent/sessions", body);
    if (epoch !== sessionEpoch || session) return session || null;
    session = created;
    store("set", "manga_agent_provider", body.provider);
    store("set", `manga_agent_model_${body.provider}`, body.model);
    store("set", "manga_agent_workspace", body.workspace);
    return session;
  }

  function autosize() {
    const input = $("agent-input");
    input.style.height = "auto";
    input.style.height = `${Math.min(240, input.scrollHeight)}px`;
  }

  UI.onDraftSkill = autosize;

  function showHints() {
    const hints = $("agent-hints");
    const match = /^\/(\S*)$/.exec($("agent-input").value.trim());
    const rows = match ? commands.filter((c) => c.name.startsWith(match[1])).slice(0, 16) : [];
    hints.hidden = !rows.length;
    hints.replaceChildren(...rows.map((c) => {
      const item = el("li");
      item.append(button(`/${c.name}`, "agent-hint", () => { $("agent-input").value = `/${c.name} `; $("agent-input").focus(); showHints(); }),
        el("span", "agent-muted", c.description || ""));
      return item;
    }));
  }

  async function send(event) {
    event?.preventDefault();
    const input = $("agent-input");
    const text = input.value.trim();
    if (!text) return;
    if (text === "/clear" || text === "/new") {
      input.value = "";
      resetLog();
      showHints();
      return;
    }
    if (!$("agent-provider").value || !$("agent-model").value.trim()) {
      window.showToast?.("Vui lòng chọn nhà cung cấp và mô hình.", "error");
      $("agent-model-menu").open = true;
      $("agent-model-sheet")?.querySelector("button")?.focus();
      return;
    }
    $("agent-send").disabled = true;
    const sendEpoch = sessionEpoch;
    try {
      const activeSession = await ensureSession();
      if (!activeSession || sendEpoch !== sessionEpoch) return;
      const reply = await post(`/api/agent/sessions/${activeSession.id}/messages`, { text });
      if (sendEpoch !== sessionEpoch || !session || session.id !== activeSession.id) return;
      input.value = "";
      autosize();
      showHints();
      if (reply.message) {
        $("agent-log").querySelector(".agent-empty")?.remove();
        $("agent-log").append(el("pre", "agent-pre agent-command", reply.message));
      }
      follow(true);
      poll();
    } catch (error) {
      window.showToast?.(error.message, "error");
    } finally {
      $("agent-send").disabled = false;
    }
  }

  async function syncSession(changes) {
    if (!session) return;
    const sid = session.id;
    const epoch = sessionEpoch;
    try {
      const hydrated = await hydrateSession();
      if (!hydrated || epoch !== sessionEpoch || !session || session.id !== sid) return;
      const snap = await post(`/api/agent/sessions/${sid}`, changes, "PATCH");
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      showStatus(snap);
    } catch (error) {
      if (epoch !== sessionEpoch || !session || session.id !== sid) return;
      window.showToast?.(error.message, "error");
    }
  }

  // The folder `manga` was typed in, handed over once in the page URL.
  const launchFolder = (() => {
    const url = new URL(window.location.href);
    const folder = url.searchParams.get("workspace");
    if (folder === null) return "";
    url.searchParams.delete("workspace");
    history.replaceState(history.state, "", url);
    return folder.trim();
  })();

  // The composer names the folder the agent works in.
  function showFolder() {
    const folder = $("agent-workspace").value.trim();
    const name = folder.split(/[\\/]/).filter(Boolean).pop() || folder;
    $("agent-input").placeholder = name ? `Việc cần làm trong ${name}… (/ xem lệnh)` : "Việc cần làm… (/ xem lệnh)";
    $("agent-input").title = folder;
  }

  window.openAgentView = async () => {
    if (loaded) return;
    loaded = true;
    try {
      const hintProvider = store("get", "manga_agent_provider") || store("get", "manga_ai_active_provider") || "";
      if (hintProvider) {
        window.aiModelCache?.fetchModels?.(hintProvider).catch(() => {});
      }
      const [config, settingsData] = await Promise.all([
        call("/api/agent/config"),
        fetch("/api/visual_qc/settings").then((r) => (r.ok ? window.parseApiResponse(r) : null)).catch(() => null),
        loadSessions(),
      ]);
      if (!session) {
        $("agent-workspace").value = launchFolder || store("get", "manga_agent_workspace") || config.workspace;
        if (launchFolder) store("set", "manga_agent_workspace", launchFolder);
        showFolder();
        await loadProviders(settingsData);
      }
    } catch (error) {
      loaded = false;
      $("agent-status").textContent = error.message;
    }
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (!$("agent-view")) return;
    const brand = $("agent-header-brand");
    if (brand && !brand.firstChild) brand.replaceChildren(chaosMark());
    showPicks();
    resetLog();
    $("agent-composer").addEventListener("submit", send);
    $("agent-input").addEventListener("keydown", (event) => {
      // Enter sends, Shift+Enter breaks the line, as in chat apps.
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) send(event);
    });
    $("agent-input").addEventListener("input", () => { autosize(); showHints(); });
    const requestStop = async () => {
      const stopBtn = $("agent-stop");
      stopRequested = true;
      stopBtn.disabled = true;
      const activeBadge = document.querySelector("#agent-status .agent-badge-active span:last-child");
      if (activeBadge) activeBadge.textContent = "Đang dừng…";
      if (!session?.id) return;
      try {
        await post(`/api/agent/sessions/${encodeURIComponent(session.id)}/stop`);
        await poll();
      } catch (err) {
        stopRequested = false;
        stopBtn.disabled = false;
        window.showToast?.("Không thể dừng phiên: " + (err?.message || err), "error");
      }
    };
    $("agent-stop").addEventListener("click", () => { void requestStop(); });
    const startNewSession = () => {
      if (narrow()) showSide(false);
      showHub(false);
      resetLog();
      loadSessions();
      $("agent-input").focus();
    };
    $("agent-new").addEventListener("click", startNewSession);
    $("agent-top-new")?.addEventListener("click", startNewSession);
    const toggleHub = () => {
      if (narrow()) showSide(false);
      showHub($("agent-hub")?.hidden !== false);
    };
    $("agent-more")?.addEventListener("click", toggleHub);
    $("agent-top-more")?.addEventListener("click", toggleHub);
    $("agent-hub-close")?.addEventListener("click", () => {
      showHub(false);
      $("agent-input").focus();
    });
    document.querySelectorAll("[data-agent-tab]").forEach((btn) => {
      btn.addEventListener("click", () => selectHubTab(btn.dataset.agentTab));
    });
    $("agent-session-filter")?.addEventListener("input", renderSessions);
    showSide(!narrow() && store("get", "manga_agent_side") !== "closed");
    $("agent-side-toggle").addEventListener("click", () => showSide($("agent-view").classList.contains("agent-side-closed")));
    $("agent-side-close")?.addEventListener("click", () => showSide(false));
    // On a narrow screen the column covers the chat, so a tap outside it folds it away.
    document.addEventListener("click", (event) => {
      if (!narrow() || $("agent-view").classList.contains("agent-side-closed")) return;
      if (!event.target.closest("#agent-side, #agent-side-toggle, #agent-side-close")) showSide(false);
    });
    $("agent-provider").addEventListener("change", () => {
      store("set", "manga_agent_provider", $("agent-provider").value);
      resetLog();
      loadModels();
    });
    document.addEventListener("ai-providers-updated", () => {
      if (loaded) loadProviders();
    });
    $("agent-workspace").addEventListener("change", () => { resetLog(); showFolder(); });
    $("agent-skill-body").value = SKILL_TEMPLATE;
    document.querySelectorAll('input[name="agent-mcp-kind"]').forEach((radio) => radio.addEventListener("change", showMcpKind));
    $("agent-mcp-save").addEventListener("click", saveMcp);
    $("agent-skill-install").addEventListener("click", installSkills);
    $("agent-skill-source").addEventListener("keydown", (event) => { if (event.key === "Enter") installSkills(); });
    $("agent-skill-file").addEventListener("change", uploadSkills);
    $("agent-skill-save").addEventListener("click", saveSkill);
    $("agent-skill-draft").addEventListener("click", draftSkill);
    $("agent-model").addEventListener("change", () => {
      const provider = $("agent-provider").value;
      if (provider && $("agent-model").value.trim()) {
        store("set", `manga_agent_model_${provider}`, $("agent-model").value.trim());
      }
      loadEffort();
      showPicks();
      syncSession({ model: $("agent-model").value.trim(), effort: $("agent-effort").value });
    });
    $("agent-effort").addEventListener("change", () => {
      store("set", effortKey(), $("agent-effort").value);
      showPicks();
      syncSession({ effort: $("agent-effort").value });
    });
    $("agent-model").addEventListener("input", showPicks);
    document.querySelectorAll(".agent-menu").forEach((menu) => menu.addEventListener("toggle", () => {
      if (menu.open) {
        document.querySelectorAll(".agent-menu[open]").forEach((other) => { if (other !== menu) other.open = false; });
        if (menu.id === "agent-model-menu") {
          const pop = $("agent-model-pop");
          if (pop) {
            requestAnimationFrame(() => {
              const rect = pop.getBoundingClientRect();
              pop.classList.toggle("agent-subpop-left", rect.right + 260 > window.innerWidth);
            });
          }
        }
      } else {
        menu.querySelectorAll(".agent-submenu-wrap.is-open").forEach((w) => w.classList.remove("is-open"));
      }
    }));
    document.addEventListener("click", (event) => {
      if (!event.target.closest(".agent-menu")) {
        document.querySelectorAll(".agent-menu[open]").forEach((menu) => { menu.open = false; });
      }
      if (!event.target.closest("#agent-ws-view-btn") && !event.target.closest("#agent-ws-view-pop")) {
        const pop = $("agent-ws-view-pop");
        if (pop) pop.hidden = true;
        $("agent-ws-view-btn")?.setAttribute("aria-expanded", "false");
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        document.querySelectorAll(".agent-menu[open]").forEach((menu) => { menu.open = false; });
        const pop = $("agent-ws-view-pop");
        if (pop) pop.hidden = true;
        $("agent-ws-view-btn")?.setAttribute("aria-expanded", "false");
      }
    });
    $("agent-ws-search-btn")?.addEventListener("click", () => {
      const box = $("agent-side-search");
      if (!box) return;
      box.hidden = !box.hidden;
      if (!box.hidden) $("agent-session-filter")?.focus();
      else {
        const inp = $("agent-session-filter");
        if (inp) inp.value = "";
        renderSessions();
      }
    });
    $("agent-ws-search-clear")?.addEventListener("click", () => {
      const inp = $("agent-session-filter");
      if (inp) inp.value = "";
      const box = $("agent-side-search");
      if (box) box.hidden = true;
      renderSessions();
    });
    $("agent-ws-view-btn")?.addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("agent-ws-view-pop");
      if (!pop) return;
      const open = pop.hidden;
      renderViewOptionsPop();
      pop.hidden = !open;
      $("agent-ws-view-btn")?.setAttribute("aria-expanded", String(open));
    });
    const applyWsFolder = (val) => {
      const clean = (val || "").trim();
      if (!clean) return;
      wsState.folders = [...new Set([clean, ...wsState.folders])];
      saveWsState();
      $("agent-workspace").value = clean;
      showFolder();
      const box = $("agent-ws-add-box");
      if (box) box.hidden = true;
      renderSessions();
    };
    const addWsFolder = () => {
      const inp = $("agent-ws-add-input");
      applyWsFolder(inp?.value || "");
      if (inp) inp.value = "";
    };
    $("agent-ws-add-btn")?.addEventListener("click", async () => {
      const btn = $("agent-ws-add-btn");
      if (btn) btn.disabled = true;
      try {
        const res = await post("/api/agent/workspace/pick", {});
        if (res?.path) applyWsFolder(res.path);
      } catch (_) {
        const box = $("agent-ws-add-box");
        if (box) {
          box.hidden = !box.hidden;
          if (!box.hidden) $("agent-ws-add-input")?.focus();
        }
      } finally {
        if (btn) btn.disabled = false;
      }
    });
    $("agent-ws-add-save")?.addEventListener("click", addWsFolder);
    $("agent-ws-add-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); addWsFolder(); }
      if (e.key === "Escape") { const box = $("agent-ws-add-box"); if (box) box.hidden = true; }
    });
    const dock = document.querySelector(".agent-dock");
    if (dock && !$("agent-scroll-bottom")) {
      const scrollBtn = button("", "agent-scroll-bottom", () => {
        window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
      });
      scrollBtn.id = "agent-scroll-bottom";
      scrollBtn.title = "Cuộn xuống cuối";
      scrollBtn.setAttribute("aria-label", "Cuộn xuống cuối");
      scrollBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>';
      scrollBtn.hidden = true;
      dock.prepend(scrollBtn);
      window.addEventListener("scroll", updateScrollBtn, { passive: true });
      window.addEventListener("resize", updateScrollBtn, { passive: true });
    }
  });

  function updateScrollBtn() {
    const btn = $("agent-scroll-bottom");
    if (!btn) return;
    const hasScroll = document.documentElement.scrollHeight > window.innerHeight + 120;
    btn.hidden = !hasScroll || nearBottom();
  }
})();
