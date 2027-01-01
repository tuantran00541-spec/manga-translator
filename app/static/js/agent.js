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
  let streamController = null;
  let loaded = false;
  // Seed slash-command hints so /trans… works in a fresh session before the
  // first snapshot arrives; snapshot commands replace this list.
  let commands = [
    { name: "help", description: "Xem các lệnh" },
    { name: "compact", description: "Tóm gọn hội thoại để giải phóng chỗ (có thể ghi điều cần giữ); /compact auto 900k đặt mức tự tóm gọn" },
    { name: "access", description: "Đổi quyền thao tác: /access readonly | workspace | full" },
    { name: "browser", description: "Trình duyệt: /browser live|text|image|local on|off|logout|close" },
    { name: "md_compact", description: "Quản lý session MD: /md_compact (xem status & danh sách file) | scan | del <file|all> | [524] (đặt ngưỡng words, mặc định 524k)" },
    { name: "init", description: "Viết AGENTS.md mô tả dự án này" },
    { name: "skills", description: "Xem skill; /skills add CHỦ/REPO[/THƯ-MỤC] cài skill từ GitHub" },
    { name: "mcp", description: "Xem MCP server và công cụ của chúng" },
    { name: "model", description: "Đổi model: /model TÊN" },
    { name: "effort", description: "Đổi mức suy nghĩ: /effort mặc định|thấp|vừa|cao|rất cao" },
    { name: "new", description: "Bắt đầu phiên mới trống (phiên cũ vẫn được giữ nguyên)" },
    { name: "goal", description: "Giao mục tiêu để agent tự làm nhiều lượt: /goal MỤC TIÊU hoặc /goal off" },
    { name: "undo", description: "Hoàn tác file agent đã sửa ở lượt gần nhất" },
    { name: "memory", description: "Xem ghi nhớ: /memory, /memory add NỘI DUNG, /memory rm project|user SỐ" },
    { name: "agents", description: "Xem các agent con" },
    { name: "rules", description: "Xem luật cho phép/hỏi/chặn" },
    { name: "cache", description: "Xem tỉ lệ cache và những lần tiền tố yêu cầu bị đổi" },
    { name: "receipts", description: "Xem mọi file đã sửa, lệnh đã chạy và lần duyệt của phiên này" },
    { name: "plugins", description: "Xem plugin và tính năng đã tắt; /plugins reload nạp lại" },
    { name: "tools", description: "Tool model đã tạo (tối đa 25): /tools, /tools show TÊN, /tools rm TÊN, /tools clear, /tools trust, /tools export TÊN" },
    { name: "models", description: "Nguồn và vai model: /models xem nguồn, vai và lượng dùng hôm nay; /models NGUỒN [từ khoá] xem model và giá" },
    { name: "intent", description: "Xem bản agent hình dung yêu cầu hiện tại (intent.md), viết tự động khi chuỗi đầu tiên của yêu cầu chạy" },
    { name: "translator", description: "Bật/tắt chế độ chỉ điều khiển app Manga Translator: /translator [on|off]" },
    { name: "persistent", description: "Tự kiểm tra lại sau khi báo xong, sửa lỗi và chạy lại tới khi có bằng chứng đạt: /persistent on|off|toggle|status" },
    { name: "test", description: "Giới hạn tool khi test nhanh: /test all [read, browser] (chỉ cho phép tool trong ngoặc) | -pytest, git | off" },
  ];
  let allSessions = [];
  let infoRev = "";
  let group = null;
  let soloStep = null;
  let agentRunning = false;
  let pendingQueue = [];
  let queueCollapsed = false;
  let queueFlushing = false;
  let turnChanges = new Map();
  let turnCount = 0;
  let stepCount = 0;
  let modelMetaWinCache = { key: "", val: 0 };
  let scrollBtnRaf = 0;
  let autosizeRaf = 0;

  function trackFileCall(c) {
    if (!c || !c.args) return;
    const a = c.args;
    if (c.name === "write") {
      const items = Array.isArray(a.files) && a.files.length ? a.files : [a];
      const count = (s) => (String(s || "").match(/\n/g) || []).length + (s ? 1 : 0);
      for (const it of items) {
        if (!it || typeof it !== "object") continue;
        const p = String(it.path || "").replace(/\s*\[.*$/, "").trim();
        if (!p) continue;
        const entry = turnChanges.get(p) || { path: p, added: 0, removed: 0, hunks: [] };
        if (it.content != null) {
          const txt = String(it.content);
          entry.added += count(txt);
          entry.hunks.push({ oldText: "", newText: txt });
        } else if (Array.isArray(it.edits) && it.edits.length) {
          for (const e of it.edits) {
            if (!e) continue;
            const o = String(e.old ?? e.old_text ?? "");
            const n = String(e.new ?? e.new_text ?? "");
            entry.added += count(n);
            entry.removed += count(o);
            entry.hunks.push({ oldText: o, newText: n });
          }
        } else if (!it.delete) {
          const o = String(it.old ?? it.old_text ?? "");
          const n = String(it.new ?? it.new_text ?? "");
          entry.added += count(n);
          entry.removed += count(o);
          entry.hunks.push({ oldText: o, newText: n });
        }
        turnChanges.set(p, entry);
      }
      return;
    }
    const p = String(a.path || "").trim();
    if (!p) return;
    if (c.name !== "edit_file" && c.name !== "write_file") return;
    const d = diffStats(c) || [0, 0];
    const entry = turnChanges.get(p) || { path: p, added: 0, removed: 0, hunks: [] };
    entry.added += d[0];
    entry.removed += d[1];
    if (c.name === "edit_file") {
      editPairs(a).forEach((e) => {
        if (e) entry.hunks.push({ oldText: String(e.old_text || ""), newText: String(e.new_text || "") });
      });
    } else if (c.name === "write_file") {
      entry.hunks.push({ oldText: "", newText: String(a.content || "") });
    }
    turnChanges.set(p, entry);
  }

  function trackChangedOutput(output) {
    const m = /\[changed:\s*([^\]]+)\]/g;
    let hit;
    while ((hit = m.exec(String(output || ""))) !== null) {
      hit[1].split(",").map((s) => s.replace(/…$/, "").trim()).filter(Boolean).forEach((p) => {
        if (!turnChanges.has(p)) turnChanges.set(p, { path: p, added: 0, removed: 0, hunks: [] });
      });
    }
  }

  function renderChangesCard() {
    if (!turnChanges.size) return null;
    const items = [...turnChanges.values()];
    const totAdd = items.reduce((s, x) => s + x.added, 0);
    const totRem = items.reduce((s, x) => s + x.removed, 0);
    const card = el("details", "agent-changes-card");
    const sum = el("summary", "agent-changes-head");
    const title = el("span", "agent-changes-title", `${items.length} ${items.length === 1 ? "file" : "files"} changed`);
    sum.append(wsSvg(["M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z", "M14 2v6h6"]), title);
    if (totAdd || totRem) sum.append(stats(totAdd, totRem));
    card.append(sum);

    const list = el("div", "agent-changes-list");
    items.forEach((it) => {
      if (it.hunks.length) {
        const row = el("details", "agent-changes-file");
        const rSum = el("summary", "agent-changes-file-head");
        rSum.append(el("span", "agent-changes-path", it.path));
        if (it.added || it.removed) rSum.append(stats(it.added, it.removed));
        row.append(rSum);
        const body = el("div", "agent-changes-diff");
        it.hunks.forEach((h) => {
          if (h.oldText) body.append(el("pre", "agent-pre agent-old", h.oldText));
          if (h.newText) body.append(el("pre", "agent-pre agent-new", h.newText));
        });
        row.append(body);
        list.append(row);
      } else {
        const row = el("div", "agent-changes-file-static");
        row.append(el("span", "agent-changes-path", it.path), el("span", "agent-changes-tag", "modified"));
        list.append(row);
      }
    });
    card.append(list);
    turnChanges.clear();
    return card;
  }

  function renderQueueTray() {
    const dock = document.querySelector(".agent-dock");
    if (!dock) return;
    let tray = $("agent-queue-tray");
    if (!pendingQueue.length) {
      tray?.remove();
      return;
    }
    if (!tray) {
      tray = el("div", "agent-queue-tray");
      tray.id = "agent-queue-tray";
      const composer = $("agent-composer") || dock.querySelector(".agent-composer");
      if (composer) dock.insertBefore(tray, composer);
      else dock.prepend(tray);
    }
    const head = el("button", "agent-queue-head");
    head.type = "button";
    const left = el("span", "agent-queue-head-left");
    left.append(
      el("strong", "agent-queue-title", "Tin nhắn trong hàng đợi"),
      el("span", "agent-queue-badge", String(pendingQueue.length)),
      el("span", "agent-queue-sub", "Sẽ gửi sau khi tác nhân hoàn tất"),
    );
    const chev = el("span", `agent-queue-chev${queueCollapsed ? " is-collapsed" : ""}`, "⌄");
    head.append(left, chev);
    head.addEventListener("click", () => {
      queueCollapsed = !queueCollapsed;
      renderQueueTray();
    });

    const list = el("div", "agent-queue-list");
    list.hidden = queueCollapsed;
    pendingQueue.forEach((item) => {
      const row = el("div", "agent-queue-row");
      row.append(el("span", "agent-queue-text", item.text));
      const acts = el("div", "agent-queue-acts");

      const sendNow = button("", "agent-queue-btn", async () => {
        const epoch = sessionEpoch;
        pendingQueue = pendingQueue.filter((q) => q.id !== item.id);
        renderQueueTray();
        if (agentRunning && session?.id) {
          const sid = session.id;
          queueFlushing = true;
          try {
            await post(`/api/agent/sessions/${encodeURIComponent(sid)}/stop`);
            const deadline = Date.now() + 5000;
            while (agentRunning && Date.now() < deadline) {
              if (epoch !== sessionEpoch || !session || session.id !== sid) return;
              await new Promise((r) => setTimeout(r, 150));
              if (epoch !== sessionEpoch || !session || session.id !== sid) return;
              try {
                const snap = await call(`/api/agent/sessions/${encodeURIComponent(sid)}?after=${lastSeq}&rev=${encodeURIComponent(infoRev)}`);
                if (epoch !== sessionEpoch || !session || session.id !== sid) return;
                applySnap(snap);
              } catch (_) { break; }
            }
          } catch (_) {
            // Fall back to normal dispatch even if stop already completed.
          } finally {
            if (epoch === sessionEpoch) queueFlushing = false;
          }
        }
        if (epoch !== sessionEpoch) return;
        await dispatchMessage(item.text);
      });
      sendNow.title = "Ngắt lượt hiện tại và gửi ngay";
      sendNow.setAttribute("aria-label", "Ngắt lượt hiện tại và gửi ngay");
      sendNow.append(wsSvg(["M5 12h14", "M13 6l6 6-6 6"]));

      const editBtn = button("", "agent-queue-btn", () => {
        pendingQueue = pendingQueue.filter((q) => q.id !== item.id);
        renderQueueTray();
        const inp = $("agent-input");
        if (inp) {
          inp.value = item.text;
          autosize();
          inp.focus();
        }
      });
      editBtn.title = "Sửa prompt";
      editBtn.setAttribute("aria-label", "Sửa prompt");
      editBtn.append(wsSvg(["M12 20h9", "M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"]));

      const delBtn = button("", "agent-queue-btn is-danger", () => {
        pendingQueue = pendingQueue.filter((q) => q.id !== item.id);
        renderQueueTray();
      });
      delBtn.title = "Xóa prompt";
      delBtn.setAttribute("aria-label", "Xóa prompt");
      delBtn.append(wsSvg(["M3 6h18", "M8 6V4h8v2", "M6 6l1 14h10l1-14"]));

      acts.append(sendNow, editBtn, delBtn);
      row.append(acts);
      list.append(row);
    });
    tray.replaceChildren(head, list);
  }

  function renderCommandCard(cmdText, message) {
    const frag = document.createDocumentFragment();
    const trimmedCmd = String(cmdText || "").trim();
    if (trimmedCmd.startsWith("/")) {
      const pillRow = el("div", "agent-cmd-pill-row");
      pillRow.append(el("span", "agent-cmd-pill", trimmedCmd));
      frag.append(pillRow);
    }
    const card = el("div", "agent-cmd-card");
    const raw = String(message || "").trim().split(/\r?\n/).map((l) => window.t ? window.t(l) : l).join("\n");
    const lines = raw.split(/\r?\n/);
    const nonEmpty = lines.filter((l) => l.trim().length > 0);
    const hasMarkdown = /^#{1,6}\s|```|\*\*[^*\n]+\*\*|`[^`\n]+`/m.test(raw);
    const kvPairs = !hasMarkdown
      ? nonEmpty.map((l) => {
          const m = /^\s*([^:\t][^:]{0,42}?)\s*:\s+(.+)$/.exec(l);
          return m ? [m[1].trim(), m[2].trim()] : null;
        })
      : [];
    const kvCount = kvPairs.filter(Boolean).length;
    if (!hasMarkdown && nonEmpty.length >= 2 && kvCount >= Math.ceil(nonEmpty.length * 0.6)) {
      const grid = el("div", "agent-cmd-grid");
      nonEmpty.forEach((line, idx) => {
        const pair = kvPairs[idx];
        if (pair) {
          const [k, v] = pair;
          const strong = /^(on|off|true|false|enabled|disabled|pass|fail|\d+(?:\.\d+)?%)$/i.test(v) || idx === 0;
          grid.append(
            el("span", "agent-cmd-k", k),
            el("span", `agent-cmd-v${strong ? " is-strong" : ""}`, v),
          );
        } else {
          grid.append(el("div", "agent-cmd-section", line.trim()));
        }
      });
      card.append(grid);
    } else {
      card.append(prose(raw));
    }
    frag.append(card);
    return frag;
  }

  async function dispatchMessage(text) {
    const sendEpoch = sessionEpoch;
    const isSlash = text.startsWith("/") && !text.startsWith("//");
    let optimisticEl = null;
    if (!isSlash) {
      const log = $("agent-log");
      if (log) {
        log.querySelector(".agent-empty")?.remove();
        optimisticEl = el("div", "agent-user is-optimistic", text);
        optimisticEl.dataset.optimistic = "1";
        log.append(optimisticEl);
        if (!log.querySelector(".agent-working")) {
          const working = el("p", "agent-working");
          working.append(el("span", "agent-dot"), el("span", "agent-working-label", "Đang gửi…"));
          log.append(working);
        }
        follow(true);
      }
    }
    try {
      const activeSession = await ensureSession();
      if (!activeSession || sendEpoch !== sessionEpoch) {
        optimisticEl?.remove();
        return false;
      }
      if (draftWorkspace) {
        draftWorkspace = "";
        renderSessions();
      }
      const reply = await post(`/api/agent/sessions/${activeSession.id}/messages`, { text });
      if (sendEpoch !== sessionEpoch || !session || session.id !== activeSession.id) {
        optimisticEl?.remove();
        return false;
      }
      if (reply.message) {
        optimisticEl?.remove();
        $("agent-log").querySelector(".agent-empty")?.remove();
        $("agent-log").append(renderCommandCard(text, reply.message));
      }
      follow(true);
      // Open SSE stream directly for normal prompts to save a full GET round-trip.
      if (!isSlash) {
        clearTimeout(pollTimer);
        if (!streamController) void startStream(activeSession.id, ++pollGeneration);
      } else {
        poll();
      }
      return true;
    } catch (error) {
      optimisticEl?.remove();
      $("agent-log")?.querySelector(".agent-working")?.remove();
      window.showToast?.(error.message, "error");
      return false;
    }
  }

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
    else if (c.name === "write") {
      const items = Array.isArray(a.files) && a.files.length ? a.files : [a];
      items.forEach((it) => {
        if (!it || typeof it !== "object") return;
        if (items.length > 1 && it.path) body.append(el("div", "agent-muted", String(it.path)));
        if (it.content != null) {
          body.append(el("pre", "agent-pre agent-new", String(it.content)));
        } else if (Array.isArray(it.edits) && it.edits.length) {
          it.edits.forEach((e) => {
            if (!e) return;
            const o = String(e.old ?? e.old_text ?? "");
            const n = String(e.new ?? e.new_text ?? "");
            if (o) body.append(el("pre", "agent-pre agent-old", o));
            if (n) body.append(el("pre", "agent-pre agent-new", n));
          });
        } else if (!it.delete) {
          const o = String(it.old ?? it.old_text ?? "");
          const n = String(it.new ?? it.new_text ?? "");
          if (o) body.append(el("pre", "agent-pre agent-old", o));
          if (n) body.append(el("pre", "agent-pre agent-new", n));
        }
      });
    }
    else if (c.name === "run_command") {
      const cmdText = String(a.command || "").trim();
      const card = el("div", "agent-run-card");
      const cmdHead = el("div", "agent-cmd-head");
      const dot = el("span", "agent-cmd-dot");
      const cmdCode = el("code", "agent-cmd-text", cmdText);
      const copyBtn = button("Sao chép", "agent-cmd-copy", (e) => {
        e.stopPropagation();
        navigator.clipboard?.writeText(cmdText).then(() => {
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Sao chép"; }, 1400);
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
    stepCount += 1;
    const { row, diff } = buildRow(c);
    pushStep(row, { kind: "tool", call: c, diff }, targetLog);
  }

  function render(event, targetLog) {
    const log = targetLog || $("agent-log");
    log.querySelector(".agent-empty")?.remove();
    if (event.type === "user") {
      clearStepGroup();
      turnChanges.clear();
      turnCount += 1;
      const opt = log.querySelector?.('.agent-user[data-optimistic="1"]');
      if (opt) opt.remove();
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
        const wrap = el("div", "agent-msg-block");
        wrap.append(prose(event.text));
        const hasCalls = Array.isArray(event.calls) && event.calls.length > 0;
        if (!hasCalls) {
          const changesCard = renderChangesCard();
          if (changesCard) wrap.append(changesCard);
          const bar = el("div", "agent-msg-actions");
          const copyBtn = button("", "agent-msg-act-btn", () => {
            navigator.clipboard?.writeText(String(event.text || "")).then(() => {
              copyBtn.classList.add("is-ok");
              setTimeout(() => copyBtn.classList.remove("is-ok"), 1200);
            }).catch(() => {});
          });
          copyBtn.title = "Sao chép phản hồi";
          copyBtn.setAttribute("aria-label", "Sao chép phản hồi");
          copyBtn.append(wsSvg(["M9 9h11v11H9z", "M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"]));

          const upBtn = button("", "agent-msg-act-btn", () => {
            const on = !upBtn.classList.contains("is-on");
            upBtn.classList.toggle("is-on", on);
            if (on) downBtn.classList.remove("is-on");
          });
          upBtn.title = "Good response";
          upBtn.setAttribute("aria-label", "Good response");
          upBtn.append(wsSvg(["M7 10v11", "M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"]));

          const downBtn = button("", "agent-msg-act-btn", () => {
            const on = !downBtn.classList.contains("is-on");
            downBtn.classList.toggle("is-on", on);
            if (on) upBtn.classList.remove("is-on");
          });
          downBtn.title = "Poor response";
          downBtn.setAttribute("aria-label", "Poor response");
          downBtn.append(wsSvg(["M17 14V3", "M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"]));

          const tsRaw = event.ts || event.time || event.at || Date.now() / 1000;
          const d = new Date(Number(tsRaw) > 1e12 ? Number(tsRaw) : Number(tsRaw) * 1000);
          const pad = (n) => String(n).padStart(2, "0");
          const stamp = `${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
          const tokTotal = event.usage
            ? Number(event.usage.prompt_tokens || 0) + Number(event.usage.completion_tokens || 0)
            : 0;
          bar.append(copyBtn, upBtn, downBtn);
          if (tokTotal > 0) bar.append(el("span", "agent-msg-meta", `Usage ${formatTokens(tokTotal)} tok`));
          bar.append(el("span", "agent-msg-meta", stamp));
          wrap.append(bar);
        }
        log.append(wrap);
      }
      (event.calls || []).forEach((c) => { trackFileCall(c); addRow(c, targetLog); });
    } else if (event.type === "tool") {
      if (event.ok !== false && event.output) trackChangedOutput(event.output);
      const row = log.querySelector(`.agent-row[data-call-id="${CSS.escape(event.id)}"]`);
      if (row) {
        row.classList.add(event.ok ? "agent-row-ok" : "agent-row-failed");
        const body = row.querySelector(".agent-row-body");
        const cmdCard = body?.querySelector(".agent-run-card");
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
    if (!c) return null;
    if (c.name === "ask_user") return questionCard(c);
    const card = el("div", "agent-approval");
    const name = String(c.name || "tool");
    const args = c.args && typeof c.args === "object" ? c.args : {};
    const title = name === "use_model"
      ? `Xác nhận gọi model: ${args.model || ""}${args.reason ? ` — ${args.reason}` : ""}`
      : `Cần duyệt chạy công cụ: ${name}`;
    card.append(el("p", "agent-approval-title", title));
    const detail = args.command || args.path || args.q || (Object.keys(args).length ? JSON.stringify(args, null, 2).slice(0, 600) : "");
    if (detail) card.append(el("pre", "agent-pre", String(detail)));
    const actions = el("div", "agent-approval-actions");
    const note = el("input", "agent-approval-note");
    note.placeholder = "Ghi chú (tuỳ chọn)";
    actions.append(
      note,
      button("Cho phép", "agent-btn agent-btn-primary", () => decide(card, "allow", note.value.trim(), `Đã cho phép ${name}.`)),
      button("Luôn cho phép", "agent-btn", () => decide(card, "allow_always", note.value.trim(), `Đã luôn cho phép ${name}.`)),
      button("Từ chối", "agent-btn", () => decide(card, "deny", note.value.trim(), `Đã từ chối ${name}.`)),
    );
    card.append(actions);
    return card;
  }

  let todosCollapsed = false;
  let todosDismissedSig = "";
  let todosLastSig = "";
  let todosRenderedKey = "";

  function showTodos(items) {
    const list = items || [];
    const done = list.filter((i) => i.status === "completed").length;
    const sig = list.map((i) => `${i.status}:${i.content}`).join("\n");
    todosLastSig = sig;
    if (sig && sig !== todosDismissedSig && todosDismissedSig) {
      todosDismissedSig = "";
    }
    const box = $("agent-todos");
    const shouldHide = !list.length || done === list.length || (sig && sig === todosDismissedSig);
    const renderKey = `${sig}|${shouldHide ? 1 : 0}|${todosCollapsed ? 1 : 0}`;
    if (todosRenderedKey === renderKey) return;
    todosRenderedKey = renderKey;
    box.hidden = shouldHide;
    box.classList.toggle("is-collapsed", todosCollapsed);
    const toggleBtn = $("agent-todos-toggle");
    if (toggleBtn) toggleBtn.textContent = todosCollapsed ? "▸" : "▾";
    if (shouldHide) return;
    const head = $("agent-todos-head");
    if (head) head.textContent = `Tiến độ kế hoạch · ${done}/${list.length} hoàn tất`;
    const progress = $("agent-todos-progress");
    if (progress) {
      progress.max = Math.max(1, list.length);
      progress.value = Math.min(list.length, done);
    }
    $("agent-todo-list").replaceChildren(...list.map((item) => el("li", `agent-todo agent-todo-${item.status}`, item.content)));
  }

  $("agent-todos-toggle")?.addEventListener("click", () => {
    todosCollapsed = !todosCollapsed;
    todosRenderedKey = "";
    const box = $("agent-todos");
    if (box) box.classList.toggle("is-collapsed", todosCollapsed);
    const btn = $("agent-todos-toggle");
    if (btn) btn.textContent = todosCollapsed ? "▸" : "▾";
  });
  $("agent-todos-close")?.addEventListener("click", () => {
    todosDismissedSig = todosLastSig;
    todosRenderedKey = "";
    const box = $("agent-todos");
    if (box) box.hidden = true;
    if (session) void syncSession({ clear_todos: true });
  });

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
  let metricsCache = { seq: -1, sid: "", textLen: 0 };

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
    const logEl = $("agent-log");
    const turns = turnCount;
    const steps = stepCount;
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

    // Context window defaults to 1M (or model metadata override); compact_at is shown separately.
    const compactAt = Number(snap.compact_at ?? 400000);
    const parseWin = (raw) => {
      const m = /^\s*(\d+(?:\.\d+)?)\s*([km]?)\s*$/i.exec(String(raw || ""));
      if (!m) return 0;
      const mult = m[2].toLowerCase() === "m" ? 1_000_000 : m[2].toLowerCase() === "k" ? 1000 : 1;
      return Math.round(Number(m[1]) * mult);
    };
    const pidNow = $("agent-provider")?.value || "";
    const midNow = $("agent-model")?.value?.trim() || "";
    const metaKey = `${pidNow}_${midNow}`;
    if (modelMetaWinCache.key !== metaKey) {
      let parsedWin = 0;
      try {
        const meta = JSON.parse(localStorage.getItem(`manga_model_meta_${metaKey}`) || "{}");
        parsedWin = parseWin(meta.contextWindow);
      } catch (_) {}
      modelMetaWinCache = { key: metaKey, val: parsedWin };
    }
    const modelMetaWin = modelMetaWinCache.val;
    const limit = modelMetaWin || 1_000_000;
    const limitLabel = limit >= 1_000_000 && limit % 1_000_000 === 0
      ? `${limit / 1_000_000}M`
      : formatTokens(limit);
    const lastEst = (() => {
      const sysTok = Number(snap.stats?.sys_tokens ?? 1400);
      const toolTok = Number(snap.stats?.tool_tokens ?? 1000);
      const realPrompt = Number(snap.stats?.last_prompt_tokens || 0);
      if (realPrompt > 0) {
        const msgTok = Math.max(0, realPrompt - sysTok - toolTok);
        return { sysTok, toolTok, msgTok, sum: realPrompt, exact: true };
      }
      // textContent serializes the whole log; only redo it when new events landed.
      if (metricsCache.seq !== lastSeq || metricsCache.sid !== sid) {
        metricsCache = { seq: lastSeq, sid, textLen: logEl ? (logEl.textContent || "").length : JSON.stringify(snap.events || []).length };
      }
      const textLen = metricsCache.textLen;
      const msgTok = Number(snap.session_md?.packet_tokens || Math.round(textLen / 3.5));
      return { sysTok, toolTok, msgTok, sum: sysTok + toolTok + msgTok, exact: false };
    })();
    const ctxPct = Math.min(100, Math.round((100 * lastEst.sum) / Math.max(1, limit)));

    const mdSig = snap.session_md ? [snap.session_md.active_segment, snap.session_md.active_words, snap.session_md.segments, snap.session_md.compact,
      (snap.session_md.files || []).map((f) => `${f.file}:${f.words}:${f.compacted ? 1 : 0}`).join(",")].join(":") : "";
    const sig = [turns, steps, total, cachePct, ctxPct, lastEst.sum, tps, Math.round(modelS), Math.round(toolS), compactAt, mdSig].join("|");
    if (host.dataset.sig === sig && host.childElementCount === 3) return;
    host.dataset.sig = sig;

    const makeMenu = (key, cls, summaryChildren, popChildren) => {
      let d = host.querySelector(`details.agent-metric-menu[data-metric="${key}"]`);
      if (!d) {
        d = el("details", `agent-metric-menu${cls ? ` ${cls}` : ""}`);
        d.dataset.metric = key;
        const sm = el("summary");
        const pop = el("div", "agent-metric-pop");
        d.addEventListener("toggle", () => {
          if (d.open) {
            host.querySelectorAll("details[open]").forEach((o) => { if (o !== d) o.open = false; });
          }
        });
        d.append(sm, pop);
        host.append(d);
      }
      d.querySelector(":scope > summary")?.replaceChildren(...summaryChildren);
      d.querySelector(":scope > .agent-metric-pop")?.replaceChildren(...popChildren);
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
        metricRow("Token / giây (TPS)", tps ? `${tps} tok/s` : "—"),
      ],
    );

    // 2. Token usage & Cache hit
    const mTok = makeMenu(
      "tokens",
      "",
      [
        metricSvg(["M4 6c0 1.7 3.6 3 8 3s8-1.3 8-3-3.6-3-8-3-8 1.3-8 3Z", "M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3", "M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"]),
        document.createTextNode(`${formatTokens(total)} tok${prompt ? ` · Trúng cache ${cachePct}%` : ""}`),
      ],
      [
        (() => { const h = el("div", "agent-metric-head"); h.append(el("span", "", "Token usage"), el("span", "", `${total.toLocaleString("en-US")} tok`)); return h; })(),
        metricRow("Trúng cache", `${cachePct}%`),
        metricRow("Đầu vào chưa cache", `${uncached.toLocaleString("en-US")} tok`),
        metricRow("Đầu vào đã cache", `${cached.toLocaleString("en-US")} tok`),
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
        (() => { const h = el("div", "agent-metric-head"); h.append(el("span", "", `Đã dùng ${ctxPct}% ngữ cảnh`), el("span", "", `${lastEst.exact ? "" : "~"}${formatTokens(lastEst.sum)} / ${limitLabel}`)); return h; })(),
        stack,
        metricRow("Prompt hệ thống", `~${formatTokens(lastEst.sysTok)}`, "is-sys"),
        metricRow("Định nghĩa tool", `~${formatTokens(lastEst.toolTok)}`, "is-tools"),
        metricRow(snap.session_md ? "Messages (lazy MD packet)" : "Messages", `~${formatTokens(lastEst.msgTok)}`, "is-msg"),
        metricRow("Tự tóm gọn tại", compactAt > 0 ? formatTokens(compactAt) : "Tắt"),
        ...(snap.session_md ? [
          metricRow("Session MD", `${snap.session_md.segments || 0} ${(snap.session_md.segments || 0) === 1 ? "file" : "files"}`),
          metricRow(
            String(snap.session_md.active_segment || "segment-0001.md"),
            `${Number(snap.session_md.active_words || 0).toLocaleString("en-US")} / ${Number(snap.session_md.word_limit || 524000).toLocaleString("en-US")} w`,
          ),
        ] : []),
      ],
    );
    // Update existing <details> nodes in-place so open popovers never flicker or close on poll.
    void mStats;
    void mTok;
    void mCtx;
  }


  // 60fps monitor-synced rAF streaming: tracks shown length in JS (zero
  // node.textContent reads) and smoothly catches up to SSE chunks with
  // frame-delta easing so text flows effortlessly on 60–240Hz displays.
  const revealState = new WeakMap();
  function smoothReveal(node, target, onGrow) {
    let st = revealState.get(node);
    const shownLen = st ? st.shown : node.textContent.length;
    if (st && st.target === target && st.shown === target.length) return;
    if (
      (st ? !target.startsWith(st.target.slice(0, st.shown)) : !target.startsWith(node.textContent))
      || window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      if (st?.raf) cancelAnimationFrame(st.raf);
      node.textContent = target;
      revealState.set(node, { target, shown: target.length, raf: 0, lastTs: 0, onGrow });
      return;
    }
    if (!st) {
      st = { target, shown: shownLen, raf: 0, lastTs: 0, onGrow };
      revealState.set(node, st);
    } else {
      st.target = target;
      st.onGrow = onGrow;
    }
    if (st.raf) return;
    const tick = (now) => {
      if (!node.isConnected) {
        st.raf = 0;
        return;
      }
      const backlog = st.target.length - st.shown;
      if (backlog <= 0) {
        st.raf = 0;
        st.lastTs = 0;
        return;
      }
      const dt = st.lastTs ? Math.min(50, Math.max(4, now - st.lastTs)) : 16;
      st.lastTs = now;
      const step = backlog <= 3 ? backlog : Math.max(2, Math.ceil(backlog * Math.min(1, dt / 85)));
      const chunk = st.target.slice(st.shown, st.shown + step);
      st.shown += chunk.length;
      if (node.firstChild && node.firstChild.nodeType === 3) {
        node.firstChild.appendData(chunk);
      } else {
        node.textContent = st.target.slice(0, st.shown);
      }
      const box = node.parentElement;
      if (box && box.dataset.autoScroll === "1" && box.scrollHeight > box.clientHeight) {
        box.scrollTop = box.scrollHeight;
      }
      if (st.onGrow) st.onGrow();
      if (st.shown < st.target.length) {
        st.raf = requestAnimationFrame(tick);
      } else {
        st.raf = 0;
        st.lastTs = 0;
      }
    };
    st.raf = requestAnimationFrame(tick);
  }

  function showStatus(snap) {
    const busy = snap.status === "running" || snap.status === "waiting";
    const wasRunning = agentRunning;
    agentRunning = snap.status === "running";
    if (!busy && wasRunning && pendingQueue.length && !queueFlushing) {
      queueFlushing = true;
      const next = pendingQueue.shift();
      renderQueueTray();
      void dispatchMessage(next.text).finally(() => { queueFlushing = false; });
    }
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
    const statusSig = [state || "", snap.title || "", statsData.cost ?? "", snap.goal || "", snap.text_tools ? 1 : 0,
      snap.persistent_mode ? `p:${snap.persistent?.status || ""}:${snap.persistent?.round || 0}` : "",
      Array.isArray(snap.test_allowed) ? `ta:${snap.test_allowed.join(",")}` : "",
      Array.isArray(snap.test_blocked) && snap.test_blocked.length ? `t:${snap.test_blocked.join(",")}` : ""].join("|");
    const statusHost = $("agent-status");
    if (statusHost && statusHost.dataset.sig !== statusSig) {
      statusHost.dataset.sig = statusSig;
      const bar = el("div", "agent-telemetry");
      const statePill = el("span", `agent-badge ${busy ? "agent-badge-active" : "agent-badge-idle"}`);
      statePill.append(el("span", "agent-dot"), el("span", "", state || "Sẵn sàng"));
      bar.append(statePill);
      bar.append(el("span", "agent-badge agent-badge-title", snap.title || "Phiên mới"));
      if (statsData.cost != null) {
        bar.append(el("span", "agent-badge agent-badge-mono", `$${statsData.cost}`));
      }
      if (snap.goal) bar.append(el("span", "agent-badge agent-badge-mode", `Mục tiêu: ${snap.goal}`));
      if (snap.persistent_mode) {
        const p = snap.persistent || {};
        const label = p.status === "verifying" ? `Persistent: kiểm tra ${p.round || 0}/${p.max_rounds || 3}`
          : p.status === "pass" ? "Persistent: đạt" : p.status === "blocked" ? "Persistent: blocker"
          : p.status === "limit" ? "Persistent: chạm giới hạn" : p.status === "no_progress" ? "Persistent: không tiến triển"
          : p.status === "cancelled" ? "Persistent: đã dừng" : "Persistent: bật";
        bar.append(el("span", "agent-badge agent-badge-mode", label));
      }
      if (Array.isArray(snap.test_allowed)) {
        const lbl = snap.test_allowed.length ? `Test: [${snap.test_allowed.join(", ")}]` : "Test: [chặn hết]";
        bar.append(el("span", "agent-badge agent-badge-mode", lbl));
      }
      if (Array.isArray(snap.test_blocked) && snap.test_blocked.length) {
        bar.append(el("span", "agent-badge agent-badge-mode", `Test: -${snap.test_blocked.join(", -")}`));
      }
      if (snap.text_tools) bar.append(el("span", "agent-badge", "Công cụ văn bản"));
      statusHost.replaceChildren(bar);
    }
    const ctxEl = $("app-context");
    if (ctxEl && document.body.dataset.landingMode === "agent") {
      const wsRaw = String(snap.workspace || $("agent-workspace")?.value || "").replace(/[\\/]+$/, "");
      const wsName = wsRaw.split(/[\\/]/).pop() || "Chaos";
      if (ctxEl.textContent !== wsName) ctxEl.textContent = wsName;
    }
    renderMetricsBar(snap, usage, statsData);
    // Sync /effort and /model changes without rebuilding the model picker on every SSE frame.
    let picksDirty = false;
    if (typeof snap.model === "string" && snap.model && $("agent-model").value !== snap.model) {
      if (![...$("agent-model").options].some((o) => o.value === snap.model)) {
        $("agent-model").append(new Option(snap.model, snap.model));
      }
      $("agent-model").value = snap.model;
      picksDirty = true;
    }
    if (typeof snap.effort === "string" && $("agent-effort").value !== snap.effort) {
      $("agent-effort").value = snap.effort;
      picksDirty = true;
    }
    if (picksDirty) showPicks();
    if (typeof snap.access_mode === "string" && snap.access_mode && accessMode !== snap.access_mode) {
      setAccessModeUi(snap.access_mode);
    }
    const log = $("agent-log");
    if (snap.status !== "waiting") {
      log.querySelectorAll(".agent-approval").forEach((node) => node.remove());
    }
    const live = snap.live;

    // Reuse live nodes in place across polls to avoid flicker and layout thrash.
    let liveThink = log.querySelector(".agent-live-think");
    if (live && live.reasoning) {
      if (!liveThink) {
        liveThink = el("details", "agent-think agent-live-think");
        liveThink.open = true;
        const body = el("div", "agent-think-body");
        body.dataset.autoScroll = "1";
        body.addEventListener("wheel", (ev) => {
          if (ev.deltaY < 0) {
            body.dataset.autoScroll = "0";
          } else if (ev.deltaY > 0 && (body.scrollHeight - body.scrollTop - body.clientHeight) <= 24) {
            body.dataset.autoScroll = "1";
          }
        }, { passive: true });
        body.addEventListener("scroll", () => {
          const dist = body.scrollHeight - body.scrollTop - body.clientHeight;
          if (dist <= 20) body.dataset.autoScroll = "1";
        }, { passive: true });
        body.append(el("p", "agent-live-think-text", ""));
        liveThink.append(el("summary", "", "Suy luận…"), body);
        log.append(liveThink);
      }
      const bodyEl = liveThink.querySelector(".agent-think-body");
      const txtEl = liveThink.querySelector(".agent-live-think-text");
      const stick = bodyEl && bodyEl.dataset.autoScroll === "1";
      if (txtEl) smoothReveal(txtEl, live.reasoning);
      if (bodyEl && stick) bodyEl.scrollTop = bodyEl.scrollHeight;
    } else if (liveThink) {
      liveThink.remove();
    }

    let liveEl = log.querySelector(".agent-live");
    const liveText = live && live.text ? live.text : "";
    if (liveText) {
      if (!liveEl) {
        liveEl = el("div", "agent-live", "");
        liveEl.dataset.noI18n = "1";
        log.append(liveEl);
      }
      smoothReveal(liveEl, liveText, () => {
        if (nearBottom()) follow(true);
      });
    } else if (liveEl) {
      liveEl.remove();
    }

    let working = log.querySelector(".agent-working");
    const workingText = live && live.tools?.length
      ? `Đang gọi ${live.tools.join(", ")}`
      : state;
    if (workingText) {
      if (!working) {
        working = el("p", "agent-working");
        working.append(el("span", "agent-dot"), el("span", "agent-working-label", ""));
        log.append(working);
      }
      const labelEl = working.querySelector(".agent-working-label");
      const nextLabel = `${workingText}…`;
      if (labelEl && labelEl.textContent !== nextLabel) labelEl.textContent = nextLabel;
      // Keep working indicator as last node without recreating it if already last.
      if (log.lastElementChild !== working) log.append(working);
    } else if (working) {
      working.remove();
    }
    updateScrollBtn();
    showTodos(snap.todos);
    showInfo(snap);
    showKeyPrompt(snap.key_prompt);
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
    const detailsMap = window.aiModelCache?.getModelDetails?.(currentProvider) || {};
    const models = [...modelSelect.options]
      .filter((o) => o.value.trim())
      .map((o) => {
        const split = splitModelId(o.value);
        const det = detailsMap[o.value];
        const apiName = det && typeof det.name === "string" && det.name.trim() ? det.name.trim() : "";
        return {
          value: o.value,
          name: apiName && apiName !== o.value ? apiName : split.name,
          org: apiName && apiName !== o.value ? o.value : (split.org || det?.owned_by || ""),
        };
      });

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
            const filtered = q
              ? extra.filter((m) => m.value.toLowerCase().includes(q) || (m.name || "").toLowerCase().includes(q))
              : extra;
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

  const ACCESS_MODES = [
    {
      id: "read_only",
      label: "Chỉ đọc",
      title: "Chỉ đọc (chặn sửa file, chạy lệnh và create)",
      paths: ["M12 3 5 6v6c0 4.5 3 7.8 7 9 4-1.2 7-4.5 7-9V6l-7-3Z", "m9.5 12 2 2 3.5-4"],
    },
    {
      id: "workspace_write",
      label: "Ghi trong workspace",
      title: "Đọc/ghi trong workspace hiện tại",
      paths: ["M12 3 5 6v6c0 4.5 3 7.8 7 9 4-1.2 7-4.5 7-9V6l-7-3Z", "M9.5 14.5 14.5 9.5", "M13 9.5h1.5V11"],
    },
    {
      id: "full_access",
      label: "Toàn quyền",
      title: "Toàn quyền (đọc/ghi cả ngoài workspace)",
      paths: ["M12 3 5 6v6c0 4.5 3 7.8 7 9 4-1.2 7-4.5 7-9V6l-7-3Z", "M12 8.5v4.5", "M12 16h.01"],
    },
  ];
  let accessMode = "workspace_write";

  function makeShieldSvg(paths, cls) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    if (cls) svg.setAttribute("class", cls);
    paths.forEach((d) => {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", d);
      svg.append(p);
    });
    return svg;
  }

  function makeCheckSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", "agent-opt-check");
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", "m5 12.5 4.5 4.5L19 7.5");
    svg.append(p);
    return svg;
  }

  function setAccessModeUi(mode) {
    const picked = ACCESS_MODES.find((m) => m.id === mode) || ACCESS_MODES[1];
    accessMode = picked.id;
    const labelEl = $("agent-access-label");
    if (labelEl) labelEl.textContent = picked.label;
    const iconEl = $("agent-access-icon");
    if (iconEl) {
      const fresh = makeShieldSvg(picked.paths, "agent-access-icon");
      fresh.id = "agent-access-icon";
      iconEl.replaceWith(fresh);
    }
    const summary = $("agent-access-menu")?.querySelector("summary");
    if (summary) summary.title = picked.title;
    const pop = $("agent-access-pop");
    if (pop) {
      pop.replaceChildren(...ACCESS_MODES.map((m) => {
        const btn = el("button", "agent-access-opt");
        btn.type = "button";
        btn.setAttribute("role", "menuitemradio");
        btn.setAttribute("aria-checked", String(m.id === accessMode));
        btn.title = m.title;
        btn.append(makeShieldSvg(m.paths, "agent-access-icon"), el("span", "agent-access-opt-label", m.label));
        if (m.id === accessMode) btn.append(makeCheckSvg());
        btn.addEventListener("click", () => {
          const menu = $("agent-access-menu");
          if (menu) menu.open = false;
          if (m.id === accessMode) return;
          setAccessModeUi(m.id);
          store("set", "manga_agent_access_mode", m.id);
          if (session) void syncSession({ access_mode: m.id });
        });
        return btn;
      }));
    }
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
  let keyAnsweredShown = "";
  function showKeyPrompt(prompt) {
    if (!prompt) {
      keyAnsweredShown = "";
      if (keyDialog?.open) keyDialog.close();
      return;
    }
    const shown = `${prompt.index}>${prompt.next}`;
    if (shown === keyAnsweredShown) return;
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
        .then(() => {
          keyAnsweredShown = shown;
          keyDialog.close();
        })
        .catch((error) => {
          if (epoch !== sessionEpoch || !session || session.id !== sid || /409|not waiting/i.test(String(error?.message || ""))) {
            keyAnsweredShown = shown;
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

  function stopStream() {
    if (streamController) {
      try { streamController.abort(); } catch (_) {}
      streamController = null;
    }
  }

  function applySnap(snap) {
    const stick = nearBottom();
    snap.events.forEach((event) => { render(event); lastSeq = Math.max(lastSeq, event.seq); });
    showStatus(snap);
    follow(stick && (snap.events.length > 0 || Boolean(snap.live)));
  }

  async function startStream(sid, generation) {
    stopStream();
    const ctrl = new AbortController();
    streamController = ctrl;
    try {
      const res = await fetch(
        `/api/agent/sessions/${encodeURIComponent(sid)}/stream?after=${lastSeq}&rev=${encodeURIComponent(infoRev)}`,
        { headers: { "X-Manga-Agent": "1" }, signal: ctrl.signal },
      );
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let lastStatus = "running";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (!session || session.id !== sid || generation !== pollGeneration) return;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const frame = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          const dataLines = frame.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim());
          if (!dataLines.length) continue;
          try {
            const snap = JSON.parse(dataLines.join("\n"));
            lastStatus = snap.status || lastStatus;
            applySnap(snap);
          } catch (_) {}
        }
      }
      if (!session || session.id !== sid || generation !== pollGeneration) return;
      if (lastStatus === "idle") loadSessions();
      else pollTimer = setTimeout(() => poll(generation), POLL_MS);
    } catch (err) {
      if (ctrl.signal.aborted || !session || session.id !== sid || generation !== pollGeneration) return;
      pollTimer = setTimeout(() => poll(generation), POLL_MS);
    } finally {
      if (streamController === ctrl) streamController = null;
    }
  }

  async function poll(generation) {
    clearTimeout(pollTimer);
    stopStream();
    if (!session || session.saved_only) return;
    // Only the latest poll loop may apply responses; a fresh poll() (send,
    // approval, session open) supersedes any loop still awaiting a reply.
    if (generation === undefined) generation = ++pollGeneration;
    try {
      const sid = session.id;
      const snap = await call(`/api/agent/sessions/${session.id}?after=${lastSeq}&rev=${encodeURIComponent(infoRev)}`);
      if (!session || session.id !== sid || generation !== pollGeneration) return;
      applySnap(snap);
      if (snap.status !== "idle") void startStream(sid, generation);
      else loadSessions();
    } catch (error) {
      if (generation !== pollGeneration) return;
      $("agent-status").textContent = error.message;
      if (!/404|Không tìm thấy phiên/i.test(String(error?.message || ""))) {
        pollTimer = setTimeout(() => poll(generation), POLL_MS * 4);
      }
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
  let draftWorkspace = "";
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

  const normWsPath = (p) => String(p || "").trim().replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase();

  function showWsHoverCard(anchor, row) {
    let card = $("agent-ws-hover-card");
    if (!card) {
      card = el("div", "agent-ws-hover-card");
      card.id = "agent-ws-hover-card";
      document.body.append(card);
    }
    const ageText = relAge(row.updated_at);
    const statusText = row.status === "running" ? "Running" : row.status === "waiting" ? "Waiting" : "Idle";
    const statusRow = el("div", "agent-ws-hc-status");
    statusRow.append(el("span", `agent-ws-hc-dot${row.status === "running" ? " is-run" : ""}`), el("span", "", statusText));
    card.replaceChildren(
      el("div", "agent-ws-hc-title", row.title || "(chưa có tin nhắn)"),
      el("div", "agent-ws-hc-path", row.workspace || ""),
      el("div", "agent-ws-hc-age", ageText ? (ageText === "now" ? "Vừa xong" : `${ageText} trước`) : ""),
      statusRow,
    );
    const rect = anchor.getBoundingClientRect();
    card.style.left = `${Math.min(window.innerWidth - 260, rect.right + 10)}px`;
    card.style.top = `${Math.max(12, Math.min(window.innerHeight - 130, rect.top - 4))}px`;
    card.classList.add("is-open");
  }

  function hideWsHoverCard() {
    $("agent-ws-hover-card")?.classList.remove("is-open");
  }

  function buildSessionItem(row) {
    const pinnedSet = new Set(wsState.pinned);
    const archivedSet = new Set(wsState.archived);
    const isPinned = pinnedSet.has(row.id);
    const isArchived = archivedSet.has(row.id);
    const item = el("li", `agent-ws-session${row.id === session?.id ? " agent-session-current" : ""}${isPinned ? " is-pinned" : ""}`);
    const open = button("", "agent-session-open", () => {
      draftWorkspace = "";
      hideWsHoverCard();
      if (narrow()) showSide(false);
      resume(row.id);
    });
    const titleSpan = el("span", "agent-session-title", row.title || "(chưa có tin nhắn)");
    open.append(titleSpan);
    item.addEventListener("mouseenter", () => showWsHoverCard(item, row));
    item.addEventListener("mouseleave", hideWsHoverCard);

    const age = el("span", "agent-ws-age", isPinned ? "📌" : relAge(row.updated_at));
    const hoverActs = el("div", "agent-ws-row-acts");
    const delBtn = button("", "agent-ws-row-btn is-danger", async (e) => {
      e.stopPropagation();
      if (!window.confirm(window.t ? window.t("Xóa phiên này? Toàn bộ lịch sử sẽ mất.") : "Xóa phiên này? Toàn bộ lịch sử sẽ mất.")) return;
      await call(`/api/agent/sessions/${row.id}`, { method: "DELETE" }).catch(() => {});
      wsState.pinned = wsState.pinned.filter((x) => x !== row.id);
      wsState.archived = wsState.archived.filter((x) => x !== row.id);
      saveWsState();
      if (row.id === session?.id) resetLog();
      loadSessions();
    });
    delBtn.title = "Delete";
    delBtn.append(wsSvg(["M3 6h18", "M8 6V4h8v2", "M6 6l1 14h10l1-14"]));

    const showArchiveToast = (sessionId, isNowArchived) => {
      $("agent-ws-toast")?.remove();
      const toast = el("div", "agent-ws-toast");
      toast.id = "agent-ws-toast";
      toast.append(el("span", "agent-ws-toast-ico", "✓"));
      if (isNowArchived) {
        toast.append(el("span", "", "Đã lưu trữ phiên. Bạn có thể "));
        const undoBtn = button("hoàn tác", "agent-ws-toast-link", () => {
          wsState.archived = wsState.archived.filter((x) => x !== sessionId);
          saveWsState();
          renderSessions();
          toast.remove();
        });
        const filterBtn = button("lọc phiên đã lưu trữ", "agent-ws-toast-link", () => {
          wsState.filter = "archived";
          saveWsState();
          renderViewOptionsPop();
          renderSessions();
          toast.remove();
        });
        toast.append(undoBtn, el("span", "", " hoặc "), filterBtn);
      } else {
        toast.append(el("span", "", "Đã khôi phục phiên."));
      }
      document.body.append(toast);
      setTimeout(() => toast.remove(), 5500);
    };

    const archBtn = button("", "agent-ws-row-btn", (e) => {
      e.stopPropagation();
      hideWsHoverCard();
      const archiving = !isArchived;
      wsState.archived = archiving
        ? [...new Set([...wsState.archived, row.id])]
        : wsState.archived.filter((x) => x !== row.id);
      saveWsState();
      renderSessions();
      showArchiveToast(row.id, archiving);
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

    const moreBtn = button("", "agent-ws-row-btn", (e) => {
      e.stopPropagation();
      $("agent-ws-row-menu")?.remove();
      const menu = el("div", "agent-ws-row-menu");
      menu.id = "agent-ws-row-menu";
      const mkItem = (label, onClick, danger = false) => {
        const b = button(label, `agent-ws-pop-opt${danger ? " is-danger" : ""}`, (ev) => {
          ev.stopPropagation();
          menu.remove();
          onClick();
        });
        return b;
      };
      menu.append(
        mkItem(isPinned ? "Unpin session" : "Pin session", () => {
          wsState.pinned = isPinned
            ? wsState.pinned.filter((x) => x !== row.id)
            : [...new Set([...wsState.pinned, row.id])];
          saveWsState();
          renderSessions();
        }),
        mkItem("Sao chép ID phiên", () => {
          navigator.clipboard?.writeText(row.id).catch(() => {});
          window.showToast?.(`Copied ID: ${row.id}`, "success");
        }),
        mkItem(isArchived ? "Unarchive session" : "Archive session", () => {
          const archiving = !isArchived;
          wsState.archived = archiving
            ? [...new Set([...wsState.archived, row.id])]
            : wsState.archived.filter((x) => x !== row.id);
          saveWsState();
          renderSessions();
          showArchiveToast(row.id, archiving);
        }),
        mkItem("Delete session", async () => {
          if (!window.confirm(window.t ? window.t("Xóa phiên này? Toàn bộ lịch sử sẽ mất.") : "Xóa phiên này? Toàn bộ lịch sử sẽ mất.")) return;
          await call(`/api/agent/sessions/${row.id}`, { method: "DELETE" }).catch(() => {});
          wsState.pinned = wsState.pinned.filter((x) => x !== row.id);
          wsState.archived = wsState.archived.filter((x) => x !== row.id);
          saveWsState();
          if (row.id === session?.id) resetLog();
          loadSessions();
        }, true),
      );
      const r = moreBtn.getBoundingClientRect();
      menu.style.left = `${Math.min(window.innerWidth - 210, r.left)}px`;
      menu.style.top = `${Math.min(window.innerHeight - 170, r.bottom + 4)}px`;
      document.body.append(menu);
    });
    moreBtn.title = "More actions";
    moreBtn.append(wsSvg(["M5 12h.01", "M12 12h.01", "M19 12h.01"]));

    hoverActs.append(moreBtn, archBtn, pinBtn);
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
      const groupLabels = new Map();
      wsState.folders.forEach((p) => {
        const display = String(p || "").trim().replace(/\//g, "\\").replace(/\\+$/, "");
        if (!display) return;
        const norm = normWsPath(display);
        if (!groups.has(norm)) {
          groups.set(norm, []);
          groupLabels.set(norm, display);
        }
      });
      filtered.forEach((row) => {
        const raw = (row.workspace || "").trim().replace(/\//g, "\\").replace(/\\+$/, "");
        const norm = raw ? normWsPath(raw) : "__ungrouped__";
        if (!groups.has(norm)) {
          groups.set(norm, []);
          groupLabels.set(norm, raw || "Ungrouped");
        }
        groups.get(norm).push(row);
      });
      groups.forEach((rows, key) => {
        const isUngrouped = key === "__ungrouped__";
        const fullPath = groupLabels.get(key) || key;
        const label = isUngrouped ? "Ungrouped" : (fullPath.split(/[\\/]/).filter(Boolean).pop() || fullPath);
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
        headBtn.title = isUngrouped ? "Ungrouped" : fullPath;
        head.append(headBtn);
        if (!isUngrouped) {
          const addBtn = button("", "agent-ws-folder-add", (e) => {
            e.stopPropagation();
            if (collapsed) {
              wsState.collapsed = wsState.collapsed.filter((k) => k !== key);
              saveWsState();
            }
            draftWorkspace = fullPath;
            $("agent-workspace").value = fullPath;
            showFolder();
            resetLog();
            renderSessions();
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
        if (draftWorkspace && normWsPath(draftWorkspace) === key) {
          const draftLi = el("li", "agent-ws-session agent-session-current agent-ws-draft");
          const draftBtn = button("", "agent-session-open", () => $("agent-input")?.focus());
          draftBtn.append(el("span", "agent-session-title", "New Session"));
          draftLi.append(draftBtn);
          out.push(draftLi);
        }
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
    const emptyMsg = query ? "Không có phiên khớp." : "Chưa có phiên nào.";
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
      setAccessModeUi(snap.access_mode || "workspace_write");
      showPicks();
      const frag = document.createDocumentFragment();
      snap.events.forEach((event) => { if (event.type !== "approval") render(event, frag); lastSeq = Math.max(lastSeq, event.seq); });
      if (!snap.saved_only && snap.status === "waiting" && snap.pending) {
        const card = approvalCard(snap.pending);
        if (card) frag.append(card);
      }
      const logEl = $("agent-log");
      logEl.classList.add("no-enter-anim");
      logEl.replaceChildren(frag);
      requestAnimationFrame(() => requestAnimationFrame(() => logEl.classList.remove("no-enter-anim")));
      showStatus(snap);
      showHub(false);
      document.querySelectorAll(".agent-menu[open]").forEach((menu) => { menu.open = false; });
      store("set", "manga_agent_last_session", snap.id);
      jumpToBottom();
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
          svg("path", { d: EYE, class: "chaos-eye-glow", stroke: "#ff2a36" }),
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
      headRow.append(el("span", "agent-starter-title", item.title));
      if (item.tag) headRow.append(el("span", "agent-starter-tag", item.tag));
      copy.append(headRow, el("span", "agent-starter-desc", item.desc));
      card.append(iconWrap, copy);
      starters.append(card);
    });
    box.append(starters);
    return box;
  }

  let createSessionPromise = null;
  function resetLog() {
    sessionEpoch += 1;
    hydratePromise = null;
    createSessionPromise = null;
    clearTimeout(pollTimer);
    stopStream();
    pollGeneration++;
    session = null;
    lastSeq = 0;
    infoRev = "";
    agentRunning = false;
    pendingQueue = [];
    queueFlushing = false;
    renderQueueTray();
    todosDismissedSig = "";
    todosLastSig = "";
    todosRenderedKey = "";
    turnCount = 0;
    stepCount = 0;
    keyAnsweredShown = "";
    if (keyDialog?.open) keyDialog.close();
    clearStepGroup();
    turnChanges.clear();
    $("agent-log").replaceChildren(emptyState());
    $("agent-tools-info")?.replaceChildren();
    $("agent-stop").hidden = true;
    $("agent-stop").disabled = false;
    stopRequested = false;
    $("agent-send").hidden = false;
    $("agent-status").textContent = "";
    const mBar = $("agent-metrics-bar");
    if (mBar) {
      mBar.hidden = true;
      mBar.dataset.sig = "";
      mBar.replaceChildren();
    }
    tpsTrack = { sid: "", output: 0, modelS: 0, tps: 0 };
    metricsCache = { seq: -1, sid: "", textLen: 0 };
    updateScrollBtn();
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
    if (createSessionPromise) return createSessionPromise;
    const epoch = sessionEpoch;
    const body = {
      provider: $("agent-provider").value, model: $("agent-model").value.trim(), effort: $("agent-effort").value,
      workspace: $("agent-workspace").value.trim(), access_mode: accessMode,
    };
    createSessionPromise = (async () => {
      const created = await post("/api/agent/sessions", body);
      if (epoch !== sessionEpoch || session) return session || null;
      session = created;
      store("set", "manga_agent_provider", body.provider);
      store("set", `manga_agent_model_${body.provider}`, body.model);
      store("set", "manga_agent_workspace", body.workspace);
      return session;
    })();
    try {
      return await createSessionPromise;
    } finally {
      if (epoch === sessionEpoch) createSessionPromise = null;
    }
  }

  function autosize() {
    if (autosizeRaf) return;
    autosizeRaf = requestAnimationFrame(() => {
      autosizeRaf = 0;
      const input = $("agent-input");
      if (!input) return;
      input.style.height = "auto";
      input.style.height = `${Math.min(240, input.scrollHeight)}px`;
    });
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
    if (text === "/help") {
      input.value = "";
      $("agent-log").querySelector(".agent-empty")?.remove();
      $("agent-log").append(renderCommandCard(text,
        commands.map((c) => `/${c.name}: ${c.description || ""}`).join("\n")));
      autosize();
      showHints();
      follow(true);
      return;
    }
    if (text === "/clear" || text === "/new") {
      input.value = "";
      pendingQueue = [];
      renderQueueTray();
      resetLog();
      showHints();
      return;
    }
    if (!text.startsWith("/") && (!$("agent-provider").value || !$("agent-model").value.trim())) {
      window.showToast?.("Vui lòng chọn nhà cung cấp và mô hình.", "error");
      $("agent-model-menu").open = true;
      $("agent-model-sheet")?.querySelector("button")?.focus();
      return;
    }
    if (agentRunning && !text.startsWith("/")) {
      pendingQueue.push({ id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`, text });
      queueCollapsed = false;
      renderQueueTray();
      input.value = "";
      autosize();
      showHints();
      return;
    }
    $("agent-send").disabled = true;
    try {
      const ok = await dispatchMessage(text);
      if (ok) {
        input.value = "";
        autosize();
        showHints();
      }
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
        const lastSid = !launchFolder ? store("get", "manga_agent_last_session") : "";
        if (lastSid && allSessions.some((row) => row.id === lastSid)) {
          await resume(lastSid);
        }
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
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !$("agent-send").disabled) send(event);
    });
    $("agent-input").addEventListener("input", () => { autosize(); showHints(); });
    const requestStop = async () => {
      const stopBtn = $("agent-stop");
      stopRequested = true;
      stopBtn.disabled = true;
      pendingQueue = [];
      renderQueueTray();
      $("agent-log")?.querySelectorAll(".agent-approval").forEach((node) => node.remove());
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
    $("agent-provider").addEventListener("change", async () => {
      const epoch = sessionEpoch;
      const pid = $("agent-provider").value;
      store("set", "manga_agent_provider", pid);
      await loadModels();
      if (epoch !== sessionEpoch) return;
      if (session && pid) {
        const mid = $("agent-model").value.trim();
        void syncSession({ provider: pid, ...(mid ? { model: mid } : {}), effort: $("agent-effort").value });
      }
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
      syncSession({ provider: $("agent-provider").value, model: $("agent-model").value.trim(), effort: $("agent-effort").value });
    });
    $("agent-effort").addEventListener("change", () => {
      store("set", effortKey(), $("agent-effort").value);
      showPicks();
      syncSession({ effort: $("agent-effort").value });
    });
    setAccessModeUi(store("get", "manga_agent_access_mode") || "workspace_write");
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
      if (!event.target.closest("#agent-ws-row-menu")) {
        $("agent-ws-row-menu")?.remove();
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
      const clean = (val || "").trim().replace(/\//g, "\\").replace(/\\+$/, "");
      if (!clean) return;
      const norm = normWsPath(clean);
      const deduped = wsState.folders.filter((p) => normWsPath(p) !== norm);
      wsState.folders = [clean, ...deduped];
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
        const sc = getAgentScrollHost();
        sc.scrollTo({ top: sc.scrollHeight, behavior: "smooth" });
      });
      scrollBtn.id = "agent-scroll-bottom";
      scrollBtn.title = "Cuộn xuống cuối";
      scrollBtn.setAttribute("aria-label", "Cuộn xuống cuối");
      scrollBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M6 13l6 6 6-6"/></svg>';
      scrollBtn.hidden = true;
      dock.prepend(scrollBtn);
      const stage = document.querySelector(".app-stage");
      if (stage) stage.addEventListener("scroll", updateScrollBtn, { passive: true });
      window.addEventListener("scroll", updateScrollBtn, { passive: true });
      window.addEventListener("resize", updateScrollBtn, { passive: true });
    }
  });

  function getAgentScrollHost() {
    const stage = document.querySelector(".app-stage");
    if (stage && stage.scrollHeight > stage.clientHeight + 2) return stage;
    return document.scrollingElement || document.documentElement;
  }

  function jumpToBottom() {
    const snapDown = () => {
      const sc = getAgentScrollHost();
      sc.scrollTop = sc.scrollHeight;
      updateScrollBtn();
    };
    snapDown();
    requestAnimationFrame(snapDown);
    setTimeout(snapDown, 140);
    setTimeout(snapDown, 320);
  }

  function updateScrollBtn() {
    if (scrollBtnRaf) return;
    scrollBtnRaf = requestAnimationFrame(() => {
      scrollBtnRaf = 0;
      const btn = $("agent-scroll-bottom");
      if (!btn) return;
      const sc = getAgentScrollHost();
      const hasScroll = sc.scrollHeight > sc.clientHeight + 120;
      const atBottom = sc.clientHeight + sc.scrollTop >= sc.scrollHeight - 160;
      const nextHidden = !hasScroll || atBottom;
      if (btn.hidden !== nextHidden) btn.hidden = nextHidden;
    });
  }
})();
