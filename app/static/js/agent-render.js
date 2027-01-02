(() => {
  const HEAD = { "X-Manga-Agent": "1" };
  const VERBS = {
    "": "Lệnh lỗi",
    read: "Đọc", write: "Ghi", browser: "Mở web", list_dir: "Xem thư mục", read_file: "Đọc", search: "Tìm", glob: "Tìm tệp", write_file: "Ghi", edit_file: "Sửa",
    run_command: "Chạy", web_fetch: "Tải trang", skill: "Kỹ năng", todo_write: "Kế hoạch",
    plugin_write: "Ghi phần mở rộng", task: "Tác vụ con", spawn_agent: "Tạo tác vụ con", wait_agent: "Chờ tác vụ con",
    send_input: "Nhắn tác vụ con", close_agent: "Đóng tác vụ con", memory: "Ghi nhớ", ask_user: "Hỏi người dùng",
    goal_done: "Hoàn tất mục tiêu", findings_append: "Ghi phát hiện",
    symbols: "Tìm ký hiệu", web_search: "Tìm kiếm web", web_download: "Tải về", view_image: "Xem ảnh",
    tool_search: "Tìm công cụ", create: "Tạo công cụ", run_script: "Chạy tập lệnh", fan_out: "Chạy song song",
    job_output: "Đọc tác vụ", job_input: "Nhập vào tác vụ", job_stop: "Dừng tác vụ",
    context_notes: "Ghi chú", new_context: "Ngữ cảnh mới",
    schedule_create: "Hẹn giờ", schedule_list: "Lịch hẹn", schedule_delete: "Hủy hẹn",
    use_model: "Dùng mô hình trả phí",
  };

  const TALLY = {
    run_command: ["chạy", "lệnh"], read: ["đọc", "tệp"], write: ["sửa", "tệp"], browser: ["duyệt", "trang"], read_file: ["đọc", "tệp"], edit_file: ["sửa", "tệp"], write_file: ["sửa", "tệp"],
    create: ["chạy", "công cụ"],
    spawn_agent: ["tạo", "tác vụ con"], wait_agent: ["chờ", "tác vụ con"],
    send_input: ["nhắn", "tác vụ con"], close_agent: ["đóng", "tác vụ con"], memory: ["ghi nhớ", "mục"],
    list_dir: ["xem", "thư mục"], search: ["tìm", "lần"], glob: ["tìm", "lần"], symbols: ["tìm", "lần"],
    web_fetch: ["tải", "trang"], skill: ["mở", "kỹ năng"], task: ["chạy", "tác vụ con"], mcp: ["gọi", "công cụ MCP"],
    run_script: ["chạy", "tập lệnh"], fan_out: ["chạy", "lô song song"], job_input: ["nhập vào", "tác vụ"],
    job_output: ["đọc", "tác vụ"], job_stop: ["dừng", "tác vụ"],
    schedule_create: ["hẹn", "lượt"], web_search: ["tìm web", "lần"],
  };

  const VERBS_EN = {
    "": "Tool error",
    read: "Read", write: "Write", browser: "Browse", list_dir: "List", read_file: "Read", search: "Search", glob: "Find files", write_file: "Write", edit_file: "Edit",
    run_command: "Run", web_fetch: "Fetch page", skill: "Skill", todo_write: "Plan",
    plugin_write: "Write extension", task: "Subtask", spawn_agent: "Spawn agent", wait_agent: "Wait for agent",
    send_input: "Message agent", close_agent: "Close agent", memory: "Memory", ask_user: "Ask user",
    goal_done: "Goal done", findings_append: "Record findings",
    symbols: "Find symbol", web_search: "Web search", web_download: "Download", view_image: "View image",
    tool_search: "Find tool", create: "Create tool", run_script: "Run script", fan_out: "Run parallel",
    job_output: "Read job", job_input: "Job input", job_stop: "Stop job",
    context_notes: "Notes", new_context: "New context",
    schedule_create: "Schedule", schedule_list: "Schedules", schedule_delete: "Cancel schedule",
    use_model: "Use paid model",
  };
  const TALLY_EN = {
    run_command: ["ran", "commands"], read: ["read", "files"], write: ["edited", "files"], browser: ["browsed", "pages"], read_file: ["read", "files"], edit_file: ["edited", "files"], write_file: ["edited", "files"],
    create: ["ran", "tools"],
    spawn_agent: ["spawned", "agents"], wait_agent: ["waited for", "agents"],
    send_input: ["messaged", "agents"], close_agent: ["closed", "agents"], memory: ["saved", "memories"],
    list_dir: ["listed", "folders"], search: ["searched", "times"], glob: ["searched", "times"], symbols: ["searched", "times"],
    web_fetch: ["fetched", "pages"], skill: ["opened", "skills"], task: ["ran", "subtasks"], mcp: ["called", "MCP tools"],
    run_script: ["ran", "scripts"], fan_out: ["ran", "parallel batches"], job_input: ["sent input to", "jobs"],
    job_output: ["read", "jobs"], job_stop: ["stopped", "jobs"],
    schedule_create: ["scheduled", "runs"], web_search: ["searched web", "times"],
  };
  const langPick = (vi, en) => new Proxy(vi, {
    get: (t, k) => (document.documentElement.dataset.uiLang === "en" && k in en ? en[k] : t[k]),
    has: (t, k) => k in t || k in en,
  });
  const VERBS_L = langPick(VERBS, VERBS_EN);
  const TALLY_L = langPick(TALLY, TALLY_EN);

  const $ = (id) => document.getElementById(id);

  function store(action, key, value) {
    try {
      if (action === "get") return localStorage.getItem(key);
      localStorage.setItem(key, value);
    } catch (_) {}
    return null;
  }

  async function call(url, options = {}) {
    const response = await fetch(url, { ...options, headers: { ...HEAD, ...(options.headers || {}) } });
    const data = await window.parseApiResponse(response);
    if (!response.ok) throw new Error(window.getErrorMessage(response.status, data));
    return data;
  }

  const post = (url, body, method = "POST") => call(url, {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}),
  });

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(label, cls, onClick) {
    const node = el("button", cls, label);
    node.type = "button";
    node.addEventListener("click", onClick);
    return node;
  }

  function scrollHost() {
    const stage = document.querySelector(".app-stage");
    if (stage && stage.scrollHeight > stage.clientHeight + 2) return stage;
    return document.scrollingElement || document.documentElement;
  }

  function nearBottom() {
    const sc = scrollHost();
    return sc.clientHeight + sc.scrollTop >= sc.scrollHeight - 160;
  }

  // Smooth stick-to-bottom: ease toward the tail on rAF instead of teleporting
  // on every poll (the OpenCode/macOS feel). Any manual scroll input cancels.
  let followRaf = 0;
  let followLastTs = 0;
  const cancelFollow = () => { if (followRaf) cancelAnimationFrame(followRaf); followRaf = 0; followLastTs = 0; };
  window.addEventListener("wheel", cancelFollow, { passive: true });
  window.addEventListener("touchstart", cancelFollow, { passive: true });
  window.addEventListener("keydown", (e) => {
    if (["PageUp", "Home", "ArrowUp"].includes(e.key)) cancelFollow();
  });
  function follow(stick) {
    if (!stick || followRaf) return;
    const sc = scrollHost();
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      sc.scrollTop = sc.scrollHeight;
      return;
    }
    const step = (now) => {
      const host = scrollHost();
      const max = host.scrollHeight - host.clientHeight;
      const diff = max - host.scrollTop;
      if (diff <= 1) { followRaf = 0; followLastTs = 0; return; }
      const dt = followLastTs ? Math.min(48, Math.max(4, now - followLastTs)) : 16;
      followLastTs = now;
      // Frame-rate-independent exponential ease (~22% per 16ms frame).
      const factor = 1 - Math.pow(0.78, dt / 16);
      host.scrollTop = host.scrollTop + Math.max(1, diff * factor);
      followRaf = requestAnimationFrame(step);
    };
    followRaf = requestAnimationFrame(step);
  }

  function inline(text) {
    const out = document.createDocumentFragment();
    const codes = [];
    const safe = String(text).replace(/`([^`\n]+)`/g, (_, inner) => {
      const idx = codes.push(inner) - 1;
      return `\u0000C${idx}\u0000`;
    });
    const appendPlain = (parent, s) => {
      String(s).split(/(\u0000C\d+\u0000)/).forEach((seg) => {
        const m = /^\u0000C(\d+)\u0000$/.exec(seg);
        if (m) parent.append(el("code", "", codes[Number(m[1])]));
        else if (seg) parent.append(document.createTextNode(seg));
      });
    };
    safe.split(/(\*\*[^*\n]+\*\*|~~[^~\n]+~~|\*[^*\n]+\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/).forEach((part) => {
      const link = /^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(part);
      if (/^\*\*[^*]+\*\*$/.test(part)) {
        const st = el("strong");
        appendPlain(st, part.slice(2, -2));
        out.append(st);
      } else if (/^~~[^~]+~~$/.test(part)) {
        const dl = el("del");
        appendPlain(dl, part.slice(2, -2));
        out.append(dl);
      } else if (/^\*[^*]+\*$/.test(part) && part.length > 2) {
        const em = el("em");
        appendPlain(em, part.slice(1, -1));
        out.append(em);
      } else if (link) {
        const a = el("a");
        appendPlain(a, link[1]);
        a.href = link[2];
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        out.append(a);
      } else if (part) {
        appendPlain(out, part);
      }
    });
    return out;
  }

  function codeCard(code, label = "code", extraCls = "") {
    const clean = String(code || "").replace(/\n$/, "");
    const card = el("div", `agent-code-card${extraCls ? ` ${extraCls}` : ""}`);
    const bar = el("div", "agent-code-bar");
    bar.append(el("span", "agent-code-lang", label || "mã nguồn"));
    const copyBtn = button("Sao chép", "agent-code-copy", () => {
      navigator.clipboard?.writeText(clean).then(() => {
        copyBtn.textContent = "Đã sao chép";
        setTimeout(() => { copyBtn.textContent = "Sao chép"; }, 1400);
      }).catch(() => {});
    });
    bar.append(copyBtn);
    card.append(bar, el("pre", "agent-pre", clean));
    return card;
  }

  function isTableSep(line) {
    const t = String(line || "").trim();
    return /^\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*)?\|?$/.test(t) && t.includes("|");
  }

  function splitTableRow(line) {
    let t = String(line || "").trim();
    if (t.startsWith("|")) t = t.slice(1);
    if (t.endsWith("|") && !t.endsWith("\\|")) t = t.slice(0, -1);
    const cells = [];
    let cur = "";
    let inCode = false;
    for (let i = 0; i < t.length; i += 1) {
      const ch = t[i];
      if (ch === "\\" && i + 1 < t.length && t[i + 1] === "|") {
        cur += "|";
        i += 1;
        continue;
      }
      if (ch === "`") inCode = !inCode;
      if (ch === "|" && !inCode) {
        cells.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    cells.push(cur.trim());
    return cells;
  }

  function renderTableBlock(lines) {
    const tblWrap = el("div", "agent-table-wrap");
    const tbl = el("table", "agent-table");
    const thead = el("thead");
    const hr = el("tr");
    const headers = splitTableRow(lines[0]);
    headers.forEach((h) => { const th = el("th"); th.append(inline(h)); hr.append(th); });
    thead.append(hr);
    tbl.append(thead);
    const tbody = el("tbody");
    lines.slice(2).forEach((rowLine) => {
      if (!rowLine.includes("|")) return;
      const tr = el("tr");
      const rawCells = splitTableRow(rowLine);
      // Merge any overflow cells back into the last column so row never breaks table layout.
      const cells = rawCells.length > headers.length
        ? rawCells.slice(0, headers.length - 1).concat(rawCells.slice(headers.length - 1).join(" | "))
        : rawCells;
      while (cells.length < headers.length) cells.push("");
      cells.forEach((cell) => {
        const td = el("td");
        td.append(inline(cell));
        tr.append(td);
      });
      tbody.append(tr);
    });
    tbl.append(tbody);
    tblWrap.append(tbl);
    return tblWrap;
  }

  let mermaidPromise = null;
  let mermaidSeq = 0;
  function loadMermaid() {
    if (window.mermaid) return Promise.resolve(window.mermaid);
    if (mermaidPromise) return mermaidPromise;
    mermaidPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "/static/vendor/mermaid.min.js";
      s.async = true;
      s.onload = () => {
        try {
          window.mermaid?.initialize({
            startOnLoad: false,
            theme: "dark",
            securityLevel: "strict",
            fontFamily: "inherit",
            themeVariables: {
              darkMode: true,
              background: "transparent",
              primaryColor: "#1f2430",
              primaryTextColor: "#eef1f6",
              primaryBorderColor: "#3a4254",
              lineColor: "#8b97ad",
              secondaryColor: "#181c24",
              tertiaryColor: "#14171f",
            },
          });
          resolve(window.mermaid);
        } catch (err) {
          reject(err);
        }
      };
      s.onerror = () => reject(new Error("Could not load mermaid.min.js"));
      document.head.appendChild(s);
    });
    return mermaidPromise;
  }

  function mermaidCard(code) {
    const clean = String(code || "").replace(/^\n+|\n+$/g, "");
    const card = el("div", "agent-code-card agent-mermaid-card");
    const head = el("div", "agent-code-head");
    const acts = el("div", "agent-mermaid-acts");
    let showingCode = false;

    const stage = el("div", "agent-mermaid-stage");
    stage.append(el("span", "agent-mermaid-loading", "Đang vẽ sơ đồ…"));
    const pre = el("pre", "agent-pre agent-mermaid-src", clean);
    pre.hidden = true;

    const toggle = button("Code", "agent-code-copy", () => {
      showingCode = !showingCode;
      stage.hidden = showingCode;
      pre.hidden = !showingCode;
      toggle.textContent = showingCode ? "Sơ đồ" : "Code";
    });
    const copy = button("Sao chép", "agent-code-copy", () => {
      navigator.clipboard?.writeText(clean).then(() => {
        copy.textContent = "Đã chép";
        setTimeout(() => { copy.textContent = "Sao chép"; }, 1400);
      });
    });

    acts.append(toggle, copy);
    head.append(el("span", "agent-code-lang", "DIAGRAM"), acts);
    card.append(head, stage, pre);

    const id = `agent-mmd-${Date.now()}-${++mermaidSeq}`;
    loadMermaid()
      .then((mmd) => mmd.render(id, clean))
      .then((res) => {
        const parsed = new DOMParser().parseFromString(res.svg || "", "image/svg+xml");
        const svgEl = parsed.documentElement && parsed.documentElement.tagName.toLowerCase() === "svg"
          ? document.importNode(parsed.documentElement, true)
          : null;
        if (svgEl) {
          svgEl.removeAttribute("height");
          svgEl.style.maxWidth = "100%";
          svgEl.style.height = "auto";
          stage.replaceChildren(svgEl);
        } else {
          stage.replaceChildren();
        }
      })
      .catch(() => {
        // Fallback to raw code if syntax is invalid or mermaid failed to load.
        showingCode = true;
        stage.hidden = true;
        pre.hidden = false;
        toggle.hidden = true;
      });
    return card;
  }

  function prose(text) {
    const wrap = el("div", "agent-prose");
    wrap.dataset.noI18n = "1";
    const raw = String(text || "").replace(/\r\n/g, "\n");
    // Line-by-line fenced code scanner so multiple code blocks never desync.
    const segments = [];
    let buf = [];
    let inFence = false;
    let fenceLang = "code";
    let fenceMark = "```";
    for (const line of raw.split("\n")) {
      const mOpen = !inFence && /^\s*(`{3,})([\w.+-]*)\s*$/.exec(line);
      const mClose = inFence && new RegExp(`^\\s*${fenceMark}\\s*$`).test(line);
      if (mOpen) {
        if (buf.length) segments.push({ type: "prose", text: buf.join("\n") });
        buf = [];
        inFence = true;
        fenceMark = mOpen[1];
        fenceLang = mOpen[2] || "code";
      } else if (mClose) {
        segments.push({ type: "code", lang: fenceLang, text: buf.join("\n") });
        buf = [];
        inFence = false;
        fenceLang = "code";
      } else {
        buf.push(line);
      }
    }
    if (buf.length) {
      segments.push(inFence
        ? { type: "code", lang: fenceLang, text: buf.join("\n") }
        : { type: "prose", text: buf.join("\n") });
    }
    for (const seg of segments) {
      if (seg.type === "code") {
        wrap.append(seg.lang.toLowerCase() === "mermaid" ? mermaidCard(seg.text) : codeCard(seg.text, seg.lang));
        continue;
      }
      const chunk = seg.text;
      if (!chunk.trim()) continue;
      // Normalize headings and insert a blank line before a table header when the model omits it.
      const norm = chunk
        .replace(/^(#{1,4} .*)\n(?=\S)/gm, "$1\n\n")
        .replace(/^([^\n|][^\n]*)\n(\|[^\n]+\|\n\|?(?:\s*:?-{2,}:?\s*\|))/gm, "$1\n\n$2");
      norm.split(/\n{2,}/).forEach((block) => {
        const lines = block.split("\n").filter((l) => l.trim());
        if (!lines.length) return;
        if (lines.length >= 2 && lines[0].includes("|") && isTableSep(lines[1])) {
          wrap.append(renderTableBlock(lines));
        } else if (lines.length === 1 && /^\s*(?:---+|\*\*\*+|___+)\s*$/.test(lines[0])) {
          wrap.append(el("hr", "agent-hr"));
        } else if (lines.every((l) => /^\s*>\s?/.test(l))) {
          const q = el("blockquote", "agent-quote");
          lines.forEach((l, n) => { if (n) q.append(el("br")); q.append(inline(l.replace(/^\s*>\s?/, ""))); });
          wrap.append(q);
        } else if (lines.every((l) => /^\s*[-*] /.test(l)) || lines.every((l) => /^\s*\d+[.)] /.test(l))) {
          const list = el(/^\s*\d/.test(lines[0]) ? "ol" : "ul");
          lines.forEach((l) => { const item = el("li"); item.append(inline(l.replace(/^\s*(?:[-*]|\d+[.)]) /, ""))); list.append(item); });
          wrap.append(list);
        } else if (/^#{1,4} /.test(lines[0]) && lines.length === 1) {
          const head = el("p", "agent-prose-head");
          head.append(inline(lines[0].replace(/^#+ /, "")));
          wrap.append(head);
        } else {
          const para = el("p");
          lines.forEach((l, n) => { if (n) para.append(el("br")); para.append(inline(l)); });
          wrap.append(para);
        }
      });
    }
    return wrap;
  }

  function isMcp(name) {
    return /^mcp__/.test(name || "");
  }

  function target(c) {
    const a = c.args || {};
    if (c.name === "run_command") return `${a.command || ""}`;
    if (c.name === "search" || c.name === "glob") return `${a.pattern || ""}${a.path && a.path !== "." ? `  (${a.path})` : ""}`;
    if (c.name === "use_model") return `${a.model || ""}  ($${a.per_million_in ?? "?"} vào / $${a.per_million_out ?? "?"} ra mỗi 1M token)`;
    if (c.name === "web_fetch") return a.url || "";
    if (c.name === "web_search") return a.query || "";
    if (c.name === "web_download") return `${a.url || ""} vào ${a.path || ""}`;
    if (c.name === "symbols") return a.name || a.path || ".";
    if (c.name === "view_image") return a.path || "";
    if (c.name === "tool_search") return a.query || "";
    if (c.name === "create") return a.name ? `${a.name}${a.keep === false ? " (chạy một lần)" : ""}` : ".";
    if (c.name === "task") return a.description || "";
    if (c.name === "spawn_agent") return `${a.agent || "explore"}: ${String(a.message || "").slice(0, 80)}`;
    if (c.name === "wait_agent") return (a.ids || []).join(", ") || "tất cả";
    if (c.name === "send_input") return `${a.id || ""}: ${String(a.message || "").slice(0, 60)}`;
    if (c.name === "close_agent") return a.id || "";
    if (c.name === "plugin_write") return `${a.scope === "workspace" ? ".agents/plugins" : "~/.manga-agent/plugins"}/${a.name || ""}.py${a.remove ? " (xóa)" : ""}`;
    if (c.name === "skill") return a.name || "";
    if (c.name === "todo_write") return `${(a.items || []).length} mục`;
    if (c.name === "ask_user") return a.question || "";
    if (c.name === "memory") return `${a.action || ""} ${a.text || ""}`.trim();
    if (c.name === "goal_done") return a.summary || "";
    if (c.name === "run_script") return String(a.code || "").split("\n").find((l) => l.trim()) || "";
    if (c.name === "fan_out") return `${(a.jobs || []).length} tác vụ${a.schema ? " có schema" : ""}`;
    if (c.name === "job_input") return `${a.id || ""}: ${JSON.stringify(String(a.chars || "")).slice(0, 60)}`;
    if (c.name === "job_output" || c.name === "job_stop" || c.name === "schedule_delete") return a.id || "";
    if (c.name === "schedule_create") return `sau ${a.in_minutes || "?"} phút${a.every_minutes ? `, mỗi ${a.every_minutes} phút` : ""}: ${String(a.prompt || "").slice(0, 50)}`;
    if (isMcp(c.name)) return c.name.replace(/^mcp__/, "").replace("__", ": ");
    return a.path || ".";
  }

  function shortPath(path) {
    const raw = String(path || "").trim();
    if (!raw || raw === ".") return raw || ".";
    const parts = raw.replace(/[\\/]+$/, "").split(/[\\/]/).filter(Boolean);
    return parts.pop() || raw;
  }

  function svgIcon(paths, vb = "0 0 16 16") {
    const ns = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(ns, "svg");
    icon.setAttribute("class", "agent-row-svg");
    icon.setAttribute("viewBox", vb);
    icon.setAttribute("aria-hidden", "true");
    paths.forEach((d) => {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      icon.append(p);
    });
    return icon;
  }

  function _shortReadQuery(a) {
    const raw = String(a.q || (Array.isArray(a.paths) ? a.paths.join(", ") : "") || "").trim();
    if (!raw) return "all";
    const compactPath = (s) => s.replace(/[A-Za-z]:[\\/][^,\s\[\]]+/g, (m) => {
      const parts = m.replace(/\\/g, "/").split("/").filter(Boolean);
      return parts.length > 3 ? parts.slice(-3).join("/") : parts.join("/");
    });
    const out = compactPath(raw) + (a.lines ? ` [${a.lines}]` : "");
    return out.length > 96 ? `${out.slice(0, 93)}…` : out;
  }

  function toolBadge(c) {
    const name = c.name || "";
    const args = c.args || {};
    const path = String(args.path || "");
    const dot = path.lastIndexOf(".");
    const ext = dot > -1 ? path.slice(dot + 1).toLowerCase() : "";
    const wrap = el("span", "agent-row-icon");
    if (name === "read") {
      const q = String(args.q || (Array.isArray(args.paths) ? args.paths[0] : "") || "").trim();
      const ql = q.toLowerCase();
      if (ql.startsWith("search ") || ql.startsWith("web ") || ql.startsWith("http://") || ql.startsWith("https://")) {
        wrap.append(svgIcon(["M7 3A4 4 0 1 0 7 11A4 4 0 1 0 7 3", "M10.2 10.2L13.5 13.5"]));
        return wrap;
      }
      const firstFile = q.split(",")[0].replace(/\s*\[.*$/, "").replace(/:\d.*$/, "").replace(/^outline\s+/i, "").trim();
      const fdot = firstFile.lastIndexOf(".");
      const fext = fdot > -1 ? firstFile.slice(fdot + 1).toLowerCase() : "";
      if (fext && /^[a-z0-9]{1,4}$/.test(fext) && !ql.startsWith("all")) {
        wrap.append(el("span", "agent-ext-badge", fext.toUpperCase()));
        return wrap;
      }
      wrap.append(svgIcon(["M4 2.5H9.5L12.5 5.5V13.5H4Z", "M9.5 2.5V5.5H12.5"]));
      return wrap;
    }
    if (name === "browser") {
      wrap.append(svgIcon(["M8 2a6 6 0 1 0 0 12A6 6 0 0 0 8 2Z", "M2.5 8h11", "M8 2c1.8 1.6 1.8 10.4 0 12", "M8 2c-1.8 1.6-1.8 10.4 0 12"]));
      return wrap;
    }
    if (name === "write") {
      const firstPath = Array.isArray(args.files) && args.files[0]?.path ? String(args.files[0].path) : path;
      const cleanP = firstPath.replace(/\s*\[.*$/, "").trim();
      const edot = cleanP.lastIndexOf(".");
      const eext = edot > -1 ? cleanP.slice(edot + 1).toLowerCase() : "";
      if (eext && /^[a-z0-9]{1,4}$/.test(eext)) {
        wrap.append(el("span", "agent-ext-badge", eext.toUpperCase()));
        return wrap;
      }
      wrap.append(svgIcon(["M10.8 2.8L13.2 5.2L5.8 12.6L2.8 13.2L3.4 10.2Z"]));
      return wrap;
    }
    if ((name === "edit_file" || name === "write_file" || name === "read_file" || name === "plugin_write") && ext && /^[a-z0-9]{1,4}$/.test(ext)) {
      wrap.append(el("span", "agent-ext-badge", ext.toUpperCase()));
      return wrap;
    }
    if (name === "run_command" || name === "run_script" || /^job_/.test(name)) {
      wrap.append(svgIcon(["M3 4.5L6.5 8L3 11.5", "M8 11.5H13"]));
    } else if (name === "create") {
      wrap.append(svgIcon(["M5.5 4.5L2 8L5.5 11.5", "M10.5 4.5L14 8L10.5 11.5", "M9 3.5L7 12.5"]));
    } else if (name === "edit_file" || name === "write_file" || name === "plugin_write") {
      wrap.append(svgIcon(["M10.8 2.8L13.2 5.2L5.8 12.6L2.8 13.2L3.4 10.2Z"]));
    } else if (name === "read_file" || name === "view_image") {
      wrap.append(svgIcon(["M4 2.5H9.5L12.5 5.5V13.5H4Z", "M9.5 2.5V5.5H12.5"]));
    } else if (name === "search" || name === "glob" || name === "symbols" || name === "tool_search" || name === "web_search") {
      wrap.append(svgIcon(["M7 3A4 4 0 1 0 7 11A4 4 0 1 0 7 3", "M10.2 10.2L13.5 13.5"]));
    } else {
      wrap.append(svgIcon(["M8 3.5A4.5 4.5 0 1 0 8 12.5A4.5 4.5 0 1 0 8 3.5"]));
    }
    return wrap;
  }

  function rowTarget(c) {
    const a = c.args || {};
    if (c.name === "read") {
      return _shortReadQuery(a);
    }
    if (c.name === "browser") {
      const q = String(a.q || "snap").trim();
      return q.length > 90 ? `${q.slice(0, 87)}…` : q;
    }
    if (c.name === "write") {
      if (Array.isArray(a.files) && a.files.length) {
        const names = a.files.map((f) => shortPath(String((f || {}).path || "").replace(/\s*\[.*$/, ""))).filter(Boolean);
        return names.length <= 2 ? names.join(", ") : `${names[0]}, ${names[1]} (+${names.length - 2})`;
      }
      return shortPath(a.path) + (a.delete ? " (xóa)" : "");
    }
    if (c.name === "read_file" || c.name === "edit_file" || c.name === "write_file" || c.name === "view_image") {
      const base = shortPath(a.path);
      if (c.name === "read_file" && a.start_line && a.end_line) return `${base} #L${a.start_line}-${a.end_line}`;
      if (c.name === "read_file" && a.offset && a.limit) return `${base} #L${a.offset}-${Number(a.offset) + Number(a.limit) - 1}`;
      return base;
    }
    if (c.name === "run_command") {
      const clean = String(a.command || "")
        .replace(/^(?:cd(?:\s+\/d)?\s+(?:"[^"]+"|[^\s&]+)\s*&&\s*)+/i, "")
        .replace(/\s+/g, " ")
        .trim();
      return `${clean || String(a.command || "").trim()}`;
    }
    return String(target(c)).replace(/\s+/g, " ").trim();
  }

  function editPairs(a) {
    return Array.isArray(a.edits) && a.edits.length ? a.edits : [{ old_text: a.old_text, new_text: a.new_text }];
  }

  function diffStats(c) {
    const a = c.args || {};
    const count = (s) => (String(s || "").match(/\n/g) || []).length + (s ? 1 : 0);
    if (c.name === "write") {
      const items = Array.isArray(a.files) && a.files.length ? a.files : [a];
      let add = 0, rem = 0;
      for (const it of items) {
        if (!it || typeof it !== "object") continue;
        if (it.content != null) { add += count(it.content); }
        else if (Array.isArray(it.edits) && it.edits.length) {
          for (const e of it.edits) {
            if (!e) continue;
            add += count(e.new ?? e.new_text);
            rem += count(e.old ?? e.old_text);
          }
        } else {
          add += count(it.new ?? it.new_text);
          rem += count(it.old ?? it.old_text);
        }
      }
      return (add || rem) ? [add, rem] : null;
    }
    if (c.name === "edit_file") return editPairs(a).reduce((t, e) => [t[0] + count((e || {}).new_text), t[1] + count((e || {}).old_text)], [0, 0]);
    if (c.name === "write_file") return [count(a.content), 0];
    return null;
  }

  function stats(added, removed) {
    const box = el("span", "agent-stats");
    box.append(el("span", "agent-add", `+${added}`), el("span", "agent-del", `−${removed}`));
    return box;
  }

  function formatTokens(n) {
    const val = Number(n || 0);
    if (val >= 1_000_000) return `${(val / 1_000_000).toFixed(val >= 10_000_000 ? 1 : 2)}M`;
    return val >= 1000 ? `${(val / 1000).toFixed(1)}k` : String(val);
  }

  window._AgentUI = {
    VERBS: VERBS_L,
    TALLY: TALLY_L,
    $,
    store,
    call,
    post,
    el,
    button,
    nearBottom,
    follow,
    inline,
    codeCard,
    prose,
    isMcp,
    target,
    rowTarget,
    toolBadge,
    editPairs,
    diffStats,
    stats,
    formatTokens,
  };
})();
