(() => {
  const listEl = document.getElementById("project-list");
  const statusEl = document.getElementById("project-status");
  const form = document.getElementById("project-create-form");
  if (!listEl || !form) return;

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  const STATE_LABELS = { todo: "Chờ chạy", running: "Đang chạy", done: "Hoàn tất", error: "Lỗi" };

  function mk(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (v === true) node.setAttribute(k, "");
      else node.setAttribute(k, String(v));
    }
    for (const ch of children.flat()) {
      if (ch === null || ch === undefined || ch === false) continue;
      node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
    }
    return node;
  }

  function chapterRow(_project, chapter) {
    const items = [
      mk("span", { class: "project-chapter-title", "data-no-i18n": true }, String(chapter.title || chapter.url || "")),
      mk("span", { class: "status-pill", "data-state": chapter.state || "" }, String(STATE_LABELS[chapter.state] || chapter.state || "")),
    ];
    if (chapter.error) items.push(mk("span", { class: "project-error" }, String(chapter.error)));
    if (chapter.warning) items.push(mk("span", { class: "project-warning" }, String(chapter.warning)));
    if (chapter.chapter_id) {
      items.push(mk("button", { class: "ui-btn ui-btn-compact project-memory-update", type: "button", "data-chapter-id": chapter.chapter_id }, "Cập nhật bộ nhớ chương"));
    }
    return mk("li", { class: "project-chapter" }, items);
  }

  function projectCard(project) {
    const header = mk(
      "header",
      {},
      mk("strong", { "data-no-i18n": true }, String(project.name || "")),
      mk("span", { class: "project-meta", "data-no-i18n": true }, `${project.comic_format || ""} · ${project.provider || ""}/${project.model || ""} · ${project.target_lang || ""}`)
    );
    const chapterItems = (project.chapters || []).map((c) => chapterRow(project, c));
    const ul = mk("ul", { class: "project-chapters" }, chapterItems.length ? chapterItems : [mk("li", { class: "project-muted" }, "Chưa có chương nào.")]);
    const addForm = mk(
      "form",
      { class: "project-add-chapter" },
      mk("input", { name: "url", type: "url", placeholder: "Dán URL chương…", "aria-label": "URL chương" }),
      mk("button", { class: "ui-btn ui-btn-compact", type: "submit" }, "Thêm chương"),
      mk("button", { class: "ui-btn ui-btn-compact ui-btn-primary project-run", type: "button" }, "Chạy nối tiếp"),
      mk("button", { class: "ui-btn ui-btn-compact ui-btn-ghost project-stop", type: "button" }, "Dừng chạy"),
      mk("button", { class: "ui-btn ui-btn-compact ui-btn-danger project-delete", type: "button" }, "Xoá project")
    );
    const memSeries = mk(
      "details",
      { class: "project-memory-editor" },
      mk("summary", {}, "Bộ nhớ bộ truyện (tính theo project)"),
      mk("textarea", { class: "project-memory-text", "aria-label": "Bộ nhớ bộ truyện", rows: 4, maxlength: 20000, placeholder: "Mỗi dòng một mục: Tên gốc = Tên dịch · term: Thuật ngữ = Bản dịch · A -> B: tôi / cậu" }),
      mk("button", { class: "ui-btn ui-btn-compact project-memory-save", type: "button" }, "Lưu bộ nhớ")
    );
    const memChapter = mk(
      "details",
      { class: "project-memory-chapter" },
      mk("summary", {}, "Bộ nhớ chương (memory_chapter.md)"),
      mk("pre", { class: "project-memory-chapter-text", "data-no-i18n": true })
    );
    return mk(
      "article",
      { class: "project-card", "data-project-id": project.id || "" },
      header,
      project.story_notes ? mk("p", { class: "project-notes", "data-no-i18n": true }, String(project.story_notes)) : null,
      ul,
      addForm,
      memSeries,
      memChapter
    );
  }

  const createDrawer = document.getElementById("project-create-drawer");
  const createToggle = document.getElementById("project-create-toggle");
  function setCreateOpen(open) {
    if (!createDrawer) return;
    const isOpen = Boolean(open);
    createDrawer.open = isOpen;
    if (createToggle) {
      createToggle.setAttribute("aria-expanded", String(isOpen));
      createToggle.classList.toggle("ui-btn-primary", !isOpen);
      createToggle.classList.toggle("ui-btn-secondary", isOpen);
      createToggle.textContent = isOpen ? "Đóng" : "+ Tạo project";
      window.applyI18n?.(createToggle);
    }
  }
  if (createToggle && createDrawer) {
    createToggle.addEventListener("click", () => {
      setCreateOpen(!createDrawer.open);
      if (createDrawer.open) document.getElementById("project-name")?.focus();
    });
  }

  async function load() {
    try {
      const { projects } = await api("/api/project_mode/projects");
      if (projects.length) {
        listEl.replaceChildren(...projects.map(projectCard));
      } else {
        listEl.replaceChildren(mk("p", { class: "project-muted" }, 'Chưa có project nào. Bấm "+ Tạo project" để bắt đầu.'));
      }
      if (projects.length === 0) setCreateOpen(true);
      statusEl.textContent = "";
    } catch (err) {
      statusEl.textContent = `Không tải được project: ${err.message}`;
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = document.getElementById("project-name").value.trim();
    if (!name) return;
    try {
      await api("/api/project_mode/projects", {
        method: "POST",
        body: JSON.stringify({
          name,
          comic_format: document.getElementById("project-format").value,
          target_lang: document.getElementById("project-lang").value,
          story_notes: document.getElementById("project-notes").value,
          series_memory: document.getElementById("project-memory")?.value || "",
        }),
      });
      form.reset();
      setCreateOpen(false);
      await load();
    } catch (err) {
      statusEl.textContent = `Không tạo được project: ${err.message}`;
    }
  });

  listEl.addEventListener("submit", async (event) => {
    const addForm = event.target.closest(".project-add-chapter");
    if (!addForm) return;
    event.preventDefault();
    const card = addForm.closest("[data-project-id]");
    const url = addForm.querySelector('input[name="url"]').value.trim();
    if (!url) return;
    try {
      await api(`/api/project_mode/projects/${card.dataset.projectId}/chapters`, {
        method: "POST",
        body: JSON.stringify({ url }),
      });
      await load();
    } catch (err) {
      statusEl.textContent = `Không thêm được chương: ${err.message}`;
    }
  });

  listEl.addEventListener("click", async (event) => {
    const stop = event.target.closest(".project-stop");
    if (stop) {
      const card = stop.closest("[data-project-id]");
      stop.disabled = true;
      try {
        const data = await api(`/api/project_mode/projects/${card.dataset.projectId}/stop`, { method: "POST", body: "{}" });
        statusEl.textContent = data.stopped
          ? "Đã yêu cầu dừng project. Chapter đang chạy sẽ dừng ở biên stage."
          : "Project không đang chạy.";
        await load();
      } catch (err) {
        statusEl.textContent = `Không dừng được project: ${err.message}`;
      } finally {
        stop.disabled = false;
      }
      return;
    }
    const run = event.target.closest(".project-run");
    if (run) {
      const card = run.closest("[data-project-id]");
      run.disabled = true;
      try {
        const data = await api(`/api/project_mode/projects/${card.dataset.projectId}/run`, { method: "POST", body: "{}" });
        statusEl.textContent = `Đã xếp ${data.chapters_queued} chương chạy nối tiếp.`;
        await load();
      } catch (err) {
        statusEl.textContent = `Không chạy được project: ${err.message}`;
      } finally {
        run.disabled = false;
      }
      return;
    }
    const del = event.target.closest(".project-delete");
    if (!del) return;
    const card = del.closest("[data-project-id]");
    try {
      await api(`/api/project_mode/projects/${card.dataset.projectId}`, { method: "DELETE" });
      await load();
    } catch (err) {
      statusEl.textContent = `Không xoá được project: ${err.message}`;
    }
  });

  listEl.addEventListener("toggle", async (event) => {
    const chapterDetails = event.target.closest?.(".project-memory-chapter");
    if (chapterDetails && chapterDetails.open && !chapterDetails.dataset.loaded) {
      const card = chapterDetails.closest("[data-project-id]");
      try {
        const data = await api(`/api/project_mode/projects/${card.dataset.projectId}/memory-chapter`);
        chapterDetails.querySelector(".project-memory-chapter-text").textContent = data.markdown || "";
        chapterDetails.dataset.loaded = "1";
      } catch (err) {
        statusEl.textContent = `Không tải được bộ nhớ chương: ${err.message}`;
      }
      return;
    }
    const details = event.target.closest?.(".project-memory-editor");
    if (!details || !details.open || details.dataset.loaded) return;
    const card = details.closest("[data-project-id]");
    try {
      const data = await api(`/api/project_mode/projects/${card.dataset.projectId}/series-memory`);
      details.querySelector(".project-memory-text").value = data.text || "";
      details.dataset.loaded = "1";
    } catch (err) {
      statusEl.textContent = `Không tải được bộ nhớ: ${err.message}`;
    }
  }, true);

  listEl.addEventListener("click", async (event) => {
    const update = event.target.closest(".project-memory-update");
    if (update) {
      const card = update.closest("[data-project-id]");
      update.disabled = true;
      try {
        await api(`/api/project_mode/projects/${card.dataset.projectId}/memory-chapter/update`, {
          method: "POST",
          body: JSON.stringify({ chapter_id: update.dataset.chapterId }),
        });
        statusEl.textContent = "Đã cập nhật bộ nhớ chương từ chương này.";
        const details = card.querySelector(".project-memory-chapter");
        if (details) delete details.dataset.loaded;
      } catch (err) {
        statusEl.textContent = `Không cập nhật được bộ nhớ chương: ${err.message}`;
      } finally {
        update.disabled = false;
      }
      return;
    }
    const save = event.target.closest(".project-memory-save");
    if (!save) return;
    const card = save.closest("[data-project-id]");
    const text = card.querySelector(".project-memory-text").value;
    save.disabled = true;
    try {
      await api(`/api/project_mode/projects/${card.dataset.projectId}/series-memory`, {
        method: "PUT",
        body: JSON.stringify({ text }),
      });
      statusEl.textContent = "Đã lưu bộ nhớ bộ truyện cho project.";
    } catch (err) {
      statusEl.textContent = `Không lưu được bộ nhớ: ${err.message}`;
    } finally {
      save.disabled = false;
    }
  });

  const refreshBtn = document.getElementById("project-refresh");
  if (refreshBtn) refreshBtn.addEventListener("click", load);
  // Poll while any chapter is running so status never looks dead.
  setInterval(() => {
    if (!document.getElementById("project-view")?.hidden &&
        listEl.querySelector(".status-pill") &&
        [...listEl.querySelectorAll(".status-pill")].some((el) => el.dataset.state === "running")) {
      load();
    }
  }, 5000);
  window.openProjectView = load;
})();
