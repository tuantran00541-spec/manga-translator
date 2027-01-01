(() => {
  const listEl = document.getElementById("project-list");
  const statusEl = document.getElementById("project-status");
  const form = document.getElementById("project-create-form");
  if (!listEl || !form) return;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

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

  function chapterRow(project, chapter) {
    return `<li class="project-chapter">
      <span class="project-chapter-title" data-no-i18n>${esc(chapter.title || chapter.url)}</span>
      <span class="status-pill" data-state="${esc(chapter.state)}">${esc(STATE_LABELS[chapter.state] || chapter.state)}</span>
      ${chapter.error ? `<span class="project-error">${esc(chapter.error)}</span>` : ""}
      ${chapter.warning ? `<span class="project-warning">${esc(chapter.warning)}</span>` : ""}
      ${chapter.chapter_id ? `<button class="ui-btn ui-btn-compact project-memory-update" type="button" data-chapter-id="${esc(chapter.chapter_id)}">Cập nhật bộ nhớ chương</button>` : ""}
    </li>`;
  }

  function projectCard(project) {
    const chapters = (project.chapters || []).map((c) => chapterRow(project, c)).join("");
    return `<article class="project-card" data-project-id="${esc(project.id)}">
      <header><strong data-no-i18n>${esc(project.name)}</strong>
      <span class="project-meta" data-no-i18n>${esc(project.comic_format)} · ${esc(project.provider)}/${esc(project.model)} · ${esc(project.target_lang)}</span></header>
      ${project.story_notes ? `<p class="project-notes" data-no-i18n>${esc(project.story_notes)}</p>` : ""}
      <ul class="project-chapters">${chapters || '<li class="project-muted">Chưa có chương nào.</li>'}</ul>
      <form class="project-add-chapter">
        <input name="url" type="url" placeholder="Dán URL chương…" aria-label="URL chương">
        <button class="ui-btn ui-btn-compact" type="submit">Thêm chương</button>
        <button class="ui-btn ui-btn-compact ui-btn-primary project-run" type="button">Chạy nối tiếp</button>
        <button class="ui-btn ui-btn-compact ui-btn-ghost project-stop" type="button">Dừng chạy</button>
        <button class="ui-btn ui-btn-compact ui-btn-danger project-delete" type="button">Xoá project</button>
      </form>
      <details class="project-memory-editor">
        <summary>Bộ nhớ bộ truyện (tính theo project)</summary>
        <textarea class="project-memory-text" aria-label="Bộ nhớ bộ truyện" rows="4" maxlength="20000" placeholder="Mỗi dòng một mục: Tên gốc = Tên dịch · term: Thuật ngữ = Bản dịch · A -> B: tôi / cậu"></textarea>
        <button class="ui-btn ui-btn-compact project-memory-save" type="button">Lưu bộ nhớ</button>
      </details>
      <details class="project-memory-chapter">
        <summary>Bộ nhớ chương (memory_chapter.md)</summary>
        <pre class="project-memory-chapter-text" data-no-i18n></pre>
      </details>
    </article>`;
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
      listEl.innerHTML = projects.length
        ? projects.map(projectCard).join("")
        : '<p class="project-muted">Chưa có project nào. Bấm "+ Tạo project" để bắt đầu.</p>';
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
