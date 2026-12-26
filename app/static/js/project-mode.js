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

  function chapterRow(project, chapter) {
    return `<li class="project-chapter">
      <span class="project-chapter-title">${esc(chapter.title || chapter.url)}</span>
      <span class="status-pill">${esc(chapter.state)}</span>
      ${chapter.error ? `<span class="project-error">${esc(chapter.error)}</span>` : ""}
    </li>`;
  }

  function projectCard(project) {
    const chapters = (project.chapters || []).map((c) => chapterRow(project, c)).join("");
    return `<article class="project-card" data-project-id="${esc(project.id)}">
      <header><strong>${esc(project.name)}</strong>
      <span class="project-meta">${esc(project.comic_format)} · ${esc(project.provider)}/${esc(project.model)} · ${esc(project.target_lang)}</span></header>
      ${project.story_notes ? `<p class="project-notes">${esc(project.story_notes)}</p>` : ""}
      <ul class="project-chapters">${chapters || '<li class="project-muted">Chưa có chương nào.</li>'}</ul>
      <form class="project-add-chapter">
        <input name="url" type="url" placeholder="Dán URL chương…" aria-label="URL chương">
        <button class="ui-btn ui-btn-compact" type="submit">Thêm chương</button>
        <button class="ui-btn ui-btn-compact ui-btn-primary project-run" type="button">Chạy nối tiếp</button>
        <button class="ui-btn ui-btn-compact project-delete" type="button">Xoá project</button>
      </form>
    </article>`;
  }

  async function load() {
    try {
      const { projects } = await api("/api/project_mode/projects");
      listEl.innerHTML = projects.length
        ? projects.map(projectCard).join("")
        : '<p class="project-muted">Chưa có project nào. Tạo project đầu tiên ở trên.</p>';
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
        }),
      });
      form.reset();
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
    const run = event.target.closest(".project-run");
    if (run) {
      const card = run.closest("[data-project-id]");
      run.disabled = true;
      try {
        const data = await api(`/api/project_mode/projects/${card.dataset.projectId}/run`, { method: "POST" });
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

  const refreshBtn = document.getElementById("project-refresh");
  if (refreshBtn) refreshBtn.addEventListener("click", load);
  // Poll while any chapter is running so status never looks dead.
  setInterval(() => {
    if (!document.getElementById("project-view")?.hidden &&
        listEl.querySelector(".status-pill") &&
        [...listEl.querySelectorAll(".status-pill")].some((el) => el.textContent === "running")) {
      load();
    }
  }, 5000);
  window.openProjectView = load;
})();
