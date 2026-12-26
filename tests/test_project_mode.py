import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MODE_STORE", str(tmp_path / "projects.json"))
    from app.main import app

    return TestClient(app, base_url="http://127.0.0.1")


def test_project_mode_config_defaults_to_qwen4_fpt(client):
    data = client.get("/api/project_mode/config").json()
    assert data["provider"] == "fpt"
    assert data["model"] == "Qwen4-35B-A3B"
    assert data["separate_from_ai_mode"] is True


def test_project_crud_and_chapter_flow(client):
    created = client.post("/api/project_mode/projects", json={"name": "Murim Login"})
    assert created.status_code == 201
    project = created.json()["project"]
    assert project["provider"] == "fpt"
    assert project["model"] == "Qwen4-35B-A3B"
    assert project["chapters"] == []

    added = client.post(
        f"/api/project_mode/projects/{project['id']}/chapters",
        json={"url": "https://example.com/chuong-1"},
    )
    assert added.status_code == 201
    chapter = added.json()["chapter"]
    assert chapter["state"] == "todo"

    updated = client.patch(
        f"/api/project_mode/projects/{project['id']}/chapters/{chapter['id']}",
        json={"state": "done", "chapter_id": "abc123"},
    )
    assert updated.json()["chapter"]["state"] == "done"
    assert updated.json()["chapter"]["chapter_id"] == "abc123"

    listed = client.get("/api/project_mode/projects").json()["projects"]
    assert len(listed) == 1
    assert listed[0]["chapters"][0]["state"] == "done"

    assert client.delete(f"/api/project_mode/projects/{project['id']}").status_code == 200
    assert client.get(f"/api/project_mode/projects/{project['id']}").status_code == 404


def test_project_mode_validation(client):
    assert client.post("/api/project_mode/projects", json={"name": ""}).status_code == 422
    bad = client.post(
        "/api/project_mode/projects", json={"name": "X", "comic_format": "novel"}
    )
    assert bad.status_code == 422
    assert client.post("/api/project_mode/projects/nope/chapters", json={"url": "https://e.com/1"}).status_code == 404


def test_project_tab_is_separate_in_ui(client):
    html = client.get("/").text
    assert 'data-route="project"' in html
    assert 'id="project-view"' in html
    assert "/static/js/project-mode.js" in html
    # Default AI mode panel still present and untouched.
    assert 'id="ai-mode-panel"' in html


def test_project_tab_strings_are_wired_into_i18n():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    i18n_js = (root / "app" / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    for vi, en in [
        ("Tên project / bộ truyện", "Project / series name"),
        ("Bối cảnh truyện (dùng chung mọi chương)", "Story context (shared across chapters)"),
        ("Ngôn ngữ đích (menu prompt riêng)", "Target language (dedicated prompt menu)"),
        ("Tạo project", "Create project"),
        ("Làm mới trạng thái", "Refresh status"),
        ("Thêm chương", "Add chapter"),
        ("Chạy nối tiếp", "Run in sequence"),
        ("Xoá project", "Delete project"),
        ("Chờ chạy", "Queued"),
    ]:
        assert f'"{vi}": "{en}"' in i18n_js, vi
    assert "Queued $1 chapter(s) to run in sequence." in i18n_js
    project_js = (root / "app" / "static" / "js" / "project-mode.js").read_text(encoding="utf-8")
    # User content must never be machine-translated by the UI switcher.
    assert project_js.count("data-no-i18n") >= 3
    assert 'el.dataset.state === "running"' in project_js


def test_series_memory_is_scoped_by_project_not_url(client):
    from app import series_memory

    assert series_memory.project_key("abc123def456") == "project-abc123def456"
    assert series_memory.project_key("../evil") is None
    # Explicit project key wins over URL keying; empty keeps AI-mode default.
    assert series_memory.resolve_key("project-abc123", "https://x.com/y/chapter-1") == "project-abc123"
    assert series_memory.resolve_key("", "https://example.com/manga/one-piece/chapter-1") == "example-com-one-piece"
    assert series_memory.resolve_key("", "") is None

    created = client.post(
        "/api/project_mode/projects",
        json={"name": "Murim", "series_memory": "Raon = Raon\nterm: Murim = Võ lâm\nRaon -> Sia: ta / nàng"},
    )
    project = created.json()["project"]
    key = series_memory.project_key(project["id"])

    # Seed happens through the memory endpoint / run path; PUT then GET.
    put = client.put(
        f"/api/project_mode/projects/{project['id']}/series-memory",
        json={"text": "Raon = Raon\nterm: Murim = Võ lâm\nRaon -> Sia: ta / nàng"},
    )
    assert put.status_code == 200
    assert put.json()["key"] == key and put.json()["scope"] == "project"
    assert put.json()["counts"] == {"names": 1, "terms": 1, "address": 1, "characters": 0}

    got = client.get(f"/api/project_mode/projects/{project['id']}/series-memory").json()
    assert "Murim = Võ lâm" in got["text"]
    # Manual seed is locked so later chapters cannot overwrite it by guessing.
    data = series_memory.load(key)
    assert data["manual_keys"]["terms"]

    # A second project has its own memory, untouched by the first.
    other = client.post("/api/project_mode/projects", json={"name": "Other"}).json()["project"]
    other_mem = client.get(f"/api/project_mode/projects/{other['id']}/series-memory").json()
    assert other_mem["counts"] == {"names": 0, "terms": 0, "address": 0, "characters": 0}
    assert client.get("/api/project_mode/projects/nope/series-memory").status_code == 404


def test_project_runner_passes_project_series_key(client, monkeypatch):
    import asyncio

    from app.routers import project_mode as pm

    project = client.post(
        "/api/project_mode/projects",
        json={"name": "Murim", "series_memory": "term: Murim = Võ lâm"},
    ).json()["project"]
    client.post(
        f"/api/project_mode/projects/{project['id']}/chapters",
        json={"url": "https://example.com/murim/chapter-1"},
    )
    seen = {}

    async def fake_start(req):
        seen["series_key"] = req.series_key
        return {"job_id": "job1"}

    class FakeJobs:
        async def wait_for_job(self, job_id):
            return {"status": "done", "chapter_id": "c1"}

    monkeypatch.setattr("app.routers.ai_mode._start_ai_mode", fake_start)
    monkeypatch.setattr("app.routers.ai_mode.ai_mode_jobs", FakeJobs())
    asyncio.run(pm._run_project_sequential(project["id"]))

    from app import series_memory

    assert seen["series_key"] == series_memory.project_key(project["id"])
    # Seed text landed in project-scoped memory before the chapter ran.
    data = series_memory.load(seen["series_key"])
    assert data["terms"] == [{"source": "Murim", "target": "Võ lâm"}]


def test_memory_chapter_md_structure_and_idempotent_update(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path))
    from app.project_mode import memory_chapter as mc

    text = mc.update_after_chapter(
        "proj1", "Murim", "Chapter 1",
        {"Raon": 5, "Sia": 2},
        ["Thuật ngữ: Murim = Võ lâm", "Xưng hô: Raon -> Sia: ta / nàng"],
        "Raon xuống núi, gặp Sia ở cổng thành.",
    )
    # Exact user structure: characters+counts, principles, latest chapter last.
    assert text.index(mc.HEAD_CHARACTERS) < text.index(mc.HEAD_RULES) < text.index(mc.HEAD_LATEST)
    assert "| Raon | 5 | 5 | Chapter 1:5 |" in text
    assert "- Thuật ngữ: Murim = Võ lâm" in text
    assert text.rstrip().endswith("Raon xuống núi, gặp Sia ở cổng thành.")
    assert mc.memory_path("proj1").name == "memory_chapter.md"

    # Chapter 2 accumulates; latest section is replaced, rules union.
    text = mc.update_after_chapter(
        "proj1", "Murim", "Chapter 2", {"Raon": 3, "Sia": 7},
        ["Thuật ngữ: Murim = Võ lâm", "Tên: Sia = Sia"],
        "Sia dẫn Raon vào thành, chapter dừng ở cổng võ quán.",
    )
    assert "| Raon | 8 | 3 | Chapter 1:5, Chapter 2:3 |" in text
    assert "| Sia | 9 | 7 | Chapter 1:2, Chapter 2:7 |" in text
    assert "xuống núi" not in text.split(mc.HEAD_LATEST)[1]
    assert text.count("Thuật ngữ: Murim = Võ lâm") == 1

    # Re-running chapter 2 replaces its counts, never double-counts.
    text = mc.update_after_chapter(
        "proj1", "Murim", "Chapter 2", {"Raon": 4, "Sia": 7}, [], "Bản cập nhật chapter 2.")
    assert "| Raon | 9 | 4 | Chapter 1:5, Chapter 2:4 |" in text

    counts = mc.count_appearances(["Bald man", "Chihiro"], ["Chihiro nói", "chihiro cười", "hello"])
    assert counts == {"Bald man": 1, "Chihiro": 2}

    # Validator: model must not ramble — headings/dupes stripped, capped.
    rambling = "# Diễn biến\n" + "\n".join(
        [f"Câu số {i} diễn ra theo trình tự." for i in range(20)]
        + ["Câu số 0 diễn ra theo trình tự."])
    cleaned = mc.validate_summary(rambling)
    assert "#" not in cleaned
    assert cleaned.count("Câu số 0") == 1
    assert len(cleaned) <= mc.MAX_SUMMARY_CHARS
    assert cleaned.count(".") <= mc.MAX_SUMMARY_SENTENCES


def test_memory_chapter_endpoint_from_translated_chapter(client, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path / "mem"))
    project = client.post("/api/project_mode/projects", json={"name": "Murim"}).json()["project"]
    got = client.get(f"/api/project_mode/projects/{project['id']}/memory-chapter")
    assert got.status_code == 200
    assert got.json()["filename"] == "memory_chapter.md"
    assert "Nhân vật và số lần xuất hiện" in got.json()["markdown"]
    assert client.get("/api/project_mode/projects/nope/memory-chapter").status_code == 404


def test_fpt_reasoning_payload_avoids_nested_reasoning_object():
    from app.ai_providers import reasoning_payload_fields

    fields = reasoning_payload_fields("Qwen4-35B-A3B", stage="translate", provider_id="fpt")
    assert fields == {"reasoning_effort": "low"}
    assert "reasoning" not in fields


def test_compact_menu_prompt_splits_vietnamese_and_other_languages():
    from app.translation.prompts import compact_translation_menu, shared_rulebook

    vi = compact_translation_menu("vi")
    en = compact_translation_menu("en", "English")
    assert "menu-vi" in vi and "Hán Việt" in vi and "xưng hô" in vi
    assert "menu-vi" not in en and "Hán Việt" not in en and "English" in en
    # Compact: less than half the old VI rulebook, no tick/evidence contract.
    old = shared_rulebook("vi", None, comic_format="manga", include_ingest_rules=False)
    assert len(vi) < len(old) / 2
    assert "evidence" not in vi and "evidence" not in en
