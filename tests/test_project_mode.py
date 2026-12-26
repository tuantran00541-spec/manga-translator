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
