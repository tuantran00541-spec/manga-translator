from app.routers.export import _render_group_workers


def test_global_seam_groups_render_serially():
    # Singleton + global group in parallel stale each other's manifest
    # snapshot and 409 the whole chapter (Asura ch4, 2026-12-27).
    assert _render_group_workers(True, [[0], list(range(1, 65))]) == 1


def test_non_global_groups_stay_parallel():
    assert _render_group_workers(False, [[0], [1], [2], [3], [4]]) == 4
    assert _render_group_workers(True, [[0], [1]]) == 2
