"""FastAPI 接口端到端测试（隔离的临时 SQLite 库）。"""

from __future__ import annotations

import concurrent.futures
import importlib
import os
import tempfile
import threading

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch):
    tmpdir = tempfile.mkdtemp()
    db_path = os.path.join(tmpdir, "test.db")
    monkeypatch.setenv("LABEL_DB_PATH", db_path)

    import app.db as db_module
    import app.main as main_module

    importlib.reload(db_module)
    importlib.reload(main_module)
    db_module.init_db(db_path)

    with TestClient(main_module.app) as test_client:
        yield test_client


def _layer(x0, y0, x1, y1, color, knockout=False):
    return {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "color": color, "knockout": knockout,
    }


def _submit(client, layers):
    resp = client.post("/manuscripts", json={"layers": layers})
    assert resp.status_code == 201, resp.text
    return resp.json()["manuscript_id"]


def test_submit_and_get_manuscript_persists_layers(client):
    mid = _submit(client, [_layer(0, 0, 10, 10, "red")])
    assert mid == 1

    detail = client.get(f"/manuscripts/{mid}").json()
    assert detail["layer_count"] == 1
    assert detail["layers"][0]["color"] == "red"
    assert detail["layers"][0]["knockout"] is False

    assert client.get("/manuscripts/999").status_code == 404


def test_plate_reuse_after_signoff_then_unchanged_revision(client):
    # 稿 1：红 + 蓝叠印。
    m1 = _submit(client, [
        _layer(0, 0, 10, 10, "red"),
        _layer(5, 0, 8, 10, "blue"),
    ])
    plates_1 = client.get(f"/manuscripts/{m1}/plates").json()["plates"]
    assert {p["color"] for p in plates_1} == {"red", "blue"}
    assert all(not p["reused"] for p in plates_1)

    # 工人凭稿 1 签红、蓝，均入账。
    for color in ("red", "blue"):
        resp = client.post("/signoffs", json={
            "proof_manuscript_id": m1, "color": color, "worker": "zhang",
        })
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "approved"

    # 稿 2：墨区完全相同（图层坐标一致）→ 沿用签过的版。
    m2 = _submit(client, [
        _layer(0, 0, 10, 10, "red"),
        _layer(5, 0, 8, 10, "blue"),
    ])
    plates_2 = client.get(f"/manuscripts/{m2}/plates").json()["plates"]
    by_color = {p["color"]: p for p in plates_2}
    assert by_color["red"]["reused"] is True
    assert by_color["red"]["source_signoff_id"] == 1
    assert by_color["red"]["source_manuscript_id"] == m1
    assert by_color["blue"]["reused"] is True

    # 稿 3：蓝版墨区变化 → 蓝不沿用，红仍沿用。
    m3 = _submit(client, [
        _layer(0, 0, 10, 10, "red"),
        _layer(6, 0, 9, 10, "blue"),
    ])
    plates_3 = client.get(f"/manuscripts/{m3}/plates").json()["plates"]
    by_color = {p["color"]: p for p in plates_3}
    assert by_color["red"]["reused"] is True
    assert by_color["blue"]["reused"] is False
    assert by_color["blue"]["source_signoff_id"] is None
    # 制版矩形互不重叠。
    for plate in plates_3:
        rects = plate["rects"]
        for i, a in enumerate(rects):
            for b in rects[i + 1:]:
                assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def test_signoff_returned_when_ink_region_changed_keeps_old(client):
    m1 = _submit(client, [_layer(0, 0, 10, 10, "red")])
    first = client.post("/signoffs", json={
        "proof_manuscript_id": m1, "color": "red", "worker": "li",
    }).json()
    assert first["status"] == "approved"
    first_id = first["signoff_id"]

    # 改稿：红版缩小。
    _submit(client, [_layer(0, 0, 8, 8, "red")])

    # 拿旧稿号签红 → 退回，原签样保留。
    returned = client.post("/signoffs", json={
        "proof_manuscript_id": m1, "color": "red", "worker": "li",
    }).json()
    assert returned["status"] == "returned"
    assert returned["previous_signoff_id"] == first_id
    assert "保留原签样" in returned["reason"]

    # 最近有效签样仍是第一次。
    latest = client.get("/signoffs", params={"color": "red", "status": "approved"}).json()
    assert [s["signoff_id"] for s in latest] == [first_id]


def test_signoff_color_without_ink_is_returned(client):
    m1 = _submit(client, [_layer(0, 0, 10, 10, "red")])
    resp = client.post("/signoffs", json={
        "proof_manuscript_id": m1, "color": "ghost", "worker": "wang",
    })
    body = resp.json()
    assert body["status"] == "returned"
    assert body["region_hash"] is None
    assert "打样稿中无墨" in body["reason"]


def test_signoff_unknown_proof_manuscript_404(client):
    resp = client.post("/signoffs", json={
        "proof_manuscript_id": 42, "color": "red", "worker": "wang",
    })
    assert resp.status_code == 404


def test_validation_layer_limit_and_bad_rect(client):
    layers = [_layer(0, 0, 1, 1, "red") for _ in range(81)]
    resp = client.post("/manuscripts", json={"layers": layers})
    assert resp.status_code == 422

    resp = client.post("/manuscripts", json={
        "layers": [_layer(5, 5, 5, 6, "red")]
    })
    assert resp.status_code == 422

    resp = client.post("/manuscripts", json={"layers": [
        {**_layer(0, 0, 1, 1, "red"), "color": "  "}
    ]})
    assert resp.status_code == 422


def test_empty_manuscript_has_no_plates(client):
    mid = _submit(client, [])
    plates = client.get(f"/manuscripts/{mid}/plates").json()["plates"]
    assert plates == []


def test_knockout_end_to_end(client):
    mid = _submit(client, [
        _layer(0, 0, 10, 10, "red", knockout=False),
        _layer(4, 0, 6, 10, "blue", knockout=True),
    ])
    plates = {p["color"]: p for p in client.get(f"/manuscripts/{mid}/plates").json()["plates"]}
    assert plates["red"]["rects"] == [[0, 0, 4, 10], [6, 0, 10, 10]]
    assert plates["blue"]["rects"] == [[4, 0, 6, 10]]


def test_concurrent_signoff_and_revision(client):
    # 打样稿 1 签样与改稿（稿 2，墨区变化）同时发生：
    # 写库事务串行化后，若改稿先落库，则旧稿签样必然退回；
    # 若签样先落库，则入账。两种结果都符合“以最新稿为准”的规则。
    m1 = _submit(client, [_layer(0, 0, 10, 10, "red")])

    results = {}

    def signoff():
        results["signoff"] = client.post("/signoffs", json={
            "proof_manuscript_id": m1, "color": "red", "worker": "zhao",
        }).json()

    def revise():
        results["revise"] = client.post("/manuscripts", json={
            "layers": [_layer(0, 0, 9, 9, "red")]
        }).json()

    t1 = threading.Thread(target=signoff)
    t2 = threading.Thread(target=revise)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results["revise"]["manuscript_id"] == 2
    assert results["signoff"]["status"] in ("approved", "returned")
    # 无论顺序如何，最终各稿色版均可查且哈希稳定。
    p1 = client.get(f"/manuscripts/1/plates").json()["plates"][0]
    p2 = client.get("/manuscripts/2/plates").json()["plates"][0]
    assert p1["region_hash"] != p2["region_hash"]


def test_concurrent_plate_queries_never_500(client):
    """多线程同时查版：连接须可在不同工作线程间使用，全部返回 200。"""
    m1 = _submit(client, [
        _layer(0, 0, 10, 10, "red"),
        _layer(0, 0, 10, 10, "blue"),
    ])
    client.post("/signoffs", json={
        "proof_manuscript_id": m1, "color": "red", "worker": "a",
    })

    def query(_):
        resp = client.get(f"/manuscripts/{m1}/plates")
        return resp.status_code, resp.json()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(query, range(160)))

    assert all(status == 200 for status, _ in results), [
        status for status, _ in results if status != 200
    ][:3]
    # 同一份清单在并发下内容稳定：红=沿用，蓝=未签不沿用。
    for _, body in results:
        by_color = {p["color"]: p for p in body["plates"]}
        assert by_color["red"]["reused"] is True
        assert by_color["blue"]["reused"] is False


def test_plate_list_uses_one_committed_snapshot(client, monkeypatch):
    """清单须按同一已入账时点判定：查询期间提交的签样不得只影响部分色版。"""
    import app.db as db_module
    import app.main as main_module

    m1 = _submit(client, [
        _layer(0, 0, 10, 10, "red"),
        _layer(0, 0, 10, 10, "blue"),
    ])
    red = client.post("/signoffs", json={
        "proof_manuscript_id": m1, "color": "red", "worker": "a",
    }).json()
    assert red["status"] == "approved"

    original = main_module._latest_approved_signoff
    injected = {"done": False}

    def hook(conn, color):
        row = original(conn, color)
        if color == "blue" and not injected["done"]:
            # 色版按字母序判定：blue 先、red 后。在 blue 判定完、red 判定前，
            # 从另一条连接提交一笔“红色墨区已变化”的有效签样。若清单不在同一
            # 快照内，随后判定的红色就会看到它而变成不沿用。
            injected["done"] = True
            writer = db_module.connect()
            try:
                writer.execute(
                    """
                    INSERT INTO signoffs
                        (proof_manuscript_id, color, worker, status, reason, region_hash)
                    VALUES (?, 'red', 'b', 'approved', 'test', 'changed-region')
                    """,
                    (m1,),
                )
                writer.commit()
            finally:
                writer.close()
        return row

    monkeypatch.setattr(main_module, "_latest_approved_signoff", hook)
    body = client.get(f"/manuscripts/{m1}/plates").json()
    by_color = {p["color"]: p for p in body["plates"]}
    # 查询开始后提交的红色签样不属于本次快照：红仍按原签样沿用。
    assert by_color["red"]["reused"] is True
    assert by_color["red"]["source_signoff_id"] == red["signoff_id"]
    assert by_color["blue"]["reused"] is False

    # 下一次查询读到已提交的签样：红因墨区不同不再沿用。
    body2 = client.get(f"/manuscripts/{m1}/plates").json()
    by_color2 = {p["color"]: p for p in body2["plates"]}
    assert by_color2["red"]["reused"] is False


def test_plates_returns_committed_state_while_signoff_uncommitted(client):
    """签样尚未提交时，查版不等待写事务，仍先返回已入账的结果。"""
    import app.db as db_module

    m1 = _submit(client, [_layer(0, 0, 10, 10, "red")])
    assert client.get(f"/manuscripts/{m1}/plates").json()["plates"][0]["reused"] is False

    writer = db_module.connect()
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(
            """
            INSERT INTO signoffs
                (proof_manuscript_id, color, worker, status, reason, region_hash)
            VALUES (?, 'red', 'w', 'approved', 'test', NULL)
            """,
            (m1,),
        )
        result = {}
        err = {}

        def query():
            try:
                result["resp"] = client.get(f"/manuscripts/{m1}/plates")
            except Exception as exc:  # pragma: no cover - 失败时保留证据
                err["exc"] = exc

        t = threading.Thread(target=query)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive(), "查版被未提交的签样写事务阻塞"
        assert not err, err
        assert result["resp"].status_code == 200
        body = result["resp"].json()
        # 未提交的签样不可见，仍按上一已入账状态判定。
        assert body["plates"][0]["reused"] is False
    finally:
        writer.execute("ROLLBACK")
        writer.close()


def test_concurrent_dense_writes_all_succeed(client):
    """大量签样与交稿同时提交：写事务须在处理函数内及时提交，不得等满超时。

    回归：旧实现把提交放到依赖清理（另一线程池线程），写锁等待占满线程池后，
    持锁请求的清理任务排不上，锁被占满 busy_timeout，其他写入全部 500。
    """
    m1 = _submit(client, [_layer(0, 0, 10, 10, "red")])

    def signoff(i):
        resp = client.post("/signoffs", json={
            "proof_manuscript_id": m1, "color": "red", "worker": f"w{i}",
        })
        return resp.status_code

    def submit(i):
        resp = client.post("/manuscripts", json={
            "layers": [_layer(0, 0, 10, 10, "red")],
        })
        return resp.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(signoff, i) for i in range(30)]
        futures += [pool.submit(submit, i) for i in range(15)]
        statuses = [f.result(timeout=20) for f in futures]

    assert statuses.count(201) == len(statuses), statuses


