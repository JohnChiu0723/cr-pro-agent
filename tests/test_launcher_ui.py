import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from scripts import launcher_ui as ui


@pytest.fixture
def root(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copy(ui.CODE_ROOT / "configs/cards.yaml", tmp_path / "configs/cards.yaml")
    return tmp_path


@pytest.fixture
def serve(root):
    servers = []

    def run(read_only=False):
        app = ui.Launcher(root, read_only, probe=False)
        server = ui.make_server(app, 0)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        servers.append((server, thread))
        return app, server

    yield run
    for server, thread in servers:
        server.shutdown()
        thread.join()
        server.server_close()


def request(server, path, payload=None, *, cookie=None, host=None, origin=None, mime="application/json"):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=4)
    address = f"127.0.0.1:{server.server_port}"
    headers = {"Host": host or address}
    if cookie:
        headers["Cookie"] = cookie
    if payload is not None:
        headers.update({"Origin": origin or "http://" + address, "Content-Type": mime})
    try:
        conn.request("GET" if payload is None else "POST", path, None if payload is None else json.dumps(payload), headers)
        res = conn.getresponse()
        return res.status, res.headers, res.read()
    finally:
        conn.close()


def auth(app, server):
    status, headers, _ = request(server, f"/?token={app.token}")
    assert status == 303 and headers["Location"] == "/"
    assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    return headers["Set-Cookie"].split(";")[0]


def test_http_boundaries(serve):
    app, server = serve()
    assert request(server, "/api/state")[0] == 403
    cookie = auth(app, server)
    assert request(server, "/api/state", host="example.com", cookie=cookie)[0] == 403
    assert request(server, "/api/deck", {"deck": None}, cookie=cookie, origin="http://example.com")[0] == 403
    assert request(server, "/api/deck", {"deck": None}, cookie=cookie, mime="text/plain")[0] == 415
    assert request(server, "/api/deck", {"deck": "x" * 9000}, cookie=cookie)[0] == 413
    assert request(server, "/cards/%2e%2e%2fconfigs/cards.yaml", cookie=cookie)[0] == 404
    code, headers, _ = request(server, "/api/state", cookie=cookie)
    assert code == 200 and headers["Cache-Control"] == "no-store"
    assert "default-src 'self'" in headers["Content-Security-Policy"]


def test_read_only_never_creates_root_files(root, serve):
    app, server = serve(True)
    cookie = auth(app, server)
    before = list(root.rglob("*"))
    assert request(server, "/api/state", cookie=cookie)[0] == 200
    for action in ("play", "train", "real-train", "stop", "deck", "settings", "spectate"):
        assert request(server, "/api/" + action, {}, cookie=cookie)[0] == 403
    assert list(root.rglob("*")) == before


def test_deck_settings_and_invalid_values(root, serve):
    app, server = serve()
    cookie = auth(app, server)
    deck = ["giant", "knight", "archers", "arrows", "mini_pekka", "minions", "fireball", "musketeer"]
    assert request(server, "/api/deck", {"deck": deck}, cookie=cookie)[0] == 200
    assert request(server, "/api/settings", {"temperature": 0.5, "policy_weights": "best"}, cookie=cookie)[0] == 200
    assert json.loads((root / "configs/play.json").read_text()) == {
        "deck": deck, "temperature": .5, "policy_weights": "best",
    }
    assert request(server, "/api/deck", {"deck": deck[:-1]}, cookie=cookie)[0] == 400
    assert request(server, "/api/settings", {"temperature": 1, "policy_weights": "../x"}, cookie=cookie)[0] == 400


def test_foreign_train_blocks_real_and_requires_confirmation(root, serve):
    app, server = serve()
    app.processes = [(123456, f'train_lookahead.py --out "{root / ui.start.TRAIN_OUT}"')]
    cookie = auth(app, server)
    assert request(server, "/api/play", {"mode": "live"}, cookie=cookie)[0] == 409
    assert request(server, "/api/real-train", {}, cookie=cookie)[0] == 409
    assert request(server, "/api/stop", {"job": "train"}, cookie=cookie)[0] == 403


def test_mumu_jobs_name_what_they_would_disturb_before_starting(root, serve, monkeypatch):
    app, server = serve()
    cookie = auth(app, server)
    started = []
    monkeypatch.setattr(app, "launch", lambda kind, command, **_: started.append(kind) or {"kind": kind})
    monkeypatch.setattr(ui, "mumu_clients", list)
    ask = lambda action, body: (lambda r: (r[0], json.loads(r[2])))(request(server, action, body, cookie=cookie))
    watch = {"mode": "dry-run"}
    assert ask("/api/play", {**watch, "check": True}) == (200, {"warnings": []})

    monkeypatch.setattr(ui, "mumu_clients", lambda: [41, 42])
    app.processes = [(41, "python.exe scripts/record_demo.py --card void"),
                     (43, f'train_lookahead.py --out "{root / ui.start.TRAIN_OUT}"')]
    app.store.mkdir(parents=True, exist_ok=True)
    hold = app.store / "mumu-hold.txt"
    hold.write_text("錄新卡示範影片", encoding="utf-8")
    status, result = ask("/api/play", {**watch, "check": True})
    assert status == 200 and len(result["warnings"]) == 2 and not started
    assert "record_demo.py、程序 42、錄新卡示範影片" in result["warnings"][0]
    status, result = ask("/api/play", watch)
    assert status == 409 and result["code"] == "confirm_training" and not started
    for flag in ("check", "confirm_training"):
        assert ask("/api/play", {**watch, flag: 1})[0] == 400
    assert ask("/api/play", {**watch, "confirm_training": True})[0] == 200 and started == ["dry-run"]

    app.processes = []
    monkeypatch.setattr(ui, "mumu_clients", list)
    assert ask("/api/real-train", {})[0] == 409
    os.utime(hold, (1, 1))  # an old note no longer counts
    assert ask("/api/real-train", {"check": True}) == (200, {"warnings": []})
    assert ask("/api/real-train", {})[0] == 200 and started == ["dry-run", "real-train"]


def test_mumu_clients_reads_the_task_list(monkeypatch):
    output = '"python.exe","1234","external_renderer_ipc.dll"\n"pythonw.exe","77","external_renderer_ipc.dll"\n'
    monkeypatch.setattr(ui.os, "name", "nt")
    monkeypatch.setattr(ui.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, output, ""))
    assert ui.mumu_clients() == [1234, 77]
    monkeypatch.setattr(ui.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "資訊: 沒有", ""))
    assert ui.mumu_clients() == []


def test_wrapper_arguments():
    cmd = ui.wrap_command(["py", "-3.12", "scripts/train_lookahead.py", "--out", "one two"], Path("stop.flag"))
    assert cmd[0] == sys.executable
    assert cmd[-4:] == ["--", "scripts/train_lookahead.py", "--out", "one two"]
    assert "--parent-pid" not in cmd


def test_child_interrupt(tmp_path):
    script = tmp_path / "fake.py"
    script.write_text("import time\ntry:\n print('ready', flush=True)\n while True: time.sleep(.05)\nexcept KeyboardInterrupt:\n print('caught', flush=True)\n")
    stop = tmp_path / "stop.flag"
    p = subprocess.Popen(ui.wrap_command([sys.executable, str(script)], stop),
                         stdout=subprocess.PIPE, text=True, cwd=tmp_path)
    with p:
        try:
            assert p.stdout.readline().strip() == "ready"
            stop.touch()
            assert p.communicate(timeout=5)[0].strip() == "caught"
            assert p.returncode == 0
        finally:
            if p.poll() is None:
                p.kill()


def test_child_exposes_the_same_script_arguments_and_import_path(tmp_path):
    script = tmp_path / "nested" / "fake.py"
    script.parent.mkdir()
    script.write_text("import json, sys\nprint(json.dumps([sys.argv, sys.path[0]]))\n")
    result = subprocess.run(ui.wrap_command([sys.executable, "nested/fake.py", "one two"],
                                           tmp_path / "stop.flag"), cwd=tmp_path, text=True,
                            capture_output=True, check=True, timeout=5)
    argv, path = json.loads(result.stdout)
    assert argv == ["nested/fake.py", "one two"]
    assert Path(path) == script.parent


def test_read_shared_closes_target_before_returning(tmp_path):
    target = tmp_path / "state.json"
    replacement = tmp_path / "state.json.tmp"
    target.write_bytes(b"old")
    replacement.write_bytes(b"new")
    assert ui.read_shared(target) == "old"
    replacement.replace(target)
    assert target.read_bytes() == b"new"


def test_progress_metrics_and_mtime(root, monkeypatch):
    train = root / ui.start.TRAIN_OUT
    stage = train / "round-3/.collect-example"
    stage.mkdir(parents=True)
    (train / "state.json").write_text('{"round":3,"stage":"collect"}')
    (stage / "child.log").write_text(
        "junk\n800/8028 states | 1500.5/s interval, 1500.5/s overall | 60.0s | x\n"
        "1600/8028 states | 1700.0/s interval, 1600.2/s overall | 120.0s | completed step\n")
    live = root / "runs/live/one"
    live.mkdir(parents=True)
    (live / "metrics.jsonl").write_text(
        '{"kind":"play","match":1,"card":"knight","t":1}\n{broken\n'
        '{"kind":"match","matches":1,"plays":1,"outcome":"victory"}\n'
    )
    calls = []
    original = ui.read_shared

    def read(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(ui, "read_shared", read)
    app = ui.Launcher(root, True, probe=False)
    one = app.state()["training"]
    assert one["progress"]["done"] == 1600 and one["progress"]["total"] == 8028
    assert one["progress"]["rates"] == [1500.5, 1700.0]
    assert one["progress"]["elapsed"] == 120 and one["progress"]["eta"] == pytest.approx(482.1)
    app.state()
    assert calls.count(train / "state.json") == 1
    (train / "state.json").write_text('{"round":3,"stage":"collect","best_round":2}')
    assert app.state()["training"]["best_round"] == 2
    assert calls.count(train / "state.json") == 2
    assert ui.read_matches(root)[0]["timeline"][0]["card"] == "knight"


def test_reopened_ui_only_signals_a_matching_train_job(root, serve):
    app, server = serve()
    cookie = auth(app, server)
    job_id = app.new_id("train")
    stop = app.stop_path(job_id)
    stop.parent.mkdir(parents=True)
    job = dict(id=job_id, kind="train", pid=98765, started=1, stop_file=str(stop))
    (app.store / "train-job.json").write_text(json.dumps(job))
    command = f'python launcher_child.py --stop-file "{stop}" -- scripts/train_lookahead.py --out "{app.base}"'
    app.processes = [(job["pid"],command.replace(".stop", ".other"))]
    assert request(server, "/api/stop", {"job": job_id}, cookie=cookie)[0] == 403
    assert not stop.exists()
    app.processes = [(job["pid"],command)]
    assert request(server, "/api/stop", {"job": job_id}, cookie=cookie)[0] == 200
    assert stop.is_file()


def test_real_training_builds_candidate_only_and_blocks_other_jobs(root, serve, monkeypatch):
    app, server = serve()
    cookie = auth(app, server)
    calls = []

    class FakeProcess:
        pid = 1978

        def poll(self):
            return None

    def fake_process(command, **kwargs):
        calls.append((command,kwargs))
        return FakeProcess()

    monkeypatch.setattr(ui, "mumu_clients", list)
    monkeypatch.setattr(ui.subprocess, "Popen", fake_process)
    assert request(server, "/api/real-train", {}, cookie=cookie)[0] == 200
    command, options = calls[0]
    assert options["cwd"] == root
    assert command[command.index("--capture")+1] == command[command.index("--driver")+1] == "mumu"
    assert "--manual-lobby" in command
    checkpoint = command[command.index("--checkpoint-root")+1]
    assert checkpoint.startswith("runs/real_training/")
    assert command[command.index("--firstlight-out")+1] == checkpoint + "/candidate.pt"
    assert request(server, "/api/train", {"hours": 8}, cookie=cookie)[0] == 409
    assert request(server, "/api/play", {"mode": "live"}, cookie=cookie)[0] == 409
    assert len(calls) == 1


def test_writable_launcher_lock_is_exclusive(root):
    with ui.launcher_lock(root):
        with pytest.raises(ui.AlreadyOpen), ui.launcher_lock(root):
            pass
    with ui.launcher_lock(root):
        pass


def test_manual_lobby_never_emits_clicks_even_after_a_match():
    from scripts.auto_rl_train import CampFlow

    flow = CampFlow(end_s=2, stuck_s=60, manual_lobby=True)
    for screen, now in [("non_battle", 0), ("non_battle", 100), ("battle", 101),
                        ("victory", 102), ("victory", 105), ("non_battle", 200)]:
        assert flow.update(screen, now) is None
    assert flow.consume_finished()
    assert not flow.consume_finished()
    assert flow.matches == 1


def test_launcher_ping_is_authenticated_and_read_only(serve):
    app, server = serve(True)
    client = "49352f36-bf80-43ff-8d4d-1e41eb7ffe5c"
    assert request(server, f"/api/ping?client={client}")[0] == 403
    cookie = auth(app, server)
    assert request(server, f"/api/ping?client={client}", cookie=cookie)[0] == 204
    assert request(server, "/api/ping", {"client": client}, cookie=cookie, origin="http://example.com")[0] == 403
    assert request(server, "/api/ping", {"client": client}, cookie=cookie)[0] == 204


def test_window_reuse_refresh_and_close():
    now = 1000
    lease = ui.WindowLease(clock=lambda: now)
    lease.touch("old")
    now += 145
    assert not lease.expired(browser_exited=True)
    lease.touch("hidden-tab")
    lease.depart("old")
    now += 12
    assert not lease.expired(browser_exited=True)
    lease.depart("hidden-tab")
    now += 1
    lease.touch("reloaded-tab")
    now += 12
    assert not lease.expired(browser_exited=True)
    lease.depart("reloaded-tab")
    now += 1
    assert not lease.expired(browser_exited=True)
    now += 12
    assert lease.expired(browser_exited=True)
    late = ui.WindowLease(clock=lambda: now)
    late.touch("tab")
    now += 149
    assert not late.expired(browser_exited=True)
    now += 1
    assert late.expired(browser_exited=True)


def test_verified_live_art_replaces_bad_card_crops(serve):
    app, server = serve()
    cards = {entry["id"]: entry for entry in app.cards}
    for card in ("mini_pekka", "arrows", "musketeer"):
        assert cards[card]["image"] is True
        assert request(server, f"/cards/{card}.png")[2] == (ui.CODE_ROOT / f"assets/live_cards/{card}.png").read_bytes()
    assert cards["hog_rider"]["image"] is True
    assert request(server, "/cards/hog_rider.png")[0] == 200
    missing = next(key for key, entry in cards.items() if not entry["image"])
    assert request(server, f"/cards/{missing}.png")[0] == 404


def test_launcher_branding_uses_only_the_cr_favicon(serve):
    _, server = serve()
    html = request(server, "/")[2]
    assert b"<title>cr-pro-agent</title>" in html
    assert b"/favicon.svg" in html
    for path in ("/favicon.svg", "/arena3d.js", "/replay.js", "/app.js", "/style.css"):
        assert request(server, path)[0] == 200
    for word in ("夜幕", "競技場", "練兵場", "戰報", "大廳"):
        assert word.encode() not in html


def test_window_monitor_keeps_a_reused_profile_alive(root, monkeypatch):
    from types import SimpleNamespace

    now = 1000.
    args = []
    lease = ui.WindowLease(clock=lambda: now)
    app = SimpleNamespace(store=root, window=lease)

    def time_passes(seconds):
        nonlocal now
        now += seconds
        if now in (1001, 1021, 1041):
            lease.touch("edge-client")
        if now == 1045:
            lease.depart("edge-client")

    def handoff(command):
        args.extend(command)
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(ui.time, "monotonic", lambda: now)
    monkeypatch.setattr(ui.time, "sleep", time_passes)
    monkeypatch.setattr(ui.subprocess, "Popen", handoff)
    assert ui.monitor_window(app, "http://127.0.0.1:1/", "fake-msedge.exe") == 0
    assert now == 1055
    assert "--disable-background-mode" in args


def test_desktop_startup_failure_falls_back_without_console_streams(monkeypatch):
    calls = []

    def broken(*args, **kwargs):
        raise OSError("模擬啟動失敗")

    monkeypatch.setattr(ui, "Launcher", broken)
    monkeypatch.setattr(ui, "desktop_message", lambda message, *, fallback=False: calls.append((message,fallback)))
    with monkeypatch.context() as streams:
        streams.setattr(ui.sys, "stdout", None)
        streams.setattr(ui.sys, "stderr", None)
        assert ui.main(["--desktop"]) == 1
    assert calls[0][1] is True and "模擬啟動失敗" in calls[0][0]


def wiki(pages, image=b""):
    """A stand-in for the card site: one category holds every page."""
    def get(url, limit):
        query = dict(ui.parse_qs(ui.urlsplit(url).query))
        if "titles" in query:
            names = query["titles"][0].split("|")
            return json.dumps({"query": {"pages": [
                {"title": n, "revisions": [{"slots": {"main": {"content": pages[n]["text"]}}}]} for n in names]}}).encode()
        if not query:
            return image
        if query["gcmtitle"] != ["Category:Troop Cards"]:
            return b'{"query": {"pages": []}}'
        half = len(pages) // 2
        part = list(pages.items())[half:] if "gcmcontinue" in query else list(pages.items())[:half]
        body = {"query": {"pages": [dict(title=n, categories=[{"title": "Category:" + c} for c in p["tags"]],
                                         original={"source": p["image"]}) for n, p in part]}}
        if "gcmcontinue" not in query:
            body["continue"] = {"gcmcontinue": "x"}
        return json.dumps(body).encode()
    return get


def test_card_check_finds_released_cards_and_keeps_marks(tmp_path):
    import cv2
    import numpy as np

    from scripts.launcher_cards import CardBook

    good = "https://static.wikia.nocookie.net/clashroyale/images/a.png"
    pages = {f"Known {n}": dict(tags=["3-Elixir Cards"], image=good, text="") for n in range(90)}
    pages |= {
        "New K.I.N.G.": dict(tags=["7-Elixir Cards"], image=good, text="|ReleaseDate=7 December 2020}}"),
        "Later": dict(tags=["2-Elixir Cards"], image=good, text="|ReleaseDate=7 December 2999}}"),
        "Gone": dict(tags=["1-Elixir Cards", "Removed Cards"], image=good, text=""),
        "Elsewhere": dict(tags=[], image="https://example.com/a.png", text=""),
        "Known 1/Evolution": dict(tags=["3-Elixir Cards"], image=good, text=""),
    }
    known = [f"known_{n}" for n in range(90)]
    png = cv2.imencode(".png", np.full((500, 400, 3), 90, np.uint8))[1].tobytes()
    book = CardBook(tmp_path, known, lambda key: key != "known_3", ["known_1"], wiki(pages, png))
    assert book.due() and book.owned == {"known_1"}
    book.update()
    assert [(c["id"], c["cost"]) for c in book.new_cards()] == [("new_king", 7), ("elsewhere", None)]
    assert book.removed() == {"gone"}
    assert book.status()["found"] == ["new_king", "elsewhere"] and not book.due()
    assert "1 張圖片" in book.status()["error"]
    assert sorted(p.name for p in (tmp_path / "art").iterdir()) == ["known_3.png", "new_king.png"]
    assert ui.card_image(book.picture("new_king"))
    book.set_owned(["new_king"])
    book.set_owned(["known_1"], False)
    book.update()
    assert book.status()["found"] == []
    again = CardBook(tmp_path, known, lambda key: True, ["known_1"], wiki({}))
    assert again.owned == {"new_king"} and len(again.new_cards()) == 2
    again.update()  # an incomplete answer must not wipe the stored list
    assert "查詢失敗" in again.status()["error"] and len(again.new_cards()) == 2 and not again.busy


def test_ownership_marks_and_new_cards_in_state(root, serve):
    folder = root / "runs/ui/cards"
    folder.mkdir(parents=True)
    (folder / "catalog.json").write_text(json.dumps({"checked": 1, "found": [], "cards": [
        {"id": "barbarian_king", "name": "Barbarian King", "cost": 7, "type": "troop"},
        {"id": "../bad", "name": "x", "cost": 1, "type": "troop"}]}), encoding="utf-8")
    app, server = serve()
    cookie = auth(app, server)

    def cards():
        state = json.loads(request(server, "/api/state", cookie=cookie)[2])
        return state, {card["id"]: card for card in state["cards"]}

    state, table = cards()
    assert {k for k, c in table.items() if c["owned"]} == {p.stem for p in (ui.CODE_ROOT / "assets/live_cards").glob("*.png")}
    assert table["barbarian_king"] == dict(id="barbarian_king", name="Barbarian King", cost=7, type="troop",
                                           known=False, zh="野蠻人之王", image=False, owned=False,
                                           removed=False)
    assert "../bad" not in table and table["knight"]["known"]
    assert request(server, "/api/owned", {"card": "barbarian_king", "owned": True}, cookie=cookie)[0] == 200
    assert request(server, "/api/owned", {"card": "knight", "owned": False}, cookie=cookie)[0] == 200
    after, table = cards()
    assert table["barbarian_king"]["owned"] and not table["knight"]["owned"]
    assert after["cards_revision"] != state["cards_revision"]
    for body in ({"card": "nope", "owned": True}, {"card": "knight", "owned": 1}, {"card": ["knight"], "owned": True}):
        assert request(server, "/api/owned", body, cookie=cookie)[0] == 400
    deck = ["knight", "archers", "giant", "minions", "arrows", "fireball", "musketeer", "hog_rider"]
    assert request(server, "/api/deck", {"deck": deck}, cookie=cookie)[0] == 200
    assert cards()[1]["hog_rider"]["owned"] and cards()[1]["knight"]["owned"]
    assert request(server, "/api/deck", {"deck": deck[:7] + ["barbarian_king"]}, cookie=cookie)[0] == 400
