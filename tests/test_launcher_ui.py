import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from scripts import launcher_data, launcher_training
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
    assert launcher_data.read_shared(target) == "old"
    replacement.replace(target)
    assert target.read_bytes() == b"new"


def ppo_round(iteration, won=6, lost=4, **extra):
    return json.dumps({"iteration": iteration, "games": won + lost, "decisions": 92160, "plays_per_game": 25.0,
                       "decisions_per_second": 800.0, "opponent_results": {
                           "everlight": {"win": won, "loss": lost, "draw": 0},
                           "push_left": {"win": 1, "loss": 0, "draw": 0}, "push_right": {"win": 0, "loss": 1, "draw": 0}},
                       "post_update_reference_kl": .03,
                       "stage_seconds": {"collect": 100.0, "total": 200.0}, **extra}) + "\n"


def ppo_process(out, extra=""):
    return [(501, f'python.exe scripts/train_overnight.py --out {out} --hours 10 --block 20 -- --lam 0.99{extra}'),
            (502, f"python.exe -m training.crforge_rl.train_ppo --out {out} --actors 2 --envs 48")]


def test_training_view_follows_the_running_round(root, serve, monkeypatch):
    run = root / "runs/crforge/ppo_account3"
    (run / "scratch").mkdir(parents=True)
    metrics = run / "metrics.jsonl"
    metrics.write_text(ppo_round(10) + "{broken\n" + ppo_round(11, 3, 7) + '{"iteration": 12')
    os.utime(metrics, (1000, 1000))
    monkeypatch.setattr(launcher_training, "process_started", lambda pid: 500)
    app, server = serve(True)
    app.processes = ppo_process("runs/crforge/ppo_account3")
    clock = [1040]
    app.monitor.clock = lambda: clock[0]
    live = app.state()["training"]["live"]
    assert (live["stage"], live["iteration"], live["elapsed"], live["span"], live["done"]) == ("collect", 12, 40, 100, [])
    assert live["plan_end"] == 500 + 36000

    for index, at in enumerate((1100, 1105)):
        path = run / f"scratch/actor-{index}.pt"
        path.touch()
        os.utime(path, (at, at))
        clock[0] = 1110
        live = app.state()["training"]["live"]
        assert live["stage"] == ("collect", "learn")[index] and len(live["done"]) == index + 1
    assert live["elapsed"] == 5 and live["span"] == 100

    revision = app.state()["training"]["revision"]
    with metrics.open("a") as file:  # the half-written line is finished and one more round lands
        file.write(ppo_round(12)[len('{"iteration": 12'):] + ppo_round(13))
    state = app.state()["training"]
    assert state["revision"] > revision and state["iteration"] == 13 and state["games"] == 40
    history = json.loads(request(server, "/api/training", cookie=auth(app, server))[2])
    assert history["rounds"] == [10, 11, 12, 13]
    assert history["versus"]["fixed"][1] == [3, 10] and history["versus"]["push"][0] == [1, 2]
    assert history["metrics"]["speed"] == [800.0] * 4

    app.processes = []
    state = app.state()["training"]
    assert not state["running"] and state["live"] is None and state["iteration"] == 13


def test_versions_show_the_round_and_the_comparison(root):
    run, account = root / "runs/crforge/ppo_account3", root / "runs/crforge/account"
    run.mkdir(parents=True)
    account.mkdir()
    (root / "runs/arena").mkdir()
    (run / "metrics.jsonl").write_text("".join(ppo_round(i) for i in range(180, 190)))
    (run / "supervisor.log").write_text("12-24 04:52:28 training block ended code=0 iterations 165 -> 185\n"
                                        "12-24 04:58:38 training block ended code=-1 iterations 185 -> 186\n"
                                        "12-24 04:58:38 time is up\n")
    candidate = run / "candidate-night.pt"
    candidate.touch()

    def report(sha, old):
        side = lambda player, wins: dict(player=player, wins=wins, valid_games=100, win_rate=wins / 100,
                                         win_rate_paired_bootstrap_95=[.4, .6])
        return json.dumps(dict(weights=str(candidate), weights_sha256=sha, results=[side(str(candidate), 57), side(old, 54)]))

    (account / "state.json").write_text('{"best_round": 1, "deck": []}')
    (account / "arena-1.json").write_text(report("a", r"C:\x\runs\crforge\lookahead_v1\round-2\policy.pt"))
    (root / "runs/arena/account-night.json").write_text(report("a", r"C:\x\runs\crforge\lookahead_v1\round-2\policy.pt"))
    three = json.loads(report("c", r"C:\x\runs\crforge\account\round-1\policy.pt"))
    for result, player, wins in zip(three["results"], ("steady.pt", three["results"][1]["player"]), (60, 50)):
        result.update(player=player, wins=wins)
    three["results"].append({**three["results"][0], "player": "bold.pt", "wins": 70})
    (root / "runs/arena/account-later.json").write_text(json.dumps(three))
    exam = json.loads(report("d", "old.pt"))  # an exam of the version in use is not a step
    exam["results"][0]["player"] = r"C:\x\runs\crforge\account\round-1\policy.pt"
    (root / "runs/arena/account-exam.json").write_text(json.dumps(exam))
    monitor = launcher_training.TrainingMonitor(root)
    versions = monitor.status([])["versions"]
    assert versions["best"] == 1
    assert [(v["version"], v["old"], v["round"]) for v in versions["items"]] == [
        (1, None, 186), (None, 1, None), (None, 1, None)]
    assert [(v["name"], v["new"]["wins"], v["base"]["wins"]) for v in versions["items"][1:]] == [
        ("steady", 60, 50), ("bold", 70, 50)]
    assert versions["items"][0]["new"]["rate"] == .57
    assert monitor.history()["breaks"] == [186]
    with (run / "metrics.jsonl").open("a") as file:  # rounds that only collect games carry no policy numbers
        file.write(ppo_round(190, post_update_reference_kl=None) + ppo_round(191, post_update_reference_kl=None))
    assert monitor.status([]) and monitor.history()["breaks"] == [186, 189]


def test_comparison_progress_and_foreign_commands(root):
    (root / "runs/arena").mkdir(parents=True)
    (root / "runs/arena/account-morning.log").write_text("[arena] 0/3000 games, 0/hour\n[arena] 900/3000 games, 3300/hour\n")
    (root / "runs/crforge/ppo_x").mkdir(parents=True)
    (root / "runs/crforge/ppo_x/metrics.jsonl").write_text(ppo_round(1))
    monitor = launcher_training.TrainingMonitor(root)
    arena = (9, "python.exe -m training.crforge_rl.arena --out runs/arena/account-morning.json")
    assert monitor.status([arena])["live"] == dict(stage="compare", done=900, total=3000, rate=3300)
    assert ui.start.find_any_training([arena]) == 9
    for shell in ("bash runs/x/train_overnight.py", "powershell.exe -Command python -m training.crforge_rl.train_ppo"):
        assert ui.start.find_any_training([(9, shell)]) is None


def test_start_training_continues_the_remembered_line(root, serve, monkeypatch):
    app, server = serve()
    cookie = auth(app, server)
    launched = []
    monkeypatch.setattr(app, "launch", lambda kind, command, **_: launched.append(command) or {"kind": kind})
    app.processes = []
    assert request(server, "/api/train", {"hours": 2}, cookie=cookie)[0] == 409  # nothing to continue yet
    (root / "runs/crforge/ppo_account3").mkdir(parents=True)
    app.processes = ppo_process("runs/crforge/ppo_account3", " --anchor runs/a.pt")
    app.remember_training()
    assert request(server, "/api/train", {"hours": 2}, cookie=cookie)[0] == 409  # already running
    app.processes = []
    assert request(server, "/api/train", {"hours": 2}, cookie=cookie)[0] == 409 and not launched  # the anchor is gone
    (root / "runs/a.pt").touch()
    assert request(server, "/api/train", {"hours": 2}, cookie=cookie)[0] == 200
    command = launched[0]
    assert command[command.index("--hours") + 1] == "2" and command[-4:] == ["--lam", "0.99", "--anchor", "runs/a.pt"]


def test_demo_yields_to_training_and_live_battles(root, serve, monkeypatch):
    app, server = serve()
    cookie = auth(app, server)
    launched = []

    class Running:
        poll = staticmethod(lambda: None)

    def launch(kind, command, **_):
        launched.append(command)
        app.jobs[kind] = dict(id=ui.Launcher.new_id(kind), pid=1, kind=kind, process=Running, started=0)
        return {"kind": kind}

    monkeypatch.setattr(app, "launch", launch)
    monkeypatch.setattr(app, "conflicts", lambda: [])
    app.processes = [(7, "python.exe scripts/run_live.py --mode live")]  # ladder battles never pause: record gently
    assert request(server, "/api/spectate", {}, cookie=cookie)[0] == 200 and "--gentle" in launched[-1]
    app.jobs.clear()
    app.processes = []
    assert request(server, "/api/spectate", {}, cookie=cookie)[0] == 200
    assert "--gentle" not in launched[-1]
    demo = app.jobs["spectate"]["id"]
    app.stop_path(demo).parent.mkdir(parents=True, exist_ok=True)
    assert request(server, "/api/play", {"mode": "live"}, cookie=cookie)[0] == 200
    assert app.stop_path(demo).exists()  # the battle gets the processor
    app.jobs.clear()
    app.processes = ppo_process("runs/crforge/ppo_account3")
    status, _, body = request(server, "/api/spectate", {}, cookie=cookie)
    assert status == 200 and json.loads(body)["single"] and launched[-1][-3:] == ["--games", "1", "--gentle"]


DECK_RUN = ("python.exe -m training.crforge_rl.train_ppo --base runs/crforge/account/round-3/policy.pt "
            "--out runs/crforge/deck_x/ppo_v1 --resume --focus-deck skeleton_king --actors 2 --envs 4 --iterations 40")


def deck_line(root):
    run = root / "runs/crforge/deck_x/ppo_v1"
    run.mkdir(parents=True)
    (run.parent / "arena").mkdir()
    (run / "policy.pt").touch()
    (run.parent / "train.log").write_text("[train] resumed from iteration 9 (continuing at 10, policy_step=1)\n")
    (run / "metrics.jsonl").write_text(ppo_round(10) + ppo_round(11))
    old = root / "runs/crforge/ppo_account3"
    old.mkdir()
    (old / "metrics.jsonl").write_text(ppo_round(500))
    os.utime(old / "metrics.jsonl", (1000, 1000))
    return run


def test_any_training_is_followed_with_its_own_comparisons(root, monkeypatch):
    run = deck_line(root)
    monkeypatch.setattr(launcher_training, "process_started", lambda pid: 500)
    monitor = launcher_training.TrainingMonitor(root)
    side = lambda player, wins: dict(player=str(player), wins=wins, valid_games=100, win_rate=wins / 100)
    base = root / "runs/crforge/account/round-3/policy.pt"
    arena = run.parent / "arena"
    (arena / "base-1.json").write_text(json.dumps(dict(results=[side("C:/x/everlight.pt", 40), side(base, 70)])))
    state = monitor.status([(4, DECK_RUN)])
    assert (state["name"], state["iteration"], state["focus"], state["base"]) == ("ppo_v1", 11, "skeleton_king", "原牌組第 3 版")
    assert [(v["name"], v["used"]) for v in state["versions"]["start"]] == [("原始 Everlight", False), ("原牌組第 3 版", True)]
    assert state["live"]["plan_end"] - monitor.stamp(run / "metrics.jsonl") == pytest.approx(38 * 200, abs=2)
    assert monitor.contestants() == dict(folder=str(run), round=11, base="runs/crforge/account/round-3/policy.pt",
                                         focus="skeleton_king")

    (arena / "block-1.json").write_text(json.dumps(dict(results=[side(run.parent / "block-1.pt", 76), side(base, 70)])))
    (run.parent / "best.txt").write_text("1\n")
    report = "python.exe -m training.crforge_rl.arena --out runs/crforge/deck_x/arena/{}.json"
    for name, stage, title in (("base-2", "choose", "base-2"), ("block-2", "compare", "第 2 段")):
        state = monitor.status([(5, report.format(name))])
        assert (state["name"], state["live"]["stage"], state["live"]["name"]) == ("ppo_v1", stage, title)
    item, = state["versions"]["items"]
    assert (item["name"], item["best"], item["new"]["wins"], item["base"]["wins"]) == ("第 1 段", True, 76, 70)
    state = monitor.status([])  # idle: the last training stays on the page
    assert (state["name"], state["running"], state["focus"]) == ("ppo_v1", False, "skeleton_king")


def test_live_battle_is_asked_for_received_and_followed(root, serve, monkeypatch):
    import socket

    monkeypatch.setattr(ui.LiveFeed, "wait", .2)
    app, server = serve()
    cookie = auth(app, server)
    read = lambda after=0: json.loads(request(server, f"/api/live?after={after}", cookie=cookie)[2])["frames"]
    note = root / "runs/ui/live-view.json"
    assert not note.exists()  # the trainer sends nothing until a page shows the battle
    assert read() == []
    ask = json.loads(note.read_text(encoding="utf-8"))

    def send(count, **frame):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(json.dumps({"key": ask["key"], **frame}).encode(), ("127.0.0.1", ask["port"]))
        with app.live.news:
            assert app.live.news.wait_for(lambda: app.live.count >= count, 3)

    send(0, game="a", tick=0, key="someone else")
    send(1, game="a", tick=5)
    send(2, game="a", tick=10, result=0)
    assert [f["tick"] for f in read()] == [5, 10] and "key" not in read()[0]
    send(3, game="b", tick=0)
    assert [(f["game"], f["tick"]) for f in read(1)] == [("a", 10), ("b", 0)]  # the end is not lost
    assert [f["game"] for f in read()] == ["b"]  # a page opened now starts with this battle
    assert read(3) == [] and [f["game"] for f in read(99)] == ["b"]
    app.live.close()
    assert not note.exists()


def test_read_only_launcher_never_asks_for_the_live_battle(root, serve, monkeypatch):
    monkeypatch.setattr(ui.LiveFeed, "wait", .1)
    app, server = serve(read_only=True)
    assert json.loads(request(server, "/api/live", cookie=auth(app, server))[2])["frames"] == []
    assert not (root / "runs/ui/live-view.json").exists()


def test_copying_the_model_never_holds_it_for_long(tmp_path, monkeypatch):
    from scripts import launcher_spectate as spectate

    monkeypatch.setitem(sys.modules, "launcher_data", launcher_data)
    now = [10_000.]
    monkeypatch.setattr(spectate.time, "time", lambda: now[0])
    monkeypatch.setattr(spectate.time, "monotonic", lambda: now[0])
    def later(seconds):
        now[0] += seconds
    monkeypatch.setattr(spectate.time, "sleep", later)
    policy, metrics = tmp_path / "policy.pt", tmp_path / "metrics.jsonl"
    policy.write_bytes(b"new")
    metrics.write_text('{"iteration": 7}\n')
    for path in (policy, metrics):
        os.utime(path, (now[0] - 5,) * 2)
    assert spectate.newest(tmp_path, tmp_path / "copy.pt") == 7 and (tmp_path / "copy.pt").read_bytes() == b"new"
    os.utime(policy, (now[0] - 60,) * 2)  # the next replacement may be near
    (tmp_path / "copy.pt").unlink()
    with pytest.raises(SystemExit):
        spectate.newest(tmp_path, tmp_path / "copy.pt")
    assert not (tmp_path / "copy.pt").exists()


def test_opening_again_shows_a_window_while_the_old_launcher_lingers(root, serve, monkeypatch):
    app, server = serve()
    opened = []
    monkeypatch.setattr(ui, "show_window", lambda: False)
    monkeypatch.setattr(ui, "browser_executable", lambda: "edge")
    monkeypatch.setattr(ui.subprocess, "Popen", lambda command: opened.append(command))
    assert not ui.reopen(root)
    note = ui.window_file(root)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(dict(port=server.server_port, token="old")))
    assert not ui.reopen(root) and not opened
    note.write_text(json.dumps(dict(port=server.server_port, token=app.token)))
    with ui.launcher_lock(root):
        assert ui.main(["--root", str(root)]) == 0
    assert opened[0][1] == f"--app=http://127.0.0.1:{server.server_port}/?token={app.token}"
    monkeypatch.setattr(ui, "show_window", lambda: True)
    assert ui.reopen(root) and len(opened) == 1  # a window that is still there comes to the front instead


def test_matches_include_automatic_battles_from_other_checkouts(root):
    own = root / "runs/live/20261223_033101"
    auto = root / ".claude/worktrees/w/runs/autoplay/r3"
    own.mkdir(parents=True)
    (auto / "match001").mkdir(parents=True)
    play = '{"kind":"play","match":1,"card":"knight","t":1}\n{broken\n'
    done = '{"kind":"match","matches":1,"plays":1,"outcome":"victory"}\n'
    (own / "metrics.jsonl").write_text(play + done)
    (auto / "match001/metrics.jsonl").write_text(play.replace("knight", "giant") + done)
    (auto / "matches.jsonl").write_text(
        '{"match":1,"folder":"match001","ended_at":"2026-12-24T22:18:02","mode":"battle","outcome":"victory","plays":1,"round":3}\n'
        '{"match":2,"folder":"../../x","ended_at":"2026-12-24T22:19:02","mode":"battle","outcome":"defeat","round":3}\n')
    data = launcher_data.MatchBook(root).read()
    assert [(m["at"], m["version"], m["timeline"][0]["card"]) for m in data["matches"]] == [
        ("2026-12-24T22:18:02", 3, "giant"), ("2026-12-23T03:31:01", None, "knight")]
    assert data["tally"] == [{"version": 3, "victory": 1}]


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
        {"id": "future_card", "name": "Future Card", "cost": 7, "type": "troop"},
        {"id": "../bad", "name": "x", "cost": 1, "type": "troop"}]}), encoding="utf-8")
    app, server = serve()
    cookie = auth(app, server)

    def cards():
        state = json.loads(request(server, "/api/state", cookie=cookie)[2])
        return state, {card["id"]: card for card in state["cards"]}

    state, table = cards()
    assert {k for k, c in table.items() if c["owned"]} == {p.stem for p in (ui.CODE_ROOT / "assets/live_cards").glob("*.png") if "__" not in p.stem}
    assert table["future_card"] == dict(id="future_card", name="Future Card", cost=7, type="troop",
                                           known=False, zh=None, image=False, owned=False,
                                           removed=False)
    assert "../bad" not in table and table["knight"]["known"]
    assert request(server, "/api/owned", {"card": "future_card", "owned": True}, cookie=cookie)[0] == 200
    assert request(server, "/api/owned", {"card": "knight", "owned": False}, cookie=cookie)[0] == 200
    after, table = cards()
    assert table["future_card"]["owned"] and not table["knight"]["owned"]
    assert after["cards_revision"] != state["cards_revision"]
    for body in ({"card": "nope", "owned": True}, {"card": "knight", "owned": 1}, {"card": ["knight"], "owned": True}):
        assert request(server, "/api/owned", body, cookie=cookie)[0] == 400
    deck = ["knight", "archers", "giant", "minions", "arrows", "fireball", "musketeer", "hog_rider"]
    assert request(server, "/api/deck", {"deck": deck}, cookie=cookie)[0] == 200
    assert cards()[1]["hog_rider"]["owned"] and cards()[1]["knight"]["owned"]
    assert request(server, "/api/deck", {"deck": deck[:7] + ["future_card"]}, cookie=cookie)[0] == 400
