"""hosts hold / hosts release: a held rental becomes a named host, then is released and removed. No network:
runara-bench is a fake process that writes the log lines the real one prints."""
from __future__ import annotations

import json

from amo import cli, hostsfile, paths
from amo.verbs import hosts as H

READY_LOG = ("chosen offer 1: 1xH100 SXM $4.08/h\n"
             "[start] amo-hold-h1: instance 65007671 1xH100 SXM $4.08/h, worst case $10.20\n"
             "ssh ready via proxy ssh2.vast.ai:25262 after 44 s\n")
END_LOG = "destroyed instance 65007671 (finally); cost $0.52\nrun amo-hold-h1-20261209: ok; 0.13 h, $0.52; phases {}\n"


import pytest


@pytest.fixture(autouse=True)
def _no_real_ledger(monkeypatch, tmp_path):
    """Never read ~/runara-bench's real ledger: its instance ids can match the ones these tests use."""
    monkeypatch.setattr(H, "RUNARA_BENCH", tmp_path / "runara-bench")


class FakeProc:
    def __init__(self, cmd, cwd, stdout, **kw):
        self.cmd, self.pid, self.returncode = cmd, 4242, None
        stdout.write(READY_LOG)
        stdout.flush()

    def poll(self):
        return None


def setup(monkeypatch, root, fake):
    seen = {}

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return FakeProc(cmd, **kw)

    monkeypatch.setattr(H.subprocess, "Popen", popen)
    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    monkeypatch.setattr(H, "RUNARA_BENCH", root)

    def responder(host, script):
        if "touch /root/STOP" in script:
            log = paths.rentals_dir() / "h1" / "runara-bench.log"
            log.write_text(log.read_text() + END_LOG)
            return 0, "RUNARA_STATE=released\n", ""
        return 0, "", ""

    fake.responder = responder
    return seen


def test_hold_then_release(monkeypatch, root, fake):
    seen = setup(monkeypatch, root, fake)
    rc = cli.main(["hosts", "hold", "nvidia-h100-80gb-hbm3", "--hours", "2.5", "--name", "h1", "--min-gpu-ram-gb", "79", "--execute"])
    assert rc == 0
    assert seen["cmd"][-1] == "--execute" and "run" in seen["cmd"]
    job = json.loads((paths.rentals_dir() / "h1" / "job.json").read_text())
    assert job["run"] == [H.HOLD_RUN] and job["max_hours"] == 2.5 and job["gpu"]["min_gpu_ram_gb"] == 79
    assert job["gpu"]["min_inet_down_mbps"] == 2000 and job["download_gb"] == 100   # never rank offers on $/h alone

    h = hostsfile.get("h1")          # merged from runs/_rentals/hosts.yaml
    assert (h.ssh["host"], h.ssh["port"], h.owner, h.status) == ("ssh2.vast.ai", 25262, "claude-bench", "ok")
    assert "rented" in hostsfile.load()   # the main hosts file is still read

    assert cli.main(["hosts", "release", "h1", "--execute"]) == 0
    assert any("touch /root/STOP" in c[2] for c in fake.calls if c[1] == "h1")
    rec = json.loads((paths.rentals_dir() / "h1" / "rental.json").read_text())
    assert (rec["status"], rec["cost_usd"]) == ("released", 0.52)
    assert "h1" not in hostsfile.load()


def test_release_falls_back_to_interrupting_the_runner(monkeypatch, root, fake):
    setup(monkeypatch, root, fake)
    assert cli.main(["hosts", "hold", "nvidia-h100-80gb-hbm3", "--hours", "1", "--name", "h1", "--min-gpu-ram-gb", "79", "--execute"]) == 0
    fake.responder = lambda host, script: (255, "", "ssh: connect refused")
    interrupted = []

    def interrupt(pid):           # stands in for SIGINT: runara-bench's finally destroys and logs it
        interrupted.append(pid)
        log = paths.rentals_dir() / "h1" / "runara-bench.log"
        log.write_text(log.read_text() + "KeyboardInterrupt\ndestroyed instance 65007671 (finally); cost $1.47\n")
        return True

    monkeypatch.setattr(H, "_interrupt", interrupt)
    assert cli.main(["hosts", "release", "h1", "--execute"]) == 0
    assert interrupted == [4242]
    assert json.loads((paths.rentals_dir() / "h1" / "rental.json").read_text())["cost_usd"] == 1.47
    assert "h1" not in hostsfile.load()


def test_hold_records_the_instance_and_runs_unbuffered(monkeypatch, root, fake):
    seen = {}

    class Starting(FakeProc):
        def __init__(self, cmd, cwd, stdout, **kw):
            seen.update(kw)
            self.pid, self.returncode = 4242, None
            stdout.write(READY_LOG.split("ssh ready")[0])   # created, ssh not ready yet
            stdout.flush()

    setup(monkeypatch, root, fake)
    monkeypatch.setattr(H.subprocess, "Popen", lambda cmd, **kw: Starting(cmd, **kw))
    interrupted = []
    monkeypatch.setattr(H, "_interrupt", lambda pid: interrupted.append(pid) or True)
    assert cli.main(["hosts", "hold", "nvidia-h100-80gb-hbm3", "--hours", "1", "--name", "h1", "--min-gpu-ram-gb", "79",
                     "--wait-min", "0.001", "--execute"]) == 1
    assert seen["env"]["PYTHONUNBUFFERED"] == "1"
    rec = json.loads((paths.rentals_dir() / "h1" / "rental.json").read_text())
    assert (rec["instance_id"], rec["status"]) == (65007671, "abandoned")
    assert interrupted == [4242]                 # a box hold gave up on is ended, not left to bill


def test_hold_needs_a_memory_floor_and_known_card(root, capsys):
    assert cli.main(["hosts", "hold", "amd-mi355x", "--hours", "1", "--min-gpu-ram-gb", "200"]) == 1
    assert "no Vast gpu_name" in capsys.readouterr().err


def test_adopt_then_release_confirms_destroy_from_the_ledger(monkeypatch, root, fake):
    setup(monkeypatch, root, fake)
    ledger = root / "ledger" / "ledger.jsonl"
    ledger.parent.mkdir()
    ledger.write_text('{"event": "create", "instance_id": 65022431}\n')
    assert cli.main(["hosts", "adopt", "65022431", "--name", "a1", "--card", "nvidia-h100-80gb-hbm3", "--pid", "68899",
                     "--ssh-host", "ssh9.vast.ai", "--ssh-port", "19982", "--execute"]) == 0
    assert hostsfile.get("a1").ssh["port"] == 19982

    def responder(host, script):      # the other runner destroys it after STOP; only the ledger says so
        ledger.write_text(ledger.read_text() + '{"event": "destroy", "instance_id": 65022431, "cost": 3.1}\n')
        return 0, "RUNARA_STATE=released\n", ""

    fake.responder = responder
    assert cli.main(["hosts", "release", "a1", "--execute"]) == 0
    assert json.loads((paths.rentals_dir() / "a1" / "rental.json").read_text())["cost_usd"] == 3.1
    assert "a1" not in hostsfile.load()


def _orphan(name: str, pid: int, log_text: str, status: str = "starting") -> None:
    d = paths.rentals_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "runara-bench.log"
    log.write_text(log_text)
    (d / "rental.json").write_text(json.dumps({"name": name, "card": "nvidia-rtx-pro-6000-blackwell-server-edition",
                                               "pid": pid, "max_hours": 3.0, "started": 1_000.0, "log": str(log),
                                               "status": status}))


def test_list_registers_a_live_hold_whose_caller_exited(root, capsys):
    import os
    _orphan("orphan-live", os.getpid(), "[start] x: instance 65014879 1xRTX\nssh ready via proxy ssh6.vast.ai:35838 after 48 s\n")
    assert cli.main(["hosts", "list"]) == 0
    assert "orphan-live" in capsys.readouterr().out
    entry = next(e for e in hostsfile.read_entries(paths.rentals_hosts_file()) if e["name"] == "orphan-live")
    assert entry["ssh"]["port"] == 35838 and entry["status"] == "ok"
    rec = json.loads((paths.rentals_dir() / "orphan-live" / "rental.json").read_text())
    assert rec["status"] == "held" and rec["instance_id"] == 65014879 and rec["reconciled"] is True


def test_list_leaves_a_dead_runner_alone(root, capsys):
    _orphan("orphan-dead", 999_999_999, "ssh ready via proxy ssh6.vast.ai:35838 after 48 s\n")
    assert cli.main(["hosts", "list"]) == 0
    assert "orphan-dead" not in capsys.readouterr().out
    assert not paths.rentals_hosts_file().exists() or "orphan-dead" not in paths.rentals_hosts_file().read_text()


def test_list_does_not_register_a_hold_that_never_reached_ssh(root, capsys):
    import os
    _orphan("orphan-nossh", os.getpid(), "[start] x: instance 65010878\nerror: No such container\n")
    assert cli.main(["hosts", "list"]) == 0
    assert "orphan-nossh" not in capsys.readouterr().out


def test_hold_loop_does_not_count_itself_as_busy():
    import re
    busy = re.compile(H.BUSY)
    assert not busy.search(H.HOLD_RUN)                       # its own command line never refreshes the lease
    for cmd in ("python -m vllm.entrypoints.openai.api_server", "python -m sglang.launch_server", "hf download Qwen/Qwen3-32B",
                "python /root/onboard/tools/ladder.py --spec s.json"):
        assert busy.search(cmd), cmd
    assert f"-gt {H.IDLE_MIN * 60}" in H.HOLD_RUN


def test_remote_run_touches_the_lease_on_held_hosts(root, fake):
    from amo import remote
    remote.run("rented", "echo hi")
    assert fake.calls[-1][2].startswith("touch /root/LEASE")


def test_a_rental_its_runner_destroyed_frees_the_name(monkeypatch, root, fake):
    """--hours ran out: runara-bench destroyed the box itself. The stale entry must not block the next hold."""
    setup(monkeypatch, root, fake)
    args = ["hosts", "hold", "nvidia-h100-80gb-hbm3", "--hours", "3", "--name", "h1", "--min-gpu-ram-gb", "79", "--execute"]
    assert cli.main(args) == 0
    log = paths.rentals_dir() / "h1" / "runara-bench.log"
    log.write_text(log.read_text() + "deadline reached (3 h): collecting what exists, then destroying\n" + END_LOG)
    assert cli.main(args) == 0                                   # re-rented under the same name
    rec = json.loads((paths.rentals_dir() / "h1" / "rental.json").read_text())
    assert rec["status"] in ("held", "starting") and "h1" in hostsfile.load()


def test_list_unregisters_a_rental_its_runner_destroyed(monkeypatch, root, fake, capsys):
    setup(monkeypatch, root, fake)
    assert cli.main(["hosts", "hold", "nvidia-h100-80gb-hbm3", "--hours", "3", "--name", "h1", "--min-gpu-ram-gb", "79", "--execute"]) == 0
    log = paths.rentals_dir() / "h1" / "runara-bench.log"
    log.write_text(log.read_text() + END_LOG)
    capsys.readouterr()
    assert cli.main(["hosts", "list"]) == 0
    assert "unregistered rental(s) their runner already destroyed: h1" in capsys.readouterr().out
    assert "h1" not in hostsfile.load()
    rec = json.loads((paths.rentals_dir() / "h1" / "rental.json").read_text())
    assert (rec["status"], rec["cost_usd"]) == ("ended", 0.52)
