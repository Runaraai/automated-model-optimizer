"""hosts list | hosts check <name> | hosts rent <card> | hosts hold <card> | hosts release <name>.

`check` contacts the host over ssh and probes GPUs, disk and the container runtime. It refuses a host marked
`owner: user` (someone's own billed box) unless --i-own-this-check is given.

`rent` does not talk to Vast itself: it writes a runara-bench job spec and runs `python -m runara_bench run`
in DRY RUN (offer + worst-case cost). runara-bench owns the guardrails (label claude-bench, $300 total, $200
credit floor, one instance at a time, destroy in `finally`).

How a rented card becomes a host: runara-bench destroys its instance when the job ends, so a rented box is not
a long-lived host entry. The GPU stages for one model on a rented card are packaged as ONE runara-bench job
(bootstrap = `env create` + `hf download` scripts, run = launch/tune/bench scripts, expected_results = the
runs/ folders), and the results are pulled back by the runner's rsync. While such a job runs, the runner's
instance id and ssh address can be written to hosts.yaml as `owner: claude-bench, status: ok` by the job
wrapper, and must be removed when the runner destroys it. `rent` itself stays a dry run.

`hold` is how a rented card becomes a host for a whole measure lane: it starts a detached runara-bench job whose
run step waits for /root/STOP, waits until ssh is ready, and adds the box to runs/_rentals/hosts.yaml
(owner: claude-bench, status: ok) so env/download/launch/tune/bench/quality can address it by name. `release`
touches /root/STOP; runara-bench then destroys the instance in its `finally` and closes the ledger line. If
release never happens, runara-bench's own deadline (max_hours) and watchdog still destroy it.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .. import hostsfile, paths, remote
from . import fail, out

RUNARA_BENCH = Path(os.environ.get("RUNARA_BENCH_DIR", Path.home() / "runara-bench"))

# card id -> Vast gpu_name as runara-bench searches it (only names seen working in runara-bench jobs)
VAST_GPU = {
    "nvidia-h100-80gb-hbm3": "H100 SXM",
    "nvidia-b200": "B200",
    "nvidia-a100-sxm4-80gb": "A100 SXM4",
    "nvidia-rtx-pro-6000-blackwell-server-edition": "RTX PRO 6000 S",
}

# the held job's run step: idle until released (touch /root/STOP) or runara-bench's deadline
# The held job's run step: idle until released (touch /root/STOP), or until the box has been idle for IDLE_MIN:
# no amo command touched /root/LEASE (remote.run does on every call) and no engine, download, env or bench
# process is running. Then the job ends and runara-bench destroys the box: a forgotten hold costs at most
# IDLE_MIN of idle time, never its whole max_hours.
IDLE_MIN = 45
# each word bracketed ([v]llm) so the pattern does not match the hold loop's own command line
BUSY = "[v]llm|[s]glang|[t]rtllm|[l]adder.py|[s]erver_probe|[h]f download|[h]uggingface|[u]v pip|[p]ip install|[r]sync"
HOLD_RUN = ("bash -c 'touch /root/HOLDING /root/LEASE; while [ ! -f /root/STOP ]; do "
            f"if pgrep -f \"{BUSY}\" >/dev/null; then touch /root/LEASE; fi; "
            f"if [ $(( $(date +%s) - $(stat -c %Y /root/LEASE) )) -gt {IDLE_MIN * 60} ]; then echo idle-release; break; fi; "
            "sleep 30; done; echo released'")
SSH_READY = re.compile(r"ssh ready via (\S+) ([\w.\-]+):(\d+)")
INSTANCE = re.compile(r"instance (\d+)")
RUN_END = re.compile(r"^run \S+: (\w+); ([\d.]+) h, \$([\d.]+)", re.M)
DESTROYED = re.compile(r"^destroyed instance \d+ \(\w+\); cost \$([\d.]+)", re.M)

PROBE = r"""
set +e
echo "== whoami: $(whoami)@$(hostname)"
if command -v nvidia-smi >/dev/null; then echo "== vendor: nvidia"; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader;
elif command -v amd-smi >/dev/null; then echo "== vendor: amd"; amd-smi static --asic --vram 2>/dev/null | head -40;
elif command -v rocm-smi >/dev/null; then echo "== vendor: amd"; rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -40;
elif command -v neuron-ls >/dev/null; then echo "== vendor: aws"; neuron-ls 2>/dev/null | head -30;
else echo "== vendor: none"; fi
for d in {workdir} {hf_cache}; do mkdir -p "$d" 2>/dev/null; echo "== disk $d: $(df -Pk "$d" 2>/dev/null | awk 'NR==2{{print $4}}') KiB free"; done
for r in docker podman; do command -v $r >/dev/null && echo "== runtime: $r $($r --version 2>/dev/null | head -1)"; done
command -v uv >/dev/null && echo "== uv: $(uv --version)"
echo "== python: $(python3 --version 2>&1)"
echo RUNARA_STATE=probed
"""


def register(sub):
    p = sub.add_parser("hosts", help="hosts in hosts/hosts.yaml")
    hs = p.add_subparsers(dest="hosts_cmd", required=True)
    ls = hs.add_parser("list", help="list hosts (no network)")
    ls.set_defaults(fn=cmd_list)
    c = hs.add_parser("check", help="ssh reachability, GPU probe, disk and container runtime")
    c.add_argument("name")
    c.add_argument("--allow-users-box", action="store_true",
                   help="allow probing a host marked owner: user (read-only commands only); "
                        "the same flag every other verb uses for this")
    c.add_argument("--timeout", type=float, default=60)
    c.set_defaults(fn=cmd_check)
    r = hs.add_parser("rent", help="plan a runara-bench rental for a card (dry run only)")
    r.add_argument("card")
    r.add_argument("--hours", type=float, required=True)
    r.add_argument("--num-gpus", type=int, default=1)
    r.add_argument("--gpu-name", help="Vast gpu_name override (default from the card)")
    r.add_argument("--disk-gb", type=int, default=200)
    r.add_argument("--min-gpu-ram-gb", type=int, default=None)
    r.set_defaults(fn=cmd_rent)
    h = hs.add_parser("hold", help="rent a card through runara-bench and keep it up as a host until `hosts release`")
    h.add_argument("card")
    h.add_argument("--hours", type=float, required=True, help="max_hours: runara-bench destroys the box by then")
    h.add_argument("--name", help="host name (default rent-<card>-<time>)")
    h.add_argument("--num-gpus", type=int, default=1)
    h.add_argument("--gpu-name", help="Vast gpu_name override (default from the card)")
    h.add_argument("--disk-gb", type=int, default=200)
    h.add_argument("--min-gpu-ram-gb", type=int, required=True, help="per-GPU memory floor (e.g. 79 for H100 80GB)")
    h.add_argument("--image", help="container image (default: runara-bench's)")
    h.add_argument("--min-inet-down-mbps", type=float, default=2000,
                   help="download bandwidth floor: a 71.8 Mb/s H100 took 80+ min for a 65 GB checkpoint")
    h.add_argument("--download-gb", type=float, default=100,
                   help="what will be downloaded (weights + envs), so runara-bench ranks offers by total time, not $/h alone")
    h.add_argument("--min-reliability", type=float, default=0.97, help="Vast reliability floor (runara-bench's own default 0.98 often matches no H100)")
    h.add_argument("--wait-min", type=float, default=30, help="how long to wait for ssh before giving up")
    h.set_defaults(fn=cmd_hold)
    ad = hs.add_parser("adopt", help="register an already-running runara-bench hold job (STOP-file run step) as a host")
    ad.add_argument("instance_id", type=int)
    ad.add_argument("--name", required=True)
    ad.add_argument("--card", required=True)
    ad.add_argument("--pid", type=int, required=True, help="the local runara-bench process holding it")
    ad.add_argument("--ssh-host", required=True)
    ad.add_argument("--ssh-port", type=int, required=True)
    ad.set_defaults(fn=cmd_adopt)
    rl = hs.add_parser("release", help="end a held rental: runara-bench destroys it and closes the ledger line")
    rl.add_argument("name")
    rl.add_argument("--wait-min", type=float, default=10)
    rl.set_defaults(fn=cmd_release)


def cmd_list(args) -> int:
    restored = _reconcile_rentals()
    ended = _reap_ended_rentals()
    if ended and not args.json:
        print(f"# unregistered rental(s) their runner already destroyed: {', '.join(ended)}")
    if restored and not args.json:
        print(f"# registered held rental(s) whose hold call had exited: {', '.join(restored)}")
    hosts = hostsfile.load()
    rows = [{"name": h.name, "provider": h.provider, "vendor": h.vendor, "card": h.card, "gpus": h.gpus,
             "owner": h.owner, "status": h.status,
             "ssh": None if h.is_local else f"{h.ssh.get('user')}@{h.ssh.get('host')}:{h.ssh.get('port')}"} for h in hosts.values()]
    if not args.json:
        for r in rows:
            print(f"{r['name']:22s} {r['owner']:12s} {r['status']:10s} {str(r['card']):46s} x{r['gpus']:<3} {r['ssh'] or ''}")
        return 0
    return out(args, f"{len(rows)} hosts", rows)


def parse_probe(stdout: str) -> dict:
    info: dict = {"gpus": [], "disk_free_kib": {}, "runtimes": [], "vendor": None}
    section = None
    for ln in stdout.splitlines():
        if ln.startswith("== vendor:"):
            info["vendor"] = ln.split(":", 1)[1].strip()
            section = "gpu"
        elif ln.startswith("== disk "):
            path, _, rest = ln[len("== disk "):].partition(":")
            try:
                info["disk_free_kib"][path.strip()] = int(rest.split()[0])
            except (ValueError, IndexError):
                info["disk_free_kib"][path.strip()] = None
            section = None
        elif ln.startswith("== runtime:"):
            info["runtimes"].append(ln.split(":", 1)[1].strip())
        elif ln.startswith("== whoami:"):
            info["whoami"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("== uv:") or ln.startswith("== python:"):
            k, _, v = ln[3:].partition(":")
            info[k.strip()] = v.strip()
        elif ln.startswith("RUNARA_STATE="):
            section = None
        elif section == "gpu" and ln.strip():
            info["gpus"].append(ln.strip())
    return info


def cmd_check(args) -> int:
    host = hostsfile.get(args.name)
    if host.is_users_box and not args.allow_users_box:
        return fail(args, f"refused: {host.name} is owner: user (someone's own billed box). "
                          f"Pass --allow-users-box only with the owner's permission.", rc=2)
    script = PROBE.replace("{workdir}", shlex.quote(host.workdir)).replace("{hf_cache}", shlex.quote(host.hf_cache))
    if not args.execute:
        print(f"# DRY RUN: would run on {host.name} ({'local' if host.is_local else host.ssh_target()}):")
        print(script)
        return 0
    res = remote.run(host, script, timeout_s=args.timeout, allow_users_box=args.allow_users_box)
    info = parse_probe(res.stdout)
    rec = {"host": host.name, "reachable": res.state == "probed", "rc": res.rc, "duration_s": round(res.duration_s, 2),
           "probe": info, "stderr_tail": res.stderr[-400:]}
    paths.write_json(paths.hosts_run_dir() / f"{host.name}.json", rec)
    line = (f"{host.name}: {'reachable' if rec['reachable'] else 'NOT reachable'}, vendor {info['vendor']}, "
            f"{len(info['gpus'])} GPU line(s), runtimes {info['runtimes'] or 'none'}")
    return out(args, line, rec, rc=0 if rec["reachable"] else 1)


def rent_job(card: str, hours: float, num_gpus: int, gpu_name: str, disk_gb: int, min_gpu_ram_gb: int | None) -> dict:
    job = {"name": f"onboard-{card}"[:60].replace("_", "-"), "gpu": {"gpu_name": gpu_name, "num_gpus": num_gpus, "verified": True},
           "disk_gb": disk_gb, "max_hours": hours, "expected_run_hours": hours,
           "run": ["echo 'placeholder: the onboard GPU stages for one model go here'"]}
    if min_gpu_ram_gb:
        job["gpu"]["min_gpu_ram_gb"] = min_gpu_ram_gb
    return job


def cmd_rent(args) -> int:
    gpu_name = args.gpu_name or VAST_GPU.get(args.card)
    if not gpu_name:
        return fail(args, f"no Vast gpu_name known for {args.card}; pass --gpu-name (known: {VAST_GPU})")
    if args.execute:
        return fail(args, "refused: live renting from automated-model_optimizer is not enabled yet (another job holds the single "
                          "runara-bench slot). Use runara-bench directly, or package the GPU stages as one runara-bench job.", rc=2)
    job = rent_job(args.card, args.hours, args.num_gpus, gpu_name, args.disk_gb, args.min_gpu_ram_gb)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(job, fh)
        job_path = fh.name
    cmd = [sys.executable, "-m", "runara_bench", "run", "--job", job_path]   # no --execute: dry run
    print("# runara-bench dry run:", " ".join(shlex.quote(c) for c in cmd))
    if not RUNARA_BENCH.exists():
        return fail(args, f"runara-bench not found at {RUNARA_BENCH} (set RUNARA_BENCH_DIR)")
    try:
        res = subprocess.run(cmd, cwd=RUNARA_BENCH, capture_output=True, text=True, timeout=180)
    finally:
        os.unlink(job_path)
    print(res.stdout[-3000:])
    if res.returncode:
        print(res.stderr[-1500:], file=sys.stderr)
    return out(args, f"rent {args.card}: runara-bench dry run exit {res.returncode}", {"job": job, "rc": res.returncode}, rc=res.returncode)


def _rental_dir(name: str) -> Path:
    return paths.rentals_dir() / name


def _hold_job(args, gpu_name: str, name: str) -> dict:
    job = rent_job(args.card, args.hours, args.num_gpus, gpu_name, args.disk_gb, args.min_gpu_ram_gb)
    job.update({"name": f"amo-hold-{name}"[:60], "run": [HOLD_RUN], "ssh_wait_min": 20})
    job["gpu"]["min_reliability"] = args.min_reliability
    job["gpu"]["min_inet_down_mbps"] = args.min_inet_down_mbps
    job["download_gb"] = args.download_gb
    if args.image:
        job["image"] = args.image
    return job


def _rental_entry(name: str, card: str, gpus: int, host: str, port: int, instance_id, expires: float) -> dict:
    return {
        "name": name, "provider": "vast", "vendor": "nvidia", "card": card, "gpus": gpus,
        "ssh": {"host": host, "port": port, "user": "root", "key_path": "~/.ssh/id_ed25519_vastai"},
        "workdir": "/root/onboard", "hf_cache": "/root/hf", "docker": False, "container_runtime": "none",
        "owner": "claude-bench", "status": "ok",
        "notes": f"held runara-bench instance {instance_id}; destroyed by `hosts release {name}` or at "
                 f"{time.strftime('%H:%M UTC', time.gmtime(expires))}"}


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _reconcile_rentals() -> list[str]:
    """Register holds that reached ssh but whose `hosts hold` caller exited before writing the host entry.

    The runner is detached and keeps the box up on its own, so a dead caller used to leave a live rental that no
    host entry pointed at (it then looked abandoned and got reaped). This only reads each hold's log and checks the
    runner pid; it never signals, destroys or changes the box."""
    restored = []
    for d in sorted(paths.rentals_dir().iterdir()):
        f = d / "rental.json"
        if not f.is_file():
            continue
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        if rec.get("status") not in ("starting", "abandoned"):
            continue
        log = Path(rec.get("log", ""))
        if not log.is_file():
            continue
        text = log.read_text(errors="replace")
        m = SSH_READY.search(text)
        if not m or not _alive(rec.get("pid")):
            continue
        inst = INSTANCE.search(text)
        name = rec.get("name") or d.name
        rec.update(status="held", ssh_host=m.group(2), ssh_port=int(m.group(3)), reconciled=True,
                   expires=rec.get("started", time.time()) + float(rec.get("max_hours") or 0) * 3600)
        if inst and not rec.get("instance_id"):
            rec["instance_id"] = int(inst.group(1))
        f.write_text(json.dumps(rec, indent=1))
        _set_rental_host(name, _rental_entry(name, rec.get("card", ""), rec.get("gpus", 1), m.group(2), int(m.group(3)),
                                             rec.get("instance_id"), rec["expires"]))
        restored.append(name)
    return restored


def _reap_ended_rentals() -> list[str]:
    """Unregister held rentals whose runner already ended the box (deadline, idle lease, STOP from elsewhere).

    A hold that hits --hours is destroyed by runara-bench's own deadline; nothing called `hosts release`, so the
    host entry stayed and the next `hosts hold` with that name was refused while every stage ran against a dead
    box. Evidence that it ended: the log's run/destroy line, or a destroy in the ledger. Never touches a live box."""
    ended = []
    for d in sorted(paths.rentals_dir().iterdir()):
        f = d / "rental.json"
        if not f.is_file():
            continue
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        if rec.get("status") not in ("held", "starting"):
            continue
        log = Path(rec.get("log", ""))
        text = log.read_text(errors="replace") if log.is_file() else ""
        m = RUN_END.search(text) or DESTROYED.search(text)
        cost = float(m.group(3) if m and m.re is RUN_END else m.group(1)) if m else _ledger_destroy_cost(rec.get("instance_id"))
        if cost is None:
            continue
        name = rec.get("name") or d.name
        rec.update(status="ended", cost_usd=cost, ended_by="runner (deadline or idle lease), not `hosts release`")
        f.write_text(json.dumps(rec, indent=1))
        _set_rental_host(name, None)
        ended.append(name)
    return ended


def _set_rental_host(name: str, entry: dict | None) -> None:
    f = paths.rentals_hosts_file()
    entries = [e for e in hostsfile.read_entries(f) if e.get("name") != name]
    if entry:
        entries.append(entry)
    hostsfile.write_entries(f, entries, "# Held rentals (amo hosts hold/release). Do not edit by hand.\n")


def cmd_hold(args) -> int:
    gpu_name = args.gpu_name or VAST_GPU.get(args.card)
    if not gpu_name:
        return fail(args, f"no Vast gpu_name known for {args.card}; pass --gpu-name (known: {VAST_GPU})")
    if not RUNARA_BENCH.exists():
        return fail(args, f"runara-bench not found at {RUNARA_BENCH} (set RUNARA_BENCH_DIR)")
    name = args.name or f"rent-{args.card.split('-')[1]}-{time.strftime('%H%M%S')}"
    _reap_ended_rentals()
    if name in hostsfile.load():
        return fail(args, f"host {name!r} already exists; release it or pick another --name")
    d = _rental_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    job = _hold_job(args, gpu_name, name)
    (d / "job.json").write_text(json.dumps(job, indent=1))
    cmd = [sys.executable, "-m", "runara_bench", "run", "--job", str(d / "job.json")]
    if not args.execute:
        print("# DRY RUN: would start, detached:", " ".join(shlex.quote(c) for c in cmd + ["--execute"]))
        res = subprocess.run(cmd, cwd=RUNARA_BENCH, capture_output=True, text=True, timeout=180)
        print(res.stdout[-3000:])
        return out(args, f"hold {args.card} as {name}: runara-bench dry run exit {res.returncode}",
                   {"name": name, "job": job, "rc": res.returncode}, rc=res.returncode)
    log = d / "runara-bench.log"
    with open(log, "w") as fh:   # detached: the rental outlives this command; runara-bench's deadline still bounds it
        # unbuffered, or the "ssh ready" line sits in runara-bench's stdout buffer and hold never sees it
        proc = subprocess.Popen(cmd + ["--execute"], cwd=RUNARA_BENCH, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    rec = {"name": name, "card": args.card, "gpus": args.num_gpus, "pid": proc.pid, "max_hours": args.hours,
           "started": time.time(), "log": str(log), "status": "starting"}
    (d / "rental.json").write_text(json.dumps(rec, indent=1))
    end = time.time() + args.wait_min * 60
    while time.time() < end:
        text = log.read_text()
        inst = INSTANCE.search(text)
        if inst and not rec.get("instance_id"):   # recorded as soon as it exists, so release can always find it
            rec["instance_id"] = int(inst.group(1))
            (d / "rental.json").write_text(json.dumps(rec, indent=1))
        m = SSH_READY.search(text)
        if m:
            rec.update(status="held", ssh_host=m.group(2), ssh_port=int(m.group(3)),
                       expires=rec["started"] + args.hours * 3600)
            (d / "rental.json").write_text(json.dumps(rec, indent=1))
            _set_rental_host(name, _rental_entry(name, args.card, args.num_gpus, m.group(2), int(m.group(3)),
                                                 rec["instance_id"], rec["expires"]))
            return out(args, f"{name}: held, instance {rec['instance_id']}, ssh {m.group(2)}:{m.group(3)}, "
                             f"release with `amo hosts release {name} --execute` (deadline {args.hours:g} h)", rec)
        if proc.poll() is not None:
            rec["status"] = "failed"
            (d / "rental.json").write_text(json.dumps(rec, indent=1))
            return fail(args, f"{name}: runara-bench exited (rc {proc.returncode}) before ssh was ready:\n{text[-1500:]}", rec)
        time.sleep(10)
    # nobody can use a box hold gave up on: end it now rather than let it bill to its deadline
    _interrupt(proc.pid)
    rec["status"] = "abandoned"
    (d / "rental.json").write_text(json.dumps(rec, indent=1))
    return fail(args, f"{name}: ssh not ready after {args.wait_min:g} min; interrupted runara-bench (pid {proc.pid}) so it destroys "
                      f"instance {rec.get('instance_id')}. Log: {log}", rec)


def cmd_release(args) -> int:
    d = _rental_dir(args.name)
    if not (d / "rental.json").exists():
        return fail(args, f"{args.name}: no held rental under {d}")
    rec = json.loads((d / "rental.json").read_text())
    log = Path(rec["log"])
    if not args.execute:
        return out(args, f"# DRY RUN: would touch /root/STOP on {args.name} (instance {rec.get('instance_id')}) and wait for runara-bench "
                         f"to destroy it", rec)
    released = False
    if args.name in hostsfile.load():
        res = remote.run(hostsfile.get(args.name), "touch /root/STOP && echo RUNARA_STATE=released", timeout_s=60)
        released = res.state == "released"
    if not released:
        # never became a host, or ssh failed: interrupt the runara-bench process; its `finally` destroys the instance
        if not _interrupt(rec.get("pid")):
            if (log.exists() and RUN_END.search(log.read_text())) or _ledger_destroy_cost(rec.get("instance_id")) is not None:
                _set_rental_host(args.name, None)
                return out(args, f"{args.name}: already ended", rec)
            return fail(args, f"{args.name}: could not reach the box and runara-bench (pid {rec.get('pid')}) is not running. Check "
                              f"instance {rec.get('instance_id')} with `python -m runara_bench status` in {RUNARA_BENCH}.", rec)
    end = time.time() + args.wait_min * 60
    while time.time() < end:
        text = log.read_text() if log.exists() else ""
        m = RUN_END.search(text) or DESTROYED.search(text)
        cost = float(m.group(m.lastindex)) if m else _ledger_destroy_cost(rec.get("instance_id"))
        if cost is not None:
            rec.update(status="released", cost_usd=cost)
            (d / "rental.json").write_text(json.dumps(rec, indent=1))
            _set_rental_host(args.name, None)
            return out(args, f"{args.name}: destroyed, ${rec['cost_usd']:.2f}", rec)
        time.sleep(10)
    return fail(args, f"{args.name}: released but runara-bench has not reported the destroy after {args.wait_min:g} min; check {log}", rec)


def _interrupt(pid) -> bool:
    """SIGINT the detached runara-bench process (KeyboardInterrupt -> its finally destroys the instance)."""
    import signal
    if not pid:
        return False
    try:
        os.kill(int(pid), signal.SIGINT)
        return True
    except ProcessLookupError:
        return False


def _ledger_destroy_cost(instance_id) -> float | None:
    """Cost of the first destroy line for this instance in runara-bench's ledger, or None if it is not destroyed yet."""
    f = RUNARA_BENCH / "ledger" / "ledger.jsonl"
    if not instance_id or not f.exists():
        return None
    for line in f.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("event") == "destroy" and d.get("instance_id") == int(instance_id):
            return float(d.get("cost") or 0)
    return None


def cmd_adopt(args) -> int:
    if args.name in hostsfile.load():
        return fail(args, f"host {args.name!r} already exists")
    d = _rental_dir(args.name)
    rec = {"name": args.name, "card": args.card, "pid": args.pid, "instance_id": args.instance_id, "status": "held", "adopted": True,
           "started": time.time(), "log": str(d / "runara-bench.log"), "ssh_host": args.ssh_host, "ssh_port": args.ssh_port}
    if not args.execute:
        return out(args, f"# DRY RUN: would register instance {args.instance_id} as host {args.name}", rec)
    d.mkdir(parents=True, exist_ok=True)
    (d / "rental.json").write_text(json.dumps(rec, indent=1))
    _set_rental_host(args.name, {
        "name": args.name, "provider": "vast", "vendor": "nvidia", "card": args.card, "gpus": 1,
        "ssh": {"host": args.ssh_host, "port": args.ssh_port, "user": "root", "key_path": "~/.ssh/id_ed25519_vastai"},
        "workdir": "/root/onboard", "hf_cache": "/root/hf", "docker": False, "container_runtime": "none",
        "owner": "claude-bench", "status": "ok", "notes": f"adopted runara-bench hold instance {args.instance_id} (pid {args.pid})"})
    return out(args, f"{args.name}: adopted instance {args.instance_id}; release with `amo hosts release {args.name} --execute`", rec)
