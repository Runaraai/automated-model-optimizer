"""hosts list | hosts check <name> | hosts rent <card>.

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
wrapper, and must be removed when the runner destroys it. Live renting from this repo is not enabled yet
(--execute is refused) because another job holds the single rental slot.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import hostsfile, paths, remote
from . import fail, out

RUNARA_BENCH = Path(os.environ.get("RUNARA_BENCH_DIR", Path.home() / "runara-bench"))

# card id -> Vast gpu_name as runara-bench searches it (only names seen working in runara-bench jobs)
VAST_GPU = {
    "nvidia-h100-80gb-hbm3": "H100 SXM",
    "nvidia-b200": "B200",
    "nvidia-a100-sxm4-80gb": "A100 SXM4",
}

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
    c.add_argument("--i-own-this-check", action="store_true", dest="own_check",
                   help="allow probing a host marked owner: user (read-only commands only)")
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


def cmd_list(args) -> int:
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
    if host.is_users_box and not args.own_check:
        return fail(args, f"refused: {host.name} is owner: user (someone's own billed box). "
                          f"Pass --i-own-this-check only with the owner's permission.", rc=2)
    script = PROBE.replace("{workdir}", shlex.quote(host.workdir)).replace("{hf_cache}", shlex.quote(host.hf_cache))
    if not args.execute:
        print(f"# DRY RUN: would run on {host.name} ({'local' if host.is_local else host.ssh_target()}):")
        print(script)
        return 0
    res = remote.run(host, script, timeout_s=args.timeout, allow_users_box=args.own_check)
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
