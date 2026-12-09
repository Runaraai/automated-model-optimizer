"""hf resolve <repo> | hf download <repo> --host H.

resolve: read-only Hub metadata -> runs/<batch>/<slug>/hf.json (pinned sha, files and sizes, gating, licence,
trust_remote_code, precision from config.json). A gated repo our token cannot read -> state `blocked`.

download: runs ON THE HOST (never pulls 100s of GB to the laptop). HF_HUB_DISABLE_XET=1, 16 workers, the pinned
revision, allow-patterns from resolve, resume (snapshot_download skips complete files), a disk check first
(refuses when free < 1.1 x size), then a sha256 manifest of the safetensors and download.json with bytes,
seconds and GB/s.

The token: for a remote host it is streamed over ssh STDIN into a 0600 file under the host's workdir
(umask 077), the script does `export HF_TOKEN="$(cat file)"` and a trap deletes the file on exit. It is never on
a command line, in the script text, in a log or in download.json. For `local` it goes in the child's env.
"""
from __future__ import annotations

import json
import shlex

from .. import hf_api, hostsfile, paths, remote, secrets
from . import fail, out


def register(sub):
    p = sub.add_parser("hf", help="Hugging Face: resolve metadata, download on a host")
    hs = p.add_subparsers(dest="hf_cmd", required=True)
    r = hs.add_parser("resolve", help="pin the revision and list files/sizes (read-only)")
    r.add_argument("repo")
    r.add_argument("--revision", help="branch, tag or sha (default: main, pinned to its sha)")
    r.add_argument("--out", help="write here instead of runs/<batch>/<slug>/hf.json")
    r.set_defaults(fn=cmd_resolve)
    d = hs.add_parser("download", help="download a resolved checkpoint ON the host")
    d.add_argument("repo")
    d.add_argument("--host", required=True)
    d.add_argument("--revision", help="sha; default: the one in hf.json, else resolve now")
    d.add_argument("--precision", help="label recorded with the download (the repo decides the actual format)")
    d.add_argument("--allow-users-box", action="store_true", help="permit a host marked owner: user")
    d.add_argument("--timeout", type=float, default=6 * 3600)
    d.set_defaults(fn=cmd_download)


def _summary_only(rec: dict) -> dict:
    """hf.json keeps sizes, not the full sibling list of huge repos beyond the selected files."""
    return rec


def cmd_resolve(args) -> int:
    try:
        rec = hf_api.resolve(args.repo, args.revision)
    except hf_api.HFBlocked as e:
        rec = {"repo": args.repo, "status": "blocked", "reason": secrets.redact(str(e))}
        _write_resolve(args, rec)
        return out(args, f"{args.repo}: {rec['reason']}", rec, rc=3)
    except hf_api.HFError as e:
        return fail(args, secrets.redact(str(e)))
    rec["status"] = "ok"
    path = _write_resolve(args, rec)
    gb = rec["download_bytes"] / 1e9
    line = (f"{args.repo}@{rec['revision'][:12]}: {rec['weights_files']} safetensors, {gb:.1f} GB to download, "
            f"precision {rec['precision']}, trust_remote_code={rec['trust_remote_code']}, gated={rec['gated']}"
            + (f" -> {path}" if path else ""))
    return out(args, line, rec)


def target(batch: str, repo: str, kind: str) -> "paths.Path":
    """runs/<batch>/<model>/<kind>.json for a model's main repo, or <kind>-<precision>.json for a per-precision
    checkpoint the batch names under models[].checkpoints (written into the OWNING model's folder)."""
    from ..batch import owner_of_repo
    own = owner_of_repo(batch, repo)
    if own is None:
        return paths.model_dir(batch, repo) / f"{kind}.json"
    slug, prec = own
    return paths.model_dir(batch, slug) / (f"{kind}-{prec}.json" if prec else f"{kind}.json")


def _write_resolve(args, rec):
    if args.out:
        return paths.write_json(args.out, rec)
    if getattr(args, "batch", None):
        return paths.write_json(target(args.batch, args.repo, "hf"), rec)
    return None


TOKEN_PREAMBLE = r"""
umask 077
mkdir -p {workdir}
TOKF={workdir}/.hf_token.$$
trap 'rm -f "$TOKF"' EXIT
cat > "$TOKF"
if [ -s "$TOKF" ]; then export HF_TOKEN="$(cat "$TOKF")"; fi
rm -f "$TOKF"
"""

DOWNLOAD = r"""
set -euo pipefail
export HF_HUB_DISABLE_XET=1
DEST={dest}
NEED={need_bytes}
mkdir -p "$DEST"
FREE=$(( $(df -Pk "$DEST" | awk 'NR==2{{print $4}}') * 1024 ))
HAVE=$(du -sb "$DEST" 2>/dev/null | cut -f1 || echo 0)
if [ $(( FREE + HAVE )) -lt $NEED ]; then echo "free $FREE + present $HAVE < needed $NEED bytes"; echo RUNARA_STATE=refused-disk; exit 3; fi
PY=$(command -v python3)
if ! "$PY" -c 'import huggingface_hub' 2>/dev/null; then
  if command -v uv >/dev/null; then uv venv -q {workdir}/.hfvenv && uv pip install -q --python {workdir}/.hfvenv/bin/python huggingface_hub && PY={workdir}/.hfvenv/bin/python;
  else "$PY" -m pip install -q --user huggingface_hub; fi
fi
T0=$(date +%s.%N)
"$PY" - <<'PYEOF'
from huggingface_hub import snapshot_download
snapshot_download(repo_id={repo!r}, revision={revision!r}, local_dir={dest!r},
                  allow_patterns={patterns!r}, max_workers=16)
PYEOF
T1=$(date +%s.%N)
cd "$DEST"
ls *.safetensors >/dev/null 2>&1 && sha256sum *.safetensors > .onboard-sha256.txt || : > .onboard-sha256.txt
BYTES=$(find . -type f ! -name '.onboard-*' -printf '%s\n' | awk '{{s+=$1}} END {{print s+0}}')
echo "AMO_DOWNLOAD {{\"bytes\": $BYTES, \"t0\": $T0, \"t1\": $T1, \"dest\": \"$DEST\"}}"
cat .onboard-sha256.txt | sed 's/^/AMO_SHA /'
echo RUNARA_STATE=done
"""


def download_script(host, rec: dict) -> tuple[str, str]:
    """(script, dest). The script never contains the token."""
    dest = f"{host.hf_cache.rstrip('/')}/{rec['repo']}"
    need = int(rec["download_bytes"] * 1.1)
    body = DOWNLOAD.format(dest=shlex.quote(dest), need_bytes=need, workdir=shlex.quote(host.workdir),
                           repo=rec["repo"], revision=rec["revision"], patterns=rec["allow_patterns"])
    return body, dest


def parse_download(stdout: str) -> dict:
    res: dict = {"sha256": {}}
    for ln in stdout.splitlines():
        if ln.startswith("AMO_DOWNLOAD "):
            d = json.loads(ln[len("AMO_DOWNLOAD "):])
            secs = max(float(d["t1"]) - float(d["t0"]), 1e-9)
            res.update(bytes=int(d["bytes"]), seconds=round(secs, 2), gb_per_s=round(int(d["bytes"]) / secs / 1e9, 3),
                       dest=d["dest"])
        elif ln.startswith("AMO_SHA "):
            parts = ln[len("AMO_SHA "):].split()
            if len(parts) == 2:
                res["sha256"][parts[1]] = parts[0]
    return res


def cmd_download(args) -> int:
    host = hostsfile.get(args.host)
    if host.is_users_box and not args.allow_users_box:
        return fail(args, f"refused: {host.name} is owner: user; pass --allow-users-box only with the owner's permission", rc=2)
    hf_path = target(args.batch, args.repo, "hf") if getattr(args, "batch", None) else None
    rec = paths.read_json(hf_path) if hf_path and hf_path.exists() else None
    if rec is None or rec.get("status") != "ok" or (args.revision and rec.get("revision") != args.revision):
        try:
            rec = hf_api.resolve(args.repo, args.revision)
            rec["status"] = "ok"
        except hf_api.HFBlocked as e:
            return out(args, f"{args.repo}: {secrets.redact(str(e))}", {"status": "blocked"}, rc=3)
    script, dest = download_script(host, rec)
    token, source = secrets.hf_token()
    plan = {"host": host.name, "repo": rec["repo"], "revision": rec["revision"], "dest": dest,
            "download_bytes": rec["download_bytes"], "token_source": source,
            "token_delivery": "none" if not token else ("child env" if host.is_local else "ssh stdin -> 0600 file, deleted on exit")}
    if not args.execute:
        print(f"# DRY RUN: download {rec['repo']}@{rec['revision'][:12]} ({rec['download_bytes'] / 1e9:.1f} GB) "
              f"on {host.name} into {dest}; token: {plan['token_delivery']} (source {source})")
        print(script)
        return out(args, "dry run", plan) if args.json else 0
    if host.is_local:
        res = remote.run(host, script, timeout_s=args.timeout, allow_users_box=args.allow_users_box,
                         secret_env={"HF_TOKEN": token} if token else None)
    else:
        pre = TOKEN_PREAMBLE.format(workdir=shlex.quote(host.workdir))
        res = remote.run(host, pre + script, timeout_s=args.timeout, allow_users_box=args.allow_users_box,
                         stdin_text=(token + "\n") if token else "")
    stdout, stderr = secrets.redact(res.stdout, token), secrets.redact(res.stderr, token)
    parsed = parse_download(stdout)
    rec_out = {**plan, "precision_label": args.precision, "state": res.state, "rc": res.rc,
               "duration_s": round(res.duration_s, 2), **parsed,
               "stdout_tail": stdout[-1500:], "stderr_tail": stderr[-1500:]}
    if getattr(args, "batch", None):
        paths.write_json(target(args.batch, args.repo, "download"), rec_out)
    ok = res.state == "done" and res.rc == 0
    line = (f"{rec['repo']} on {host.name}: " + (f"{parsed.get('bytes', 0) / 1e9:.1f} GB in {parsed.get('seconds')} s "
            f"({parsed.get('gb_per_s')} GB/s), {len(parsed['sha256'])} shards hashed" if ok else f"FAILED ({res.state or 'rc ' + str(res.rc)})"))
    return out(args, line, rec_out, rc=0 if ok else 1)
