"""Install workspace CLI binaries (`py`, `fh_view`)."""

from __future__ import annotations

from pathlib import Path
import stat


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def install_workspace_tools(bin_dir: Path, lib_dir: Path, method_pkg_name: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    _write_exec(
        bin_dir / "py",
        """#!/usr/bin/env python3
import json, os, sys, urllib.request

def main():
    endpoint = os.environ["FH_KERNEL_URL"].rstrip("/")
    if len(sys.argv) >= 3 and sys.argv[1] == "-c":
        code = sys.argv[2]
    elif len(sys.argv) >= 2 and sys.argv[1] != "-":
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            code = f.read()
    else:
        code = sys.stdin.read()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{endpoint}/exec",
        data=json.dumps({"code": code, "cwd": os.getcwd()}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=1800) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    if res.get("stdout"):
        sys.stdout.write(res["stdout"])
    if res.get("error"):
        sys.stderr.write(str(res["error"]) + "\\n")
    if res.get("episode_over"):
        sys.stdout.write("[SESSION_ENDED]\\n")
    return 0 if res.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())
""",
    )

    _write_exec(
        bin_dir / "fh_view",
        """#!/usr/bin/env python3
import json, os, sys, urllib.error, urllib.request

def _resolve_img(arg: str, obs_dir: str) -> str:
    cands = [arg]
    if obs_dir:
        cands.extend([os.path.join(obs_dir, arg), os.path.join(obs_dir, f"{arg}.jpg")])
    cands.append(f"{arg}.jpg")
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return os.path.abspath(arg)

def main():
    if len(sys.argv) < 2:
        print("usage: fh_view IMG_PATH [...]", file=sys.stderr)
        return 1
    endpoint = os.environ["FH_KERNEL_URL"].rstrip("/")
    obs_dir = os.environ.get("OBS_DIR", "")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for p in sys.argv[1:]:
        img_path = _resolve_img(p, obs_dir)
        stem = os.path.splitext(os.path.basename(img_path))[0] or "view"
        req = urllib.request.Request(
            f"{endpoint}/queue_image",
            data=json.dumps({"path": img_path, "cam": stem, "caption": f"view {os.path.basename(img_path)}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=30) as resp:
                res = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(f"fh_view error ({exc.code}): {body}", file=sys.stderr)
            return 1
        if not res.get("ok"):
            print(f"fh_view error: {res.get('error')}", file=sys.stderr)
            return 1
    print(f"queued {len(sys.argv) - 1} image(s) for next turn")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
""",
    )
