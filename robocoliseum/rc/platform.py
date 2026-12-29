"""robocoliseum.ai HTTP API helpers.

Endpoints follow the official challenge skills (login / submit-job / poll-result / ranking).
State is persisted to `~/.simubotix-challenge.env` in the same KEY=VALUE format the official
skills `source`, so both toolchains can drive the same job. Credentials never go on a command
line or into a log; only variable names are ever printed.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = os.environ.get("RC_BASE_URL", "https://robocoliseum.ai")
API = BASE_URL.rstrip("/") + "/api/challenge"
SEASON_I_BOARDS = ("instruction", "spatial", "manip", "robust")
STATE_FILE = Path(os.environ.get("RC_STATE_FILE") or Path.home() / ".simubotix-challenge.env")


class PlatformError(RuntimeError):
    def __init__(self, status: int, path: str, body: str):
        super().__init__(f"HTTP {status} on {path}: {body[:400]}")
        self.status, self.path, self.body = status, path, body

    @property
    def semantic(self) -> bool:
        """4xx is a rejection, never a network blip: retrying the same request is pointless."""
        return 400 <= self.status < 500


def _opener() -> urllib.request.OpenerDirector:
    # Direct connection: the platform is domestic and answers ~2x faster than through http_proxy.
    if os.environ.get("RC_USE_PROXY") == "1":
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _call(path: str, *, token: str | None = None, body: Any = None, method: str | None = None, timeout: float = 30.0) -> Any:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    try:
        with _opener().open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise PlatformError(exc.code, path, exc.read().decode(errors="replace")) from None


# ------------------------------------------------------------------ state file
def read_state(path: Path | None = None) -> dict[str, str]:
    path = Path(path) if path else STATE_FILE
    state: dict[str, str] = {}
    if not path.is_file():
        return state
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, sep, value = line.partition("=")
        if not sep:
            continue
        parts = shlex.split(value, comments=True)
        state[key] = " ".join(parts)
    return state


def save_var(key: str, value: Any, path: Path | None = None) -> None:
    """Idempotent upsert into the 0600 state file."""
    path = Path(path) if path else STATE_FILE
    state = read_state(path)
    state[key] = str(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".rc-state-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            for k, v in state.items():
                f.write(f"{k}={shlex.quote(v)}\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    os.chmod(path, 0o600)


def token(state: dict[str, str] | None = None) -> str:
    tok = (state or read_state()).get("CHALLENGE_TOKEN", "")
    if not tok:
        raise PlatformError(401, "state", "CHALLENGE_TOKEN missing: run `rc login` first")
    return tok


def load_credentials(explicit: str | None = None) -> tuple[str, str]:
    """EMAIL/PASSWORD from the environment or a private JSON file {"email","password"} (mode 0600)."""
    email, password = os.environ.get("CHALLENGE_EMAIL", ""), os.environ.get("CHALLENGE_PASSWORD", "")
    if email and password:
        return email, password
    path = Path(explicit or os.environ.get("RC_CREDENTIALS") or Path(__file__).resolve().parents[1] / "state" / "credentials.json")
    if not path.is_file():
        raise PlatformError(401, "login", "no credentials: set CHALLENGE_EMAIL/CHALLENGE_PASSWORD or create a 0600 credentials.json")
    if path.stat().st_mode & 0o077:
        raise PlatformError(401, "login", f"{path} must be mode 0600")
    data = json.loads(path.read_text())
    return data["email"], data["password"]


# ----------------------------------------------------------------------- auth
def login(email: str, password: str) -> dict:
    return _call("/login", body={"email": email, "password": password})


def refresh(token_value: str) -> dict:
    return _call("/login/refresh", token=token_value)


def current_user(token_value: str) -> dict:
    return _call("/current-user-info", token=token_value)


# ------------------------------------------------------------------ submission
def submission_quota(token_value: str) -> dict:
    return _call("/submission/quota", token=token_value)


def tunnel_endpoint(token_value: str) -> dict:
    return _call("/tunnel/endpoint", token=token_value)


def submit_job(token_value: str, *, name: str, board: str, description: str | None = None, paper_link: str | None = None) -> dict:
    if board not in SEASON_I_BOARDS and board != "v2":
        raise ValueError(f"board must be one of {SEASON_I_BOARDS} or 'v2', got {board!r}")
    config: dict[str, Any] = {"board": board}
    if description:
        config["description"] = description
    if paper_link:
        config["paper_link"] = paper_link
    return _call("/job", token=token_value, body={"name": name, "config": config}, method="POST")


def record_job(job: dict, path: Path | None = None) -> dict[str, str]:
    """Persist the job descriptor the way challenge-submit-job Step 4 does."""
    fields = {
        "JOB_ID": job["id"],
        "JOB_UUID": job["uuid"],
        "PARALLELISM": job.get("parallelism", 1),
        "TUNNEL_ENDPOINT": job.get("tunnel_endpoint") or "",
        "JOB_SEASON": "2" if job.get("board") == "v2" else "1",
        "JOB_TOKEN": job.get("job_token") or "",
        "JOB_NAME": job.get("name") or "",
        "JOB_BOARD": job.get("board") or "",
    }
    for key, value in fields.items():
        save_var(key, value, path)
    return fields


# --------------------------------------------------------------------- results
def list_jobs(token_value: str, season: int = 1, page: int = 1, per_page: int = 100) -> dict:
    return _call(f"/jobs?season={season}&page={page}&per-page={per_page}", token=token_value)


def find_job(token_value: str, job_id: int, season: int = 1) -> dict:
    listing = list_jobs(token_value, season)
    for item in listing.get("items", []):
        if int(item["id"]) == int(job_id):
            return item
    raise PlatformError(404, "/jobs", f"job {job_id} not found in season {season}")


def job_result(token_value: str, job_id: int) -> dict:
    return _call(f"/job/{int(job_id)}/result", token=token_value)


def job_log(token_value: str, job_id: int) -> dict:
    return _call(f"/job/{int(job_id)}/log", token=token_value)


def episode_videos(token_value: str, job_id: int) -> dict:
    return _call(f"/job/{int(job_id)}/episodes/videos", token=token_value)


# ------------------------------------------------------------------ leaderboard
def leaderboard(board: str, model_type: str = "all", page: int = 1, per_page: int = 20) -> dict:
    if model_type not in ("policy", "agent", "all"):
        raise ValueError("model_type must be policy, agent or all")
    return _call(f"/leaderboard?board={board}&model_type={model_type}&page={page}&per-page={per_page}")


def leaderboard_detail(board: str, user_uid: str) -> dict:
    return _call(f"/leaderboard/{board}/detail?user_uid={user_uid}")


def best_score(token_value: str, board: str) -> dict:
    return _call(f"/best-score?board={board}", token=token_value)


def top5(season: int = 1, model_type: str = "all") -> dict:
    return _call(f"/leaderboard/top5?season={season}&model_type={model_type}")


def citation() -> dict:
    return _call("/leaderboard/citation")
