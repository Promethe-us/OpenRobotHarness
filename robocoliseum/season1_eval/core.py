"""Frozen inputs and strict native checkpoint/result validation."""
import hashlib
import json
import math
from pathlib import Path

COUNTS = {"if": 10, "manip": 10, "spatial": 8, "robust": 50}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON number")
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def load_manifest():
    value = read_json(Path(__file__).with_name("manifest.json"))
    rows = value["entries"]
    if value["model"] != "gpt-6.2-astra" or len(rows) != 78 or len({r["config_name"] for r in rows}) != 78:
        raise ValueError("invalid Season I manifest")
    if {k: sum(r["group"] == k for r in rows) for k in COUNTS} != COUNTS:
        raise ValueError("wrong Season I group counts")
    for row in rows:
        if any(row[k] != 0 for k in ("instance_id", "file_idx", "episode_id", "instruction_index")) or row["seed"] != 1:
            raise ValueError("unsupported fixed selection")
    return value


def verify_sources(source, rows):
    source = Path(source).resolve()
    for row in rows:
        for name, expected in row["source_sha256"].items():
            path = (source / name).resolve()
            if source not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"source changed: {name}; regenerate/review manifest")


def coordinate(row):
    return {k: row[k] for k in ("instance_id", "file_idx", "episode_id")}


def parse_result(result, checkpoint, *, run_id, selection):
    """Accept only one committed, terminal row for this exact owned run.

    Native results do not carry run_id: the separately validated checkpoint binds
    the result filename and content digest to the expected run identity.
    """
    if checkpoint.get("version") != 1 or checkpoint.get("run_id") != run_id:
        raise ValueError("wrong run identity")
    identity = checkpoint.get("identity", {}).get("season1_selection")
    if identity != selection:
        raise ValueError("wrong selected episode identity")
    plan, completed = checkpoint.get("plan"), checkpoint.get("completed")
    expected = {"episode_idx": 0, **coordinate(selection)}
    if plan != [expected] or not isinstance(completed, list) or len(completed) != 1 or checkpoint.get("skipped") != []:
        raise ValueError("checkpoint is incomplete or has extra episodes")
    if any(completed[0].get(k) != v for k, v in expected.items()):
        raise ValueError("committed coordinate mismatch")
    stats = result.get("statistics", {})
    if stats.get("run_complete") is not True:
        raise ValueError("run_complete must be explicitly true")
    progress = {"planned": 1, "committed": 1, "skipped": 0, "remaining": 0, "finished": True}
    if result.get("checkpoint") != progress:
        raise ValueError("result checkpoint counts mismatch")
    rows = result.get("details")
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("expected exactly one result row")
    row = rows[0]
    if row.get("episode_coord") != coordinate(selection) or row.get("sub_task_name") != selection["sub_task_name"]:
        raise ValueError("result selection mismatch")
    if completed[0].get("result_digest") != digest(row):
        raise ValueError("uncommitted result content")
    native = row.get("result", {})
    if type(native.get("code")) is not int or native["code"] not in (0, 2):
        raise ValueError("invalid or missing terminal result code")
    e2e = native.get("scores", {}).get("E2E")
    if type(e2e) not in (int, float) or e2e not in (0, 1):
        raise ValueError("missing or invalid E2E score")
    counts = stats.get("episode_counts", {})
    expected_counts = {"attempted": 1, "completed": int(e2e), "failed": 1-int(e2e), "invalid": 0}
    if counts != expected_counts or any(type(v) is not int for v in counts.values()):
        raise ValueError("episode counts do not match terminal row")
    for key in ("average", "average_e2e"):
        value = stats.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid or missing {key}")
    if stats["average_e2e"] != e2e:
        raise ValueError("aggregate E2E disagrees with row")
    return {"run_id": run_id, "config_name": selection["config_name"], "e2e": e2e,
            "average": stats["average"], "episode_counts": counts}


def parse_directory(directory, run_id, selection):
    directory = Path(directory)
    checkpoint = read_json(directory / "checkpoint_manifest.json")
    name = checkpoint.get("result_file")
    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
        raise ValueError("invalid result filename")
    path = directory / name
    if path.is_symlink():
        raise ValueError("result symlink is not owned output")
    return parse_result(read_json(path), checkpoint, run_id=run_id, selection=selection)
