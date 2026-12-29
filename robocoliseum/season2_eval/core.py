"""Frozen dual-season inputs and strict, shared terminal-result validation."""
from pathlib import Path
from season1_eval.core import digest, read_json, verify_sources, parse_result as _parse_result

COUNTS = {1: {"if": 10, "spatial": 8, "manip": 10, "robust": 50},
          2: {"finemanip": 8, "crsemb": 24, "wbc": 8, "dexmanip": 10}}
SPECIAL = {"cloth_hanger": "libuipc", "drawstring_bag": "libuipc", "fold_cloth": "libuipc",
           "wok_flip": "newton", "rubik_cube_solve": "mujoco"}


def expected_runtime(row):
    if row["season"] == 2 and row["group"] == "dexmanip":
        return SPECIAL.get(row["config_name"].split("_dexmanip_", 1)[1], "isaac")
    return "isaac"


def load_manifest(path=None):
    value = read_json(path or Path(__file__).with_name("manifest.json"))
    rows = value["entries"]
    if value.get("schema_version") != 1 or value.get("model") != "gpt-6.2-astra":
        raise ValueError("unsupported manifest schema or model")
    if len(rows) != 128 or len({r["config_name"] for r in rows}) != 128:
        raise ValueError("expected 128 unique local configurations")
    for season, groups in COUNTS.items():
        selected = [r for r in rows if r["season"] == season]
        if len(selected) != sum(groups.values()) or {g: sum(r["group"] == g for r in selected) for g in groups} != groups:
            raise ValueError("wrong season/group counts")
    for row in rows:
        if any(type(row[k]) is not int or row[k] != 0 for k in ("instance_id", "file_idx", "episode_id", "instruction_index")) or row["seed"] != 1:
            raise ValueError("unsupported fixed coordinate")
        if row["runtime"] != expected_runtime(row) or row["backend"] != row["runtime"]:
            raise ValueError("incorrect backend/runtime mapping")
        if not row.get("source_sha256") or f'config/{row["config_name"]}.yaml' not in row["source_sha256"]:
            raise ValueError("missing source fingerprints")
    return value


def validate_selection(row):
    """Reject altered config/runtime/robot identity before command construction."""
    expected = next((r for r in load_manifest()["entries"] if r["config_name"] == row.get("config_name")), None)
    if expected is None or row != expected:
        raise ValueError("selection differs from frozen manifest")


def parse_result(result, checkpoint, *, run_id, selection):
    validate_selection(selection)
    if selection["runtime"] != "isaac":
        from .native import parse_result as parse_native
        return parse_native(result, checkpoint, run_id=run_id, selection=selection)
    # Isaac uses the unchanged Season I iteration adapter and identity key.
    return _parse_result(result, checkpoint, run_id=run_id, selection=selection)


def parse_directory(directory, run_id, selection):
    directory = Path(directory)
    cp_path = directory / "checkpoint_manifest.json"
    if cp_path.is_symlink():
        raise ValueError("checkpoint symlink is not owned output")
    checkpoint = read_json(cp_path)
    name = checkpoint.get("result_file")
    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
        raise ValueError("invalid result filename")
    path = directory / name
    if path.is_symlink():
        raise ValueError("result symlink is not owned output")
    return parse_result(read_json(path), checkpoint, run_id=run_id, selection=selection)


def summarize(results):
    """Infrastructure failures remain explicit and never become scored successes."""
    completed = [r for r in results if r.get("status") == "completed"]
    return {"total": len(results), "completed": len(completed),
            "failed": sum(r.get("status") == "failed" for r in results),
            "blocked": sum(r.get("status") == "blocked" for r in results),
            "e2e_successes": sum(r["e2e"] for r in completed),
            "e2e_completed_mean": sum(r["e2e"] for r in completed) / len(completed) if completed else None}
