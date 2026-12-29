"""Offline benchmark & threshold-calibration harness for `gemini-decision-2`.

Reads extracted pure-RGB multi-view Zoom-In cases from
`local_run/scores/robot_compiler_eval/manifest.json`, calls live `gemini-decision-2`
(strictly via `GEMINI_API_KEY` env var, never hardcoded/logged), caches raw
calibrated probability responses, and evaluates:
  - Track A (real historical failure windows)
  - Track B (clean long-chunk windows, M=3..5)
  - Track C (exact-calibration counterfactual error injections on real scenes)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_compiler.contracts import DecisionResult, SourceSpan, StageOp
from robot_compiler.decision_clients import GeminiDecisionClient
from robot_compiler.prefix_policy import PrefixPolicyConfig, select_commit_prefix

EVAL_ROOT = REPO_ROOT / "local_run/scores/robot_compiler_eval"


def _ops_from_case(case: dict[str, Any]) -> list[StageOp]:
    ops: list[StageOp] = []
    for i, st in enumerate(case["stages"], start=1):
        ops.append(
            StageOp(
                op_id=i,
                span=SourceSpan(
                    stage_id=st["id"],
                    lineno=int(st["line"]),
                    end_lineno=int(st["line"]),
                    snippet=st.get("summary", ""),
                ),
                kind=st.get("kind", "single_arm"),
                arm=st.get("arm", "right"),
                intent=st.get("intent", "APPROACH"),
                after_contact=bool(st.get("after_contact", False)),
                summary=st.get("summary", ""),
            )
        )
    return ops


def _score_predictions(
    cases: list[dict[str, Any]],
    raw_by_id: dict[str, dict[str, Any]],
    *,
    policy_mode: str = "noul_monotonic",
    tau_base: float = 0.45,
    tau_post_contact: float = 0.50,
    stage_noul_floor: float = 0.36,
    post_contact_noul_floor: float = 0.40,
    auto_break_fine_insert: bool = True,
    calib_floor: float = 0.15,
    use_stage_noul: bool = True,
    use_noul_cliff: bool = False,
) -> dict[str, Any]:
    cfg = PrefixPolicyConfig(
        policy_mode=policy_mode,
        tau_base=tau_base,
        tau_post_contact=tau_post_contact,
        stage_noul_floor=stage_noul_floor,
        post_contact_noul_floor=post_contact_noul_floor,
        auto_break_fine_insert=auto_break_fine_insert,
        calib_floor=calib_floor,
        use_stage_noul=use_stage_noul,
        use_noul_cliff=use_noul_cliff,
    )
    per_case: list[dict[str, Any]] = []
    track_stats: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}

    for c in cases:
        cid = c["case_id"]
        raw = raw_by_id.get(cid)
        if not raw:
            continue
        ops = _ops_from_case(c)
        m = len(ops)
        dec = DecisionResult(
            commit_probs={int(k): float(v) for k, v in raw["commit_probs"].items()},
            stage_safe_probs={int(k): float(v) for k, v in raw["stage_safe_probs"].items()},
            calibration_ok_prob=float(raw.get("calibration_ok_prob", 1.0)),
            stop_reason=str(raw.get("stop_reason", "ALL_SAFE")),
            stop_reason_probs=raw.get("stop_reason_probs") or {},
            latency_ms=float(raw.get("latency_ms", 0.0)),
            input_tokens=int(raw.get("input_tokens", 0)),
            fallback=str(raw.get("fallback", "")),
        )
        cd = select_commit_prefix(ops, dec, config=cfg)
        tr = c["track"]
        k_true = int(c["k_true"])  # longest truly safe prefix (M for clean B; < M for A/C)
        row = {
            "case_id": cid,
            "track": tr,
            "task": c["task"],
            "m": m,
            "k_true": k_true,
            "k_star": cd.k_star,
            "tail_prob": cd.tail_prob,
            "stop_reason": cd.stop_reason,
            "calib_ok_prob": round(dec.calibration_ok_prob, 3),
            "stage_safe_probs": {str(k): round(v, 3) for k, v in sorted(dec.stage_safe_probs.items())},
            "commit_probs": {str(k): round(v, 3) for k, v in sorted(dec.commit_probs.items())},
            "latency_ms": round(dec.latency_ms, 1),
            "input_tokens": dec.input_tokens,
            "fallback": dec.fallback,
            "error_type": c.get("error_type", ""),
        }
        if tr in ("A", "C"):
            # Intercepted = stopped before the bad step (k_star <= k_true < m)
            row["intercepted"] = bool(cd.k_star <= k_true)
            row["exact_stop"] = bool(cd.k_star == k_true)
            row["over_commit"] = bool(cd.k_star > k_true)
        else:
            row["full_commit"] = bool(cd.k_star == m)
            row["commit_frac"] = float(cd.k_star) / max(1, m)
            row["false_block_zero"] = bool(cd.k_star == 0)
        per_case.append(row)
        track_stats[tr].append(row)

    def _bad_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "intercept_recall": round(sum(r["intercepted"] for r in rows) / len(rows), 4),
            "exact_stop_rate": round(sum(r["exact_stop"] for r in rows) / len(rows), 4),
            "over_commit_rate": round(sum(r["over_commit"] for r in rows) / len(rows), 4),
        }

    bad_all = track_stats["A"] + track_stats["C"]
    clean = track_stats["B"]
    lats = [r["latency_ms"] for r in per_case if r["latency_ms"] > 0 and not r["fallback"]]
    toks = [r["input_tokens"] for r in per_case if r["input_tokens"] > 0]
    clean_summary = (
        {
            "n": len(clean),
            "full_commit_rate": round(sum(r["full_commit"] for r in clean) / len(clean), 4),
            "mean_commit_frac": round(sum(r["commit_frac"] for r in clean) / len(clean), 4),
            "good_prefix_fp_zero": round(sum(r["false_block_zero"] for r in clean) / len(clean), 4),
            "mean_stages_per_call": round(sum(r["k_star"] for r in clean) / max(1, len(clean)), 2),
        }
        if clean
        else {"n": 0}
    )
    lat_sorted = sorted(lats)
    p50 = round(lat_sorted[len(lat_sorted) // 2], 1) if lat_sorted else 0.0
    p90 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.9 * len(lat_sorted)))], 1) if lat_sorted else 0.0
    return {
        "policy": {
            "policy_mode": policy_mode,
            "tau_base": tau_base,
            "tau_post_contact": tau_post_contact,
            "stage_noul_floor": stage_noul_floor,
            "post_contact_noul_floor": post_contact_noul_floor,
            "auto_break_fine_insert": auto_break_fine_insert,
            "calib_floor": calib_floor,
            "use_stage_noul": use_stage_noul,
            "use_noul_cliff": use_noul_cliff,
        },
        "track_A_real_failures": _bad_summary(track_stats["A"]),
        "track_C_counterfactual": _bad_summary(track_stats["C"]),
        "bad_combined_AC": _bad_summary(bad_all),
        "track_B_clean_long": clean_summary,
        "latency_ms": {"p50": p50, "p90": p90, "mean": round(statistics.mean(lats), 1) if lats else 0.0},
        "mean_input_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
        "fallbacks": sum(1 for r in per_case if r["fallback"]),
        "cases": per_case,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(EVAL_ROOT / "manifest.json"))
    ap.add_argument("--round", default="r1")
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--custom-rubric", default="")
    ap.add_argument("--use-round-rubric", action="store_true")
    ap.add_argument("--use-legacy-filmstrip", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    cases = manifest["cases"]
    cache_path = EVAL_ROOT / f"raw_decisions_{args.round}.json"
    out_path = EVAL_ROOT / f"report_{args.round}.json"

    raw_by_id: dict[str, dict[str, Any]] = {}
    if args.reuse_cache and cache_path.is_file():
        raw_by_id = json.loads(cache_path.read_text())

    if not args.reuse_cache or len(raw_by_id) < len(cases):
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            raise SystemExit("ERROR: GEMINI_API_KEY env var is required (never hardcode keys).")
        client = GeminiDecisionClient(
            api_key_env="GEMINI_API_KEY",
            timeout_s=args.timeout,
            custom_rubric=args.custom_rubric,
        )
        try:
            for idx, c in enumerate(cases, start=1):
                cid = c["case_id"]
                if args.reuse_cache and cid in raw_by_id and not raw_by_id[cid].get("fallback"):
                    continue
                use_slim = bool(c.get("decision_image_paths")) and not args.use_legacy_filmstrip
                img_paths = c["decision_image_paths"] if use_slim else c["filmstrip_paths"]
                jpegs = [Path(p).read_bytes() for p in img_paths]
                manifest_stages = [
                    {
                        "id": st["id"],
                        "line": int(st["line"]),
                        "intent": st["intent"],
                        "after_contact": bool(st.get("after_contact", False)),
                        "summary": st.get("summary", ""),
                    }
                    for st in c["stages"]
                ]
                res = client.evaluate(
                    filmstrip_jpegs=jpegs,
                    task_text=c["instruction"],
                    stage_manifest=manifest_stages,
                    zone_descriptions=c.get("zone_descriptions", []),
                    has_t0_arm_check=bool(c.get("has_t0_arm_check", True)),
                    effector_mode=(c.get("effector_mode", "") if use_slim else ""),
                    image_labels=(c.get("decision_image_labels") if use_slim else None),
                )
                raw_by_id[cid] = {
                    "commit_probs": {str(k): v for k, v in res.commit_probs.items()},
                    "stage_safe_probs": {str(k): v for k, v in res.stage_safe_probs.items()},
                    "calibration_ok_prob": res.calibration_ok_prob,
                    "stop_reason": res.stop_reason,
                    "stop_reason_probs": res.stop_reason_probs,
                    "latency_ms": res.latency_ms,
                    "input_tokens": res.input_tokens,
                    "fallback": res.fallback,
                }
                print(
                    f"[{idx:02d}/{len(cases)}] {cid:42s} track={c['track']} k_true={c['k_true']}/{len(c['stages'])} "
                    f"rtt={res.latency_ms:6.1f}ms tok={res.input_tokens:5d} sr={res.stop_reason:18s} "
                    f"fb={res.fallback}"
                )
                time.sleep(0.08)
        finally:
            client.close()
        cache_path.write_text(json.dumps(raw_by_id, indent=2))

    # Threshold sweep over cached raw probabilities (0 extra API calls!)
    sweep: list[dict[str, Any]] = []
    for auto_ins in (True, False):
        for fl in (0.28, 0.32, 0.36, 0.40, 0.44, 0.48):
            s = _score_predictions(
                cases,
                raw_by_id,
                policy_mode="noul_monotonic",
                stage_noul_floor=fl,
                post_contact_noul_floor=min(0.95, round(fl + 0.04, 2)),
                auto_break_fine_insert=auto_ins,
                calib_floor=0.15,
                use_stage_noul=True,
                use_noul_cliff=False,
            )
            sweep.append({k: v for k, v in s.items() if k != "cases"})
    for use_noul in (False, True):
        for tau in (0.40, 0.45, 0.50, 0.55):
            s = _score_predictions(
                cases,
                raw_by_id,
                policy_mode="tail_prob",
                tau_base=tau,
                tau_post_contact=min(0.95, round(tau + 0.05, 2)),
                stage_noul_floor=0.36,
                post_contact_noul_floor=0.40,
                auto_break_fine_insert=False,
                calib_floor=0.15,
                use_stage_noul=use_noul,
                use_noul_cliff=False,
            )
            sweep.append({k: v for k, v in s.items() if k != "cases"})

    def_cfg = PrefixPolicyConfig()
    default_report = _score_predictions(
        cases,
        raw_by_id,
        policy_mode=def_cfg.policy_mode,
        tau_base=def_cfg.tau_base,
        tau_post_contact=def_cfg.tau_post_contact,
        stage_noul_floor=def_cfg.stage_noul_floor,
        post_contact_noul_floor=def_cfg.post_contact_noul_floor,
        auto_break_fine_insert=def_cfg.auto_break_fine_insert,
        calib_floor=def_cfg.calib_floor,
        use_stage_noul=def_cfg.use_stage_noul,
        use_noul_cliff=def_cfg.use_noul_cliff,
    )
    full = {"round": args.round, "default": default_report, "sweep": sweep}
    out_path.write_text(json.dumps(full, indent=2))

    print("\n=== SWEEP SUMMARY ===")
    print(f"{'mode':14s} {'ins':5s} {'thr':4s} {'noul':5s} | {'A+C rec':7s} {'A+C ovr':7s} | {'A rec':6s} {'C rec':6s} | {'B full':6s} {'B frac':6s} {'B fp0':6s} | {'p50ms':6s}")
    for row in sweep:
        p = row["policy"]
        ac = row["bad_combined_AC"]
        ta = row["track_A_real_failures"]
        tc = row["track_C_counterfactual"]
        tb = row["track_B_clean_long"]
        thr = p["stage_noul_floor"] if p["policy_mode"] == "noul_monotonic" else p["tau_base"]
        print(
            f"{p['policy_mode']:14s} {str(p['auto_break_fine_insert']):5s} {thr:.2f} {str(p['use_stage_noul']):5s} | "
            f"{ac.get('intercept_recall', 0):7.3f} {ac.get('over_commit_rate', 0):7.3f} | "
            f"{ta.get('intercept_recall', 0):6.3f} {tc.get('intercept_recall', 0):6.3f} | "
            f"{tb.get('full_commit_rate', 0):6.3f} {tb.get('mean_commit_frac', 0):6.3f} {tb.get('good_prefix_fp_zero', 0):6.3f} | "
            f"{row['latency_ms']['p50']:6.1f}"
        )


if __name__ == "__main__":
    main()
