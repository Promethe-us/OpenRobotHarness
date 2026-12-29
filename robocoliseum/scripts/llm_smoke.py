#!/usr/bin/env python3
"""Verify LLM access: each key, model string, wire API, and latency per reasoning effort.

Reads state/llm.env (LLM_BASE_URL, LLM_MODEL, LLM_API_KEYS). Never prints a key.

  scripts/llm_smoke.py            # key + model check
  scripts/llm_smoke.py --latency  # one vision+tool request per effort level (costs tokens)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shlex
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            parts = shlex.split(value)
            env[key] = " ".join(parts)
    return env


def mask(key: str) -> str:
    return key[:6] + "…" + key[-4:]


def responses_call(client, base, key, model, effort, max_tokens=64, input_items=None, timeout=180.0):
    body = {"model": model, "reasoning": {"effort": effort}, "store": False, "max_output_tokens": max_tokens}
    body["input"] = input_items or [{"role": "user", "content": [{"type": "input_text", "text": "Reply with the single word OK."}]}]
    t0 = time.monotonic()
    r = client.post(base.rstrip("/") + "/responses", headers={"Authorization": "Bearer " + key}, json=body, timeout=timeout)
    dt = time.monotonic() - t0
    if r.status_code != 200:
        return {"ok": False, "status": r.status_code, "error": r.text[:200], "s": round(dt, 2)}
    data = r.json()
    text = "".join(part.get("text", "") for item in data.get("output", []) if item.get("type") == "message"
                   for part in item.get("content", []) if part.get("type") == "output_text")
    usage = data.get("usage", {})
    return {"ok": True, "status": 200, "model": data.get("model"), "text": text[:80], "s": round(dt, 2),
            "incomplete": data.get("incomplete_details"), "tokens": [usage.get("input_tokens"), usage.get("output_tokens")]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    env = load_env(ROOT / "state" / "llm.env")
    base, model = env["LLM_BASE_URL"], env["LLM_MODEL"]
    keys = [k for k in env["LLM_API_KEYS"].split(",") if k]
    print(f"base={base} model={model} keys={len(keys)}")
    trust = None if os.environ.get("RC_USE_PROXY") == "1" else False  # direct unless asked otherwise
    with httpx.Client(trust_env=trust) as client:
        for i, key in enumerate(keys):
            for name in (model, "openai." + model):
                out = responses_call(client, base, key, name, "low")
                print(f"key[{i}] {mask(key):14s} model={name:22s} -> {out}")
                if out["ok"]:
                    break
        if args.latency:
            import numpy as np
            import cv2
            img = np.full((400, 640, 3), 90, dtype=np.uint8)
            cv2.rectangle(img, (280, 170), (360, 250), (0, 0, 220), -1)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
            tools = [{"type": "function", "name": "move", "description": "Move the gripper.", "parameters": {"type": "object", "properties": {"xyz": {"type": "array"}}}}]
            items = [{"role": "user", "content": [{"type": "input_text", "text": "What is in the image? Then call move with the object's center in metres assuming the camera is 0.75 m above the table with fx=fy=400."},
                                             {"type": "input_image", "image_url": data_url}]}]
            for key in keys[:1]:
                for effort in ("low", "medium", "high"):
                    out = responses_call(client, base, key, model, effort, max_tokens=1500, input_items=items)
                    print(f"vision+tool effort={effort:6s} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
