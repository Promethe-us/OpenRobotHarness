#!/usr/bin/env python3
"""Export request fixtures in wire (MessagePack) format for probes and relay warm-up payloads.

  scripts/make_fixture.py            writes fixtures/
    corobot_payload_legacy.msgpack   genie_sim's bundled sample, verbatim (LEGACY embodiment tags)
    g2op_pick_block_color.msgpack    the same images re-labelled with the Season I wire tags,
                                     G2 joint layout, depth + calibration (schema check only:
                                     the pixels do not match the synthetic depth)

A real Season I observation can only be captured from a running simulator (corobotpolicy debug
dump `debug_preview/debug_NNNN.pkl`) or logged by an agent on a hosted job.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pickle

import msgpack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rc import mock  # noqa: E402

PKG = ROOT.parent / "third_party" / "genie_sim" / "source" / "geniesim_benchmark" / "src" / "geniesim_benchmark"


def main() -> int:
    out = ROOT / "fixtures"
    out.mkdir(exist_ok=True)
    legacy = mock.load_fixture_payload(str(PKG / "scripts" / "corobot_payload.pkl"))
    (out / "corobot_payload_legacy.msgpack").write_bytes(msgpack.packb(legacy, use_bin_type=True))
    # check_inference.py loads pickle and re-packs with its numpy hooks, so probes take the .pkl form
    (out / "corobot_payload_legacy.pkl").write_bytes(pickle.dumps(legacy, protocol=4))

    world = mock.MockWorld(fixture_images=mock.fixture_images(str(PKG / "scripts" / "corobot_payload.pkl")),
                           prompt="Right arm picks up red block on the table", task_name="pick_block_color")
    world.reset()
    params = msgpack.unpackb(world.payload(), raw=False)["params"]
    for cam in mock.CAMERAS:  # keep the real 640x400 / 640x528 frame sizes of the bundled sample
        rec = params["images"][cam]
        if rec["width"] != world.scene.width or rec["height"] != world.scene.height:
            rec["calibration"].update(width=rec["width"], height=rec["height"], cx=rec["width"] / 2, cy=rec["height"] / 2)
            params["images"].pop(f"{cam}_depth", None)  # synthetic depth does not match the real frame
    params["timestamps"] = {"head": time.time_ns(), "states": time.time_ns()}
    request = {"method": "infer", "params": params}
    (out / "g2op_pick_block_color.msgpack").write_bytes(msgpack.packb(request, use_bin_type=True))
    (out / "g2op_pick_block_color.pkl").write_bytes(pickle.dumps(request, protocol=4))
    for path in sorted(out.iterdir()):
        print(f"{path.name:36} {path.stat().st_size:>9} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
