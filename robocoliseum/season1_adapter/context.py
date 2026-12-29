"""Adapter-owned image retention; never resize calibrated source images.

Limits are local byte/count budgets, not estimates of a provider token window.
A frame is one image-bearing message (a complete camera batch). Configure via
actor.cfg: context_recent_frames=3, context_image_bytes=6 MiB,
context_request_bytes=12 MiB. Bytes use the provider's json.dumps UTF-8 encoding,
including base64. Text, instructions and tool pairs are never summarized/dropped.
If protected images or remaining text exceed a limit, fail before network I/O.
"""
import copy
import hashlib
import json

DEFAULTS = {"context_recent_frames": 3, "context_image_bytes": 6 * 1024 * 1024,
            "context_request_bytes": 12 * 1024 * 1024}
OMISSION = "[Older camera image omitted by adapter context retention.]"

class ContextBudgetExceeded(RuntimeError):
    """Explicit local pre-send budget failure, with no request contents."""


def size(value):
    return len(json.dumps(value).encode("utf-8"))


def fingerprint(part):
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).digest()


def retain(body, key, cfg, pinned=()):
    """Return an independent bounded body and metadata; latest batch is pinned.

    Optional pinned indices identify image-bearing input messages to preserve.
    Only input_image parts are replaced, at their original positions.
    """
    limits = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    if any(type(v) is not int or v < 1 for v in limits.values()):
        raise ContextBudgetExceeded("context limits must be positive integers")
    out = copy.deepcopy(body)
    entries = [(i, j, part) for i, item in enumerate(out[key])
               for j, part in enumerate(item.get("content", []))
               if isinstance(part, dict) and part.get("type") == "input_image"]
    frames = list(dict.fromkeys(i for i, _, _ in entries))
    protected = set(pinned) | set(frames[-1:])
    recent = set(frames[-limits["context_recent_frames"]:]) | protected
    removed = set()
    duplicates = 0
    seen = set()
    for i, j, part in reversed(entries):
        digest = fingerprint(part)
        duplicate = digest in seen
        seen.add(digest)
        if i not in protected and (i not in recent or duplicate):
            removed.add((i, j))
            duplicates += int(duplicate)
    def omit(i, j):
        out[key][i]["content"][j] = {"type": "input_text", "text": OMISSION}
    for i, j in removed:
        omit(i, j)
    image_bytes = sum(size(p) for i, j, p in entries if (i, j) not in removed)
    request_bytes = size(out)
    for i, j, part in entries:
        if image_bytes <= limits["context_image_bytes"] and request_bytes <= limits["context_request_bytes"]:
            break
        if i in protected or (i, j) in removed:
            continue
        omit(i, j)
        removed.add((i, j))
        image_bytes -= size(part)
        request_bytes = size(out)
    if image_bytes > limits["context_image_bytes"] or request_bytes > limits["context_request_bytes"]:
        raise ContextBudgetExceeded(
            f"protected images/text exceed local context budget: image_bytes={image_bytes}, "
            f"request_bytes={request_bytes}, image_limit={limits['context_image_bytes']}, "
            f"request_limit={limits['context_request_bytes']}")
    kept = [p for i, j, p in entries if (i, j) not in removed]
    return out, {"event": "context_retention", "image_count": len(kept),
                 "unique_image_count": len({fingerprint(p) for p in kept}),
                 "image_bytes": image_bytes, "request_bytes": request_bytes,
                 "pruned_images": len(removed), "duplicate_images_pruned": duplicates,
                 "images_before": len(entries), **limits}
