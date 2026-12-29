"""HTTP clients for SAM3 (:18300), LoMa/RoMaV2 (:18310/:18320), and CoTracker3_Online (:18315)."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import os
import threading
from typing import Any, Sequence
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

HTTP_TIMEOUT_S = 20.0  # ALG: HTTP RPC timeout for local GPU services
HTTP_PROBE_S = 1.5  # ALG: fast health probe timeout
JPEG_QUALITY_RPC = 92  # SENSOR: JPEG quality for vision service RPC
LOMA_FILTER_THRESHOLD = 0.08  # ALG: matcher confidence filter threshold
ROMA_QUERY_MATCH_PX = 1.0  # ALG: tolerance matching returned query pixel coordinates from RoMaV2


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class Segment:
    mask: np.ndarray
    score: float
    box: tuple[int, int, int, int]
    area: int

    @property
    def center(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        if xs.size == 0:
            return (0.5 * (self.box[0] + self.box[2]), 0.5 * (self.box[1] + self.box[3]))
        return float(xs.mean()), float(ys.mean())


class Sam3Client:
    def __init__(self, url: str | None = None):
        env_url = os.environ.get("SAM3_URL")
        self.url = (url or env_url or "http://127.0.0.1:18300").rstrip("/")
        self._opener = _direct_opener()
        self._known: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = HTTP_TIMEOUT_S) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.url}{path}", data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            except Exception:
                return exc.code, {"error": str(exc)}
        except Exception as exc:
            return 0, {"error": str(exc)}

    def available(self) -> bool:
        st, data = self._req("GET", "/health", timeout=HTTP_PROBE_S)
        return st == 200 and bool(data.get("ok"))

    @staticmethod
    def image_id(rgb: np.ndarray) -> str:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        d = hashlib.sha256(b"%dx%d:" % (h, w))
        d.update(memoryview(arr).cast("B"))
        return d.hexdigest()

    def _upload(self, rgb: np.ndarray, key: str) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        st, data = self._req("POST", "/image", {"rgb_b64": base64.b64encode(memoryview(arr).cast("B")).decode("ascii"), "shape": list(arr.shape[:2])})
        if st != 200:
            raise RuntimeError(f"SAM3 upload failed ({st}): {data}")
        with self._lock:
            self._known[key] = None
            while len(self._known) > 256:
                self._known.popitem(last=False)

    def segment(
        self,
        rgb: np.ndarray,
        *,
        text: str | None = None,
        points: Sequence[Sequence[float]] | None = None,
        labels: Sequence[int] | None = None,
        box: Sequence[float] | None = None,
        max_masks: int = 8,
        min_score: float = 0.0,
    ) -> list[Segment]:
        arr = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        key = self.image_id(arr)
        with self._lock:
            known = key in self._known
        if not known:
            self._upload(arr, key)
        body: dict[str, Any] = {"image_id": key, "max_masks": int(max_masks), "min_score": float(min_score)}
        if text is not None:
            body["text"] = str(text)
        else:
            if points is not None:
                pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).tolist()
                body["points"] = pts
                body["labels"] = [int(v) for v in labels] if labels is not None else [1] * len(pts)
            if box is not None:
                body["box"] = [float(v) for v in box]
        st, data = self._req("POST", "/segment", body)
        if st == 404 and data.get("error") == "unknown image":
            self._upload(arr, key)
            st, data = self._req("POST", "/segment", body)
        if st != 200:
            raise RuntimeError(f"SAM3 segment failed ({st}): {data}")
        h, w = arr.shape[:2]
        out: list[Segment] = []
        for m in data.get("masks") or []:
            with Image.open(io.BytesIO(base64.b64decode(m["png_b64"]))) as im:
                mask = np.asarray(im.convert("L")) > 0
            if mask.shape == (h, w):
                out.append(Segment(mask=mask, score=float(m["score"]), box=tuple(int(v) for v in m["box"]), area=int(m.get("area", mask.sum()))))
        return out


class LomaClient:
    def __init__(self, url: str | None = None, romav2_url: str | None = None):
        env_url = os.environ.get("LOMA_URL")
        self.url = (url or env_url or "http://127.0.0.1:18310").rstrip("/")
        env_roma = os.environ.get("ROMAV2_URL")
        self.romav2_url = (romav2_url or env_roma or "http://127.0.0.1:18320").rstrip("/")
        self._opener = _direct_opener()
        self._loma_down = False
        self._loma_probed = False
        self._romav2_up: bool | None = None

    @staticmethod
    def _encode_b64(rgb: np.ndarray) -> str:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY_RPC])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _post_url(self, base_url: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=HTTP_TIMEOUT_S) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._post_url(self.url, path, body)

    def _probe(self, base_url: str) -> bool:
        try:
            with self._opener.open(f"{base_url}/health", timeout=HTTP_PROBE_S) as resp:
                return bool(json.loads(resp.read().decode("utf-8")).get("ok"))
        except Exception:
            return False

    def available(self) -> bool:
        self._loma_probed = True
        if self._probe(self.url):
            self._loma_down = False
            return True
        self._loma_down = True
        if self._probe(self.romav2_url):
            self._romav2_up = True
            return True
        self._romav2_up = False
        return False

    def _match_romav2(
        self,
        img_a_b64: str,
        img_b_b64: str,
        q_list: list[dict[str, Any]],
        min_certainty: float,
    ) -> dict[str, Any]:
        queries_uv = [[float(q["uv"][0]), float(q["uv"][1])] for q in q_list]
        res = self._post_url(
            self.romav2_url,
            "/match_dense",
            {
                "image_a_b64": img_a_b64,
                "image_b_b64": img_b_b64,
                "queries_uv": queries_uv,
                "min_certainty": float(min_certainty),
            },
        )
        if not res.get("ok"):
            return res
        ret_ua = res.get("uv_a") or []
        ret_ub = res.get("uv_b") or []
        ret_cert = res.get("certainty") or []
        out_q: dict[str, Any] = {}
        for q in q_list:
            qu, qv = float(q["uv"][0]), float(q["uv"][1])
            best_idx = -1
            best_d2 = ROMA_QUERY_MATCH_PX * ROMA_QUERY_MATCH_PX
            for idx, ua in enumerate(ret_ua):
                du = float(ua[0]) - qu
                dv = float(ua[1]) - qv
                d2 = du * du + dv * dv
                if d2 <= best_d2:
                    best_d2 = d2
                    best_idx = idx
            if best_idx >= 0 and best_idx < len(ret_ub):
                score = float(ret_cert[best_idx]) if best_idx < len(ret_cert) else 1.0
                out_q[str(q["name"])] = {"uv": [float(ret_ub[best_idx][0]), float(ret_ub[best_idx][1])], "score": score}
        return {"ok": True, "queries": out_q, "backend": "romav2"}

    def match_pair(
        self,
        img_a: np.ndarray,
        img_b: np.ndarray,
        queries: list[dict[str, Any]] | dict[str, Any],
        *,
        num_keypoints: int = 1024,
        filter_threshold: float = LOMA_FILTER_THRESHOLD,
        prefer_romav2: bool = False,
    ) -> dict[str, Any]:
        if not queries:
            return {"ok": True, "queries": {}}
        if isinstance(queries, dict):
            q_list = [{"name": str(k), "uv": [float(v[0]), float(v[1])]} for k, v in queries.items()]
        else:
            q_list = list(queries)
        a_b64 = self._encode_b64(img_a)
        b_b64 = self._encode_b64(img_b)
        if prefer_romav2:
            if self._romav2_up is None:
                self._romav2_up = self._probe(self.romav2_url)
            if self._romav2_up:
                res_r = self._match_romav2(a_b64, b_b64, q_list, float(filter_threshold))
                if res_r.get("ok"):
                    return res_r
        if not self._loma_down and not self._loma_probed:
            self._loma_probed = True
            if not self._probe(self.url):
                self._loma_down = True
                if self._romav2_up is None:
                    self._romav2_up = self._probe(self.romav2_url)
        if not self._loma_down:
            res = self._post(
                "/match_pair",
                {
                    "image_a_b64": a_b64,
                    "image_b_b64": b_b64,
                    "queries": q_list,
                    "num_keypoints": int(num_keypoints),
                    "filter_threshold": float(filter_threshold),
                },
            )
            if res.get("ok") is not False or "queries" in res:
                return res
            self._loma_down = True
        return self._match_romav2(a_b64, b_b64, q_list, float(filter_threshold))


class CoTrackerClient:
    """Thin HTTP+JSON client for stationary CoTracker3_Online (`127.0.0.1:18315`)."""

    def __init__(self, url: str | None = None):
        env_url = os.environ.get("COTRACKER_URL")
        self.url = (url or env_url or "http://127.0.0.1:18315").rstrip("/")
        self._opener = _direct_opener()

    @staticmethod
    def _encode_b64(rgb: np.ndarray) -> str:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY_RPC])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=HTTP_TIMEOUT_S) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    data.setdefault("ok", "error" not in data)
                    return data
                return {"ok": False, "error": "invalid_json"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def available(self) -> bool:
        if os.environ.get("COTRACKER_OFF") == "1":
            return False
        try:
            with self._opener.open(f"{self.url}/health", timeout=HTTP_PROBE_S) as resp:
                return bool(json.loads(resp.read().decode("utf-8")).get("ok"))
        except Exception:
            return False

    def init_session(self, session_id: str, rgb: np.ndarray, points: list[list[float]]) -> dict[str, Any]:
        return self._post(
            "/session/init",
            {
                "session_id": str(session_id),
                "points": [[float(p[0]), float(p[1])] for p in points],
                "image_b64": self._encode_b64(rgb),
            },
        )

    def step_session(
        self,
        session_id: str,
        frames_rgb: list[np.ndarray],
        *,
        return_all: bool = True,
    ) -> dict[str, Any]:
        return self._post(
            "/session/step",
            {
                "session_id": str(session_id),
                "frames": [{"image_b64": self._encode_b64(fr)} for fr in frames_rgb],
                "return_all": bool(return_all),
            },
        )

    def close_session(self, session_id: str) -> dict[str, Any]:
        return self._post("/session/close", {"session_id": str(session_id)})
