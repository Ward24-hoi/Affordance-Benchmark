"""
Live gateway. Phone (camera page) -> frames -> one task per model worker -> viewer dashboard.

Normally started by live_start.py. Manually:  python live/live_gateway.py [--public-url https://...]
  viewer (laptop): http://localhost:8000/        camera (phone): <public url>/camera
"""
import argparse
import asyncio
import io
import json
import os
import socket
import struct
import time

import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response

from live_proto import HEAD, pack

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI()
PHONE_URL = ""

WORKERS = {
    "uad": {"label": "UAD", "port": 9101},
    "locate": {"label": "LOCATE", "port": 9103},
    "affkernel": {"label": "AffKernel", "port": 9102},
    "ooal": {"label": "OOAL", "port": 9105},
}
ROOM = {"cfg": {}, "size": 960, "frame": None, "fid": 0, "viewers": set(), "cameras": set(), "gradio_mode": False, "results": {}, "active_model": "locate", "worker_generation": 0, "paused": False, "gpu_busy": False, "inference_busy_model": None}
INFERENCE_LOCK = asyncio.Lock()


class Link:
    """Persistent connection to one worker; calls are serialised."""

    def __init__(self, port):
        self.port, self.rw, self.info, self.lock = port, None, None, asyncio.Lock()

    async def _rpc(self, header, payload):
        reader, writer = self.rw
        writer.write(pack(header, payload))
        await writer.drain()
        hl, pl = HEAD.unpack(await reader.readexactly(HEAD.size))
        out = json.loads(await reader.readexactly(hl))
        return out, (await reader.readexactly(pl) if pl else b"")

    async def _ensure(self):
        if self.rw is not None and not self.rw[0].at_eof():
            return
        self.rw = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", self.port), 0.5)
        self.info, _ = await self._rpc({"op": "info"}, b"")

    async def _discard_unlocked(self):
        """Retire a stale/reset TCP stream without letting close errors escape."""
        old = self.rw
        self.rw = None
        self.info = None
        if old is not None:
            writer = old[1]
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, RuntimeError):
                pass

    async def online(self):
        async with self.lock:
            for attempt in range(2):
                try:
                    await self._ensure()
                    return True
                except (OSError, EOFError, asyncio.TimeoutError):
                    await self._discard_unlocked()
                    if attempt:
                        return False
            return False

    async def close_idle(self):
        async with self.lock:
            await self._discard_unlocked()

    async def call(self, header, payload):
        async with self.lock:
            for attempt in range(2):
                try:
                    await self._ensure()
                    return await self._rpc(header, payload)
                except (OSError, EOFError, asyncio.TimeoutError):
                    await self._discard_unlocked()
                    if attempt:
                        raise
            raise ConnectionError("Model worker connection failed after retry")


LINKS = {k: Link(v["port"]) for k, v in WORKERS.items()}


async def close_model_link(mid):
    """Close an idle worker socket before the manager is allowed to reap it."""
    link = LINKS[mid]
    if link.rw is None:
        return
    # live_start polls this marker before terminating a worker on model switch.
    # Without it, taskkill can race with wait_closed() and surface WinError 64.
    ROOM["inference_busy_model"] = mid
    try:
        await link.close_idle()
    finally:
        if ROOM["inference_busy_model"] == mid:
            ROOM["inference_busy_model"] = None


async def worker_online(mid):
    """Mark the short worker handshake so switching cannot kill it mid-RPC."""
    ROOM["inference_busy_model"] = mid
    try:
        return await LINKS[mid].online()
    finally:
        if ROOM["inference_busy_model"] == mid:
            ROOM["inference_busy_model"] = None


def to_browser(header, payload=b""):
    head = json.dumps(header).encode("utf-8")
    return struct.pack(">I", len(head)) + head + payload


async def push(targets, data, text=False):
    for t in list(targets):
        try:
            await (t.send_text(data) if text else t.send_bytes(data))
        except Exception:
            targets.discard(t)


async def model_loop(mid):
    """Runs one model on the newest camera frame; independent of the other models."""
    link, last = LINKS[mid], 0
    while True:
        cfg = ROOM["cfg"].get(mid, {})
        if ROOM["paused"] or ROOM["active_model"] != mid or not cfg.get("enabled", False):
            await close_model_link(mid)
            await asyncio.sleep(0.03)
            continue
        if (not ROOM["viewers"] and not ROOM["gradio_mode"]) or ROOM["frame"] is None or ROOM["fid"] == last:
            await asyncio.sleep(0.03)
            continue
        if not await worker_online(mid):
            await asyncio.sleep(1.0)
            continue
        async with INFERENCE_LOCK:
            cfg = ROOM["cfg"].get(mid, {})
            if (ROOM["paused"] or ROOM["active_model"] != mid or not cfg.get("enabled", False)
                    or ROOM["frame"] is None or ROOM["fid"] == last):
                if ROOM["paused"] or ROOM["active_model"] != mid or not cfg.get("enabled", False):
                    await close_model_link(mid)
                continue
            fid, frame = ROOM["fid"], ROOM["frame"]
            last = fid
            if (link.info or {}).get("needs") in ("text", "choice") and not cfg.get("task"):
                continue
            ROOM["inference_busy_model"] = mid
            try:
                header, payload = await link.call({"op": "infer", "task": cfg.get("task", ""), "thr": cfg.get("thr", 0.5)}, frame)
            except Exception as exc:
                current = ROOM["cfg"].get(mid, {})
                if ROOM["active_model"] != mid or not current.get("enabled", False):
                    header, payload = None, b""
                else:
                    header, payload = {"error": f"{type(exc).__name__}: {exc}"}, b""
                    await asyncio.sleep(0.2)
            finally:
                if ROOM["paused"] or ROOM["active_model"] != mid:
                    await link.close_idle()
                ROOM["inference_busy_model"] = None
        if header is None:
            continue
        if ROOM["paused"] or ROOM["active_model"] != mid:
            continue
        header["model"] = mid
        header["frame_id"] = fid
        header["completed_at"] = time.time()
        ROOM["results"][mid] = (dict(header), frame, payload)
        data = to_browser(header) if "error" in header else to_browser(dict(header, frame_len=len(frame)), frame + payload)
        await push(ROOM["viewers"], data)


@app.on_event("startup")
async def start_loops():
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()

    def ignore_expected_windows_disconnects(active_loop, context):
        error = context.get("exception")
        if isinstance(error, ConnectionResetError) and getattr(error, "winerror", None) in (64, 10053, 10054):
            return
        if previous_handler is not None:
            previous_handler(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    # Windows Proactor can report a reset from an already-disconnected phone,
    # browser, or worker as an unhandled transport callback. These are normal
    # live-stream reconnects; unexpected exceptions still use Uvicorn's handler.
    loop.set_exception_handler(ignore_expected_windows_disconnects)
    for mid in WORKERS:
        asyncio.create_task(model_loop(mid))


@app.get("/")
async def viewer():
    return FileResponse(
        os.path.join(HERE, "live_viewer.html"),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/camera")
async def camera():
    return FileResponse(os.path.join(HERE, "live_camera.html"))


@app.get("/api/models")
async def api_models():
    static_info = {
        "uad": {"kind": "heat", "needs": "text"},
        "locate": {"kind": "heat", "needs": "choice", "options": [
            "carry", "catch", "cut", "cut_with", "drink_with", "eat", "hit", "hold", "jump", "kick", "lie_on", "open", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick", "swing", "take_photo", "throw", "type_on", "wash"
        ]},
        "affkernel": {"kind": "classes", "needs": "none", "class_names": [
            "contain", "cut", "display", "engine", "grasp", "hit", "pound", "support", "w-grasp"
        ]},
        "ooal": {"kind": "heat", "needs": "choice", "options": [
            "carry", "catch", "cut", "cut_with", "drink_with", "eat", "hit", "hold", "jump", "kick", "lie_on", "open", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick", "swing", "take_photo", "throw", "type_on", "wash"
        ]},
    }
    out = []
    for k, v in WORKERS.items():
        ok = await LINKS[k].online()
        out.append({
            "id": k, "label": v["label"], "online": ok, "available": True,
            "selected": k == ROOM["active_model"],
            "info": LINKS[k].info if ok else static_info[k],
        })
    return JSONResponse(out)


@app.get("/api/active-model")
async def api_active_model():
    return {
        "model": ROOM["active_model"], "generation": ROOM["worker_generation"],
        "paused": ROOM["paused"], "gpu_busy": ROOM["gpu_busy"],
        "inference_busy_model": ROOM["inference_busy_model"],
    }


@app.get("/api/info")
async def api_info():
    camera_url = PHONE_URL.rstrip("/") + "/camera" if PHONE_URL.startswith("https://") else ""
    return {"camera_url": camera_url, "secure_camera": bool(camera_url)}


@app.post("/api/gradio/select")
async def gradio_select(request: Request):
    data = await request.json()
    mid = str(data.get("model", ""))
    if mid not in WORKERS:
        return JSONResponse({"error": "Unknown live model."}, status_code=400)
    ROOM["gradio_mode"] = True
    ROOM["active_model"] = mid
    ROOM["gpu_busy"] = False
    ROOM["paused"] = False
    for key in WORKERS:
        ROOM["cfg"].setdefault(key, {}).update(enabled=(key == mid))
    return {"model": mid, "selected": True}


@app.post("/api/gradio/config")
async def gradio_config(request: Request):
    data = await request.json()
    mid = str(data.get("model", ""))
    if mid not in WORKERS:
        return JSONResponse({"error": "Unknown live model."}, status_code=400)
    cfg = ROOM["cfg"].setdefault(mid, {})
    if "task" in data:
        cfg["task"] = str(data["task"])
    if "thr" in data:
        try:
            cfg["thr"] = min(1.0, max(0.0, float(data["thr"])))
        except (TypeError, ValueError):
            return JSONResponse({"error": "Threshold must be numeric."}, status_code=400)
    ROOM["gradio_mode"] = True
    ROOM["active_model"] = mid
    ROOM["paused"] = ROOM["gpu_busy"]
    return {"model": mid, "config": cfg}


@app.post("/api/gradio/pause")
async def gradio_pause(request: Request):
    try:
        data = await request.json()
        if "gpu_busy" in data:
            ROOM["gpu_busy"] = bool(data["gpu_busy"])
    except Exception:
        pass
    for key in WORKERS:
        ROOM["cfg"].setdefault(key, {}).update(enabled=False)
    ROOM["gradio_mode"] = False
    ROOM["paused"] = True
    return {"paused": True}


@app.post("/api/gradio/refresh")
async def gradio_refresh(request: Request):
    data = await request.json()
    mid = str(data.get("model", ""))
    if mid not in WORKERS:
        return JSONResponse({"error": "Unknown live model."}, status_code=400)
    ROOM["gradio_mode"] = True
    ROOM["active_model"] = mid
    ROOM["gpu_busy"] = False
    ROOM["paused"] = False
    ROOM["worker_generation"] += 1
    for key in WORKERS:
        ROOM["cfg"].setdefault(key, {}).update(enabled=(key == mid))
    ROOM["results"].pop(mid, None)
    return {"model": mid, "refreshed": True}


@app.get("/api/gradio/state")
async def gradio_state(model: str = ""):
    online = {model: await LINKS[model].online()} if model in LINKS else {}
    result = ROOM["results"].get(model)
    return {
        "camera": bool(ROOM["cameras"]),
        "workers": online,
        "model_info": LINKS[model].info if model in LINKS and online.get(model) else None,
        "result": result is not None,
        "header": result[0] if result else None,
    }


@app.get("/api/gradio/result/{model}")
async def gradio_result(model: str):
    if model not in WORKERS:
        return JSONResponse({"error": "Unknown live model."}, status_code=404)
    result = ROOM["results"].get(model)
    if result is None:
        return Response(status_code=204)
    header, frame, payload = result
    if "error" in header:
        return JSONResponse(header, status_code=503)
    return Response(
        content=to_browser(dict(header, frame_len=len(frame)), frame + payload),
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/qr.png")
async def qr_png(u: str):
    if not u.startswith("https://"):
        return Response(status_code=400)
    try:
        import qrcode
    except ImportError:
        return Response(status_code=404)
    buf = io.BytesIO()
    qrcode.make(u).save(buf)
    return Response(buf.getvalue(), media_type="image/png")


@app.websocket("/ws")
async def ws_endpoint(sock: WebSocket, role: str = "viewer"):
    await sock.accept()
    if role == "camera":
        ROOM["cameras"].add(sock)
        await sock.send_text(json.dumps({"size": ROOM["size"]}))
        await push(ROOM["viewers"], json.dumps({"camera": True}), text=True)
    else:
        ROOM["viewers"].add(sock)
        await sock.send_text(json.dumps({"camera": bool(ROOM["cameras"])}))
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") is not None and role == "viewer":
                data = json.loads(msg["text"])
                for mid, vals in (data.get("cfg") or {}).items():
                    requested_enabled = bool(vals.get("enabled"))
                    ROOM["cfg"].setdefault(mid, {}).update(vals)
                    if ROOM["gpu_busy"]:
                        ROOM["cfg"][mid]["enabled"] = False
                    if requested_enabled and mid in WORKERS:
                        ROOM["active_model"] = mid
                        if not ROOM["gpu_busy"]:
                            ROOM["paused"] = False
                if "size" in data:
                    ROOM["size"] = int(data["size"])
                    await push(ROOM["cameras"], json.dumps({"size": ROOM["size"]}), text=True)
            elif msg.get("bytes") and role == "camera":
                ROOM["frame"] = msg["bytes"]
                ROOM["fid"] += 1
                await sock.send_text("ack")
    except Exception:
        pass
    finally:
        ROOM["viewers"].discard(sock)
        ROOM["cameras"].discard(sock)
        if role == "camera" and not ROOM["cameras"]:
            await push(ROOM["viewers"], json.dumps({"camera": False}), text=True)
        if role != "camera" and not ROOM["viewers"]:
            ROOM["gradio_mode"] = False


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description="Live gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--public-url", default="", help="https URL of the tunnel (used for the QR code)")
    ap.add_argument("--model", choices=list(WORKERS), default="locate")
    ap.add_argument("--ssl-cert", default=None)
    ap.add_argument("--ssl-key", default=None)
    a = ap.parse_args()

    global PHONE_URL
    ROOM["active_model"] = a.model
    PHONE_URL = a.public_url.rstrip("/") if a.public_url.startswith("https://") else (
        f"https://{lan_ip()}:{a.port}" if a.ssl_cert else "")
    print(f"[gateway] viewer: http://localhost:{a.port}/")
    if PHONE_URL:
        print(f"[gateway] phone:  {PHONE_URL}/camera")
    else:
        print("[gateway] phone QR disabled until an HTTPS tunnel is available")
    uvicorn.run(app, host=a.host, port=a.port,
                ssl_certfile=os.path.abspath(a.ssl_cert) if a.ssl_cert else None,
                ssl_keyfile=os.path.abspath(a.ssl_key) if a.ssl_key else None)


if __name__ == "__main__":
    main()
