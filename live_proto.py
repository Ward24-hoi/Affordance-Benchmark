"""Framing helpers shared by the live gateway and the model workers (stdlib only).

Message = [u32 header length][u32 payload length][JSON header][payload bytes]
"""
import json
import socket
import struct

HEAD = struct.Struct(">II")


def pack(header, payload=b""):
    h = json.dumps(header).encode("utf-8")
    return HEAD.pack(len(h), len(payload)) + h + payload


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock):
    hl, pl = HEAD.unpack(recv_exact(sock, HEAD.size))
    header = json.loads(recv_exact(sock, hl).decode("utf-8"))
    payload = recv_exact(sock, pl) if pl else b""
    return header, payload


def serve(host, port, handler):
    """Serve one gateway connection at a time; handler(header, payload) -> (header, payload)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[worker] listening on {host}:{port}", flush=True)
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                header, payload = recv_msg(conn)
                if header.get("op") == "shutdown":
                    conn.sendall(pack({"stopped": True}))
                    return
                try:
                    out_header, out_payload = handler(header, payload)
                except Exception as exc:  # keep the worker alive on a bad frame
                    out_header, out_payload = {"error": f"{type(exc).__name__}: {exc}"}, b""
                conn.sendall(pack(out_header, out_payload))
        except (EOFError, OSError):
            pass
        finally:
            conn.close()
    srv.close()


def blank_jpeg(size=224):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (size, size)).save(buf, format="JPEG")
    return buf.getvalue()
