"""
One-click launcher: model workers + phone tunnel + live gateway.

    .venv\\Scripts\\python.exe live\\live_start.py        (or double-click live_start.bat)

Model paths and Python environments come from the active benchmark registry.

Environment:
    LIVE_AFFKERNEL_TRT = auto | on | off   (default off; faster startup) TensorRT for the AffKernel worker
"""
import argparse
import atexit
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PORT = 8000
PROJECT = Path(__file__).resolve().parent.parent
LIVE = PROJECT / "live"
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
procs = []
WORKER_PORTS_BY_PID = {}
MANAGED = False
WORKER_PORTS = {"uad": 9101, "affkernel": 9102, "locate": 9103, "ooal": 9105}
# AffKernel may need a long first start while TensorRT compiles (cached afterwards).
READY_TIMEOUT = {"uad": 300, "affkernel": 900, "locate": 600, "ooal": 300}
MAX_RESTARTS = 5


def _recv_exact(conn, count):
    data = bytearray()
    while len(data) < count:
        chunk = conn.recv(count - len(data))
        if not chunk:
            raise ConnectionError("worker closed before acknowledging shutdown")
        data.extend(chunk)
    return bytes(data)


def request_worker_shutdown(port, timeout=2.0):
    """Ask a finished worker to exit cleanly before using taskkill as fallback."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as conn:
        conn.settimeout(timeout)
        header = json.dumps({"op": "shutdown"}).encode("utf-8")
        conn.sendall(struct.pack(">II", len(header), 0) + header)
        fixed = _recv_exact(conn, 8)
        header_len, payload_len = struct.unpack(">II", fixed)
        _recv_exact(conn, header_len + payload_len)


def wait_worker_ready(process, port, timeout=300):
    """Wait until a model has finished initialization and answers its info RPC."""
    deadline = time.monotonic() + timeout
    header = json.dumps({"op": "info"}).encode("utf-8")
    packet = struct.pack(">II", len(header), 0) + header
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.8) as conn:
                conn.settimeout(0.8)
                conn.sendall(packet)
                sizes = _recv_exact(conn, 8)
                header_len, payload_len = struct.unpack(">II", sizes)
                _recv_exact(conn, header_len + payload_len)
                return True
        except OSError:
            time.sleep(0.5)
    return False


# ----------------------------------------------------------------- stale cleanup
def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pids_listening_on(port):
    pids = set()
    try:
        if os.name == "nt":
            out = subprocess.run(["netstat", "-ano", "-p", "tcp"], capture_output=True, text=True).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                    pids.add(int(parts[4]))
        else:
            out = subprocess.run(["lsof", "-t", "-i", f"TCP:{port}", "-sTCP:LISTEN"],
                                 capture_output=True, text=True).stdout
            pids.update(int(x) for x in out.split())
    except Exception:
        pass
    pids.discard(os.getpid())
    return pids


def kill_pid(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def wait_port_free(port, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not port_in_use(port):
            return True
        time.sleep(0.25)
    return not port_in_use(port)


def free_worker_port(port, label):
    """A leftover worker from a previous run would answer instead of the new one."""
    if not port_in_use(port):
        return True
    print(f"[start] port {port} ({label}) is busy; stopping the leftover worker", flush=True)
    try:
        request_worker_shutdown(port)
    except Exception:
        pass
    if wait_port_free(port, 5):
        return True
    for pid in pids_listening_on(port):
        kill_pid(pid)
    if wait_port_free(port, 5):
        return True
    print(f"[start] WARNING: port {port} ({label}) is still in use by another program", flush=True)
    return False


def gateway_alive():
    try:
        with urllib.request.urlopen(f"http://localhost:{PORT}/api/info", timeout=1):
            return True
    except Exception:
        return False


def free_gateway_port():
    if not port_in_use(PORT):
        return
    if gateway_alive():
        print(f"[start] a leftover gateway is running on port {PORT}; stopping it", flush=True)
        for pid in pids_listening_on(PORT):
            kill_pid(pid)
        if wait_port_free(PORT, 8):
            return
    print(f"[start] ERROR: port {PORT} is used by another program. Close it and start again.", flush=True)
    sys.exit(1)


# ----------------------------------------------------------------- process control
def spawn(args, console=True):
    args = [str(x) for x in args]
    if MANAGED:
        console = False
    if console and os.name == "nt":
        p = subprocess.Popen(["cmd", "/k"] + args, creationflags=NEW_CONSOLE, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    else:
        p = subprocess.Popen(args, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    procs.append(p)
    return p


def stop_all():
    for p in list(procs):
        stop_process(p)


def stop_process(p):
    if p is None:
        return
    if p.poll() is not None:
        if p in procs:
            procs.remove(p)
        return
    port = WORKER_PORTS_BY_PID.get(p.pid)
    if port is not None:
        try:
            request_worker_shutdown(port)
            p.wait(timeout=5)
        except Exception:
            pass
        if p.poll() is not None:
            WORKER_PORTS_BY_PID.pop(p.pid, None)
            if p in procs:
                procs.remove(p)
            return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        p.terminate()
    try:
        p.wait(timeout=10)
    except Exception:
        pass
    if p in procs:
        procs.remove(p)
    WORKER_PORTS_BY_PID.pop(p.pid, None)


def install_exit_handlers():
    """Make sure workers/tunnel/gateway die with the launcher (also on SIGTERM)."""
    atexit.register(stop_all)

    def _exit(_signum, _frame):
        sys.exit(0)  # runs the finally blocks and atexit

    for name in ("SIGTERM", "SIGBREAK", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _exit)
            except (ValueError, OSError):
                pass


def worker_command(model_key, runner):
    scripts = {
        "uad": "live_worker_uad.py",
        "affkernel": "live_worker_affkernel.py",
        "locate": "live_worker_locate.py",
        "ooal": "live_worker_ooal.py",
    }
    script = scripts[model_key]
    info = runner.inspect_method(model_key, include_provenance=False)
    repo = info.get("repo")
    checkpoint = info.get("checkpoint")
    config = info.get("config")
    python_exe = info.get("python") or sys.executable
    if model_key == "locate":
        checkpoint = (info.get("dataset_checkpoints") or {}).get("agd20k_unseen") or checkpoint
    extra = ["--repo", repo, "--ckpt", checkpoint]
    if model_key == "uad":
        extra += ["--config", config]
    elif model_key == "affkernel" and config:
        extra += ["--config", config]
        trt_mode = os.environ.get("LIVE_AFFKERNEL_TRT", "off").lower()
        if trt_mode in {"auto", "on", "off"}:
            extra += ["--trt", trt_mode]
    elif model_key == "ooal":
        extra += ["--divide", "Unseen", "--port", str(WORKER_PORTS[model_key])]
    required = [python_exe, repo, checkpoint, LIVE / script]
    if model_key in {"uad", "affkernel"}:
        required.append(config)
    missing = [str(path) for path in required if not path or not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"{info.get('name', model_key)} is missing {missing[0]}")
    return [python_exe, LIVE / script, *extra], info


def start_worker(model_key, runner):
    try:
        command, info = worker_command(model_key, runner)
    except Exception as exc:
        print(f"[start] could not start {model_key}: {exc}", flush=True)
        return None
    free_worker_port(WORKER_PORTS[model_key], model_key)
    print(f"[start] starting {info['name']} worker", flush=True)
    process = spawn(command)
    WORKER_PORTS_BY_PID[process.pid] = WORKER_PORTS[model_key]
    return process


def start_gateway(selected_model, public):
    command = [sys.executable, LIVE / "live_gateway.py", "--model", selected_model]
    if public:
        command += ["--public-url", public]
    process = spawn(command)
    for _ in range(60):
        if process.poll() is not None:
            break
        if gateway_alive():
            return process
        time.sleep(0.5)
    if process.poll() is not None:
        print(f"[start] ERROR: live gateway exited with code {process.returncode}", flush=True)
    else:
        print("[start] WARNING: live gateway did not answer within 30 s", flush=True)
    return process


def main():
    global MANAGED
    parser = argparse.ArgumentParser(description="Start the dashboard live demo workers.")
    parser.add_argument("--managed", action="store_true", help="run in the background under dashboard control")
    parser.add_argument("--model", choices=["uad", "affkernel", "locate", "ooal"], help="initially selected model")
    args = parser.parse_args()
    MANAGED = args.managed
    install_exit_handlers()

    try:
        import qrcode  # noqa: F401
    except ImportError:
        print("[start] installing qrcode ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "qrcode[pil]"])

    try:
        import websockets  # noqa: F401  (uvicorn needs it for WebSocket support)
    except ImportError:
        print("[start] installing websockets ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "websockets"])

    # Use the active benchmark registry as the single source of truth. The
    # old root-level models.py was removed when configuration moved into the
    # registry, so importing it made this launcher fail before startup.
    import runner

    # Leftovers of a previous run (e.g. hard-killed by the dashboard) hold ports and VRAM.
    free_gateway_port()
    for key, port in WORKER_PORTS.items():
        free_worker_port(port, key)

    selected_model = args.model or "locate"
    worker_processes = {}
    preload_attempted = False
    worker_retry_after = {}
    model_keys = ("uad", "affkernel", "locate", "ooal")
    if not MANAGED:
        # Keep one model resident to avoid loading several checkpoints into
        # the laptop GPU. Model changes in managed dashboard mode start the
        # newly selected worker on demand.
        first_worker = start_worker(selected_model, runner)
        if first_worker is not None:
            worker_processes[selected_model] = first_worker
    else:
        # In managed mode the selected model used to start only after the HTTPS
        # tunnel and gateway were up, so its (slow) loading waited for them.
        # Start it now so it loads in parallel with the tunnel negotiation.
        early_worker = start_worker(selected_model, runner)
        if early_worker is not None:
            worker_processes[selected_model] = early_worker
            preload_attempted = True

    public = ""
    tunnel = None
    cf = shutil.which("cloudflared") or next((p for p in (
        r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
        r"C:\Program Files\cloudflared\cloudflared.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe")) if os.path.exists(p)), None)
    if cf:
        # Quick tunnels can take a little while to negotiate. Retry over TCP
        # if QUIC is unavailable on the current network.
        for attempt, (protocol, timeout_s) in enumerate(((None, 25), ("http2", 35)), 1):
            print(f"[start] opening HTTPS tunnel (attempt {attempt}/2) ...", flush=True)
            found, tunnel_lines = [], []
            tunnel_command = [cf, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"]
            if protocol:
                tunnel_command += ["--protocol", protocol]
            tun = subprocess.Popen(
                tunnel_command,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1)
            procs.append(tun)

            def read_tunnel_output(process=tun, found_lines=found, logs=tunnel_lines):
                # Keep draining the pipe for the whole lifetime of the tunnel,
                # otherwise cloudflared can block on a full stdout buffer.
                for line in process.stdout:
                    line = line.rstrip()
                    if line:
                        logs.append(line)
                        del logs[:-50]
                    hit = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line, re.I)
                    if hit and not found_lines:
                        found_lines.append(hit.group(0))

            threading.Thread(target=read_tunnel_output, daemon=True).start()
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and not found and tun.poll() is None:
                time.sleep(0.25)
            if found:
                public = found[0]
                tunnel = tun
                break
            stop_process(tun)
            for line in tunnel_lines[-8:]:
                print(f"[cloudflared] {line}", flush=True)
            if attempt < 2:
                time.sleep(2)
    if public:
        print(f"[start] phone link: {public}/camera")
    elif cf:
        print("[start] HTTPS tunnel could not be established after two attempts. Phone QR is disabled; check the cloudflared messages above.", flush=True)
    else:
        print("[start] cloudflared not found. A phone camera needs https: winget install Cloudflare.cloudflared")

    gateway = start_gateway(selected_model, public)

    def revive_gateway(state):
        """Restart the gateway if it died (limited, with backoff)."""
        if state["gateway"].poll() is None or state["gateway_restarts"] >= MAX_RESTARTS:
            return
        state["gateway_restarts"] += 1
        print(f"[start] gateway stopped; restarting ({state['gateway_restarts']}/{MAX_RESTARTS})", flush=True)
        stop_process(state["gateway"])
        time.sleep(min(2 * state["gateway_restarts"], 10))
        state["gateway"] = start_gateway(state["selected_model"], public)

    def check_tunnel(state):
        if tunnel is not None and tunnel.poll() is not None and not state["tunnel_reported"]:
            state["tunnel_reported"] = True
            print("[start] WARNING: the HTTPS tunnel stopped. The phone link no longer works; restart the live demo to get a new one.", flush=True)

    state = {"gateway": gateway, "gateway_restarts": 0, "selected_model": selected_model, "tunnel_reported": False}

    if MANAGED:
        print("[start] Only the selected model will be loaded; switching loads the next model on demand.", flush=True)
    print("\n[start] Live services are ready. Open Run > Live demo in dashboard.py.")
    print("[start] The phone QR code and live output are shown in Gradio.")
    if MANAGED:
        print("[start] Managed by the Gradio dashboard; stop/restart it there.")
        try:
            generation = 0

            def stop_resident_workers():
                for process in list(worker_processes.values()):
                    stop_process(process)
                worker_processes.clear()

            def preload_resident_worker(key):
                current = worker_processes.get(key)
                if current is not None and current.poll() is None:
                    return
                if current is not None:
                    worker_processes.pop(key, None)
                process = start_worker(key, runner)
                if process is None:
                    worker_retry_after[key] = time.monotonic() + 15
                    return
                worker_processes[key] = process
                if wait_worker_ready(process, WORKER_PORTS[key], READY_TIMEOUT.get(key, 300)):
                    worker_retry_after.pop(key, None)
                    print(f"[start] {key} is ready.", flush=True)
                else:
                    worker_processes.pop(key, None)
                    stop_process(process)
                    worker_retry_after[key] = time.monotonic() + 15

            while True:
                revive_gateway(state)
                check_tunnel(state)
                try:
                    with urllib.request.urlopen(f"http://localhost:{PORT}/api/active-model", timeout=1) as request:
                        active = json.loads(request.read().decode("utf-8"))
                    requested_model = active.get("model", selected_model)
                    requested_generation = int(active.get("generation", generation))
                    if requested_model in model_keys:
                        old_inference_active = active.get("inference_busy_model") == selected_model
                        if active.get("paused") and not old_inference_active:
                            stop_resident_workers()
                            preload_attempted = False
                            selected_model = requested_model
                            generation = requested_generation
                        elif not active.get("paused") and not old_inference_active:
                            if not worker_processes and not preload_attempted:
                                preload_resident_worker(requested_model)
                                preload_attempted = True
                            elif requested_generation != generation:
                                previous = worker_processes.pop(requested_model, None)
                                if previous is not None:
                                    stop_process(previous)
                                process = start_worker(requested_model, runner)
                                if process is not None:
                                    worker_processes[requested_model] = process
                                    if not wait_worker_ready(process, WORKER_PORTS[requested_model],
                                                             READY_TIMEOUT.get(requested_model, 300)):
                                        worker_processes.pop(requested_model, None)
                                        stop_process(process)
                                        worker_retry_after[requested_model] = time.monotonic() + 15
                                generation = requested_generation
                            elif (requested_model not in worker_processes
                                  or worker_processes[requested_model].poll() is not None):
                                if time.monotonic() >= worker_retry_after.get(requested_model, 0):
                                    # If preloading exceeded VRAM, free the idle
                                    # workers before retrying this selected model.
                                    stop_resident_workers()
                                    worker_processes.pop(requested_model, None)
                                    worker_retry_after[requested_model] = time.monotonic() + 15
                                    selected_model = requested_model
                                    process = start_worker(requested_model, runner)
                                    if process is not None:
                                        worker_processes[requested_model] = process
                                        if wait_worker_ready(process, WORKER_PORTS[requested_model],
                                                             READY_TIMEOUT.get(requested_model, 300)):
                                            worker_retry_after.pop(requested_model, None)
                                        else:
                                            worker_processes.pop(requested_model, None)
                                            stop_process(process)
                            selected_model = requested_model
                            state["selected_model"] = requested_model
                except Exception:
                    pass
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            stop_all()
    else:
        def report_ready():
            process = worker_processes.get(selected_model)
            if process is None:
                return
            if wait_worker_ready(process, WORKER_PORTS[selected_model], READY_TIMEOUT.get(selected_model, 300)):
                print(f"[start] {selected_model} is ready.", flush=True)
            else:
                print(f"[start] WARNING: {selected_model} did not become ready.", flush=True)

        def supervise():
            restarts = 0
            while True:
                time.sleep(2)
                revive_gateway(state)
                check_tunnel(state)
                process = worker_processes.get(selected_model)
                if process is not None and process.poll() is not None and restarts < MAX_RESTARTS:
                    restarts += 1
                    print(f"[start] {selected_model} worker stopped (code {process.returncode}); "
                          f"restarting ({restarts}/{MAX_RESTARTS})", flush=True)
                    stop_process(process)
                    time.sleep(min(3 * restarts, 15))
                    new_process = start_worker(selected_model, runner)
                    if new_process is not None:
                        worker_processes[selected_model] = new_process
                        if wait_worker_ready(new_process, WORKER_PORTS[selected_model],
                                             READY_TIMEOUT.get(selected_model, 300)):
                            print(f"[start] {selected_model} is ready.", flush=True)
                            restarts = 0

        threading.Thread(target=report_ready, daemon=True).start()
        threading.Thread(target=supervise, daemon=True).start()
        try:
            input("[start] Press Enter here to stop everything.\n")
        finally:
            stop_all()


if __name__ == "__main__":
    main()