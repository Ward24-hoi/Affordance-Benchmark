from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from .database import JobDatabase, utc_now


class JobManager:
    """Persistent background subprocess manager, one benchmark at a time."""

    TERMINAL_STATES = {
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }

    def __init__(
        self,
        database: JobDatabase,
        log_dir: str | Path,
        poll_interval: float = 0.5,
        terminate_timeout: float = 5.0,
    ):
        self.database = database
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.poll_interval = max(0.05, float(poll_interval))
        self.terminate_timeout = max(0.5, float(terminate_timeout))

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._process_lock = threading.RLock()
        self._processes: dict[str, subprocess.Popen] = {}
        self._cancel_events: dict[str, threading.Event] = {}

        self._shutdown_requested = False

        # Jobs left running after an application crash cannot be resumed
        # safely. Mark them interrupted instead of silently rerunning them.
        for job in self.database.list_jobs(limit=100000):
            if job["status"] == "running":
                self.database.update_job(
                    job["id"],
                    status="interrupted",
                    finished_at=utc_now(),
                    error="Application restarted while job was running.",
                )

    def start(self):
        with self._process_lock:
            if self._thread and self._thread.is_alive():
                return

            self._shutdown_requested = False
            self._stop_event.clear()

            self._thread = threading.Thread(
                target=self._worker_loop,
                name="benchmark-job-manager",
                daemon=True,
            )
            self._thread.start()

    def stop(self, wait: bool = True):
        """Stop accepting work and terminate the currently running job."""
        self._stop_event.set()

        with self._process_lock:
            self._shutdown_requested = True
            active = list(self._processes.items())

            for _, cancel_event in self._cancel_events.items():
                cancel_event.set()

        for _, process in active:
            self._terminate_process(process)

        if wait:
            thread = self._thread
            if thread and thread.is_alive():
                thread.join(timeout=self.terminate_timeout + 5)

    def submit(
        self,
        name: str,
        command: list[str],
        cwd: str | Path,
        env: dict[str, str] | None = None,
        metadata: dict | None = None,
    ) -> str:
        if not command or not isinstance(command, (list, tuple)):
            raise ValueError("Command must be a non-empty list of arguments.")

        command = [str(part) for part in command]
        cwd = Path(cwd).resolve()

        if not cwd.is_dir():
            raise FileNotFoundError(f"Working directory not found: {cwd}")

        if self._shutdown_requested:
            raise RuntimeError("JobManager is shutting down.")

        return self.database.create_job(
            name=name,
            command=command,
            cwd=cwd,
            env=env,
            metadata=metadata,
        )

    def cancel(self, job_id: str):
        job = self.database.get_job(job_id)

        if not job:
            raise KeyError(f"Unknown job: {job_id}")

        status = job["status"]

        if status in self.TERMINAL_STATES:
            return

        if status == "queued":
            self.database.update_job(
                job_id,
                status="cancelled",
                finished_at=utc_now(),
                error="Cancelled before execution.",
            )
            return

        if status != "running":
            return

        with self._process_lock:
            cancel_event = self._cancel_events.get(job_id)

            if cancel_event is None:
                cancel_event = threading.Event()
                self._cancel_events[job_id] = cancel_event

            cancel_event.set()
            process = self._processes.get(job_id)

        if process and process.poll() is None:
            self._terminate_process(process)

    def _worker_loop(self):
        while not self._stop_event.is_set():
            job = self.database.claim_next_job()

            if job is None:
                self._stop_event.wait(self.poll_interval)
                continue

            if self._stop_event.is_set():
                # The job has already been claimed. Do not launch it during
                # shutdown; leave an explicit terminal state.
                self.database.update_job(
                    job["id"],
                    status="cancelled",
                    finished_at=utc_now(),
                    error="Application shutdown before process launch.",
                )
                break

            self._execute(job)

    def _create_process(self, command, cwd, env):
        kwargs = {
            "args": command,
            "cwd": cwd,
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "shell": False,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }

        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        return subprocess.Popen(**kwargs)

    def _terminate_process(self, process):
        """Terminate the complete process tree, with a graceful first step."""
        if process.poll() is not None:
            return

        if os.name == "nt":
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
                process.wait(timeout=self.terminate_timeout)
                return
            except (OSError, subprocess.TimeoutExpired, ValueError):
                pass

            # taskkill /T also terminates descendants started by the worker.
            try:
                subprocess.run(
                    [
                        "taskkill",
                        "/PID",
                        str(process.pid),
                        "/T",
                        "/F",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self.terminate_timeout,
                    check=False,
                    creationflags=getattr(
                        subprocess, "CREATE_NO_WINDOW", 0
                    ),
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=self.terminate_timeout)
                return
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass

        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass

    def _execute(self, job: dict):
        job_id = job["id"]
        log_path = self.log_dir / f"{job_id}.log"

        cancel_event = threading.Event()

        with self._process_lock:
            self._cancel_events[job_id] = cancel_event
            if self._shutdown_requested:
                cancel_event.set()

        self.database.update_job(
            job_id,
            log_path=str(log_path),
        )

        env = os.environ.copy()
        env.update({
            str(key): str(value)
            for key, value in (job.get("env") or {}).items()
        })

        process = None
        exit_code = None
        error = None

        try:
            with log_path.open(
                "w",
                encoding="utf-8",
                errors="replace",
            ) as log:
                log.write(f"Job: {job['name']}\n")
                log.write(f"ID: {job_id}\n")
                log.write(f"Working directory: {job['cwd']}\n")
                log.write(f"Command: {job['command']}\n")
                log.write(f"Started: {utc_now()}\n")
                log.write("-" * 70 + "\n")
                log.flush()

                if cancel_event.is_set() or self._stop_event.is_set():
                    cancel_event.set()
                else:
                    process = self._create_process(
                        job["command"],
                        job["cwd"],
                        env,
                    )

                    with self._process_lock:
                        self._processes[job_id] = process
                        should_terminate = (
                            cancel_event.is_set()
                            or self._shutdown_requested
                        )

                    if should_terminate:
                        cancel_event.set()
                        self._terminate_process(process)

                    # Stream output to the persistent job log.
                    if process.stdout is not None:
                        for line in process.stdout:
                            log.write(line)
                            log.flush()

                    exit_code = process.wait()

                log.write("\n" + "-" * 70 + "\n")
                log.write(f"Exit code: {exit_code}\n")
                log.write(f"Finished: {utc_now()}\n")

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            try:
                with log_path.open(
                    "a",
                    encoding="utf-8",
                    errors="replace",
                ) as log:
                    log.write(f"\nERROR: {error}\n")
            except OSError:
                pass

            if process and process.poll() is None:
                self._terminate_process(process)

        finally:
            with self._process_lock:
                self._processes.pop(job_id, None)
                self._cancel_events.pop(job_id, None)

        if cancel_event.is_set():
            status = "cancelled"
            error = error or "Job cancelled."
        elif error is not None:
            status = "failed"
        elif exit_code == 0:
            status = "completed"
        else:
            status = "failed"
            error = error or f"Process exited with code {exit_code}."

        self.database.update_job(
            job_id,
            status=status,
            exit_code=exit_code,
            finished_at=utc_now(),
            error=error,
        )