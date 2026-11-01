"""Durable asynchronous job management for RiNALMo MCP."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from lib.path_utils import (
    allowed_roots,
    resolve_allowed_directory,
    resolve_allowed_path,
    validate_job_id,
)

_JOB_RUNNER = (
    "import pathlib, subprocess, sys\n"
    "completed = subprocess.run(sys.argv[2:])\n"
    "pathlib.Path(sys.argv[1]).write_text("
    "str(completed.returncode), encoding='ascii')\n"
    "raise SystemExit(completed.returncode)\n"
)

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobManager:
    """Manage subprocess jobs and their durable metadata."""

    def __init__(self, jobs_dir: Path | None = None):
        self.jobs_dir = resolve_allowed_directory(
            jobs_dir or Path(__file__).parent.parent.parent / "jobs", create=True
        )
        self.script_root = Path(__file__).parent.parent.parent
        self.scripts_dir = self.script_root / "scripts"
        self._running_jobs: dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()
        self._recover_interrupted_jobs()
        logger.info(f"Job manager initialized with jobs_dir: {self.jobs_dir}")
        logger.info(f"Scripts directory: {self.scripts_dir}")

    def _now(self) -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def _job_dir(self, job_id: str) -> Path:
        validate_job_id(job_id)
        path = (self.jobs_dir / job_id).resolve()
        if path.parent != self.jobs_dir or not path.is_relative_to(self.jobs_dir):
            raise ValueError("Job path escapes jobs root")
        return path

    def _save_metadata(self, job_id: str, metadata: dict[str, Any]) -> None:
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        target = job_dir / "metadata.json"
        with self._lock:
            temporary = job_dir / f"metadata-{uuid.uuid4().hex}.tmp"
            temporary.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(target)

    def _load_metadata(self, job_id: str) -> dict[str, Any] | None:
        try:
            meta_file = self._job_dir(job_id) / "metadata.json"
        except (ValueError, OSError):
            return None
        if not meta_file.is_file():
            return None
        try:
            value = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error(f"Failed to load metadata for job {job_id}: {exc}")
            return None
        return value if isinstance(value, dict) else None

    def _recover_interrupted_jobs(self) -> None:
        for job_dir in self.jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            try:
                validate_job_id(job_dir.name)
            except ValueError:
                continue
            metadata = self._load_metadata(job_dir.name)
            if metadata and metadata.get("status") in {"pending", "running"}:
                self._reconcile_job_metadata(job_dir.name, metadata)

    @staticmethod
    def _process_start_ticks(pid: int) -> int | None:
        """Return the Linux process start tick used to detect PID reuse."""
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
            fields = stat.rsplit(")", 1)[1].split()
            return int(fields[19])
        except (OSError, IndexError, ValueError):
            return None

    def _process_alive(self, pid: int, start_ticks: int | None) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        except OSError:
            return False
        current_ticks = self._process_start_ticks(pid)
        if current_ticks is None:
            return False
        return start_ticks is None or current_ticks == start_ticks

    def _reconcile_job_metadata(
        self, job_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """Reconcile a persisted running job after a server restart."""
        with self._lock:
            status = metadata.get("status")
            if status not in {JobStatus.PENDING.value, JobStatus.RUNNING.value}:
                return metadata
            job_dir = self._job_dir(job_id)
            exit_file = job_dir / "exit_code"
            if exit_file.is_file():
                try:
                    returncode = int(exit_file.read_text(encoding="ascii").strip())
                except (OSError, ValueError):
                    returncode = None
                if returncode is not None:
                    metadata["returncode"] = returncode
                    if returncode != 0:
                        metadata["status"] = JobStatus.FAILED.value
                        metadata["error"] = f"Process exited with code {returncode}"
                    else:
                        args = metadata.get("args") or {}
                        output_roots = self._output_roots(job_dir, args)
                        metadata["output_roots"] = [str(path) for path in output_roots]
                        outputs = self._discover_outputs(
                            *output_roots,
                            newer_than_ns=metadata.get("started_ns"),
                        )
                        metadata["output_files"] = [str(path) for path in outputs]
                        if metadata.get("require_output", True) and not outputs:
                            metadata["status"] = JobStatus.FAILED.value
                            metadata["error"] = (
                                "Job completed without discovering a "
                                "non-empty output artifact"
                            )
                        else:
                            metadata["status"] = JobStatus.COMPLETED.value
                            metadata["error"] = None
                    metadata["completed_at"] = self._now()
                    self._save_metadata(job_id, metadata)
                    return metadata

            pid_value = metadata.get("pid")
            try:
                pid = int(pid_value) if pid_value is not None else None
            except (TypeError, ValueError):
                pid = None
            start_ticks_value = metadata.get("pid_start_time")
            try:
                start_ticks = (
                    int(start_ticks_value)
                    if start_ticks_value is not None
                    else None
                )
            except (TypeError, ValueError):
                start_ticks = None
            if pid is not None and self._process_alive(pid, start_ticks):
                return metadata
            process = self._running_jobs.get(job_id)
            if process is not None and process.poll() is None:
                return metadata

            metadata["status"] = JobStatus.FAILED.value
            metadata["error"] = "Job was interrupted by a server restart"
            metadata["completed_at"] = self._now()
            self._save_metadata(job_id, metadata)
            return metadata

    def _command_for(
        self,
        script_path: Path,
        args: dict[str, Any],
        job_dir: Path,
    ) -> list[str]:
        python_exe = Path(
            os.environ.get("RINALMO_PYTHON", self.script_root / "env" / "bin" / "python")
        )
        if not python_exe.is_file():
            raise FileNotFoundError(f"Job interpreter not found: {python_exe}")

        command = [str(python_exe), str(script_path)]
        is_batch = script_path.name == "analyze_rna_batch.py"
        output_value = args.get("output_dir") or args.get("output_file")
        output_format = str(args.get("output_format") or args.get("format") or "npz")

        aliases = {
            "input_file": "input",
            "input_files": "input-files",
            "config_file": "config",
            "model_name": "model-name",
            "batch_size": "batch-size",
            "max_sequences_per_file": "max-sequences",
            "analysis_type": "analysis-type",
            "output_format": "format",
            "threshold": "thresholds",
            "include_contact_maps": None,
        }
        skip = {"job_name", "output_dir", "output_file", "format", "use_mock"}

        if output_value:
            output_dir = resolve_allowed_directory(
                self._job_path(output_value), create=True
            )
            if is_batch:
                output_path = output_dir
            else:
                suffix = ".json" if output_format == "json" else ".npz"
                output_path = output_dir / f"{script_path.stem}{suffix}"
        else:
            output_path = job_dir / "outputs"
            output_path.mkdir(parents=True, exist_ok=True)
            if not is_batch:
                suffix = ".json" if output_format == "json" else ".npz"
                output_path = output_path / f"{script_path.stem}{suffix}"

        if bool(args.get("use_mock")):
            command.append("--use-mock")

        for key, value in args.items():
            if key in skip or value is None:
                continue
            if key == "include_contact_maps":
                if value is False:
                    command.append("--no-contact-maps")
                continue
            if isinstance(value, bool):
                if value:
                    command.append(f"--{aliases.get(key, key.replace('_', '-'))}")
                continue
            if isinstance(value, (list, tuple)):
                value = ",".join(str(item) for item in value)
            option = aliases.get(key, key.replace("_", "-"))
            command.extend([f"--{option}", str(value)])

        command.extend(["--output", str(resolve_allowed_path(output_path, must_exist=False))])
        return command

    def _job_path(self, value: str | Path) -> Path:
        """Resolve persisted relative paths against the project root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.script_root / path

    def submit_job(
        self,
        script_path: str,
        args: dict[str, Any],
        job_name: str | None = None,
        *,
        require_output: bool = True,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:8]
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)

        if not Path(script_path).is_absolute():
            resolved_script = self.scripts_dir / script_path
        else:
            resolved_script = Path(script_path)
        resolved_script = resolve_allowed_path(resolved_script, must_exist=True)

        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"rna_job_{job_id}",
            "script": str(resolved_script),
            "args": args,
            "status": JobStatus.PENDING.value,
            "submitted_at": self._now(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "cancel_requested": False,
            "require_output": require_output,
            "output_files": [],
        }
        self._save_metadata(job_id, metadata)
        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, resolved_script, args, job_dir, require_output, timeout_seconds),
            daemon=True,
        )
        thread.start()
        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress.",
        }

    def _run_job(
        self,
        job_id: str,
        script_path: Path,
        args: dict[str, Any],
        job_dir: Path,
        require_output: bool,
        timeout_seconds: float | None,
    ) -> None:
        started_ns = time.time_ns()
        process: subprocess.Popen | None = None
        # Hold the lock across the cancellation check and process registration.
        # cancel_job uses the same lock, so an immediate cancel cannot race a
        # job into running state after the user was told it was cancelled.
        with self._lock:
            metadata = self._load_metadata(job_id) or {}
            if metadata.get("cancel_requested") or metadata.get("status") == JobStatus.CANCELLED.value:
                metadata["status"] = JobStatus.CANCELLED.value
                metadata["cancel_requested"] = True
                metadata["completed_at"] = self._now()
                self._save_metadata(job_id, metadata)
                return
            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = self._now()
            self._save_metadata(job_id, metadata)
            try:
                command = self._command_for(script_path, args, job_dir)
                logger.info(f"Job {job_id} starting: {' '.join(command)}")
                log_file = job_dir / "job.log"
                exit_file = job_dir / "exit_code"
                launcher_command = [
                    sys.executable,
                    "-c",
                    _JOB_RUNNER,
                    str(exit_file),
                    *command,
                ]
                with log_file.open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        launcher_command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=str(self.script_root),
                        env=dict(
                            os.environ,
                            PYTHONPATH=f"{self.scripts_dir}:{self.script_root / 'src'}",
                        ),
                        start_new_session=True,
                    )
                self._running_jobs[job_id] = process
                metadata["pid"] = process.pid
                metadata["pid_start_time"] = self._process_start_ticks(process.pid)
                metadata["started_ns"] = started_ns
                self._save_metadata(job_id, metadata)
            except Exception as exc:
                metadata["status"] = JobStatus.FAILED.value
                metadata["error"] = str(exc)
                metadata["completed_at"] = self._now()
                self._save_metadata(job_id, metadata)
                return

        try:
            if process is None:
                raise RuntimeError("Job process was not started")
            process.wait(timeout=timeout_seconds)

            latest = self._load_metadata(job_id) or {}
            metadata["cancel_requested"] = latest.get(
                "cancel_requested", metadata.get("cancel_requested", False)
            )
            if metadata.get("cancel_requested"):
                metadata["status"] = JobStatus.CANCELLED.value
                metadata["completed_at"] = self._now()
            elif process.returncode != 0:
                metadata["status"] = JobStatus.FAILED.value
                metadata["error"] = f"Process exited with code {process.returncode}"
            else:
                output_roots = self._output_roots(job_dir, args)
                metadata["output_roots"] = [str(path) for path in output_roots]
                outputs = self._discover_outputs(
                    *output_roots, newer_than_ns=started_ns
                )
                metadata["output_files"] = [str(path) for path in outputs]
                if require_output and not outputs:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = "Job completed without discovering a non-empty output artifact"
                else:
                    metadata["status"] = JobStatus.COMPLETED.value
            metadata["returncode"] = process.returncode
        except subprocess.TimeoutExpired:
            if process is not None:
                self._terminate(process)
            metadata["status"] = JobStatus.FAILED.value
            metadata["error"] = f"Job exceeded timeout of {timeout_seconds} seconds"
        except Exception as exc:
            if process is not None:
                self._terminate(process)
            metadata["status"] = JobStatus.FAILED.value
            metadata["error"] = str(exc)
        finally:
            if process is not None and process.returncode is None:
                self._terminate(process)
            latest = self._load_metadata(job_id) or {}
            metadata["cancel_requested"] = latest.get(
                "cancel_requested", metadata.get("cancel_requested", False)
            )
            if metadata.get("cancel_requested"):
                metadata["status"] = JobStatus.CANCELLED.value
            metadata["completed_at"] = metadata.get("completed_at") or self._now()
            self._save_metadata(job_id, metadata)
            with self._lock:
                self._running_jobs.pop(job_id, None)

    def _output_roots(
        self, job_dir: Path, args: dict[str, Any]
    ) -> list[Path]:
        roots = [job_dir]
        if args.get("output_dir"):
            roots.append(
                resolve_allowed_path(
                    self._job_path(args["output_dir"]), must_exist=False
                )
            )
        elif args.get("output_file"):
            resolved = resolve_allowed_path(
                self._job_path(args["output_file"]), must_exist=False
            )
            roots.append(resolved.parent)
        return list(dict.fromkeys(roots))

    @staticmethod
    def _discover_outputs(
        *roots: Path, newer_than_ns: int | None = None
    ) -> list[Path]:
        outputs: dict[Path, None] = {}
        for root in roots:
            candidates = [root] if root.is_file() else root.rglob("*")
            for path in candidates:
                if (
                    path.is_file()
                    and path.suffix.lower() in {".npz", ".json"}
                    and path.stat().st_size > 0
                    and path.name != "metadata.json"
                    and (
                        newer_than_ns is None
                        or path.stat().st_mtime_ns >= newer_than_ns
                    )
                ):
                    outputs[path] = None
        return sorted(outputs)

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)

    def _terminate_pid(self, pid: int) -> None:
        """Terminate a detached job process group recovered after restart."""
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self._process_start_ticks(pid) is None:
                return
            time.sleep(0.05)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        metadata = self._reconcile_job_metadata(job_id, metadata)
        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata.get("status"),
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at"),
            "output_files": metadata.get("output_files", []),
        }
        if metadata.get("status") == JobStatus.FAILED.value:
            result["error"] = metadata.get("error")
        return result

    def get_job_result(self, job_id: str) -> dict[str, Any]:
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        metadata = self._reconcile_job_metadata(job_id, metadata)
        if metadata.get("status") != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata.get('status')}",
            }
        job_dir = self._job_dir(job_id)
        output_files: dict[str, Any] = {}
        recorded = metadata.get("output_files", [])
        candidates: list[Path] = []
        if recorded:
            for value in recorded:
                try:
                    candidates.append(resolve_allowed_path(value, must_exist=True))
                except (FileNotFoundError, ValueError) as exc:
                    output_files[Path(str(value)).name] = {
                        "path": str(value),
                        "error": f"Invalid recorded artifact: {exc}",
                    }
        else:
            candidates = self._discover_outputs(job_dir)
        for path in candidates:
            entry: dict[str, Any] = {"path": str(path), "type": path.suffix.lstrip(".")}
            try:
                if path.suffix.lower() == ".npz":
                    import numpy as np

                    with np.load(path, allow_pickle=False) as data:
                        entry["keys"] = list(data.keys())
                        entry["shapes"] = {
                            key: list(data[key].shape) for key in data.keys()
                        }
                elif path.suffix.lower() == ".json":
                    value = json.loads(path.read_text(encoding="utf-8"))
                    entry["preview"] = str(value)[:300]
            except Exception as exc:
                entry["error"] = f"Could not parse artifact: {exc}"
            output_files[path.name] = entry
        if not output_files:
            return {"status": "error", "error": "No output artifacts found"}
        if all("error" in entry for entry in output_files.values()):
            return {
                "status": "error",
                "error": "All output artifacts failed safe parsing",
                "job_id": job_id,
                "output_files": output_files,
            }
        return {"status": "success", "job_id": job_id, "output_files": output_files, "metadata": metadata}

    def get_job_log(self, job_id: str, tail: int = 50) -> dict[str, Any]:
        try:
            log_file = self._job_dir(job_id) / "job.log"
        except (ValueError, OSError):
            return {"status": "error", "error": f"Invalid job id: {job_id}"}
        if not log_file.is_file():
            return {"status": "error", "error": f"Log not found for job {job_id}"}
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        selected = lines[-tail:] if tail and tail > 0 else lines
        return {
            "status": "success",
            "job_id": job_id,
            "logs": selected,
            "log_lines": selected,
            "total_lines": len(lines),
        }

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            metadata = self._load_metadata(job_id)
            if not metadata:
                return {"status": "error", "error": f"Job {job_id} not found"}
            if metadata.get("status") not in {JobStatus.PENDING.value, JobStatus.RUNNING.value}:
                return {"status": "error", "error": f"Job {job_id} not running or already finished"}
            metadata["cancel_requested"] = True
            metadata["status"] = JobStatus.CANCELLED.value
            metadata["completed_at"] = self._now()
            self._save_metadata(job_id, metadata)
            process = self._running_jobs.get(job_id)
            pid_value = metadata.get("pid")
            try:
                pid = int(pid_value) if pid_value is not None else None
            except (TypeError, ValueError):
                pid = None
            start_value = metadata.get("pid_start_time")
            try:
                start_ticks = int(start_value) if start_value is not None else None
            except (TypeError, ValueError):
                start_ticks = None
        if process is not None:
            self._terminate(process)
        elif pid is not None and self._process_alive(pid, start_ticks):
            self._terminate_pid(pid)
        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def list_jobs(self, status: str | None = None) -> dict[str, Any]:
        jobs = []
        try:
            for job_dir in self.jobs_dir.iterdir():
                if not job_dir.is_dir():
                    continue
                metadata = self._load_metadata(job_dir.name)
                if not metadata:
                    continue
                metadata = self._reconcile_job_metadata(job_dir.name, metadata)
                if status is None or metadata.get("status") == status:
                    jobs.append(
                        {
                            "job_id": metadata.get("job_id"),
                            "job_name": metadata.get("job_name"),
                            "status": metadata.get("status"),
                            "submitted_at": metadata.get("submitted_at"),
                            "script": Path(metadata.get("script", "unknown")).name,
                        }
                    )
        except OSError as exc:
            return {"status": "error", "error": f"Failed to list jobs: {exc}"}
        jobs.sort(key=lambda item: item.get("submitted_at", ""), reverse=True)
        return {"status": "success", "jobs": jobs, "total": len(jobs)}


job_manager = JobManager()
