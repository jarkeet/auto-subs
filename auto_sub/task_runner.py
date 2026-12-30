"""Single-process background task runner with live progress, ETA, and log ring buffer."""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from .media import TaskCancelledError

__all__ = ["ProgressSnapshot", "TaskCancelledError", "TaskRunner"]


@dataclass
class ProgressSnapshot:
    stage: str = ""
    stage_label: str = ""
    current: float = 0.0
    total: float = 0.0
    unit: str = ""
    speed_text: str = ""
    eta_sec: float | None = None
    elapsed_sec: float = 0.0

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return max(0.0, min(1.0, self.current / self.total))


@dataclass
class TaskRunner:
    """Runs a callable in a daemon thread with cancellation, logs, and ETA tracking."""

    state: str = "idle"  # idle | running | stopping | stopped | completed | error
    error_msg: str = ""
    result: Any = None
    progress: ProgressSnapshot = field(default_factory=ProgressSnapshot)
    stage_timings: dict[str, float] = field(default_factory=dict)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=300))

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _started_at: float = 0.0
    _stage_started_at: float = 0.0

    @property
    def is_active(self) -> bool:
        return self.state in ("running", "stopping") or bool(self._thread and self._thread.is_alive())

    @property
    def is_done(self) -> bool:
        return self.state in ("completed", "stopped", "error")

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{ts}] {message}")

    def set_stage(self, stage: str, label: str, total: float = 0.0, unit: str = "") -> None:
        now = time.monotonic()
        with self._lock:
            if self.progress.stage and self._stage_started_at > 0:
                self.stage_timings[self.progress.stage] = round(now - self._stage_started_at, 2)
            self._stage_started_at = now
            self.progress = ProgressSnapshot(
                stage=stage,
                stage_label=label,
                current=0.0,
                total=max(0.0, float(total or 0.0)),
                unit=unit,
                speed_text="",
                eta_sec=None,
                elapsed_sec=max(0.0, now - self._started_at),
            )
        self.log(f"开始阶段：{label}")

    def update_progress(
        self,
        current: float,
        total: float | None = None,
        speed_text: str = "",
    ) -> None:
        now = time.monotonic()
        with self._lock:
            cur = max(0.0, float(current))
            tot = float(total) if (total is not None and total > 0) else self.progress.total
            stage_elapsed = max(0.0, now - self._stage_started_at) if self._stage_started_at else 0.0
            eta: float | None = None
            if tot > 0 and cur > 0 and cur < tot and stage_elapsed >= 0.5:
                rate = cur / stage_elapsed
                if rate > 0:
                    eta = (tot - cur) / rate
            self.progress = ProgressSnapshot(
                stage=self.progress.stage,
                stage_label=self.progress.stage_label,
                current=min(cur, tot) if tot > 0 else cur,
                total=tot,
                unit=self.progress.unit,
                speed_text=speed_text or self.progress.speed_text,
                eta_sec=eta,
                elapsed_sec=max(0.0, now - self._started_at),
            )

    def snapshot(self) -> tuple[str, ProgressSnapshot, list[str], dict[str, float], str]:
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self._started_at) if (self._started_at and self.is_active) else self.progress.elapsed_sec
            snap = ProgressSnapshot(
                stage=self.progress.stage,
                stage_label=self.progress.stage_label,
                current=self.progress.current,
                total=self.progress.total,
                unit=self.progress.unit,
                speed_text=self.progress.speed_text,
                eta_sec=self.progress.eta_sec,
                elapsed_sec=elapsed,
            )
            return self.state, snap, list(self.logs), dict(self.stage_timings), self.error_msg

    def start(self, fn: Callable[["TaskRunner"], Any]) -> None:
        if self.is_active:
            raise RuntimeError("当前已有任务正在运行")
        with self._lock:
            self._stop_event.clear()
            self.state = "running"
            self.error_msg = ""
            self.result = None
            self.stage_timings = {}
            self.logs.clear()
            self._started_at = time.monotonic()
            self._stage_started_at = self._started_at
            self.progress = ProgressSnapshot()

        def _worker() -> None:
            try:
                res = fn(self)
                now = time.monotonic()
                with self._lock:
                    if self.progress.stage and self._stage_started_at > 0:
                        self.stage_timings[self.progress.stage] = round(now - self._stage_started_at, 2)
                    self.progress.elapsed_sec = max(0.0, now - self._started_at)
                    if self.progress.total > 0:
                        self.progress.current = self.progress.total
                    self.result = res
                    self.state = "completed"
                self.log("任务已完成 ✅")
            except TaskCancelledError:
                with self._lock:
                    self.state = "stopped"
                self.log("任务已停止 ⏹")
            except Exception as exc:
                traceback.print_exc()
                with self._lock:
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self.state = "error"
                self.log(f"任务失败 ❌: {self.error_msg}")

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.state == "running":
            with self._lock:
                self.state = "stopping"
                self._stop_event.set()
            self.log("正在请求停止任务...")

    def reset(self) -> None:
        if not self.is_active:
            with self._lock:
                self.state = "idle"
                self.error_msg = ""
                self.progress = ProgressSnapshot()
                self.stage_timings = {}
