import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


def _format_duration(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass
class JobProgressCallback(TrainerCallback):
    output_file: Path
    save_interval_seconds: int = 600
    start_time: float = field(default_factory=time.time)
    _last_persist_time: float = field(default=0.0, init=False)
    _latest_payload: dict[str, Any] | None = field(default=None, init=False)

    def _estimate_remaining_seconds(self, state: TrainerState) -> float | None:
        if state.global_step <= 0 or state.max_steps <= 0:
            return None
        elapsed = max(0.0, time.time() - self.start_time)
        seconds_per_step = elapsed / state.global_step
        remaining_steps = max(0, state.max_steps - state.global_step)
        return seconds_per_step * remaining_steps

    def _persist_payload(self, payload: dict[str, Any]) -> None:
        try:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = self.output_file.with_suffix(self.output_file.suffix + ".tmp")
            tmp_file.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
            os.replace(tmp_file, self.output_file)
        except (OSError, FileNotFoundError) as e:
            # Silently handle file write errors in distributed training to avoid crashes
            # This can happen if multiple ranks try to write simultaneously or if the
            # directory cannot be created due to permissions/NFS issues
            pass

    def _build_payload(self, state: TrainerState, logs: dict[str, Any]) -> dict[str, Any]:
        eta_seconds = self._estimate_remaining_seconds(state)
        payload: dict[str, Any] = {
            "timestamp": int(time.time()),
            "global_step": state.global_step,
            "max_steps": state.max_steps,
            "progress_ratio": (state.global_step / state.max_steps) if state.max_steps > 0 else None,
            "elapsed_seconds": max(0.0, time.time() - self.start_time),
            "estimated_remaining_seconds": eta_seconds,
            "estimated_remaining_hms": _format_duration(eta_seconds),
            "metrics": logs,
        }
        return payload

    def _print_payload(self, payload: dict[str, Any]) -> None:
        eta_text = payload.get("estimated_remaining_hms") or "unknown"
        progress = payload.get("progress_ratio")
        progress_text = f"{progress * 100:.2f}%" if isinstance(progress, float) else "unknown"
        print(
            f"[job-progress] step={payload['global_step']}/{payload['max_steps']} "
            f"progress={progress_text} eta={eta_text} metrics={json.dumps(payload['metrics'], ensure_ascii=True)}",
            flush=True,
        )

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.start_time = time.time()
        self._last_persist_time = 0.0
        self._latest_payload = None

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return

        eta_seconds = self._estimate_remaining_seconds(state)
        logs["estimated_remaining_seconds"] = eta_seconds
        logs["estimated_remaining_hms"] = _format_duration(eta_seconds)

        payload = self._build_payload(state, dict(logs))
        self._latest_payload = payload
        self._print_payload(payload)

        now = time.time()
        if now - self._last_persist_time >= self.save_interval_seconds:
            self._persist_payload(payload)
            self._last_persist_time = now

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if self._latest_payload is not None:
            self._persist_payload(self._latest_payload)
