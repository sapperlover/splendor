"""Opt-in timing of a short window of offline training steps."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .alphazero_recording import write_json


class TrainingStepTiming:
    def __init__(self, step: int, stream: torch.cuda.Stream | None):
        self.step = step
        self.stream = stream
        self.host_marks: list[tuple[str, float]] = []
        self.cuda_marks: list[tuple[str, torch.cuda.Event]] = []

    def mark(self, phase: str, *, cuda: bool = True) -> None:
        """Start a phase and end the previous one."""
        self.host_marks.append((phase, perf_counter()))
        if cuda and self.stream is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record(self.stream)
            self.cuda_marks.append((phase, event))

    def report(self) -> dict:
        host_ms = {
            phase: (end - start) * 1000
            for (phase, start), (_, end) in zip(self.host_marks, self.host_marks[1:])
        }
        cuda_stream_ms = {
            phase: start.elapsed_time(end)
            for (phase, start), (_, end) in zip(self.cuda_marks, self.cuda_marks[1:])
        }
        return {"step": self.step, "host_ms": host_ms, "cuda_stream_ms": cuda_stream_ms}


class TrainingTimingWindow:
    def __init__(self, device: torch.device, *, warmup_steps: int, sample_steps: int, path: Path):
        self.device = device
        self.warmup_steps = warmup_steps
        self.sample_steps = sample_steps
        self.path = path
        self.published = False
        self.steps: list[TrainingStepTiming] = []

    def start_step(self, step: int, session_steps: int) -> TrainingStepTiming | None:
        if not self.warmup_steps <= session_steps < self.warmup_steps + self.sample_steps:
            return None
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        row = TrainingStepTiming(step, stream)
        self.steps.append(row)
        return row

    def finish_step(self) -> None:
        if len(self.steps) == self.sample_steps:
            self.publish()

    def publish(self) -> None:
        """Publish the complete window, or the available prefix on normal session exit."""
        if self.published:
            return
        write_json(self.path, self.report())
        self.published = True
        self.steps.clear()
        print(f"分段计时报告 {self.path}", flush=True)

    def report(self) -> dict:
        if self.steps and self.steps[-1].cuda_marks:
            self.steps[-1].cuda_marks[-1][1].synchronize()
        rows = [step.report() for step in self.steps]
        summary = {}
        for clock in ("host_ms", "cuda_stream_ms"):
            totals = defaultdict(list)
            for row in rows:
                for phase, duration in row[clock].items():
                    totals[phase].append(duration)
            summary[clock] = {
                phase: {"count": len(values), "mean": sum(values) / len(values), "median": median(values)}
                for phase, values in totals.items()
            }
        return {
            "device": str(self.device),
            "warmup_steps": self.warmup_steps,
            "requested_sample_steps": self.sample_steps,
            "sampled_steps": len(rows),
            "summary": summary,
            "steps": rows,
        }
