"""Parse chunkscribe CLI stdout lines into a UI job state (stdlib only)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

STAGES = ["upload", "probe", "mka", "transcribe", "assemble", "done"]

_CHUNKS = re.compile(r"^Chunks\s*:\s*(\d+) total \((\d+) done")
_CHUNK_LINE = re.compile(r"^\[(\d+)/(\d+)\]\s+(Extracting|Transcribing|Done)")
_ETA = re.compile(r"ETA:\s*(.+?)\s*$")
_OUT = re.compile(r"^\s+\[(\w+)\]\s+(.+)$")


@dataclass
class JobState:
    status: str = "idle"  # idle | running | done | error | cancelled
    stage: str = "upload"
    uses_mka: bool = False
    total: int = 0
    done: int = 0
    current: int = 0
    eta: str = ""
    percent: float = 0.0
    message: str = ""
    outputs: list = field(default_factory=list)
    log: list = field(default_factory=list)
    started: float = field(default_factory=time.time)

    def feed(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        self.log.append(line)
        if len(self.log) > 400:
            del self.log[:100]

        if line.startswith("Prep") and ("extracting audio" in line.lower()):
            self.uses_mka = True
            self.stage = "mka"
            self.message = "Converting to .mka"
        elif line.startswith("Prep") and "Reusing" in line:
            self.uses_mka = True
            self.stage = "mka"
        elif line.startswith("Prep"):
            self.stage = "mka" if self.uses_mka else "probe"
        elif line.startswith("Input") or line.startswith("Audio"):
            if "auto-extracted" in line:
                self.uses_mka = True
            self.stage = "probe"
        elif (m := _CHUNKS.match(line)):
            self.total, self.done = int(m.group(1)), int(m.group(2))
            self.stage = "transcribe"
        elif (m := _CHUNK_LINE.match(line)):
            self.current, self.total = int(m.group(1)), int(m.group(2))
            self.stage = "transcribe"
            if m.group(3) == "Done":
                self.done = max(self.done, self.current)
                e = _ETA.search(line)
                self.eta = e.group(1) if e else ""
                self.message = f"Chunk {self.current}/{self.total} done"
            else:
                self.message = f"Chunk {self.current}/{self.total}: {m.group(3).lower()}"
        elif line.startswith("Assembling"):
            self.stage = "assemble"
            self.eta = ""
            self.message = "Assembling transcripts"
        elif self.stage == "assemble" and (m := _OUT.match(line)):
            self.outputs.append({"fmt": m.group(1), "path": m.group(2)})
        elif line.startswith("Error:"):
            self.message = line

        if self.total:
            self.percent = round(100.0 * self.done / self.total, 1)

    def finish(self, code: int, cancelled: bool = False) -> None:
        if cancelled or code == 130:
            self.status, self.message = "cancelled", "Cancelled. Progress saved; start again to resume."
        elif code == 0:
            self.status, self.stage, self.percent, self.eta = "done", "done", 100.0, ""
            self.message = "Finished"
        else:
            self.status = "error"
            if not self.message.startswith("Error"):
                self.message = f"Failed (exit code {code})"

    def snapshot(self) -> dict:
        return {
            "status": self.status, "stage": self.stage, "usesMka": self.uses_mka,
            "total": self.total, "done": self.done, "current": self.current,
            "eta": self.eta, "percent": self.percent, "message": self.message,
            "outputs": self.outputs, "log": self.log[-60:],
            "elapsed": int(time.time() - self.started),
        }
