"""Local web UI for chunkscribe. Stdlib only. Run: python -m ui"""
from __future__ import annotations

import json
import mimetypes
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from ui.parser import JobState

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
UPLOADS = ROOT / "work" / "uploads"
OUTPUT = ROOT / "output"
HOST, PORT = "127.0.0.1", 8765

_lock = threading.Lock()
_job: JobState | None = None
_proc: subprocess.Popen | None = None
_cancel = False


def _safe_name(name: str) -> str:
    name = Path(unquote(name)).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name or "upload"


def available_profiles() -> dict:
    from chunkscribe.config import DEFAULT_MODELS_DIR, MODEL_PROFILES

    out = {}
    for name, prof in MODEL_PROFILES.items():
        f = DEFAULT_MODELS_DIR / prof.filename
        out[name] = {"file": prof.filename, "installed": f.is_file() and f.stat().st_size > 0}
    return out


def build_command(opts: dict, input_path: Path) -> list[str]:
    fmts = [f for f in opts.get("formats", ["txt", "srt"]) if f in ("txt", "srt", "vtt")] or ["txt", "srt"]
    if not available_profiles().get(opts.get("profile", "fast"), {}).get("installed"):
        raise ValueError(f"Model for profile '{opts.get('profile')}' is not installed in models/")
    cmd = [sys.executable, "-u", "-m", "chunkscribe", str(input_path),
           "--profile", opts.get("profile", "fast") if opts.get("profile") in ("fast", "balanced", "accurate") else "fast",
           "--lang", str(opts.get("lang") or "auto-lock"),
           "--formats", ",".join(fmts)]
    if opts.get("audioTrack") not in (None, ""):
        cmd += ["--audio-track", str(int(opts["audioTrack"]))]
    if opts.get("forceRemux"):
        cmd.append("--remux-audio")
    if opts.get("enhanceAudio"):
        cmd.append("--enhance-audio")
    script_style = str(opts.get("scriptStyle") or "auto")
    if script_style in ("devanagari", "hinglish", "romanized"):
        cmd += ["--script-style", script_style]
    prompt = str(opts.get("prompt") or "").strip()
    if prompt:
        cmd += ["--prompt", prompt]
    if opts.get("translate"):
        cmd.append("--translate")
    return cmd


def _run(cmd: list[str], uploaded: Path | None, delete_after: bool) -> None:
    global _proc, _cancel
    job = _job
    try:
        _proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        job.stage = "probe"
        for line in _proc.stdout:
            with _lock:
                job.feed(line)
        code = _proc.wait()
    except Exception as exc:  # noqa: BLE001
        code = 1
        job.message = f"Error: {exc}"
    with _lock:
        job.finish(code, cancelled=_cancel)
    if code == 0 and uploaded and delete_after:
        try:
            uploaded.unlink()
        except OSError:
            pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _file(self, path: Path, download: bool = False):
        if not path.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
        self.send_header("Content-Length", str(path.stat().st_size))
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(path.name)}")
        self.end_headers()
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                self.wfile.write(chunk)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/events":
            return self._events()
        if u.path == "/api/state":
            with _lock:
                return self._json(_job.snapshot() if _job else {"status": "idle"})
        if u.path == "/api/download":
            name = _safe_name(q.get("name", [""])[0])
            return self._file(OUTPUT / name, download=True)
        if u.path == "/api/profiles":
            return self._json(available_profiles())
        if u.path == "/api/tracks":
            return self._tracks(q)
        rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        target = (STATIC / rel).resolve()
        if STATIC not in target.parents and target != STATIC:
            return self._json({"error": "forbidden"}, 403)
        self._file(target)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            last = None
            while True:
                with _lock:
                    snap = _job.snapshot() if _job else {"status": "idle"}
                payload = json.dumps(snap)
                if payload != last or snap.get("status") == "running":
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
                    last = payload
                if snap.get("status") in ("done", "error", "cancelled"):
                    break
                time.sleep(0.7)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _tracks(self, q):
        path = self._resolve_input(q.get("file", [""])[0], "")
        if not path:
            return self._json({"error": "file not found"}, 404)
        try:
            from chunkscribe.media import format_audio_stream, probe_media, select_audio_stream

            info = probe_media(path)
            if not info.audio_streams:
                return self._json({"tracks": [], "default": None, "container": info.container})
            default = select_audio_stream(info, None).audio_index
            self._json({
                "container": info.container,
                "duration": info.duration_sec,
                "default": default,
                "tracks": [{"index": s.audio_index, "label": format_audio_stream(s)}
                           for s in info.audio_streams],
            })
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 500)

    @staticmethod
    def _resolve_input(upload_name: str, local_path: str) -> Path | None:
        if local_path:
            p = Path(local_path.strip().strip('"'))
            return p if p.is_file() else None
        if upload_name:
            p = UPLOADS / _safe_name(upload_name)
            return p if p.is_file() else None
        return None

    def do_POST(self):
        global _job, _cancel
        u = urlparse(self.path)
        if u.path == "/api/upload":
            name = _safe_name(parse_qs(u.query).get("name", ["upload"])[0])
            UPLOADS.mkdir(parents=True, exist_ok=True)
            n = int(self.headers.get("Content-Length") or 0)
            dest = UPLOADS / name
            with dest.open("wb") as f:
                left = n
                while left > 0:
                    buf = self.rfile.read(min(1 << 20, left))
                    if not buf:
                        break
                    f.write(buf)
                    left -= len(buf)
            return self._json({"file": name, "size": dest.stat().st_size})
        if u.path == "/api/start":
            opts = self._body()
            with _lock:
                if _job and _job.status == "running":
                    return self._json({"error": "A job is already running"}, 409)
            is_upload = not opts.get("localPath")
            path = self._resolve_input(opts.get("file", ""), opts.get("localPath", ""))
            if not path:
                return self._json({"error": "Input file not found"}, 400)
            try:
                cmd = build_command(opts, path)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            _cancel = False
            with _lock:
                _job = JobState(status="running")
                _job.uses_mka = False
            threading.Thread(
                target=_run,
                args=(cmd, path if is_upload else None,
                      bool(opts.get("deleteUpload", True))),
                daemon=True,
            ).start()
            return self._json({"ok": True})
        if u.path == "/api/discard":
            name = _safe_name(self._body().get("file", ""))
            if not (_job and _job.status == "running"):
                try:
                    (UPLOADS / name).unlink()
                except OSError:
                    pass
            return self._json({"ok": True})
        if u.path == "/api/cancel":
            _cancel = True
            if _proc and _proc.poll() is None:
                _proc.terminate()
            return self._json({"ok": True})
        self._json({"error": "not found"}, 404)


def main() -> None:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"chunkscribe UI running at {url}  (Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

