#!/usr/bin/env python3
"""Live multi-run dashboard server (Cloudflare Tunnel path). Serves the static dashboard, a LIVE
progress.json (every run under --runs-root + machine telemetry, regenerated per request), and
rendered videos with HTTP range support (iOS Safari needs it). Password gate via DASH_PASSWORD.

Each run is a subdir of --runs-root containing progress.csv (+ optional meta.json {name,nodes,target}
and a videos/ dir). Run behind `cloudflared tunnel --url http://localhost:8787`:
    DASH_PASSWORD=secret python server.py --web web --runs-root runs --port 8787
"""
import argparse
import base64
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dashlib

CFG = {}
CT = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
      ".json": "application/json", ".mp4": "video/mp4"}


def _authed(handler):
    pw = os.environ.get("DASH_PASSWORD")
    if not pw:
        return True
    h = handler.headers.get("Authorization", "")
    if h.startswith("Basic "):
        try:
            dec = base64.b64decode(h[6:]).decode("utf-8", "ignore")
        except Exception:
            dec = ""
        i = dec.find(":")
        u, p = (dec, "") if i < 0 else (dec[:i], dec[i + 1:])
        if pw in (p, u):
            return True
    return False


def list_runs():
    root = CFG["runs_root"]
    runs = []
    try:
        subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    except OSError:
        subs = []
    for d in subs:
        rd = os.path.join(root, d)
        rows = dashlib.read_progress(rd)
        if not rows and not os.path.exists(os.path.join(rd, "meta.json")):
            continue
        meta = {}
        try:
            meta = json.load(open(os.path.join(rd, "meta.json")))
        except (OSError, ValueError):
            pass
        vdir = os.path.join(rd, "videos")
        try:
            vids = sorted((v for v in os.listdir(vdir) if v.endswith(".mp4")), reverse=True)
        except OSError:
            vids = []
        runs.append({"name": meta.get("name", d), "dir": d,
                     "nodes": meta.get("nodes"), "target": meta.get("target"),
                     "latest": rows[-1] if rows else None, "history": rows,
                     "videos": [f"vid/{d}/{v}" for v in vids]})
    return runs


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        if not _authed(self):
            msg = b"Enter the dashboard password (any/blank username)."
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Tetra DRL - password only"')
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
            self.close_connection = True
            return
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._file(os.path.join(CFG["web"], "index.html"))
        if path in ("/app.js", "/style.css"):
            return self._file(os.path.join(CFG["web"], path.lstrip("/")))
        if path == "/progress.json":
            data = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "machine": dashlib.machine_stats([r for run in list_runs() for r in run["history"]]),
                    "runs": list_runs()}
            return self._send(200, json.dumps(data).encode(), "application/json")
        if path.startswith("/vid/"):
            parts = path.split("/")                       # /vid/<run>/<file>
            if len(parts) == 4:
                fp = os.path.join(CFG["runs_root"], parts[2], "videos", os.path.basename(parts[3]))
                return self._file(fp, ranged=True)
        return self._send(404, b"not found")

    def _send(self, code, body=b"", ctype="text/plain", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _file(self, fp, ranged=False):
        if not os.path.isfile(fp):
            return self._send(404, b"not found")
        ctype = CT.get(os.path.splitext(fp)[1], "application/octet-stream")
        size = os.path.getsize(fp)
        rng = self.headers.get("Range") if ranged else None
        if rng and rng.startswith("bytes="):
            s, _, e = rng[6:].partition("-")
            start = int(s) if s else 0
            end = min(int(e) if e else size - 1, size - 1)
            start = min(start, end)
            with open(fp, "rb") as f:
                f.seek(start)
                chunk = f.read(end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(chunk)
            return
        with open(fp, "rb") as f:
            body = f.read()
        self._send(200, body, ctype, {"Accept-Ranges": "bytes"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", default="web")
    ap.add_argument("--runs-root", default="runs", help="dir whose subdirs are runs (progress.csv + videos/)")
    ap.add_argument("--port", type=int, default=8787)
    a = ap.parse_args()
    CFG.update(web=a.web, runs_root=a.runs_root)
    if not os.environ.get("DASH_PASSWORD"):
        print("WARNING: DASH_PASSWORD not set -> dashboard is OPEN. Export it before exposing the tunnel.")
    print(f"serving dashboard on http://localhost:{a.port}  (runs-root={a.runs_root})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
