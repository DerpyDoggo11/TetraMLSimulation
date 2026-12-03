#!/usr/bin/env python3
"""Live dashboard server for the Cloudflare Tunnel path. Serves the static dashboard, a LIVE
progress.json (machine telemetry + training progress regenerated per request), and rendered videos
with HTTP range support (iOS Safari needs it). Password gate via the DASH_PASSWORD env var.

Run (behind `cloudflared tunnel --url http://localhost:8787`):
    DASH_PASSWORD=secret python server.py --web web --out runs/current --videos runs/current/videos \
        --nodes 9 --target 0.3 0 0.02 --port 8787
"""
import argparse
import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dashlib

CFG = {}
CT = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
      ".json": "application/json", ".mp4": "video/mp4"}


def _authed(handler):
    pw = os.environ.get("DASH_PASSWORD")
    if not pw:
        return True                                  # no password set -> open (warned at startup)
    h = handler.headers.get("Authorization", "")
    if h.startswith("Basic "):
        try:
            dec = base64.b64decode(h[6:]).decode("utf-8", "ignore")
        except Exception:
            dec = ""
        i = dec.find(":")
        u, p = (dec, "") if i < 0 else (dec[:i], dec[i + 1:])
        if pw in (p, u):                             # password in either field
            return True
    return False


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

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
        if path == "/" or path == "/index.html":
            return self._file(os.path.join(CFG["web"], "index.html"))
        if path in ("/app.js", "/style.css"):
            return self._file(os.path.join(CFG["web"], path.lstrip("/")))
        if path == "/progress.json":
            rows = dashlib.read_progress(CFG["out"])
            data = {"updated": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                    "nodes": CFG["nodes"], "target": CFG["target"],
                    "latest": rows[-1] if rows else None, "history": rows,
                    "machine": dashlib.machine_stats(rows)}
            return self._send(200, json.dumps(data).encode(), "application/json")
        if path == "/videos.json":
            vids = self._list_videos()
            return self._send(200, json.dumps(vids).encode(), "application/json")
        if path.startswith("/videos/"):
            name = os.path.basename(path)
            return self._file(os.path.join(CFG["videos"], name), ranged=True)
        return self._send(404, b"not found")

    def _list_videos(self):
        d = CFG["videos"]
        try:
            vs = sorted([f for f in os.listdir(d) if f.endswith(".mp4")], reverse=True)
        except OSError:
            vs = []
        return ["videos/" + v for v in vs]

    def _file(self, fp, ranged=False):
        if not os.path.isfile(fp):
            return self._send(404, b"not found")
        ctype = CT.get(os.path.splitext(fp)[1], "application/octet-stream")
        size = os.path.getsize(fp)
        rng = self.headers.get("Range") if ranged else None
        if rng and rng.startswith("bytes="):
            s, _, e = rng[6:].partition("-")
            start = int(s) if s else 0
            end = int(e) if e else size - 1
            end = min(end, size - 1)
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
    ap.add_argument("--out", required=True, help="training dir with progress.csv")
    ap.add_argument("--videos", required=True, help="dir of rendered mp4s")
    ap.add_argument("--nodes", type=int, default=9)
    ap.add_argument("--target", type=float, nargs=3, default=None)
    ap.add_argument("--port", type=int, default=8787)
    a = ap.parse_args()
    CFG.update(web=a.web, out=a.out, videos=a.videos, nodes=a.nodes, target=a.target)
    os.makedirs(a.videos, exist_ok=True)
    if not os.environ.get("DASH_PASSWORD"):
        print("WARNING: DASH_PASSWORD not set -> dashboard is OPEN. Export it before exposing the tunnel.")
    print(f"serving dashboard on http://localhost:{a.port}  (out={a.out}, videos={a.videos})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
