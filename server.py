#!/usr/bin/env python3
"""Tetra dashboard MANAGER: one long-running process that (1) serves the live, password-gated
dashboard, (2) owns the training + render jobs as child processes so they can be started / stopped /
restarted from the website (and optionally auto-started on boot), and (3) reports rich robot +
training + machine telemetry. Meant to run as a systemd service behind Tailscale Funnel.

    DASH_PASSWORD=secret python server.py --project . --runs-root runs --nodes0 9 --nodes1 12 \
        --steps 40000000 --envs 256 --interval 300 --port 8787 [--autostart]
"""
import argparse
import base64
import http.client
import json
import os
import signal
import subprocess
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dashlib

CFG = {}
JOBS = {}            # name -> spec; built in main() from node counts
PROCS = {}           # name -> Popen
CT = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
      ".json": "application/json", ".mp4": "video/mp4"}


# ---- job control -------------------------------------------------------------
def running(name):
    p = PROCS.get(name)
    return p is not None and p.poll() is None


def start(name):
    if name not in JOBS or running(name):
        return
    job = JOBS[name]
    if job.get("run"):                                   # training job -> set up its run dir + meta
        rd = os.path.join(CFG["runs_root"], job["run"])
        os.makedirs(os.path.join(rd, "videos"), exist_ok=True)
        json.dump({"name": job["label"], "nodes": job["nodes"], "steps": job["steps"],
                   "target": None, "job": name},
                  open(os.path.join(rd, "meta.json"), "w"))
    logp = os.path.join(CFG["runs_root"], name + ".log")
    os.makedirs(CFG["runs_root"], exist_ok=True)
    PROCS[name] = subprocess.Popen(
        ["bash", "-c", job["cmd"]], cwd=CFG["project"], env={**os.environ, **job.get("env", {})},
        stdout=open(logp, "ab"), stderr=subprocess.STDOUT, start_new_session=True)


def stop(name):
    p = PROCS.get(name)
    if p and p.poll() is None:
        try:
            pgid = os.getpgid(p.pid)
        except ProcessLookupError:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    PROCS.pop(name, None)


def control(action, target):
    names = list(JOBS) if target in ("all", "", None) else ([target] if target in JOBS else [])
    for nm in names:
        if action == "start":
            start(nm)
        elif action == "stop":
            stop(nm)
        elif action == "restart":
            stop(nm)
            start(nm)
    return {n: running(n) for n in JOBS}


# ---- data --------------------------------------------------------------------
def build_runs():
    root = CFG["runs_root"]
    out = []
    try:
        subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    except OSError:
        subs = []
    for d in subs:
        rd = os.path.join(root, d)
        rows = dashlib.read_progress(rd)
        meta = {}
        try:
            meta = json.load(open(os.path.join(rd, "meta.json")))
        except (OSError, ValueError):
            pass
        if not rows and not meta:
            continue
        nodes = meta.get("nodes")
        try:
            vdir = os.path.join(rd, "videos")      # newest FIRST by mtime (name-sort breaks after a session reset)
            vids = sorted((v for v in os.listdir(vdir) if v.endswith(".mp4")),
                          key=lambda v: os.path.getmtime(os.path.join(vdir, v)), reverse=True)
        except OSError:
            vids = []
        job = meta.get("job") or (f"train{nodes}" if nodes is not None else None)
        cur = {}
        for fn in ("curriculum.json", "train_state.json", "eval.json"):
            try:
                cur.update(json.load(open(os.path.join(rd, fn))))
            except (OSError, ValueError):
                pass
        sessions = []
        try:
            for ts in sorted(os.listdir(os.path.join(rd, "sessions")), reverse=True):
                try:
                    s = json.load(open(os.path.join(rd, "sessions", ts, "session.json")))
                    s["dir"] = ts
                    sessions.append(s)
                except (OSError, ValueError):
                    pass
        except OSError:
            pass
        out.append({
            "name": meta.get("name", d), "dir": d, "nodes": nodes, "job": job,
            "curriculum": cur,
            "robot": dashlib.robot_info(nodes) if nodes else None,
            "training": dashlib.training_info(rows, meta.get("steps")),
            "latest": rows[-1] if rows else None, "history": rows,
            "videos": [f"vid/{d}/{v}" for v in vids], "sessions": sessions,
            "active": running(job or ""),
        })
    return out


def progress_json():
    runs = build_runs()
    return {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": dashlib.machine_stats([r for run in runs for r in run["history"]]),
            "jobs": {n: running(n) for n in JOBS},
            "autostart": CFG["autostart"], "runs": runs}


# ---- http --------------------------------------------------------------------
# URL layout (one Funnel, separate logins):
#   /          public chooser page, no data
#   /tetra/    this dashboard, gated by DASH_PASSWORD
#   /astral/   proxied to the Create: Astral panel, which has its own process and password. The Tetra
#              login is neither checked nor forwarded there, and the Astral login opens nothing here.
ASTRAL_PORT = 8788
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "transfer-encoding", "upgrade"}


def _authed(h):
    pw = os.environ.get("DASH_PASSWORD")
    if not pw:
        return False                 # fail closed: no password set -> nobody gets in (Funnel is public)
    hdr = h.headers.get("Authorization", "")
    if hdr.startswith("Basic "):
        try:
            dec = base64.b64decode(hdr[6:]).decode("utf-8", "ignore")
        except Exception:
            dec = ""
        i = dec.find(":")
        u, p = (dec, "") if i < 0 else (dec[:i], dec[i + 1:])
        if pw in (p, u):
            return True
    return False


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _auth_fail(self):
        msg = b"Enter the dashboard password (any/blank username)."
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Tetra DRL - password only"')
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(msg)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(msg)
        self.close_connection = True

    def _astral(self):
        """Stream a request to the Astral panel and its reply back (world uploads can be gigabytes)."""
        self.close_connection = True
        if self.headers.get("Transfer-Encoding"):
            return self._send(411, b"length required")
        conn = http.client.HTTPConnection("127.0.0.1", ASTRAL_PORT, timeout=300)
        try:
            conn.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for k, v in self.headers.items():
                if k.lower() not in HOP and k.lower() not in ("authorization", "expect"):
                    conn.putheader(k, v)
            conn.putheader("Connection", "close")
            conn.endheaders()
            left = int(self.headers.get("Content-Length") or 0)
            try:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        return
                    conn.send(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass                                  # panel refused early; pass its answer on
            r = conn.getresponse()
            body = r.read()
        except (OSError, http.client.HTTPException):
            return self._send(502, b"The modpack panel is not running.")
        finally:
            conn.close()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP and k.lower() not in ("server", "date", "content-length"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _is_astral(self):
        path = self.path.split("?", 1)[0]
        return path == "/astral" or path.startswith("/astral/")

    def do_PUT(self):
        if self._is_astral():
            return self._astral()
        self.close_connection = True
        return self._send(404, b"not found")

    def do_POST(self):
        if self._is_astral():
            return self._astral()
        if not _authed(self):
            return self._auth_fail()
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n:
            self.rfile.read(n)
        path, _, qs = self.path.partition("?")
        if path != "/tetra/control":
            return self._send(404, b"not found")
        q = urllib.parse.parse_qs(qs)
        jobs = control(q.get("action", [""])[0], q.get("target", ["all"])[0])
        self._send(200, json.dumps({"ok": True, "jobs": jobs}).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/tetra", "/astral"):             # relative asset URLs need the trailing slash
            return self._send(302, extra={"Location": path + "/"})
        if self._is_astral():
            return self._astral()
        if path == "/":
            return self._file(os.path.join(CFG["web"], "home.html"))
        if not _authed(self):
            return self._auth_fail()
        if not path.startswith("/tetra/"):
            return self._send(404, b"not found")
        path = path[len("/tetra"):]
        if path in ("/", "/index.html"):
            return self._file(os.path.join(CFG["web"], "index.html"))
        if path in ("/app.js", "/style.css"):
            return self._file(os.path.join(CFG["web"], path.lstrip("/")))
        if path == "/progress.json":
            return self._send(200, json.dumps(progress_json()).encode(), "application/json")
        if path.startswith("/vid/"):
            parts = path.split("/")
            if len(parts) == 4:
                return self._file(os.path.join(CFG["runs_root"], parts[2], "videos",
                                                os.path.basename(parts[3])), ranged=True)
        if path.startswith("/sess/"):
            p = path.split("/")                          # /sess/<run>/<ts>/<file>
            if len(p) == 5:
                sd = os.path.join(CFG["runs_root"], os.path.basename(p[2]), "sessions", os.path.basename(p[3]))
                if p[4] == "progress.json":
                    return self._send(200, json.dumps({"history": dashlib.read_progress(sd)}).encode(),
                                      "application/json")
                if p[4] == "final.mp4":
                    return self._file(os.path.join(sd, "final.mp4"), ranged=True)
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
    ap.add_argument("--project", default=".")
    ap.add_argument("--web", default="web")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--nodes0", type=int, default=9)
    ap.add_argument("--nodes1", type=int, default=12)
    ap.add_argument("--steps", type=int, default=40_000_000)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="0.0.0.0", help="bind address (0.0.0.0 for tailnet access + Funnel)")
    ap.add_argument("--autostart", action="store_true")
    # extra CPU training run (JAX on CPU), capped so the terminal stays responsive
    ap.add_argument("--cpu-threads", type=int, default=6, help="CPU cores for the CPU run (0 disables it)")
    ap.add_argument("--cpu-nodes", type=int, default=0, help="robot size for the CPU run (0 = same as --nodes0)")
    ap.add_argument("--cpu-envs", type=int, default=64)
    ap.add_argument("--cpu-nice", type=int, default=10)
    a = ap.parse_args()
    project = os.path.abspath(a.project)
    CFG.update(project=project, web=os.path.join(project, a.web),
               runs_root=os.path.join(project, a.runs_root), autostart=a.autostart)

    def train_cmd(nodes, gpu):      # staged curriculum trainer, one robot per GPU
        run = f"n{nodes}"
        JOBS[f"train{nodes}"] = {
            "cmd": f"source env.sh; python train_curriculum.py --nodes {nodes} "
                   f"--envs {a.envs} --out {a.runs_root}/{run}",
            "env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "run": run, "nodes": nodes,
            "steps": a.steps, "label": f"{nodes}-node"}
    train_cmd(a.nodes0, 0)
    train_cmd(a.nodes1, 1)
    # Render on the CPU end-to-end: policy/physics via JAX_PLATFORMS=cpu, and rasterization via mesa
    # software EGL (llvmpipe) by loading ONLY the mesa EGL vendor + swrast driver -> the NVIDIA GPUs
    # are never touched, so both stay 100% for training. Paths are the stable NixOS opengl-driver tree.
    cpu_gl = ("__EGL_VENDOR_LIBRARY_FILENAMES=/run/opengl-driver/share/glvnd/egl_vendor.d/50_mesa.json "
              "LIBGL_DRIVERS_PATH=/run/opengl-driver/lib/dri "
              "GALLIUM_DRIVER=llvmpipe MESA_LOADER_DRIVER_OVERRIDE=llvmpipe EGL_PLATFORM=surfaceless ")
    JOBS["render"] = {"cmd": f"source env.sh; JAX_PLATFORMS=cpu MUJOCO_GL=egl {cpu_gl}"
                             f"python render_loop.py --runs-root {a.runs_root} --interval 150",
                      "env": {}}
    if a.cpu_threads > 0:            # CPU job: high-fidelity eval + curriculum controller (pinned + niced)
        cores = f"0-{a.cpu_threads - 1}"
        JOBS["cpueval"] = {
            "cmd": f"source env.sh; JAX_PLATFORMS=cpu OMP_NUM_THREADS={a.cpu_threads} "
                   f"taskset -c {cores} nice -n {a.cpu_nice} "
                   f"python hifi_eval.py --runs-root {a.runs_root} --interval {a.interval}",
            "env": {}}

    signal.signal(signal.SIGTERM, lambda *_: (control("stop", "all"), os._exit(0)))
    if not os.environ.get("DASH_PASSWORD"):
        print("WARNING: DASH_PASSWORD not set -> dashboard is LOCKED (set it in /etc/tetra.env).")
    if a.autostart:
        control("start", "all")
        print("autostarted:", {n: running(n) for n in JOBS})
    print(f"manager serving on http://{a.host}:{a.port}  jobs={list(JOBS)}")
    try:
        ThreadingHTTPServer((a.host, a.port), H).serve_forever()
    finally:
        control("stop", "all")


if __name__ == "__main__":
    main()
