#!/usr/bin/env python3
"""
wall_web.py - phone page that starts and stops the LED-wall programs on the Pi.

Open http://mirror-pi.local/ on a phone on the home Wi-Fi, tap a program, and
it takes over the wall. Tap Stop to turn the wall off. "Add to Home Screen"
makes it behave like an app.

How it works: every program runs as an instance of the led@.service systemd
template (led@snake runs snake.py). Only one can own the panel, the camera and
the gamepad, so starting one stops the others first. Command-line options for
a variation (snake --wrap, xmas --no-santa, ...) are written to
.led_args/<app>.json, and the unit starts the program through

    wall_web.py --launch <app>

which reads that file and execs the script with those options. Phone shortcuts
that call `systemctl start led@<app>` keep working and show up on the page.

    python3 wall_web.py                # serve on :8080
    python3 wall_web.py --port 80      # what wall-web.service does
    python3 wall_web.py --fake         # no systemd: pretend, to try the page on a laptop

Pure standard library.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
ARGS_DIR = os.path.join(BASE, ".led_args")
WLED = "http://192.168.1.60"      # same panel wall.py streams to

SONGS = [
    ("mary", "Mary Had a Little Lamb"), ("macdonald", "Old MacDonald"),
    ("amazing", "Amazing Grace"), ("mygirl", "My Girl"),
    ("twinkle", "Twinkle Twinkle"), ("ode", "Ode to Joy"),
    ("birthday", "Happy Birthday"), ("jingle", "Jingle Bells"),
    ("korobeiniki", "Korobeiniki"), ("starwars", "Star Wars"),
    ("thrones", "Game of Thrones"), ("pirates", "He's a Pirate"),
    ("scale", "Warm-up scale"),
]

EFFECTS = [
    ("fire", "Fire"), ("fireworks", "Fireworks"), ("lightning", "Lightning"),
    ("plasma", "Plasma"), ("aurora", "Aurora"), ("warp", "Warp"),
    ("helix", "Helix"), ("vortex", "Vortex"), ("metaballs", "Lava"),
    ("ripple", "Ripple"), ("rain", "Matrix rain"), ("meteors", "Meteors"),
    ("life", "Life"), ("wipe", "Rainbow"), ("clock", "Clock"),
    ("all", "Cycle all"),
]


def item(id, label, app, args=(), need="", param=None):
    return {"id": id, "label": label, "app": app, "args": list(args),
            "need": need, "param": param}


# Everything the page can start. `need` is only a hint shown on the button.
# `param` adds one user-supplied option: "song" (a choice) or "text" (free text).
CATALOG = [
    ("Christmas", [
        item("xmas", "Tree, snow and Santa", "xmas"),
        item("xmas-nosanta", "Tree and snow only", "xmas", ["--no-santa"]),
        item("xmas-rush", "Santa rush", "xmas", ["--santa-every=15", "--santa-first=3"]),
    ]),
    ("Mirror", [
        item("mirror-rgb", "Colour mirror", "mirror_rgb", need="camera"),
        item("mirror-ghost", "White ghost", "mirror_udp", need="camera"),
        item("mirror-solid", "Solid silhouette", "mirror_led", need="camera"),
        item("mirror-parts", "Two-tone", "mirror_parts", need="camera"),
        item("mirror-bgsub", "Motion ghost", "mirror_bgsub", need="camera"),
    ]),
    ("Eye", [
        item("eye", "Giant eye that watches you", "eye", need="camera"),
    ]),
    ("Games", [
        item("snake", "Snake", "snake", need="gamepad"),
        item("snake-wrap", "Snake, no walls", "snake", ["--wrap"], need="gamepad"),
        item("blocks", "Block game", "block_game", need="gamepad"),
        item("invaders", "Space invaders", "space_invaders", need="gamepad"),
        item("doom", "Doom", "doom", need="gamepad"),
        item("breakout", "Camera breakout", "camera_breakout", need="camera"),
    ]),
    ("Music", [
        item("piano", "Piano, free play", "piano", need="camera"),
        item("piano-penta", "Piano, pentatonic jam", "piano", ["--scale=pentatonic"], need="camera"),
        item("piano-song", "Piano practice", "piano", need="camera", param="song"),
        item("notecatch", "Note catch", "notecatch", need="camera", param="song"),
    ]),
    ("Effects", [item("fx-" + n, lbl, "niji", [n]) for n, lbl in EFFECTS] + [
        item("fx-text", "Scrolling text", "niji", ["text"], param="text"),
    ]),
    ("Tools", [
        item("calib", "Lane calibration", "calib", need="gamepad"),
        item("linetest", "Line test", "linetest"),
        item("ledtest", "LED test", "ledtest"),
    ]),
]
ITEMS = {it["id"]: it for _, group in CATALOG for it in group}
APP_RE = re.compile(r"^[a-z0-9_]+$")


def param_args(it, value):
    """Extra argv for an item's user-supplied option. Raises ValueError if bad."""
    if it["param"] == "song":
        if value not in dict(SONGS):
            raise ValueError("unknown song")
        return ["--song=" + value]
    if it["param"] == "text":
        text = " ".join(str(value or "").split())[:120]
        if not text:
            raise ValueError("empty text")
        return ["--text=" + text]          # --text=VALUE: safe even if it starts with a dash
    return []


def args_path(app):
    return os.path.join(ARGS_DIR, app + ".json")


def read_args(app):
    try:
        with open(args_path(app)) as f:
            args = json.load(f)
        return [str(a) for a in args] if isinstance(args, list) else []
    except (OSError, ValueError):
        return []


def write_args(app, args):
    os.makedirs(ARGS_DIR, exist_ok=True)
    tmp = args_path(app) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(args, f)
    os.replace(tmp, args_path(app))


def launch(app):
    """ExecStart of led@.service: become <app>.py with its saved options."""
    script = os.path.join(BASE, app + ".py")
    if not APP_RE.match(app) or not os.path.isfile(script):
        sys.exit(f"wall_web: no such program: {app}")
    os.chdir(BASE)
    os.execv(sys.executable, [sys.executable, script] + read_args(app))


def identify(app, args):
    """Which catalog item is `app` running with `args`? Returns (id, param value)."""
    fallback = None
    for it in ITEMS.values():
        if it["app"] != app:
            continue
        if it["param"]:
            n = len(it["args"])
            if args[:n] == it["args"] and len(args) == n + 1 and "=" in args[n]:
                return it["id"], args[n].split("=", 1)[1]
        elif args == it["args"]:
            return it["id"], None
        elif fallback is None:
            fallback = it["id"]
    return fallback, None


# ----------------------------------------------------------------------------
# systemd backend
# ----------------------------------------------------------------------------
class Systemd:
    UNITS = ["led@*.service", "mirror.service"]

    def _run(self, *cmd, timeout=20):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def stop_all(self):
        self._run("sudo", "-n", "systemctl", "stop", *self.UNITS)
        # clear failed units and their start-rate limit so the next start is clean
        self._run("sudo", "-n", "systemctl", "reset-failed", *self.UNITS)

    def start(self, app):
        r = self._run("sudo", "-n", "systemctl", "start", "--no-block", f"led@{app}.service")
        if r.returncode:
            raise RuntimeError(r.stderr.strip() or "systemctl start failed")

    def units(self):
        """[(app, active state)] for every loaded wall unit."""
        r = self._run("systemctl", "list-units", "--all", "--plain", "--no-legend",
                      *self.UNITS, timeout=8)
        out = []
        for line in r.stdout.splitlines():
            f = line.split()
            if len(f) < 4:
                continue
            unit, active = f[0], f[2]
            if unit == "mirror.service":
                out.append(("mirror_rgb", active, unit))
            elif unit.startswith("led@") and unit.endswith(".service"):
                out.append((unit[4:-8], active, unit))
        return out

    def log(self, unit):
        r = self._run("journalctl", "-u", unit, "-n", "6", "--no-pager", "-o", "cat", timeout=8)
        return r.stdout.strip()


class Fake:
    """Stand-in for systemd so the page can be tried on a laptop."""
    def __init__(self):
        self.app = None

    def stop_all(self):
        self.app = None

    def start(self, app):
        self.app = app

    def units(self):
        return [(self.app, "active", f"led@{self.app}.service")] if self.app else []

    def log(self, unit):
        return ""


BACKEND = Systemd()
LOCK = threading.Lock()          # one start/stop at a time


def state():
    running, failed = None, None
    for app, active, unit in BACKEND.units():
        if active in ("active", "activating", "reloading"):
            id_, value = identify(app, read_args(app) if unit != "mirror.service" else [])
            running = {"app": app, "id": id_, "value": value,
                       "starting": active != "active"}
        elif active == "failed" and failed is None:
            failed = {"app": app, "log": BACKEND.log(unit)}
    return {"running": running, "failed": None if running else failed,
            "brightness": wled_brightness()}


def start(id_, value):
    it = ITEMS.get(id_)
    if it is None:
        raise ValueError("unknown program")
    args = it["args"] + param_args(it, value)
    if not os.path.isfile(os.path.join(BASE, it["app"] + ".py")):
        raise ValueError(it["app"] + ".py is not on this machine")
    with LOCK:
        BACKEND.stop_all()
        write_args(it["app"], args)
        BACKEND.start(it["app"])


def stop():
    with LOCK:
        BACKEND.stop_all()


# ----------------------------------------------------------------------------
# WLED master brightness (applies to every program, no restart)
# ----------------------------------------------------------------------------
_bri = {"value": None}


def wled_brightness(set_to=None):
    """Read (cached) or set the panel's master brightness, in percent."""
    if isinstance(BACKEND, Fake):
        if set_to is not None:
            _bri["value"] = set_to
        return _bri["value"] or 50
    if set_to is None and _bri["value"] is not None:
        return _bri["value"]
    try:
        if set_to is None:
            req = WLED + "/json/state"
        else:
            body = json.dumps({"on": True, "bri": max(1, round(set_to * 255 / 100))}).encode()
            req = urllib.request.Request(WLED + "/json/state", data=body,
                                         headers={"Content-Type": "application/json"})
        # WLED's web server is slow while it receives a live stream; retry once
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=3) as r:
                    reply = json.load(r)
                break
            except OSError:
                if attempt:
                    raise
        if set_to is None:
            _bri["value"] = round(reply["bri"] * 100 / 255)
        else:
            _bri["value"] = set_to
    except (OSError, ValueError, KeyError):
        pass
    return _bri["value"]


# ----------------------------------------------------------------------------
# Web page
# ----------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#111">
<title>LED Wall</title>
<style>
  html,body{margin:0;background:#111;color:#eee;font-family:-apple-system,system-ui,sans-serif;
    -webkit-user-select:none;user-select:none;-webkit-touch-callout:none;-webkit-tap-highlight-color:transparent}
  main{display:flex;flex-direction:column;align-items:center;gap:14px;padding:0 16px 40px;box-sizing:border-box}
  .w{width:min(100%,420px);box-sizing:border-box}
  header{position:sticky;top:0;z-index:2;background:#111;padding:14px 0 10px;display:flex;align-items:center;gap:12px}
  header div{flex:1;min-width:0}
  h1{font-size:13px;font-weight:600;margin:0 0 3px;letter-spacing:.08em;opacity:.6;text-transform:uppercase}
  #now{font-size:19px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  #now.off{opacity:.45;font-weight:500}
  button{appearance:none;border:0;font:inherit;color:#eee;cursor:pointer;touch-action:manipulation}
  #stop{flex:none;height:48px;padding:0 22px;border-radius:24px;background:#ff4d5e;color:#111;font-size:16px;font-weight:700}
  #stop:disabled{background:#2a2a2a;color:#666}
  section{background:#1c1c1c;border-radius:16px;padding:12px 14px 14px}
  h2{font-size:15px;font-weight:600;margin:0 0 10px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .it{min-height:52px;border-radius:14px;background:#2c2c2c;padding:8px 10px;font-size:15px;font-weight:600;
    line-height:1.2;transition:filter .05s,background .15s}
  .it small{display:block;font-size:11px;font-weight:500;opacity:.55;margin-top:3px}
  .it:active{filter:brightness(1.35)}
  .it.sel{background:#ffb000;color:#111}
  .it.wait{background:#7a5a10}
  .one .grid{grid-template-columns:1fr}
  .pr{display:flex;gap:8px;margin-top:8px}
  .pr select,.pr input{flex:1;min-width:0;font:inherit;font-size:16px;color:#eee;background:#2c2c2c;border:0;
    border-radius:14px;padding:0 12px;height:52px;color-scheme:dark;-webkit-user-select:text;user-select:text}
  .pr .it{flex:none;width:42%}
  .row{display:flex;align-items:center;gap:12px;font-size:15px}
  .row input{flex:1;min-width:0;accent-color:#ffb000;height:34px}
  .row output{width:44px;text-align:right;font-variant-numeric:tabular-nums;opacity:.8}
  #err{background:#3a1c20;color:#ffb3ba;font-size:13px;white-space:pre-wrap;word-break:break-word;
    -webkit-user-select:text;user-select:text}
  #err b{display:block;margin-bottom:6px;font-size:14px}
  [hidden]{display:none!important}
</style></head><body><main>
<header class="w">
  <div><h1>LED Wall</h1><div id="now" class="off">...</div></div>
  <button id="stop" disabled>Stop</button>
</header>
<section class="w" id="err" hidden></section>
<section class="w">
  <div class="row"><label for="bri">Brightness</label>
    <input type="range" id="bri" min="2" max="100" value="50"><output id="bv">50%</output></div>
</section>
<div id="cat" class="w" style="display:flex;flex-direction:column;gap:14px"></div>
</main>
<script>
const CATALOG = __CATALOG__, SONGS = __SONGS__;
const $ = id => document.getElementById(id);
const items = {};
let pending = null, briBusy = 0;

function el(tag, cls, text){ const e = document.createElement(tag);
  if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

function button(it){
  const b = el('button', 'it', it.label);
  if (it.need) b.appendChild(el('small', '', 'needs ' + it.need));
  b.onclick = () => startItem(it);
  it.btn = b; items[it.id] = it;
  return b;
}

for (const [title, group] of CATALOG){
  const s = el('section', group.length === 1 ? 'one' : '');
  s.appendChild(el('h2', '', title));
  const g = el('div', 'grid'); s.appendChild(g);
  for (const it of group){
    if (!it.param){ g.appendChild(button(it)); continue; }
    const row = el('div', 'pr');
    if (it.param === 'song'){
      it.input = el('select');
      for (const [v, name] of SONGS){ const o = el('option', '', name); o.value = v; it.input.appendChild(o); }
    } else {
      it.input = el('input'); it.input.type = 'text'; it.input.maxLength = 120;
      it.input.value = localStorage.getItem('wall-text') || 'HELLO WORLD';
      it.input.enterKeyHint = 'go';
      it.input.onkeydown = e => { if (e.key === 'Enter'){ it.input.blur(); startItem(it); } };
    }
    row.appendChild(button(it)); row.appendChild(it.input);
    s.appendChild(row);
  }
  $('cat').appendChild(s);
}

async function api(path, body){
  const r = await fetch(path, body === undefined ? {} :
    {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function showError(title, text){
  const e = $('err'); e.hidden = !title; e.textContent = '';
  if (title){ e.appendChild(el('b', '', title)); e.appendChild(document.createTextNode(text || '')); }
}

function render(s){
  const run = s.running;
  for (const it of Object.values(items)){
    const on = !!run && run.id === it.id;
    it.btn.classList.toggle('sel', on && !run.starting);
    it.btn.classList.toggle('wait', (on && run.starting) || (!run && pending === it.id));
    if (on && it.input && run.value != null && document.activeElement !== it.input) it.input.value = run.value;
  }
  if (run) pending = null;
  const now = $('now'), it = run && items[run.id];
  now.className = run ? '' : 'off';
  now.textContent = run ? (it ? it.label : run.app) + (run.starting ? ' (starting)' : '')
                        : pending ? 'Starting...' : 'Wall is off';
  $('stop').disabled = !run && !pending;
  if (s.failed){ pending = null; showError(s.failed.app + ' stopped with an error', s.failed.log); }
  else if (run) showError();
  if (s.brightness != null && !briBusy && document.activeElement !== $('bri')){
    $('bri').value = s.brightness; $('bv').textContent = s.brightness + '%'; }
}

async function refresh(){ try { render(await api('/api/state')); } catch (e) {} }

async function startItem(it){
  const body = {id: it.id};
  if (it.input){ body.value = it.input.value;
    if (it.param === 'text') localStorage.setItem('wall-text', it.input.value); }
  pending = it.id; showError();
  render({running: null});
  try { render(await api('/api/start', body)); }
  catch (e){ pending = null; showError('Could not start ' + it.label, e.message); refresh(); }
}

$('stop').onclick = async () => {
  pending = null;
  try { render(await api('/api/stop', {})); } catch (e){ showError('Could not stop', e.message); }
};
$('bri').oninput = e => { $('bv').textContent = e.target.value + '%'; };
$('bri').onchange = async e => {
  briBusy++;
  try { await api('/api/brightness', {value: +e.target.value}); } catch (err) {}
  briBusy--;
};

refresh();
setInterval(refresh, 2500);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
</script></body></html>
"""


def page():
    public = [[title, [{k: it[k] for k in ("id", "label", "need", "param")} for it in group]]
              for title, group in CATALOG]
    return (PAGE.replace("__CATALOG__", json.dumps(public))
                .replace("__SONGS__", json.dumps(SONGS)))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, page().encode(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, state())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 4096)
            body = json.loads(self.rfile.read(n) or "{}")
            if not isinstance(body, dict):
                raise ValueError("bad request")
            if self.path == "/api/start":
                start(body.get("id"), body.get("value"))
            elif self.path == "/api/stop":
                stop()
            elif self.path == "/api/brightness":
                wled_brightness(set_to=max(2, min(100, int(body.get("value")))))
            else:
                return self._send(404, {"error": "not found"})
            self._send(200, state())
        except (ValueError, TypeError) as e:
            self._send(400, {"error": str(e)})
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *a):
        # journal shows who opened the page and what they tapped; skip the 2.5 s poll
        if "/api/state" not in (a[0] if a else ""):
            print(self.client_address[0], fmt % a, flush=True)


class Server(ThreadingHTTPServer):
    """Listen on IPv4 and IPv6: mirror-pi.local resolves to both, and phones try IPv6 first."""
    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def main():
    global BACKEND
    ap = argparse.ArgumentParser(description="Phone page that starts and stops the LED-wall programs.")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fake", action="store_true", help="no systemd, just pretend (to try the page)")
    ap.add_argument("--launch", metavar="APP", help="internal: run APP.py with its saved options")
    args = ap.parse_args()
    if args.launch:
        launch(args.launch)
    if args.fake:
        BACKEND = Fake()
    srv = Server(("::", args.port), Handler)
    print(f"LED wall page on port {args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
