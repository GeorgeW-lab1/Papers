
"""
CryptoPerimeter - Real Network Event Analysis
George Wagenknecht

Windows 11 / Python 3.10+

Install:
    pip install psutil

Dashboard:
    http://127.0.0.1:8765
"""

import os
import json
import math
import time
import hmac
import socket
import hashlib
import secrets
import threading
import subprocess

from pathlib import Path
from dataclasses import dataclass, field
from collections import deque

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

from urllib.parse import urlparse, parse_qs

import psutil


# ==========================================
# CONFIGURATION
# ==========================================

HOST = "127.0.0.1"
PORT = 58694

VIRTUAL_ENDPOINTS = 1_000_000

POLL_INTERVAL = 1.0
VPN_INTERVAL = 2.0

TABLE_LIMIT = 250
EVENT_HISTORY = 500
MAX_TRACKED = 20000

KEY = secrets.token_bytes(32)

START = time.monotonic()
STOP = threading.Event()

WIREGUARD = Path(
    os.environ.get(
        "ProgramFiles",
        r"C:\Program Files"
    )
) / "WireGuard" / "wg.exe"


# ==========================================
# ENDPOINT STATISTICS
# ==========================================

@dataclass
class Endpoint:

    events: int = 0

    opened: int = 0
    closed: int = 0
    changes: int = 0

    first_seen: float = 0
    last_seen: float = 0

    protocols: set = field(
        default_factory=set
    )

    connections: set = field(
        default_factory=set
    )

    status: str = "UNKNOWN"

    active_connections: int = 0


# ==========================================
# PERIMETER ANALYSER
# ==========================================

class Perimeter:

    def __init__(self):

        self.lock = threading.RLock()

        self.endpoints = {}

        self.history = deque(
            maxlen=EVENT_HISTORY
        )

        self.events = 0
        self.opened = 0
        self.closed = 0
        self.changes = 0

        self.evicted = 0

        self.active_connections = 0
        self.poll_duration = 0

        self.error = None

        self.vpn = {
            "installed": False,
            "interfaces": [],
            "received": 0,
            "sent": 0,
            "rx_rate": None,
            "tx_rate": None,
            "error": None
        }

    def identity(self, value):

        digest = hmac.new(
            KEY,
            repr(value).encode(),
            hashlib.sha256
        ).digest()

        endpoint = int.from_bytes(
            digest, "big"
        ) % VIRTUAL_ENDPOINTS

        return endpoint

    def ensure_endpoint(self, endpoint):

        if endpoint in self.endpoints:
            return self.endpoints[endpoint]

        if len(self.endpoints) >= MAX_TRACKED:

            inactive = [
                i for i, e
                in self.endpoints.items()
                if not e.active_connections
            ]

            if not inactive:
                return None

            oldest = min(
                inactive,
                key=lambda i:
                    self.endpoints[i].last_seen
            )

            del self.endpoints[oldest]

            self.evicted += 1

        now = time.monotonic()

        self.endpoints[endpoint] = Endpoint(
            first_seen=now,
            last_seen=now
        )

        return self.endpoints[endpoint]

    def observe(
        self,
        endpoint,
        connection,
        protocol,
        event,
        status
    ):

        with self.lock:

            e = self.ensure_endpoint(endpoint)

            if e is None:
                return

            now = time.monotonic()

            e.events += 1
            e.last_seen = now
            e.status = status

            e.protocols.add(protocol)

            self.events += 1

            if event in ("DISCOVERED", "APPEARED"):

                e.opened += 1
                self.opened += 1

            elif event == "DISAPPEARED":

                e.closed += 1
                self.closed += 1

            elif event == "STATE_CHANGED":

                e.changes += 1
                self.changes += 1

            if event == "DISAPPEARED":

                e.connections.discard(connection)

            else:

                e.connections.add(connection)

            e.active_connections = len(
                e.connections
            )

            record = {
                "time": time.strftime("%H:%M:%S"),
                "endpoint": endpoint,
                "protocol": protocol,
                "event": event,
                "status": status
            }

            self.history.appendleft(record)

            print(
                record["time"],
                f"ID={endpoint:06d}",
                protocol,
                event,
                status
            )

    def reconcile(self, current):

        with self.lock:

            for e in self.endpoints.values():

                e.connections.clear()
                e.active_connections = 0

            for key, state in current.items():

                endpoint = state["endpoint"]

                e = self.ensure_endpoint(endpoint)

                if e is None:
                    continue

                e.connections.add(key)

                e.active_connections = len(
                    e.connections
                )

                e.last_seen = time.monotonic()

                e.protocols.add(
                    state["protocol"]
                )

                e.status = state["status"]

            self.active_connections = len(
                current
            )

    def inspect(self, endpoint):

        with self.lock:

            e = self.endpoints.get(endpoint)

            if e is None:

                return {
                    "id": endpoint,
                    "state": "UNOBSERVED_OR_EVICTED",
                    "events": 0,
                    "active_connections": 0
                }

            return {
                "id": endpoint,

                "state": (
                    "ACTIVE"
                    if e.active_connections
                    else "INACTIVE"
                ),

                "events": e.events,

                "opened": e.opened,
                "closed": e.closed,
                "changes": e.changes,

                "protocol": ", ".join(
                    sorted(e.protocols)
                ),

                "status": e.status,

                "active_connections":
                    e.active_connections,

                "collision":
                    e.active_connections > 1,

                "age": round(
                    time.monotonic() -
                    e.first_seen, 2
                ),

                "idle": round(
                    time.monotonic() -
                    e.last_seen, 2
                ),

                "bytes": None,
                "latency": None,
                "authentication": None
            }

    def summary(self):

        with self.lock:

            retained_events = sum(
                e.events
                for e in self.endpoints.values()
            )

            entropy = 0.0

            if retained_events:

                for e in self.endpoints.values():

                    if not e.events:
                        continue

                    p = (
                        e.events /
                        retained_events
                    )

                    entropy -= p * math.log2(p)

            active = sum(
                bool(e.active_connections)
                for e in self.endpoints.values()
            )

            collisions = sum(
                e.active_connections > 1
                for e in self.endpoints.values()
            )

            return {
                "capacity": VIRTUAL_ENDPOINTS,

                "observed": len(self.endpoints),

                "active": active,

                "inactive":
                    len(self.endpoints) - active,

                "untracked":
                    VIRTUAL_ENDPOINTS -
                    len(self.endpoints),

                "connections":
                    self.active_connections,

                "events": self.events,

                "opened": self.opened,
                "closed": self.closed,
                "changes": self.changes,

                "collisions": collisions,

                "evicted": self.evicted,

                "entropy": round(entropy, 5),

                "effective": round(
                    2 ** entropy
                    if retained_events else 0,
                    3
                ),

                "max_entropy": round(
                    math.log2(VIRTUAL_ENDPOINTS),
                    5
                ),

                "poll_ms": round(
                    self.poll_duration * 1000,
                    2
                ),

                "uptime": round(
                    time.monotonic() - START,
                    2
                ),

                "error": self.error,

                "vpn": dict(self.vpn)
            }

    def snapshot(self):

        with self.lock:

            ranked = sorted(
                self.endpoints,
                key=lambda i: (
                    bool(
                        self.endpoints[i]
                        .active_connections
                    ),
                    self.endpoints[i].last_seen
                ),
                reverse=True
            )

            return [
                self.inspect(i)
                for i in ranked[:TABLE_LIMIT]
            ]


perimeter = Perimeter()


# ==========================================
# REAL NETWORK CONNECTION EVENTS
# ==========================================

def real_event_worker():

    previous = {}

    first_scan = True

    while not STOP.is_set():

        start = time.monotonic()

        try:

            current = {}

            connections = psutil.net_connections(
                kind="inet"
            )

            for conn in connections:

                if not conn.laddr:
                    continue

                protocol = (
                    "TCP"
                    if conn.type ==
                    socket.SOCK_STREAM
                    else "UDP"
                )

                local = tuple(conn.laddr)

                remote = (
                    tuple(conn.raddr)
                    if conn.raddr else ()
                )

                key = (
                    protocol,
                    local,
                    remote,
                    conn.pid
                )

                endpoint = perimeter.identity(key)

                current[key] = {
                    "endpoint": endpoint,
                    "protocol": protocol,
                    "status": conn.status
                }

            with perimeter.lock:

                for key, state in current.items():

                    old = previous.get(key)

                    if old is None:

                        event = (
                            "DISCOVERED"
                            if first_scan
                            else "APPEARED"
                        )

                    elif (
                        old["status"] !=
                        state["status"]
                    ):

                        event = "STATE_CHANGED"

                    else:

                        continue

                    perimeter.observe(
                        state["endpoint"],
                        key,
                        state["protocol"],
                        event,
                        state["status"]
                    )

                for key, old in previous.items():

                    if key not in current:

                        perimeter.observe(
                            old["endpoint"],
                            key,
                            old["protocol"],
                            "DISAPPEARED",
                            "NOT_OBSERVED"
                        )

                perimeter.reconcile(current)

                perimeter.error = None

                perimeter.poll_duration = (
                    time.monotonic() - start
                )

            previous = current
            first_scan = False

        except (psutil.Error, OSError) as error:

            with perimeter.lock:

                perimeter.error = str(error)

            print("Network telemetry error:", error)

        STOP.wait(POLL_INTERVAL)


# ==========================================
# REAL WIREGUARD TRANSFER MEASUREMENTS
# ==========================================

def command(args):

    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=getattr(
            subprocess,
            "CREATE_NO_WINDOW",
            0
        )
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stderr.strip()
            or "Command failed"
        )

    return result.stdout.strip()


def wireguard_worker():

    previous = None

    while not STOP.is_set():

        data = {
            "installed": WIREGUARD.exists(),
            "interfaces": [],
            "received": 0,
            "sent": 0,
            "rx_rate": None,
            "tx_rate": None,
            "error": None
        }

        if data["installed"]:

            try:

                interfaces = command([
                    str(WIREGUARD),
                    "show",
                    "interfaces"
                ]).split()

                data["interfaces"] = interfaces

                for interface in interfaces:

                    output = command([
                        str(WIREGUARD),
                        "show",
                        interface,
                        "transfer"
                    ])

                    for line in output.splitlines():

                        parts = line.split()

                        if len(parts) >= 3:

                            data["received"] += int(
                                parts[-2]
                            )

                            data["sent"] += int(
                                parts[-1]
                            )

                now = time.monotonic()

                current = (
                    now,
                    data["received"],
                    data["sent"],
                    tuple(sorted(interfaces))
                )

                if previous is not None:

                    dt = now - previous[0]

                    rx = (
                        current[1] - previous[1]
                    )

                    tx = (
                        current[2] - previous[2]
                    )

                    if (
                        dt > 0
                        and rx >= 0
                        and tx >= 0
                        and current[3] == previous[3]
                    ):

                        data["rx_rate"] = rx / dt
                        data["tx_rate"] = tx / dt

                previous = current

            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.TimeoutExpired
            ) as error:

                data["error"] = str(error)

                previous = None

        with perimeter.lock:

            perimeter.vpn = data

        STOP.wait(VPN_INTERVAL)


# ==========================================
# LOCALHOST DASHBOARD
# ==========================================

HTML = r"""
<!DOCTYPE html>
<html>
<head>

<meta charset="UTF-8">

<title>CryptoPerimeter</title>

<style>

* {
    box-sizing: border-box;
}

body {
    background: #101820;
    color: #e6edf3;
    font-family: Consolas, monospace;
    margin: 24px;
}

h1, h2 {
    color: #5ce1b9;
}

.panel {
    background: #192632;
    border: 1px solid #30404d;
    padding: 18px;
    margin-bottom: 16px;
    border-radius: 8px;
}

.grid {
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
}

.metric {
    background: #101820;
    padding: 14px;
    border-radius: 5px;
}

.label {
    color: #93a5b4;
    font-size: 12px;
}

.value {
    color: #5ce1b9;
    font-size: 23px;
    margin-top: 8px;
}

canvas {
    width: 100%;
    max-width: 1000px;
    image-rendering: pixelated;
    border: 1px solid #30404d;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
}

th, td {
    padding: 9px;
    border-bottom: 1px solid #30404d;
    text-align: right;
}

th {
    color: #5ce1b9;
}

tr:hover {
    background: #253746;
    cursor: pointer;
}

input, button {
    background: #101820;
    color: #e6edf3;
    border: 1px solid #5ce1b9;
    padding: 10px;
}

button {
    cursor: pointer;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.scroll {
    overflow: auto;
    max-height: 550px;
}

.note {
    color: #a9b7c5;
    font-size: 13px;
}

</style>

</head>

<body>

<h1>CRYPTOGRAPHIC NETWORK PERIMETER</h1>

<p>George Wagenknecht</p>

<p id="connection">Connecting...</p>

<div class="panel">

<h2>Real Windows network events</h2>

<div class="grid" id="metrics"></div>

<pre id="error"></pre>

</div>

<div class="panel">

<h2>Real WireGuard telemetry</h2>

<div class="grid" id="vpn"></div>

<pre id="vpnerror"></pre>

</div>

<div class="panel">

<h2>Million-identity activity map</h2>

<canvas id="map"
        width="1000"
        height="1000"></canvas>

<p class="note">

Green: active identity.
Blue: inactive identity.
Orange: multiple active connections.
Grey: untracked identity.

Click any pixel to inspect its identity.

</p>

</div>

<div class="panel">

<h2>Individual virtual identity</h2>

<input id="endpoint"
       type="number"
       min="0"
       max="999999"
       value="0">

<button id="inspect">Inspect</button>

<pre id="details"></pre>

</div>

<div class="panel">

<h2>Observed identities</h2>

<div class="scroll">

<table>

<thead>
<tr>
<th>ID</th>
<th>State</th>
<th>Protocol</th>
<th>Status</th>
<th>Events</th>
<th>Connections</th>
<th>Appeared</th>
<th>Disappeared</th>
<th>Changes</th>
</tr>
</thead>

<tbody id="rows"></tbody>

</table>

</div>

</div>

<div class="panel">

<h2>Live network event history</h2>

<div class="scroll">

<pre id="history"></pre>

</div>

</div>

<script>

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");

const number = n =>
    n == null
    ? "Unavailable"
    : Number(n).toLocaleString();

function metric(label, value) {

    const box = document.createElement("div");
    box.className = "metric";

    const title = document.createElement("div");
    title.className = "label";
    title.textContent = label;

    const text = document.createElement("div");
    text.className = "value";
    text.textContent = value;

    box.append(title, text);

    return box;
}

function displayMetrics(id, entries) {

    const root = document.getElementById(id);

    root.replaceChildren(
        ...entries.map(
            ([label, value]) =>
                metric(label, value)
        )
    );
}

async function request(path) {

    const response = await fetch(
        path,
        {cache: "no-store"}
    );

    if (!response.ok) {
        throw new Error("HTTP " + response.status);
    }

    return response.json();
}

async function inspect() {

    const id = Number(
        document.getElementById("endpoint").value
    );

    if (!Number.isInteger(id) ||
        id < 0 || id >= 1000000) {
        return;
    }

    const e = await request(
        "/endpoint?id=" + id
    );

    document.getElementById(
        "details"
    ).textContent = JSON.stringify(
        e, null, 2
    );
}

function drawMap(endpoints) {

    ctx.fillStyle = "#26333e";
    ctx.fillRect(0, 0, 1000, 1000);

    for (const e of endpoints) {

        const x = e.id % 1000;
        const y = Math.floor(e.id / 1000);

        if (e.connections > 1) {

            ctx.fillStyle = "#f5ae52";

        } else if (e.connections === 1) {

            ctx.fillStyle = "#5ce1b9";

        } else {

            ctx.fillStyle = "#5089cb";
        }

        ctx.fillRect(x, y, 1, 1);
    }
}

function drawTable(endpoints) {

    const rows = document.getElementById("rows");

    rows.replaceChildren();

    for (const e of endpoints) {

        const row = document.createElement("tr");

        const values = [
            e.id,
            e.state,
            e.protocol,
            e.status,
            e.events,
            e.active_connections,
            e.opened,
            e.closed,
            e.changes
        ];

        for (const value of values) {

            const td = document.createElement("td");

            td.textContent = value ?? "-";

            row.appendChild(td);
        }

        row.onclick = () => {

            document.getElementById(
                "endpoint"
            ).value = e.id;

            inspect().catch(console.error);
        };

        rows.appendChild(row);
    }
}

async function refresh() {

    try {

        const data = await request("/status");

        const s = data.summary;
        const v = s.vpn;

        document.getElementById(
            "connection"
        ).textContent =
            "LOCALHOST ONLINE | REAL EVENTS | " +
            s.uptime + " seconds";

        displayMetrics("metrics", [

            ["IDENTITY CAPACITY", number(s.capacity)],
            ["TRACKED", number(s.observed)],
            ["ACTIVE", number(s.active)],
            ["CONNECTIONS", number(s.connections)],
            ["EVENTS", number(s.events)],
            ["APPEARED", number(s.opened)],
            ["DISAPPEARED", number(s.closed)],
            ["STATE CHANGES", number(s.changes)],
            ["COLLISIONS", number(s.collisions)],
            ["ENTROPY", s.entropy + " bits"],
            ["EFFECTIVE IDENTITIES", s.effective],
            ["POLL TIME", s.poll_ms + " ms"],
            ["EVICTED", number(s.evicted)]

        ]);

        displayMetrics("vpn", [

            ["INSTALLED", v.installed ? "YES" : "NO"],
            ["INTERFACES", v.interfaces.join(", ") || "-"],
            ["RX BYTES", number(v.received)],
            ["TX BYTES", number(v.sent)],
            ["RX B/s", number(v.rx_rate)],
            ["TX B/s", number(v.tx_rate)]

        ]);

        document.getElementById(
            "error"
        ).textContent = s.error || "";

        document.getElementById(
            "vpnerror"
        ).textContent = v.error || "";

        drawMap(data.map);
        drawTable(data.endpoints);

        document.getElementById(
            "history"
        ).textContent = data.history.map(
            e =>
                e.time +
                " | ID=" +
                String(e.endpoint).padStart(6, "0") +
                " | " + e.protocol +
                " | " + e.event +
                " | " + e.status
        ).join("\n");

        await inspect();

    } catch (error) {

        document.getElementById(
            "connection"
        ).textContent =
            "ERROR: " + error.message;

    } finally {

        setTimeout(refresh, 1000);
    }
}

canvas.onclick = event => {

    const r = canvas.getBoundingClientRect();

    const x = Math.max(0, Math.min(999, Math.floor(
        (event.clientX - r.left) * 1000 / r.width
    )));

    const y = Math.max(0, Math.min(999, Math.floor(
        (event.clientY - r.top) * 1000 / r.height
    )));

    document.getElementById(
        "endpoint"
    ).value = y * 1000 + x;

    inspect().catch(console.error);
};

document.getElementById(
    "inspect"
).onclick = () => inspect().catch(console.error);

refresh();

</script>

</body>
</html>
"""


# ==========================================
# HTTP SERVER
# ==========================================

class Handler(BaseHTTPRequestHandler):

    def respond(
        self,
        body,
        mime,
        code=200
    ):

        self.send_response(code)

        self.send_header(
            "Content-Type",
            mime
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff"
        )

        self.send_header(
            "X-Frame-Options",
            "DENY"
        )

        self.end_headers()

        self.wfile.write(body)

    def send_json(self, data, code=200):

        self.respond(
            json.dumps(data).encode(),
            "application/json",
            code
        )

    def do_GET(self):

        if self.headers.get("Host") != f"{HOST}:{PORT}":

            self.send_json(
                {"error": "Invalid host"},
                403
            )
            return

        path = urlparse(self.path)

        if path.path == "/":

            self.respond(
                HTML.encode(),
                "text/html; charset=utf-8"
            )

        elif path.path == "/status":

            with perimeter.lock:

                activity = [
                    {
                        "id": i,
                        "connections":
                            e.active_connections
                    }
                    for i, e
                    in perimeter.endpoints.items()
                ]

                result = {
                    "summary":
                        perimeter.summary(),

                    "endpoints":
                        perimeter.snapshot(),

                    "map":
                        activity,

                    "history":
                        list(perimeter.history)
                }

            self.send_json(result)

        elif path.path == "/endpoint":

            try:

                endpoint = int(
                    parse_qs(path.query)["id"][0]
                )

                if not 0 <= endpoint < VIRTUAL_ENDPOINTS:

                    raise ValueError()

                self.send_json(
                    perimeter.inspect(endpoint)
                )

            except (
                KeyError,
                ValueError,
                IndexError
            ):

                self.send_json(
                    {"error": "Invalid endpoint"},
                    400
                )

        else:

            self.send_json(
                {"error": "Not found"},
                404
            )

    def log_message(self, *args):

        pass


# ==========================================
# MAIN
# ==========================================

def main():

    server = ThreadingHTTPServer(
        (HOST, PORT),
        Handler
    )

    server.daemon_threads = True

    for worker in (
        real_event_worker,
        wireguard_worker
    ):

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    print("=" * 65)

    print("CRYPTOGRAPHIC NETWORK PERIMETER")
    print("George Wagenknecht")

    print("=" * 65)

    print("MODE: REAL NETWORK TELEMETRY")

    print(f"Dashboard: http://{HOST}:{PORT}")

    print(
        f"Virtual identities: "
        f"{VIRTUAL_ENDPOINTS:,}"
    )

    print(
        f"Polling interval: "
        f"{POLL_INTERVAL} seconds"
    )

    print("Synthetic events: DISABLED")
    print("External packet generation: DISABLED")
    print("Routing modification: DISABLED")

    print("=" * 65)

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nStopping analyser...")

    finally:

        STOP.set()
        server.server_close()


if __name__ == "__main__":
    main()
