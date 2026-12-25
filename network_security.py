
"""
CryptoPerimeter
George Wagenknecht

Windows 11
WireGuard system-wide tunnel monitor
Localhost dashboard
Python standard library only
"""

import os
import json
import time
import hashlib
import hmac
import secrets
import subprocess

from pathlib import Path
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

HOST = "127.0.0.1"
PORT = 8765

VIRTUAL_ENDPOINTS = 1_000_000

START = time.monotonic()
KEY = secrets.token_bytes(32)

WIREGUARD = Path(
    os.environ.get(
        "ProgramFiles",
        r"C:\Program Files"
    )
) / "WireGuard" / "wg.exe"


def run_command(args):

    try:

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
            return ""

        return result.stdout.strip()

    except (
        OSError,
        subprocess.TimeoutExpired
    ):
        return ""


def virtual_identity():

    session = secrets.token_bytes(32)

    digest = hmac.new(
        KEY,
        session,
        hashlib.sha256
    ).digest()

    endpoint = int.from_bytes(
        digest, "big"
    ) % VIRTUAL_ENDPOINTS

    return {
        "endpoint": endpoint,
        "session": session.hex(),
        "authentication": digest.hex()
    }


def wireguard_status():

    if not WIREGUARD.exists():

        return {
            "installed": False,
            "interfaces": [],
            "received": 0,
            "sent": 0
        }

    output = run_command([
        str(WIREGUARD),
        "show",
        "interfaces"
    ])

    interfaces = output.split()

    received = 0
    sent = 0

    for interface in interfaces:

        output = run_command([
            str(WIREGUARD),
            "show",
            interface,
            "transfer"
        ])

        for line in output.splitlines():

            parts = line.split()

            if len(parts) >= 3:

                try:

                    received += int(parts[-2])
                    sent += int(parts[-1])

                except ValueError:
                    pass

    return {
        "installed": True,
        "interfaces": interfaces,
        "received": received,
        "sent": sent
    }


def network_adapters():

    output = run_command([
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        (
            "Get-NetAdapter | "
            "Select-Object Name,Status,LinkSpeed | "
            "ConvertTo-Json -Compress"
        )
    ])

    try:

        data = json.loads(output)

        if isinstance(data, dict):
            return [data]

        return data

    except (ValueError, TypeError):
        return []


def status():

    vpn = wireguard_status()

    return {
        "controller": "ONLINE",
        "localhost": f"{HOST}:{PORT}",
        "virtual_endpoints": VIRTUAL_ENDPOINTS,
        "authentication": "HMAC-SHA-256",
        "wireguard_installed": vpn["installed"],
        "tunnel_detected": bool(vpn["interfaces"]),
        "interfaces": vpn["interfaces"],
        "received_bytes": vpn["received"],
        "sent_bytes": vpn["sent"],
        "adapters": network_adapters(),
        "uptime": round(
            time.monotonic() - START, 2
        )
    }


HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>CryptoPerimeter</title>
<style>

body {
    background: #101820;
    color: #e6edf3;
    font-family: Arial, sans-serif;
    max-width: 850px;
    margin: 40px auto;
    padding: 20px;
}

h1 {
    color: #5ce1b9;
}

.panel {
    background: #1b2633;
    padding: 20px;
    margin: 12px 0;
    border-radius: 10px;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

button {
    background: #5ce1b9;
    color: #101820;
    padding: 12px;
    border: 0;
    border-radius: 5px;
    cursor: pointer;
    font-weight: bold;
}

</style>
</head>

<body>

<h1>CryptoPerimeter</h1>
<p>George Wagenknecht</p>

<div class="panel">
    <h2>Network tunnel</h2>
    <pre id="status">Connecting...</pre>
</div>

<div class="panel">
    <h2>Virtual endpoint identity</h2>
    <button id="generate">
        Generate logical identity
    </button>
    <pre id="identity"></pre>
</div>

<div class="panel">
    <h2>Windows network adapters</h2>
    <pre id="adapters"></pre>
</div>

<script>

async function refresh() {

    try {

        const response = await fetch("/status");
        const s = await response.json();

        document.getElementById(
            "status"
        ).textContent =

            "CONTROLLER: " + s.controller + "\\n" +

            "LOCALHOST: " + s.localhost + "\\n" +

            "WIREGUARD: " +
                (s.wireguard_installed ?
                "INSTALLED" : "NOT INSTALLED") +
                "\\n" +

            "TUNNEL: " +
                (s.tunnel_detected ?
                "DETECTED" : "NOT DETECTED") +
                "\\n" +

            "INTERFACES: " +
                s.interfaces.join(", ") + "\\n" +

            "IDENTITIES: " +
                s.virtual_endpoints.toLocaleString() +
                "\\n" +

            "AUTHENTICATION: " +
                s.authentication + "\\n" +

            "RECEIVED: " +
                s.received_bytes.toLocaleString() +
                " bytes\\n" +

            "SENT: " +
                s.sent_bytes.toLocaleString() +
                " bytes\\n" +

            "UPTIME: " + s.uptime + " seconds";

        document.getElementById(
            "adapters"
        ).textContent = JSON.stringify(
            s.adapters, null, 2
        );

    } catch (error) {

        document.getElementById(
            "status"
        ).textContent = "OFFLINE";
    }
}

document.getElementById(
    "generate"
).addEventListener("click", async () => {

    const response = await fetch("/identity");

    const identity = await response.json();

    document.getElementById(
        "identity"
    ).textContent = JSON.stringify(
        identity, null, 2
    );
});

refresh();

setInterval(refresh, 3000);

</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):

    def respond(
        self,
        body,
        content_type,
        code=200
    ):

        self.send_response(code)

        self.send_header(
            "Content-Type",
            content_type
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

        if self.path == "/":

            self.respond(
                HTML.encode(),
                "text/html; charset=utf-8"
            )

        elif self.path == "/status":

            self.send_json(status())

        elif self.path == "/identity":

            self.send_json(virtual_identity())

        else:

            self.send_json(
                {"error": "Not found"},
                404
            )

    def log_message(self, fmt, *args):

        print(
            time.strftime("%H:%M:%S"),
            fmt % args
        )


def main():

    print("=" * 60)
    print("CRYPTOGRAPHIC NETWORK PERIMETER")
    print("George Wagenknecht")
    print("=" * 60)

    print(f"Dashboard: http://{HOST}:{PORT}")
    print(f"Logical endpoints: {VIRTUAL_ENDPOINTS:,}")
    print("Authentication: HMAC-SHA-256")
    print("Transport: External WireGuard tunnel")
    print("Routing changes: Disabled")

    server = ThreadingHTTPServer(
        (HOST, PORT),
        Handler
    )

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nController stopped")

    finally:

        server.server_close()


if __name__ == "__main__":
    main()
