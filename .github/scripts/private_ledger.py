#!/usr/bin/env python3
"""Private VECTOR ledger client, authenticated with short-lived GitHub Actions OIDC."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

URL = "https://vector-ledger-vault.ndtjv86c8s.workers.dev/v1/ledger"
AUDIENCE = "https://vector-ledger-vault.ndtjv86c8s.workers.dev"
MAX_BYTES = 8 * 1024 * 1024
TRANSIENT = {429, 500, 502, 503, 504}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect())


def request(url, headers, method="GET", data=None, max_bytes=MAX_BYTES):
    for attempt in range(3):
        try:
            request_headers = {"User-Agent": "VECTOR-Ledger-Workflow/1.0", **headers}
            req = urllib.request.Request(url, headers=request_headers, method=method, data=data)
            with OPENER.open(req, timeout=20) as res:
                body = res.read(max_bytes + 1)
                if len(body) > max_bytes:
                    raise RuntimeError("Response exceeds ledger size limit")
                return body, res.headers
        except urllib.error.HTTPError as exc:
            if exc.code not in TRANSIENT or attempt == 2:
                service = "Private vault" if url == URL else "Actions identity endpoint"
                media = (exc.headers.get("Content-Type") or "").split(";")[0]
                if media not in {"application/json", "text/html", "text/plain"}:
                    media = "unknown"
                raise RuntimeError(f"{service} returned HTTP {exc.code} ({media})") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("Ledger service unavailable") from None
        time.sleep(1 + attempt)
    raise RuntimeError("Ledger service unavailable")


def token():
    endpoint = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    parsed = urllib.parse.urlsplit(endpoint)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".actions.githubusercontent.com") or parsed.username or parsed.password or parsed.port:
        raise RuntimeError("Unexpected Actions identity endpoint")
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query = [(k, v) for k, v in query if k != "audience"]
    query.append(("audience", AUDIENCE))
    url = urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(query)))
    body, _ = request(url, {"Authorization": "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"], "Accept": "application/json"}, max_bytes=32768)
    value = json.loads(body)["value"]
    if not isinstance(value, str) or not value or len(value) > 12000:
        raise RuntimeError("Invalid Actions identity response")
    return value


def authorized():
    return {"Authorization": "Bearer " + token(), "Accept": "application/json"}


def inspect(data):
    if not data or len(data) > MAX_BYTES:
        raise RuntimeError("Ledger missing or oversized")
    parsed = json.loads(data)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("__ledger__"), list):
        raise RuntimeError("Unexpected ledger structure")
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".private-tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def read_private():
    data, headers = request(URL, authorized())
    sha = inspect(data)
    if headers.get("ETag") != '"' + sha + '"':
        raise RuntimeError("Private ledger integrity check failed")
    return data, sha


def read_local(path):
    with open(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    return data, inspect(data)


def write_private(data, sha, condition):
    # Reads may recover recognizable positions from older data. Only an
    # explicitly versioned current ledger may replace the durable snapshot.
    version = json.loads(data).get("__ledger_version__")
    if type(version) is not int or version != 2:
        raise RuntimeError("Refusing to persist unknown ledger schema")
    headers = authorized()
    headers.update({"Content-Type": "application/json", **condition})
    _, out = request(URL, headers, method="PUT", data=data, max_bytes=4096)
    if out.get("ETag") != '"' + sha + '"':
        raise RuntimeError("Private write digest mismatch")
    check, actual = read_private()
    if actual != sha or check != data:
        raise RuntimeError("Private read-back mismatch")
    print(f"Verified private ledger write and exact read-back: {len(data)} bytes, SHA-256 {sha[:12]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("operation", choices=["get", "put", "bootstrap", "verify"])
    ap.add_argument("--state", default="signal_state.json")
    args = ap.parse_args()
    etag_path = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "vector-ledger.etag"
    if args.operation == "get":
        data, sha = read_private()
        atomic_write(args.state, data)
        atomic_write(etag_path, sha.encode("ascii"))
        print(f"Restored private durable ledger: {len(data)} bytes, SHA-256 {sha[:12]}")
    elif args.operation == "bootstrap":
        data, sha = read_local(args.state)
        write_private(data, sha, {"If-None-Match": "*"})
    elif args.operation == "verify":
        data, sha = read_private()
        print(f"Verified private durable ledger: {len(data)} bytes, SHA-256 {sha[:12]}")
    else:
        data, sha = read_local(args.state)
        previous = etag_path.read_text().strip()
        if len(previous) != 64 or any(c not in "0123456789abcdef" for c in previous):
            raise RuntimeError("Missing restore version; refusing overwrite")
        write_private(data, sha, {"If-Match": '"' + previous + '"'})
        atomic_write(etag_path, sha.encode("ascii"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never emit credential values, raw ledger records, URLs or stack traces.
        message = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        print("Private ledger operation failed: " + message, file=sys.stderr)
        sys.exit(1)
