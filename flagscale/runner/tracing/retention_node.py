# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Job-scoped recorder for one node. Only the control manifest and reports are shared."""

import argparse
import errno
import hashlib
import hmac
import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .retention import NodeEvidence, incident_snapshot
from .status_journal import StatusJournal
from .stop_evidence import stop_requested


def socket_path(directory, run_id, node):
    identity = f"{Path(directory).resolve()}\0{run_id}\0{node}".encode()
    return (
        Path("/tmp")
        / ("flagscale-trace-" + str(os.getuid()) + "-" + hashlib.sha256(identity).hexdigest()[:24])
        / "events"
    )


def atomic(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def local_exit_confirmed(sources):
    """Verify a single worker from the local recorder's PID namespace."""
    if len(sources) != 1:
        return False
    _, pid, host = sources[0]
    if type(pid) is not int or pid <= 0 or host != socket.gethostname():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except (OSError, OverflowError):
        pass
    return False


class IncidentFiles:
    """Keep the first window and one later window per affected rank."""

    def __init__(self, evidence, shared, node):
        self.evidence, self.shared, self.node = evidence, shared, node
        self.lock = threading.Lock()
        self.generation = self.persisted = 0
        self.queued = {}
        self.triggers = {}
        self.last_capture = {}
        self.last_progress = {}

    def request(self, rank, trigger):
        if type(rank) is not int or rank < 0 or not isinstance(trigger, dict):
            raise ValueError("invalid incident")
        with self.lock:
            first = (rank, "first")
            slot = first if first not in self.triggers else (rank, "latest")
            if any(self.triggers.get((rank, name)) == trigger for name in ("first", "latest")):
                return
            signature = (trigger.get("kind"), trigger.get("comm_uid_hash"))
            previous = self.last_capture.get(rank)
            if previous and signature == previous[0] and time.monotonic() - previous[1] < 60:
                return
            self.last_capture[rank] = (signature, time.monotonic())
            self.generation += 1
            self.triggers[slot] = trigger
            self.queued[slot] = self.evidence.freeze_rank(rank, slot)

    def publish(self):
        with self.lock:
            generation = self.generation
            queued, self.queued = self.queued, {}
            triggers = self.triggers.copy()
            updates = {slot: self.evidence.followup(slot) for slot in triggers}
        for (rank, name), frozen in queued.items():
            snap = incident_snapshot(rank, frozen)
            snap.update(run_id=self.evidence.run_id, rank=rank, trigger=triggers[rank, name])
            atomic(self.shared / f"node-{self.node}.rank-{rank}.{name}-incident.json", snap)
        for slot, trigger in triggers.items():
            rank, name = slot
            rows, omitted = updates[slot]
            if (trigger, rows, omitted) == self.last_progress.get(slot):
                continue
            self.last_progress[slot] = (trigger, rows, omitted)
            atomic(
                self.shared / f"node-{self.node}.rank-{rank}.{name}-progress.json",
                dict(
                    run_id=self.evidence.run_id,
                    rank=rank,
                    trigger=trigger,
                    observed_at_unix_ns=time.time_ns(),
                    omitted_updates=omitted,
                    observations=[json.loads(raw) for raw in rows],
                ),
            )

        self.persisted = generation


class Ingest(socketserver.StreamRequestHandler):
    def handle(self):
        node = self.server
        with node.condition:
            node.active += 1
        try:
            marker = None
            stream = None
            rows = 0
            for line in iter(lambda: self.rfile.readline(1024 * 1024 + 1), b""):
                if marker is not None:
                    raise ValueError("payload after trace cutoff")
                if not line.endswith(b"\n") or len(line) > 1024 * 1024:
                    raise ValueError("truncated or oversized native record")
                row = node.evidence.add(line)
                identity = (row["hostname"], row["pid"], "record_type" in row)
                if stream is None:
                    stream = identity
                elif stream != identity:
                    raise ValueError("source changed on native stream")
                if row.get("record_type") == "flagscale_bridge_drain_v1" or (
                    row.get("event") == "probe_status" and row.get("planned_cutoff") is True
                ):
                    marker = row
                else:
                    rows += 1
            if marker is not None:
                node.evidence.confirm_cutoff(marker, rows)
        except (OSError, ValueError, KeyError, TypeError):
            with node.evidence.lock:
                node.evidence.loss["invalid_input_stream"] += 1
        finally:
            with node.condition:
                node.active -= 1
                node.condition.notify_all()
                last = node.active == 0
            if last and getattr(node, "local_rank", None) is not None:
                receipt = node.evidence.drain_receipt()
                if receipt:
                    # The launcher's bounded wait uses only this private local directory.
                    atomic(
                        Path(node.server_address).parent / "drained.json",
                        dict(receipt, local_rank=node.local_rank),
                    )


class NodeSocket(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128


class Query(BaseHTTPRequestHandler):
    # A certificate pinned by the job manifest authenticates the node. A separate
    # per-node credential authenticates the monitor; no arbitrary file access.
    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        if self.path != "/trace" or not hmac.compare_digest(
            self.headers.get("Authorization", ""), server.credential
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                raise ValueError("request size")
            request = json.loads(self.rfile.read(size))
            if request["op"] == "poll":
                cursor = request["cursor"]
                if type(cursor) is not int or cursor < 0:
                    raise ValueError("cursor")
                response = server.evidence.read(cursor)
            elif request["op"] == "consumed" and server.evidence.sealed:
                server.acknowledged.set()
                response = {"consumed": True}
            elif request["op"] == "incident":
                for rank in request["ranks"]:
                    server.incidents.request(rank, request["trigger"])
                response = {"generation": server.incidents.generation}
            elif request["op"] == "incident_status":
                response = {"persisted": server.incidents.persisted}
            elif request["op"] == "lookup":
                response = server.evidence.lookup(request["event"])
            else:
                raise ValueError("operation")
            data = json.dumps(response, separators=(",", ":")).encode()
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (OSError, ssl.SSLError):
            pass


class NodeClient:
    def __init__(self, endpoint):
        self.address = endpoint["address"]
        self.port = endpoint["port"]
        self.credential = endpoint["credential"]
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # Each freshly generated self-signed cert is trusted only for this node.
        self.context.check_hostname = False
        self.context.load_verify_locations(cadata=endpoint["certificate"])

    def request(self, **payload):
        conn = http.client.HTTPSConnection(self.address, self.port, context=self.context, timeout=3)
        try:
            conn.request(
                "POST",
                "/trace",
                json.dumps(payload),
                {"Authorization": self.credential, "Content-Type": "application/json"},
            )
            res = conn.getresponse()
            if res.status != 200:
                raise OSError(f"trace query returned HTTP {res.status}")
            return json.loads(res.read())
        except http.client.HTTPException as exc:
            # IncompleteRead (and other protocol failures) are not OSErrors.
            # Retry this recorder from its last committed cursor on the next poll.
            raise OSError(f"incomplete trace response: {type(exc).__name__}") from exc
        finally:
            conn.close()


def _consumed(shared, run_id):
    try:
        return json.loads((shared / "consumed").read_text()) == {"run_id": run_id}
    except (OSError, ValueError):
        return False


def start_workers(args):
    """Start local collectors together and return the worker socket directory once all are ready."""
    root = socket_path(args.directory, args.run_id, args.node).parent
    shared = Path(args.directory) / "retention"
    shared.mkdir(mode=0o700, parents=True, exist_ok=True)
    budget, remainder = divmod(args.window_bytes, args.workers)
    if budget < 1:
        raise ValueError("retention_window_bytes must provide at least one byte per local worker")
    root.mkdir(mode=0o700)
    workers = []
    try:
        for local_rank in range(args.workers):
            collector = args.first_collector + local_rank
            command = [
                sys.executable,
                "-m",
                "flagscale.runner.tracing.retention_node",
                "--directory",
                args.directory,
                "--run-id",
                args.run_id,
                "--bind",
                args.bind,
                "--node",
                str(collector),
                "--host-node",
                str(args.node),
                "--local-rank",
                str(local_rank),
                "--window-bytes",
                str(budget + (local_rank < remainder)),
            ]
            if args.heartbeat_dir:
                command.extend(["--heartbeat-dir", args.heartbeat_dir])
            log = shared / f"node-{collector}.log"
            with log.open("a") as output:
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            workers.append(
                (
                    child,
                    root / f"worker-{local_rank}" / "events",
                    shared / f"node-{collector}.endpoint",
                    log,
                )
            )
        deadline = time.monotonic() + 30
        while True:
            for child, _, _, log in workers:
                if child.poll() is not None:
                    raise RuntimeError(f"Trace collector exited during startup; see {log}")
            if all(path.is_socket() and manifest.is_file() for _, path, manifest, _ in workers):
                return root
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Trace collectors did not become ready; see {shared}")
            time.sleep(0.1)
    except BaseException:
        for child, *_ in workers:
            child.terminate()
        for child, _, manifest, _ in workers:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            manifest.unlink(missing_ok=True)
        shutil.rmtree(root, ignore_errors=True)
        raise


def serve(args):
    shared = Path(args.directory) / "retention"
    shared.mkdir(mode=0o700, parents=True, exist_ok=True)
    host_node = args.node if getattr(args, "host_node", None) is None else args.host_node
    host_path = socket_path(args.directory, args.run_id, host_node)
    path = host_path
    if getattr(args, "local_rank", None) is not None:
        path = host_path.parent / f"worker-{args.local_rank}" / "events"
    path.parent.mkdir(mode=0o700)  # Exclusive ownership of this run/node endpoint.
    endpoint = shared / f"node-{args.node}.endpoint"
    ing = api = None
    finished = False
    try:
        # Reserve both segments before publishing the endpoint. Only this
        # recorder owns the run-scoped stream, including across rotations.
        summary = shared / f"node-{args.node}.summary.json"
        journal = StatusJournal(summary, args.run_id)
        journal.reserve()
        key, cert = path.parent / "key.pem", path.parent / "cert.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "30",
                "-subj",
                "/CN=FlagScaleTraceNode",
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        evidence = NodeEvidence(args.run_id, args.window_bytes)
        ing = NodeSocket(str(path), Ingest)
        ing.local_rank = getattr(args, "local_rank", None)
        ing.evidence, ing.condition, ing.active = evidence, threading.Condition(), 0
        api = ThreadingHTTPServer((args.bind, 0), Query)
        api.evidence, api.credential = evidence, secrets.token_urlsafe(32)
        api.acknowledged = threading.Event()
        api.incidents = IncidentFiles(evidence, shared, args.node)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        api.socket = ctx.wrap_socket(api.socket, server_side=True)
        for server in (ing, api):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        atomic(
            endpoint,
            dict(
                run_id=args.run_id,
                node=args.node,
                address=args.bind,
                port=api.server_port,
                credential=api.credential,
                certificate=cert.read_text(),
            ),
        )
        terminate = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: terminate.set())
        final = shared / f"node-{args.node}.final.json"
        sealed = False
        seal_time = None
        last_summary = 0
        previous_counts = {}
        minute_start = time.monotonic()

        def publish_summary(*, finished=False):
            status = evidence.status()
            try:
                journal.publish(status, final=finished)
            except (OSError, ValueError) as exc:
                print(f"Trace status publication failed: {exc}", file=sys.stderr)
            if finished:
                # Keep the final snapshot available to offline tools.
                atomic(summary, status)

        def interval():
            nonlocal previous_counts, minute_start
            counts = evidence.status()["counts"]
            delta = {k: v - previous_counts.get(k, 0) for k, v in counts.items()}
            with (shared / f"node-{args.node}.intervals.jsonl").open("a") as out:
                out.write(
                    json.dumps(
                        dict(
                            end_unix_ns=time.time_ns(),
                            seconds=time.monotonic() - minute_start,
                            counts=delta,
                        )
                    )
                    + "\n"
                )
            minute_start, previous_counts = time.monotonic(), counts

        while not terminate.is_set():
            now = time.monotonic()
            if not sealed and now - last_summary >= 5:
                publish_summary()
                last_summary = now
            if not sealed and now - minute_start >= 60:
                interval()
            if api.incidents.triggers:
                api.incidents.publish()
            if not sealed and (
                host_path.with_suffix(".seal").exists() or (shared / f"seal-{host_node}").exists()
            ):
                if seal_time is None:
                    # Producers have been confirmed exited by their local supervisor.
                    seal_time = now
                with ing.condition:
                    active = ing.active
                if (active == 0 and now - seal_time >= 0.5) or now - seal_time >= 10:
                    ing.shutdown()
                    with ing.condition:
                        active = ing.active
                    if active:
                        with evidence.lock:
                            evidence.loss["unclosed_producer_stream"] += active
                    stopped = stop_requested(args.directory, args.run_id)
                    with evidence.lock:
                        evidence.training_failed = not stopped and (
                            host_path.with_suffix(".failed").exists()
                            or (shared / f"failed-{host_node}").exists()
                        )
                    if evidence.training_failed or (evidence.loss and not api.incidents.triggers):
                        # Failure with no online capture still needs the local recent window.
                        atomic(shared / f"node-{args.node}.stop.json", evidence.snapshot(True))
                    if stopped and not active and getattr(args, "heartbeat_dir", None):
                        atomic(
                            Path(args.heartbeat_dir) / f"node-{args.node}.heartbeat-exit.json",
                            dict(run_id=args.run_id, sources=evidence.status()["sources"]),
                        )
                    if not stopped and not active and host_path.with_suffix(".success").exists():
                        verified = local_exit_confirmed(evidence.status()["sources"])
                        with evidence.lock:
                            evidence.local_exit_verified = verified
                    snap = evidence.snapshot(False)
                    snap.update(run_id=args.run_id, node=args.node)
                    atomic(final, snap)
                    with evidence.lock:
                        evidence.sealed = True
                    publish_summary(finished=True)
                    interval()
                    sealed = True
                    seal_time = now
            if sealed and (
                api.acknowledged.is_set() or _consumed(shared, args.run_id) or now - seal_time > 300
            ):
                finished = True
                break
            terminate.wait(0.2)
        api.incidents.publish()
        if not finished and not sealed:
            with evidence.lock:
                evidence.loss["collector_terminated_before_seal"] += 1
            atomic(final, dict(run_id=args.run_id, node=args.node, **evidence.snapshot(True)))
    finally:
        endpoint.unlink(missing_ok=True)
        for server in (api, ing):
            if server:
                server.server_close()
        shutil.rmtree(path.parent)
        if path != host_path and not any(host_path.parent.glob("worker-*")):
            host_path.with_suffix(".seal").unlink(missing_ok=True)
            host_path.with_suffix(".success").unlink(missing_ok=True)
            host_path.with_suffix(".failed").unlink(missing_ok=True)
            try:
                host_path.parent.rmdir()
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.ENOENT):
                    raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--heartbeat-dir")
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--bind", required=True)
    p.add_argument("--window-bytes", type=int, default=32 * 1024 * 1024)
    p.add_argument("--workers", type=int)
    p.add_argument("--first-collector", type=int, default=0)
    p.add_argument("--host-node", type=int)
    p.add_argument("--local-rank", type=int)
    args = p.parse_args()
    if args.workers is None:
        serve(args)
    else:
        if args.workers < 1:
            p.error("--workers must be positive")
        print(start_workers(args))


if __name__ == "__main__":
    main()
