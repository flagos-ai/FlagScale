# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded snapshots for single-writer status streams on shared filesystems."""

import json
import os
import zlib


class StatusJournal:
    """Keep the last complete snapshot readable while reusing the older segment."""

    def __init__(self, base, run_id, limit=65536):
        self.paths = [base.with_name(f"{base.name}.{i}.jsonl") for i in range(2)]
        self.identity = [run_id, base.name]
        self.limit = limit
        self.slot = self.sequence = self.rotations = 0
        self.sizes = [0, 0]
        self.finished = False
        self.high = 0
        self.open_errors = self.invalid_rows = self.regressions = 0

    def reserve(self):
        for path in self.paths:
            path.touch(mode=0o600, exist_ok=False)

    def publish(self, value, *, final=False):
        if self.finished or not isinstance(value, dict):
            raise ValueError("Invalid or already completed status stream")
        seq = self.sequence + 1
        payload = json.dumps(
            [self.identity, seq, final, value], separators=(",", ":"), allow_nan=False
        ).encode()
        length = len(payload) + 10  # tab, CRC32 and newline
        if length > self.limit:
            raise ValueError("Status snapshot exceeds the segment limit")
        slot = self.slot
        rotate = self.sizes[slot] + length > self.limit
        if rotate:
            slot = 1 - slot
            # Equal file sizes and coarse mtimes can leave the peer reading
            # the old generation. Vary JSON whitespace on segment reuse.
            room = min(self.limit - length, 250)
            pad = (self.rotations + 1) % (room + 1)
            if room and length + pad == self.sizes[slot]:
                pad = (pad + 1) % (room + 1)
            payload += b" " * pad
        record = payload + b"\t%08x\n" % zlib.crc32(payload)
        with self.paths[slot].open("r+b") as stream:
            if stream.seek(0, os.SEEK_END) != self.sizes[slot]:
                raise OSError("Status segment changed outside its writer")
            if rotate:
                stream.seek(0)
                stream.truncate()
            stream.write(record)
            stream.flush()
            os.fsync(stream.fileno())
            self.sizes[slot] = stream.tell()
        self.rotations += int(rotate)
        self.slot, self.sequence, self.finished = slot, seq, final

    def latest(self):
        best = None
        for path in self.paths:
            try:
                with path.open("rb") as stream:
                    data = stream.read(self.limit + 1)
            except OSError:
                self.open_errors += 1
                continue
            if len(data) > self.limit:
                self.invalid_rows += 1
                continue
            for row in reversed(data.splitlines(keepends=True)):
                try:
                    raw, crc = row.rsplit(b"\t", 1)
                    if crc != b"%08x\n" % zlib.crc32(raw):
                        raise ValueError("Incomplete or corrupt status")
                    identity, seq, final, value = json.loads(raw)
                    if (
                        identity != self.identity
                        or type(seq) is not int
                        or seq < 1
                        or type(final) is not bool
                        or not isinstance(value, dict)
                    ):
                        raise ValueError("Invalid status identity or payload")
                except (TypeError, ValueError):
                    self.invalid_rows += 1
                    continue
                if best is None or seq > best[0]:
                    best = (seq, final, value)
                break
        if best is not None:
            if best[0] < self.high:
                self.regressions += 1
                return None
            self.high = best[0]
        return best
