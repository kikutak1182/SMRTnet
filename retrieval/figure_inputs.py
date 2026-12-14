"""Record and verify the inputs used by the thesis analysis."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fields(row, *names):
    return {name: row[name] for name in names}


def selected_rows(*names):
    return lambda rows: [fields(row, *names) for row in rows]


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


class FigureInputs:
    """Read experiment files by logical path, optionally retaining a shareable subset."""

    def __init__(self, roots, *, archive=None, record=False):
        self.roots = roots
        self.record = record
        self.entries = {}
        self.archive = archive
        if archive is not None:
            with gzip.open(archive, "rt", encoding="utf-8") as stream:
                bundle = json.load(stream)
            if bundle["format_version"] != 1:
                raise ValueError(f"Unsupported figure input version: {bundle['format_version']}")
            self.entries = bundle["inputs"]
            if hashlib.sha256(json_bytes(self.entries)).hexdigest() != bundle["inputs_sha256"]:
                raise ValueError(f"Figure input checksum differs: {archive}")

    def local_path(self, key):
        path = Path(key)
        if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
            raise ValueError(f"Expected a relative input path: {key}")
        return self.roots[path.parts[0]].joinpath(*path.parts[1:])

    def available(self, key):
        if self.archive is not None:
            return str(key) in self.entries
        return self.local_path(key).is_file()

    def replay(self, key):
        try:
            return self.entries[str(key)]["value"]
        except KeyError:
            raise ValueError(f"Missing figure input in {self.archive}: {key}") from None

    def read(self, key, decoder, select):
        if self.archive is not None:
            return self.replay(key)
        path = self.local_path(key)
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            raise FileNotFoundError(f"Missing analysis input {key}: {path}") from None
        value = decoder(content)
        if self.record:
            self.entries[str(key)] = {
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "value": select(value),
            }
        return value

    def json(self, key, select):
        return self.read(key, json.loads, select)

    def table(self, key, *columns, delimiter=","):
        def decode(content):
            stream = io.StringIO(content.decode("utf-8"), newline="")
            return list(csv.DictReader(stream, delimiter=delimiter))

        return self.read(key, decode, selected_rows(*columns))

    def verified(self, key, select=lambda row: fields(row, "status")):
        value = self.json(key, select)
        if value["status"] != "passed":
            raise ValueError(f"Unverified result: {key}")
        return value

    def size(self, key):
        if self.archive is not None:
            return self.replay(key)
        value = self.local_path(key).stat().st_size
        if self.record:
            self.entries[str(key)] = {"value": value}
        return value

    def export(self, path):
        payload = {
            "format_version": 1,
            "inputs_sha256": hashlib.sha256(json_bytes(self.entries)).hexdigest(),
            "inputs": self.entries,
        }
        data = gzip.compress(json_bytes(payload), mtime=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        try:
            with stream:
                stream.write(data)
        except OSError:
            path.unlink()
            raise
        return hashlib.sha256(data).hexdigest()
