"""Shared capture version and fixture metadata writer."""
import json

VERSION = "26.3"

def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf8")
