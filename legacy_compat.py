"""Identify the grader-injection refactor compatible with recorded Arena v1 calls."""
from pathlib import Path
import hashlib

def compatible_collection():
    return hashlib.sha256(Path(__file__).with_name("collect.py").read_bytes()).hexdigest() == "b8568435cc872feb929404110a3b4a067c1c539bfbef8abafe5d6384ff036732"
