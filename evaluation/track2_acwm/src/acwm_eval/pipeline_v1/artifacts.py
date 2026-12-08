"""Content identities and immutable outputs, independent of task/run layout."""
import hashlib
import json
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def ref(path):
    return {"path": str(Path(path).absolute()), "sha256": sha(path)}

def checked(ref):
    p = Path(ref["path"])
    if not p.is_absolute() or sha(p) != ref["sha256"]:
        raise ValueError("artifact identity mismatch: " + str(p))
    return p

def read(path):
    return json.loads(Path(path).read_text())

def load(ref):
    return read(checked(ref))

def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

def array_sha(array):
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(json.dumps(list(array.shape)).encode())
    h.update(array.tobytes(order="C"))
    return h.hexdigest()

def cache_key(*, rgb_sha256, times_sha256, role, recipe, protocol, bindings):
    payload = dict(rgb=rgb_sha256, times=times_sha256, role=role,
                   recipe=recipe, protocol=protocol, bindings=bindings)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def empty_output(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p
