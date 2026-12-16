"""Read only pinned regular file bytes; no extraction to disk and no execution of corpus contents."""

import hashlib
import tarfile
from pathlib import PurePosixPath

DIST = {
    "Python-3.12.8.tar.xz": "c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e",
    "Django-5.1.4.tar.gz": "de450c09e91879fa5a307f696e57c851955c910a438a35e6b4c895e86bedc82a",
}
ROLES = ("practice", "cpython/python", "cpython/docs", "django/python", "django/docs")


def sha(x):
    return hashlib.sha256(x).hexdigest()


def classify(name):
    root, *parts = PurePosixPath(name).parts
    if len(parts) < 2:
        return None
    first = parts[0]
    leaf = parts[-1]
    stem = leaf.split(".")[0]
    if root == "Python-3.12.8":
        if first == "Lib" and leaf.endswith(".py"):
            if parts[1] == "test" and len(parts) > 2:
                return "cpython/python", parts[2] if len(parts) > 3 else stem.removeprefix("test_")
            if all("test" not in c for c in parts[1:]):
                return "practice", "train"
        if first == "Doc" and leaf.endswith(".rst"):
            return "cpython/docs", parts[1] if len(parts) > 2 and parts[1] != "library" else stem
    if root == "Django-5.1.4" and (
        (first == "django" and leaf.endswith(".py")) or (first == "docs" and leaf.endswith(".txt"))
    ):
        return "django/" + ("python" if first == "django" else "docs"), "/".join(parts[1:-1][:2]) or stem
    return None


def prepare(root, smoke=False):
    groups = {k: [] for k in ROLES}
    if smoke:
        for j, k in enumerate(ROLES):
            for i in range(160 if k == "practice" else 8):
                data = f"{j}-{i}: ".encode() + b"blue sky " * (8 + i * 2)
                groups[k].append((sha(data), str(i % 4), data))
    else:
        for filename, pin in DIST.items():
            path = root / filename
            if sha(path.read_bytes()) != pin:
                raise ValueError("wrong archive")
            with tarfile.open(path, "r|*") as t:
                for m in t:
                    if not m.isfile() or not 64 <= m.size <= 2**20:
                        continue
                    kind = classify(m.name)
                    if not kind:
                        continue
                    role, group = kind
                    data = t.extractfile(m).read()
                    rel = m.name.split("/", 1)[1]
                    if len(data) != m.size:
                        raise ValueError("truncated")
                    groups[role].append((sha(("0|" + rel).encode()), group, data))
    rows = []
    bank = {}
    counts = {}
    for key, group in groups.items():
        count = 0
        for order, g, data in sorted(group):
            h = sha(data)
            if h in bank:
                continue
            bank[h] = data
            role = "calibrate" if key == "practice" and count < 128 else key
            rows.append({"id": h, "role": role, "group": key + "/" + g, "n": len(data), "order": order})
            count += 1
        counts[key] = len(group), count
        if count <= (128 if key == "practice" else 1):
            raise ValueError("missing role")
    return rows, bank, counts
