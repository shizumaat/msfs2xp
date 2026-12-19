"""The numbers of an OBJ8's text, read in C (shizumaat fork, owner 2026-12-19: faster conversions, same results).

The finishing passes read thousands of objects as text, several times over; float() on every word was most of their time. numpy's text
reader parses to the same doubles. Anything that isn't the plain layout this converter writes goes the slow way."""
import re

import numpy as np

import finish_pool

_VT, _IDX = re.compile(r'^VT[ \t]+(.*)$', re.M), re.compile(r'^IDX(?:10)?[ \t]+(.*)$', re.M)


def _read(rows, kind):
    s = ' '.join(rows)
    try:
        return np.fromstring(s, dtype=kind, sep=' ')
    except (ValueError, DeprecationWarning):
        return None


def floats(rows):
    """(n, k) float64 of n lines' numbers (the keyword already off), k the width they all share; None when they differ"""
    if not rows:
        return np.zeros((0, 8))
    k = len(rows[0].split()); a = _read(rows, np.float64)
    if a is None or a.size != k * len(rows):
        return None
    # one short line and one long one would add up too: the spaces say how many words each line has
    return a.reshape(len(rows), k) if all(r.count(' ') == k - 1 for r in rows) else None


def ints(rows):
    """int64 of all the lines' numbers, in order"""
    a = _read(rows, np.int64) if rows else np.zeros(0, np.int64)
    if a is None or a.size != sum(map(str.count, rows, [' '] * len(rows))) + len(rows):
        a = np.array([int(x) for r in rows for x in r.split()], np.int64)
    return a


def vt(text):
    """(n, k) of the VT lines; raises ValueError where a line has no numbers"""
    rows = _VT.findall(text); a = floats(rows)
    if a is None:
        w = [[float(x) for x in r.split()] for r in rows]; k = min(map(len, w)); a = np.array([r[:k] for r in w], np.float64)
    return a


def idx(text):
    return ints(_IDX.findall(text))


def _box(path):
    """((time, size), (x0, x1, y0, y1, z0, z1) of an object's vertices, or None)"""
    try:
        st = path.stat(); V = vt(path.read_text(errors="replace"))
    except OSError:
        return None, None
    lo, hi = (V[:, :3].min(0).tolist(), V[:, :3].max(0).tolist()) if len(V) else (None, None)
    return (st.st_mtime_ns, st.st_size), (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]) if lo else None


_boxes = {}


def boxes(paths):
    """{path: box or None}; a file not written since the last time is not read again"""
    def now(p):
        try:
            st = p.stat(); return st.st_mtime_ns, st.st_size
        except OSError:
            return None
    old = [p for p in dict.fromkeys(paths) if p not in _boxes or _boxes[p][0] != now(p)]
    _boxes.update(zip(old, finish_pool.each(_box, [(p,) for p in old], least=200)))
    return {p: _boxes[p][1] for p in paths}
