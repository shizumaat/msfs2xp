"""One set of worker processes for the finishing passes (shizumaat fork, owner 2026-12-19: conversions faster, same results).

The passes over a finished pack work object by object, so they spread over every core of the machine (memory permitting, as the model
conversion does; the system shares the cores out when something else is running). Results come back in the order of the jobs, whoever
finished first. The processes stay for the next pass: starting them costs a second or two."""
import contextlib
import os
import sys

_pool = None
_width = 0


def width():
    pipeline = sys.modules.get('pipeline')                  # its count is held down where memory is short
    return pipeline.pool_worker_count() if pipeline else os.cpu_count() or 1


def _run(fn, jobs):
    return [fn(*j) for j in jobs]


@contextlib.contextmanager
def open_pool():
    """Keep the processes for every each() inside"""
    global _pool, _width
    if _pool is not None:
        yield; return
    try:
        yield
    finally:
        if _pool is not None:
            _pool.shutdown(); _pool = None


def each(fn, jobs, least=16):
    """[fn(*job) for job in jobs], spread over the cores. fn: a module's own function whose every call touches only its own files; one
    that fails raises here. Few jobs, or no processes to be had (frozen, sandboxed): one by one."""
    global _pool, _width
    jobs = list(jobs); n = width()
    if n < 2 or len(jobs) < least:
        return _run(fn, jobs)
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    own = _pool is None
    try:
        if own:
            _pool, _width = ProcessPoolExecutor(max_workers=n), n
        parts = min(len(jobs), _width * 8); out = [None] * len(jobs)
        done = [_pool.submit(_run, fn, jobs[k::parts]) for k in range(parts)]       # dealt out like cards, so neighbours of one size spread
    except (OSError, NotImplementedError, RuntimeError):
        _pool = None
        return _run(fn, jobs)
    for k, f in enumerate(done):
        try:
            out[k::parts] = f.result()
        except BrokenProcessPool:
            _pool = None
            out[k::parts] = _run(fn, jobs[k::parts])
    return out
