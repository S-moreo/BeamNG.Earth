"""TEMPORARY (not for the PR): replay adapter for PR #1528's port of grading.bench_lean / rural_lean to earthfast
ruralbank.rs. capture: the clean base's Python, driven by real road tiles (BNE_RURAL_BANK=on) at RB_AT (lat,lon),
RB_TILES (n: (2n+1)^2 tiles), offline on a private warm cache with the derived caches removed. invoke: the
candidate's binding. RB_PERTURB=1 changes one value of the first output (the comparator must reject it)."""
import os
import queue
import shutil
import threading
import sys

MAX_RURAL = 3000


def capture(record, cache):
    os.environ["BNE_RURAL_BANK"] = "on"
    for d in ("plans", "revisit", "blocks"):
        shutil.rmtree(os.path.join(cache, d), ignore_errors=True)
    import numpy as np
    import blockworker
    import dem as demmod
    import grading
    assert grading.RURAL_BANK_ON
    n = {"bench_lean": 0, "rural_lean": 0, "rows": 0, "nan_rows": 0, "finite_rows": 0, "fades": set(), "ext": 0}
    ob, orl = grading.bench_lean, grading.rural_lean
    lock = threading.RLock()    # (the road builder calls these from several threads)

    def bench_lean(zc, step=None):
        out = ob(zc, step)
        with lock:
            _bench(zc, step, out)
        return out

    def _bench(zc, step, out):
        n["bench_lean"] += 1
        n["rows"] += len(out)
        n["nan_rows"] += int(np.isnan(out).sum())
        n["finite_rows"] += int(np.isfinite(out).sum())
        record(f"bench_lean-{n['bench_lean']}", ["bench_lean", [np.ascontiguousarray(zc, np.float64), step]], out)

    def rural_lean(lean, step, fade, ext=(0, 0)):
        out = orl(lean, step, fade, ext)
        with lock:
            _rural(lean, step, fade, ext, out)
        return out

    def _rural(lean, step, fade, ext, out):
        if n["rural_lean"] < MAX_RURAL:
            n["rural_lean"] += 1
            n["fades"].add((bool(fade[0]), bool(fade[1])))
            n["ext"] += int(ext[0] > 0 or ext[1] > 0)
            record(f"rural_lean-{n['rural_lean']}", ["rural_lean", [np.asarray(lean, np.float64), float(step),
                                                      [bool(fade[0]), bool(fade[1])], [int(ext[0]), int(ext[1])]]],
                   out)
    grading.bench_lean, grading.rural_lean = bench_lean, rural_lean
    lat, lon = (float(v) for v in os.environ.get("RB_AT", "39.5950,-79.9850").split(","))
    blockworker.init(cache, True, True, True, True, True, queue.Queue(), 30, True, True)
    out_dir = os.path.join(cache, "..", "replay-tiles")
    os.makedirs(out_dir, exist_ok=True)
    zoom = demmod.zoom_for(lat, 2.5)
    t = int(os.environ.get("RB_TILES", "1"))
    for tx in range(-t, t + 1):
        for ty in range(-t, t + 1):
            blockworker.roads_tile(1, lat, lon, zoom, tx, ty, out_dir, "/temp/x", True, 0.0, True, False, True)
    n["fades"] = sorted(n["fades"])
    print("coverage", n, file=sys.stderr)
    assert n["bench_lean"] > 0 and n["nan_rows"] > 0 and n["finite_rows"] > 0, n
    assert n["rural_lean"] > 0 and n["ext"] > 0, n


def invoke(inputs, cache):
    import numpy as np
    import grading
    import fast
    fast.require(699, "ruralbank")
    fn, args = inputs
    if fn == "bench_lean":
        out = grading.bench_lean(*args)
    else:
        lean, step, fade, ext = args
        out = grading.rural_lean(lean, step, tuple(fade), tuple(ext))
    out = np.asarray(out, np.float64)
    if os.environ.get("RB_PERTURB") == "1" and len(out):
        out = out.copy()
        out[0] = np.nextafter(out[0], np.inf) if np.isfinite(out[0]) else 0.0
    return out
