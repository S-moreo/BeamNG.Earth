#!/usr/bin/env python3
"""bankab.py: BNE_RURAL_BANK's cost on cold road tiles, on against off (PR #1528's review). A scratch helper, not
for the PR.

    python3 tools/roadcorpus/bankab.py --cache /mnt/models/x/cache --at 39.585,-79.955 --warm
    python3 tools/roadcorpus/bankab.py --cache /mnt/models/x/cache --at 39.585,-79.955 --runs 8 --json out.json

--warm builds the place once online with the switch on and once off (the map data and elevation fetched and kept).
Then every run is a fresh process, offline, with the derived caches removed first (plans, revisit, blocks: a cold
tile), alternating off / on, building the (2n+1)^2 road tiles round the place. Per run: CPU (process_time, all
threads) and wall of the tile builds, and the CPU inside grading.plan_roads."""
import argparse
import json
import os
import queue
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DERIVED = ("plans", "revisit", "blocks")


def child(a, offline):
    sys.path.insert(0, os.path.join(ROOT, "server"))
    if offline:
        for d in DERIVED:
            shutil.rmtree(os.path.join(a.cache, d), ignore_errors=True)
    lat, lon = (float(v) for v in a.at.split(","))
    import blockworker
    import dem as demmod
    import grading
    plan = [0.0]
    inner = grading.plan_roads

    def timed_plan(*args, **kw):
        c0 = time.process_time()
        try:
            return inner(*args, **kw)
        finally:
            plan[0] += time.process_time() - c0
    grading.plan_roads = timed_plan
    blockworker.init(a.cache, offline, True, True, True, True, queue.Queue(), 30, True, True)
    out_dir = os.path.join(a.cache, "..", "tiles-out")
    os.makedirs(out_dir, exist_ok=True)
    zoom = demmod.zoom_for(lat, 2.5)
    n = a.tiles
    c0, t0 = time.process_time(), time.perf_counter()
    fails = 0
    for tx in range(-n, n + 1):
        for ty in range(-n, n + 1):
            try:
                blockworker.roads_tile(1, lat, lon, zoom, tx, ty, out_dir, "/temp/x", True, 0.0, True, False, True)
            except Exception as e:      # (reported: an offline miss makes the run unusable)
                fails += 1
                print(f"tile {tx},{ty}: {type(e).__name__}: {e}", file=sys.stderr)
    print(json.dumps({"cpu": time.process_time() - c0, "wall": time.perf_counter() - t0, "plan_cpu": plan[0],
                      "fails": fails, "bank": os.environ.get("BNE_RURAL_BANK", "off")}))


def run(a, bank, offline):
    env = dict(os.environ, BNE_RURAL_BANK=bank, BNE_TELEMETRY="off")
    args = [sys.executable, os.path.abspath(__file__), "--child", "--cache", a.cache, "--at", a.at,
            "--tiles", str(a.tiles)] + (["--offline"] if offline else [])
    p = subprocess.run(args, env=env, capture_output=True, text=True)
    last = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not last:
        sys.exit(f"run failed ({bank}):\n{p.stderr[-3000:]}")
    return json.loads(last[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--at", required=True)
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    real = os.path.realpath(os.path.expanduser("~/.cache/beamng-earth"))
    if os.path.realpath(a.cache).startswith(real) or "beampearth" in os.path.realpath(a.cache):
        sys.exit("refused: a player's cache")
    if a.child:
        child(a, a.offline)
        return
    if a.warm:
        for bank in ("on", "off"):
            print(bank, run(a, bank, False))
        return
    got = {"off": [], "on": []}
    for i in range(a.runs):
        for bank in (("off", "on") if i % 2 == 0 else ("on", "off")):
            r = run(a, bank, True)
            print(i, r, flush=True)
            got[bank].append(r)
    summary = {}
    for k in ("cpu", "wall", "plan_cpu"):
        off = statistics.median(r[k] for r in got["off"])
        on = statistics.median(r[k] for r in got["on"])
        summary[k] = {"off": round(off, 3), "on": round(on, 3), "delta_pct": round(100.0 * (on - off) / off, 1)}
    summary["fails"] = sum(r["fails"] for v in got.values() for r in v)
    print(json.dumps(summary, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"at": a.at, "tiles": a.tiles, "runs": got, "summary": summary}, f, indent=1)


if __name__ == "__main__":
    main()
