@TecnaGamer thanks for the review. I've worked through all four points, rebased onto current dev (2ed35304e) and taken the PR out of draft. It's ready for review.

**1. Per-tile work in Rust.** The camber read is now `earthfast` `ruralbank.rs` (VERSION 699), called through `fast.require(grading.RURAL_KERNEL, ...)`, with no Python twin left:
- `rural_bench_points`: each part's normals, the two far ends of every reading's cross line in the frame's geodetic places (`e2g_one`), and the read points between them.
- `rural_bench_lean`: every candidate strip of every reading (running sums in one fixed order), the most level believable one, spread to the samples.
- `rural_lean`: clip, then `median_core` / `smooth_core` along the road, then the fade at free ends.

The elevation read itself is still the one `elev(lat, lon)` call. Before deleting the Python, I checked that the kernels give byte-identical output: 62k random rows, 300 random parts and 50 whole random sets through the old and new paths, no differing bit. I also replayed real production calls: I captured the old Python's `bench_lean` / `rural_lean` calls while building cold road tiles south of Morgantown WV with the switch on. That was 934 calls, covering 45k rows (3.4k with no road found), all four fade cases and 815 parts with road past their ends. All 934 were identical on the new kernels through `tools/portcheck/replay.py`, and a deliberate one-ulp change to the first output was caught at the first case.

**2. Cache key.** `BNE_RURAL_BANK` was already in the plans' key through `plans_switches_key` (it isn't plan-neutral), and so are `BNE_LIDARBC`, `BNE_HRDEM_NEAR` and `BNE_DEM_ZOOM`. The elevation's identity (Mapterhorn release and source digest, which pin the lidar products and years) is in `MapData.versions()["dem"]`. I added `SWITCH_VERSIONS["BNE_RURAL_BANK"] = 1`, so any later change to the reading gets new keys. `PlanKeyTest` pins all of this: on vs off, a version bump, the lidar switches and the elevation release each give another key.

**3. Cold-tile CPU A/B.** Cold road tiles, 3 x 3 tiles of 256 m round two rural lidar places, a fresh process for each run, derived caches removed (plans, revisit, blocks), 6 runs each, alternating off/on, medians. Ryzen 7 5800X3D, 8 cores / 16 threads:

| place | CPU of the tile builds, off → on | wall | CPU inside `plan_roads` |
|---|---|---|---|
| south of Morgantown WV (39.595, -79.985) | 6.22 → 6.45 s (+3.7 %) | 5.09 → 5.26 s (+3.3 %) | 3.15 → 3.53 s (+12 %) |
| east of Uniontown PA (39.895, -79.690) | 2.93 → 3.07 s (+4.6 %) | 2.14 → 2.21 s (+3.4 %) | 2.52 → 2.98 s (+18 %) |

The whole tile's CPU has a small order bias: the second run of each pair was a little slower either way. Comparing only the first run of each pair, it is +2.7 % and +4.9 %. The `plan_roads` column is the clean number. What's left there is mostly the elevation read (about 7.5 points per 2 m of country road) rather than the kernels. The PR description's earlier +8.5 % measured plan + grade of two places, not whole road tiles or `plan_roads` alone, so the numbers aren't directly comparable. The cost is zero with the switch off, since nothing new runs.

**4. Determinism.** No NumPy reduction is left in the decision path. The kernel's only maths beyond + - * / sqrt is `dm.rs` hypot, and LLVM doesn't fuse multiply-adds unless asked. `KernelBitsTest` pins a digest of all three kernels' output on fixed inputs, so a platform that gives other bits fails it. It passes on Linux x86_64 and on Linux aarch64 (a cross build run under qemu), and a 20k-row bulk digest matched between the two. Windows is covered by the same test in the PR's CI.

Tests: `test_rural_bank` (35), plus `test_grading`, `test_plan_neutral`, `test_plancache`, `test_determinism`, `test_fast` and `test_bake_formats`. 247 passed, 13 skipped.

The checked-in `earthfast` binaries are still 698. The feature only requires 699 while the switch is on, so nothing changes with it off. I didn't rebuild the shipped `.so` / `.pyd` in the PR. Tell me if you'd rather I did.
