Adds an Experimental switch, off by default: **Banked country roads** (`BNE_RURAL_BANK=on`).

## The problem

Roads below a trunk are graded level across. Real country roads are not: some bends are banked, some lean the wrong way, and most straights are close to level. A design-speed rule (as motorways and trunks use) does not fit them. Tried first, it leaned every bend inward and drove like a racetrack.

## What this changes

Rural primary to residential roads take the cross slope of the **real road**, read from the elevation where it is lidar, with nothing made up on top. Town streets, slip roads, mountain pass roads, roundabouts and bridge decks stay level across.

- `grading.bench_lean`: reads the elevation every 0.75 m across the road, at every other profile sample (4 m along). The real carriageway is the most level, smooth 3 m strip within 3 m of the map line, and its slope is the road's lean.
- The strip is looked for, not assumed under the map line. The map line often lies 1 to 3 m beside the real road, and a slope read across the line itself then spans the cut bank or the fill (see the picture).
- Where no strip shows (rough ground, an open slope that leans as the land round it does, a strip at the end of the reach), the road is level there.
- `rural_lean`: a 10 m median and a 10 m Gaussian along the road, smoothed together with the road going on past the part's ends, held within 8%, faded level at bridges and loose ends.
- The per-tile work is native, in `earthfast` `ruralbank.rs` (VERSION 699), called through `fast.require(grading.RURAL_KERNEL, ...)`, with no Python twin: `rural_bench_points` (where to read), `rural_bench_lean` (the strips) and `rural_lean`. It is only required while the switch is on, so `MIN_VERSION` stays 698.
- Where the elevation shows no roads (`dem.coarse_at`), the design-speed rule stands in, scaled by a per-class share measured on the real roads (primary 0.6, secondary 0.4, tertiary 0.3, unclassified 0.1, residential 0).
- Keys: the switch is keyed with the plans like every build switch, and has its own `SWITCH_VERSIONS` entry (1), so a later change to the reading gets new keys. The elevation's release and sources are already in `MapData.versions()["dem"]`.
- `tools/roadcorpus/camber.py` (new) compares the built lean with the real road's, per road and class. It reads the real road finer than the plans do (0.5 m across, every sample), so it stays an independent check.
- The switch is named in the README's Experimental list and checked in `mod/tests/test_settings.lua`.

![Cross-sections of Bakers Ridge Road](https://raw.githubusercontent.com/S-moreo/BeamNG.Earth/b7ada7523552d98b217996df5d6f8682f6d8aca3/camber_cross_sections.png)

## Measured

64 km of country roads round Morgantown WV and Uniontown PA (USGS lidar), 11 km of it in bends tighter than 150 m:

| Share of bend length | Leans in (&gt; 1%) | Level | Leans out (&gt; 1%) |
|---|---|---|---|
| Real roads (lidar) | 34% | 51% | 15% |
| Built with the switch on | 35% | 50% | 15% |

- The built lean is within 0.2 to 0.7% slope (rms) of the real road's, junction mouths left out.
- A slope read across the map line itself (the first try) leaned into 78% of Bakers Ridge Road's bend length, against the real road's 30%, and tilted its straights up to 8%. With this change those stretches are at 1% or less (90th percentile).
- The steepest real banking found was 11 to 12% (Smithtown Road). It is built at the 8% cap.

Driven in game on the dev.555 base: Roads are much more realistic and engaging to drive on.

## Cost

- **Off:** the same plans as before, and nothing new runs.
- **On, cold road tiles** (3 x 3 tiles of 256 m round two rural lidar places, a fresh process each run, derived caches removed, 6 runs each alternating off/on, medians, Ryzen 7 5800X3D):

| place | CPU of the tile builds | wall | CPU inside `plan_roads` |
|---|---|---|---|
| south of Morgantown WV | 6.22 → 6.45 s (+3.7%) | 5.09 → 5.26 s (+3.3%) | 3.15 → 3.53 s (+12%) |
| east of Uniontown PA | 2.93 → 3.07 s (+4.6%) | 2.14 → 2.21 s (+3.4%) | 2.52 → 2.98 s (+18%) |

The road is read at 7.5 points per 2 m of road, and most of what is left is the elevation read, not the kernels.

## Determinism

No NumPy reduction is in the decision path. The kernels sum in one fixed order and use only `dm.rs` maths. `KernelBitsTest` pins a digest of all three kernels' output on fixed inputs. It passes on Linux x86_64 and Linux aarch64 (a cross build under qemu), and Windows is covered by CI. The port gives the same bits as the Python it replaced: 934 production calls captured from cold road tiles with `tools/portcheck/replay.py` replayed identical, and a deliberate one-ulp change was caught.

## Limits and open questions

- The strip finder has eleven constants, tuned on West Virginia and Pennsylvania lidar only. I have not checked other countries' lidar or coarser national models (2 to 5 m), where a road may not show as a strip.
- The per-class shares for places without lidar rest on a few hundred metres of bends per class.
- No crown. That needs a two-sided cross section.
- Where a rural road becomes a town street, the lean can step at the join.
- The cheaper reading moves the lean by 0.41% slope (rms) against the full one, over 83 km of saved cross-sections. Two full readings of the same road from alternate samples differ by 0.58%, so the change is inside the reading's own noise.
- **The road system rewrite (`BNE_ROADSYS`):** `part.rs` `crossfall` is a fixed 2% (2.5% on structures). If the rewrite takes over ground roads, would a per-stroke measured lean be welcome there? The strip finder is a pure function of the cross profiles, so it could feed that. Happy to port it if that is the better home.
- The checked-in `earthfast` binaries are still 698. I haven't rebuilt the shipped `.so` / `.pyd` in this PR.

## Tests

`server/tests/test_rural_bank.py` (35 tests: synthetic benches beside the line, open slopes, rough ground, banked roads on level land, `plan_roads` end to end, the plan keys, the pinned kernel digest) plus `test_grading`, `test_plan_neutral`, `test_plancache`, `test_plan_order`, `test_determinism`, `test_fast`, `test_i80_banking` and `test_bake_formats`: 247 pass, 13 skipped.
