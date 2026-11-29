//! The MUTCD's curve signs (the US, params[11] = 1), in place of curves() and the long chevron boards: W1-1 Turn, W1-2 Curve,
//! W1-3 Reverse turn, W1-4 Reverse curve, W1-5 Winding road, each with the W13-1P advisory speed plaque under it, and the
//! W1-8 chevrons (MUTCD 2009 Sections 2C.07-2C.10, Tables 2C-4 to 2C-6). A curve's advisory speed comes from its radius by
//! the ball-bank criterion, its need of signs from the drop from the road's posted limit (meta column 6) to it; a road whose
//! limit is not known gets none (doubt: no sign).
//!
//! Per piece (between junctions): the curves (maximal runs of WINDOW_M windows turning IN_CURVE_DEG or more the same way,
//! MIN_TURN_DEG in all), read once along the piece's forward edge and mirrored for the other way of travel, so that the two
//! directions see the same curves and stand their chevrons at the same spots (back_to_back puts each pair on one post).
//! Per edge (one way of travel): curves less than p[14] m of tangent apart are one sequence. A sequence with a curve p[12]
//! km/h or more under the limit gets one warning by its count and least advisory speed A (one curve, or two the same way:
//! Turn if A <= TURN_MAX_MPH, else Curve; two opposite: Reverse turn / Reverse curve; three or more: Winding road), turning
//! the way its first curve turns, Table 2C-4's Condition B distance before that curve, the plaque of A under it. Each curve
//! of it p[13] km/h or more under the limit gets chevrons.
use super::*;

const WINDOW_M: f64 = 30.0;             // a curve's radius read from the turn over this much road
const IN_CURVE_DEG: f64 = 8.0;          // a window turning this much (a radius under ~215 m) is in a curve
const MIN_TURN_DEG: f64 = 30.0;         // a curve turning less in all is a kink of the drawing to the eye
const MIN_BOARDS: usize = 3;            // chevrons: the MUTCD's two in view at all times, the first in line with the approach
const MAX_BOARDS: usize = 12;
const MIN_LEFT: usize = 2;              // chevrons left inside the piece: fewer, none
const TOWN_MIN_KMH: f64 = 64.0;         // in town only a road posted 40 mph or more (doubt: a town street's corner)
const AIM_S: f64 = 3.0;                 // a chevron faces the traffic this many seconds back along the curve at the advisory
const AIM_MIN_M: f64 = 20.0;            // speed (2C.10: two in view ahead), between these
const AIM_MAX_M: f64 = 60.0;
const TURN_MAX_MPH: f64 = 30.0;         // Turn (W1-1, W1-3) at this advisory speed or under, Curve (W1-2, W1-4) above (2C.07)
const MAX_PLAQUE_MPH: f64 = 65.0;       // the highest plaque drawn (ADVISORY_BASE + 12)
const MPH_KMH: f64 = 1.609344;
const FT_M: f64 = 0.3048;
const MPH_FTS: f64 = 5280.0 / 3600.0;
const PRT_S: f64 = 2.5;                 // Table 2C-4, Condition B: perception-reaction time s
const DECEL_FTS2: f64 = 10.0;           // deceleration ft/s^2
const LEGIBILITY_FT: f64 = 250.0;       // the sign's legibility distance, taken off
const MIN_ADVANCE_FT: f64 = 100.0;      // the table's least distance
const STRAIGHT_ON_COS: f64 = 0.9;       // a piece arriving this straight at the junction before a curve carries its warning

#[derive(Clone, Copy)]
struct Curve {
    a: f64,             // u of the curve proper (the windows turning at least half the sharpest one's): first window's centre
    b: f64,             // and last (u: m from the edge's start in its direction of travel)
    left: bool,
    advisory: f64,      // mph
}

/// The advisory speed (mph, down to a multiple of 5, at least 5) of a curve of radius r m by the ball-bank criterion the
/// MUTCD's advisory speeds are set with (FHWA, Procedures for Setting Advisory Speeds on Curves: 16 degrees below 20 mph,
/// 14 up to 30 mph, 12 from 35 mph): V^2 = 15 R tan(bank), R in feet. (The road's superelevation is not known: none taken,
/// which errs low.)
pub(super) fn advisory_mph(r: f64) -> f64 {
    let v = |deg: f64| (15.0 * (r / FT_M) * deg.to_radians().dtan()).sqrt();
    let s = if v(12.0) >= 35.0 { v(12.0) } else if v(14.0) >= 25.0 { v(14.0).min(30.0) } else { v(16.0).min(20.0) };
    ((s / 5.0).floor() * 5.0).max(5.0)
}

/// The MUTCD's chevron spacing (Table 2C-6) for an advisory speed in mph, in m.
pub(super) fn spacing_m(advisory: f64) -> f64 {
    let ft = if advisory <= 15.0 { 40.0 } else if advisory <= 30.0 { 80.0 } else if advisory <= 45.0 { 120.0 }
             else if advisory <= 60.0 { 160.0 } else { 200.0 };
    ft * FT_M
}

/// Table 2C-4's advance placement, Condition B (a deceleration to the advisory speed), in m: PRT_S at the limit, braking
/// at DECEL_FTS2 from the limit to the advisory speed, less the legibility distance, at least MIN_ADVANCE_FT.
pub(super) fn advance_m(limit_mph: f64, advisory: f64) -> f64 {
    let (v, va) = (limit_mph * MPH_FTS, advisory * MPH_FTS);
    let ft = PRT_S * v + (v * v - va * va) / (2.0 * DECEL_FTS2) - LEGIBILITY_FT;
    ft.max(MIN_ADVANCE_FT) * FT_M
}

/// The curves of edge e in travel order, clear of the piece's ends by BEND_EDGE_M (a junction's corner is not a curve).
fn curves_of(net: &Net, e: usize) -> Vec<Curve> {
    let len = net.len(e);
    let w = (WINDOW_M / BEND_STEP_M).round() as usize;
    let steps = (len / BEND_STEP_M).floor() as usize;
    if steps < w + 2 { return Vec::new(); }
    let head: Vec<f64> = (0..steps).map(|k| {
        let d = travel(net, e, k as f64 * BEND_STEP_M, (k + 1) as f64 * BEND_STEP_M);
        d[1].datan2(d[0])
    }).collect();
    let pi = std::f64::consts::PI;
    // dh[j]: the turn at (j + 1) * BEND_STEP_M; window i sums dh[i..i + w], centred at centre(i)
    let dh: Vec<f64> = head.windows(2).map(|h| (h[1] - h[0] + pi).rem_euclid(std::f64::consts::TAU) - pi).collect();
    if dh.len() < w { return Vec::new(); }
    let sums: Vec<f64> = (0..=dh.len() - w).map(|i| dh[i..i + w].iter().sum()).collect();
    let centre = |i: usize| (i as f64 + (w as f64 + 1.0) / 2.0) * BEND_STEP_M;
    let (in_curve, min_turn) = (IN_CURVE_DEG.to_radians(), MIN_TURN_DEG.to_radians());
    let mut out = Vec::new();
    let mut i = 0;
    while i < sums.len() {
        if sums[i].abs() < in_curve { i += 1; continue; }
        let sign = sums[i].signum();
        let mut k = i;
        while k < sums.len() && sums[k].abs() >= in_curve && sums[k].signum() == sign { k += 1; }
        let (i0, i1) = (i, k - 1);
        i = k;
        let turn: f64 = dh[i0..(i1 + w).min(dh.len())].iter().sum::<f64>().abs();
        if turn < min_turn { continue; }
        let peak = sums[i0..=i1].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let inside: Vec<usize> = (i0..=i1).filter(|&j| sums[j].abs() >= peak * 0.5).collect();
        let (a, b) = (centre(inside[0]), centre(inside[inside.len() - 1]));
        if a < BEND_EDGE_M || b > len - BEND_EDGE_M { continue; }
        out.push(Curve { a, b, left: sign > 0.0, advisory: advisory_mph(WINDOW_M / peak) });
    }
    out
}

/// The curves of a piece of length len as the other way of travel meets them.
fn mirrored(list: &[Curve], len: f64) -> Vec<Curve> {
    list.iter().rev().map(|c| Curve { a: len - c.b, b: len - c.a, left: !c.left, advisory: c.advisory }).collect()
}

/// The one piece leading straight on into edge e at its start (the traffic that meets e's curve after the junction), or
/// None: none, or more than one (doubt).
fn straight_before(net: &Net, e: usize, incoming: &HashMap<i64, Vec<usize>>) -> Option<usize> {
    let d = net.start_dir(e);
    let ed = &net.edges[e];
    let mut found = None;
    for &i in incoming.get(&ed.from).map_or(&[][..], |v| &v[..]) {
        let o = &net.edges[i];
        let rd = &net.roads[o.road];
        if (o.road, o.piece) == (ed.road, ed.piece) || rd.link || rd.ring || dot(net.end_dir(i), d) < STRAIGHT_ON_COS { continue; }
        if found.is_some() { return None; }
        found = Some(i);
    }
    found
}

/// Every MUTCD curve sign of the box: see the module's head.
pub(super) fn curves(net: &Net, p: &[f64; N_PARAMS], out: &mut Vec<Cand>) {
    let (warn, chevron) = (p[12] / MPH_KMH - 1e-6, p[13] / MPH_KMH - 1e-6);
    let mut incoming: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, ed) in net.edges.iter().enumerate() { incoming.entry(ed.to).or_default().push(i); }
    let mut read: Option<(usize, Vec<Curve>)> = None;      // the last piece's curves, along its forward edge
    for e in 0..net.edges.len() {
        let ed = &net.edges[e];
        let rd = &net.roads[ed.road];
        if rd.link || rd.ring || rd.rank < p[3] as i64 || rd.rank > TRUNK || rd.limit <= 0.0 { continue; }
        if rd.urban && rd.limit < TOWN_MIN_KMH { continue; }
        let len = net.len(e);
        if len < MIN_PIECE_M { continue; }
        let limit = rd.limit / MPH_KMH;
        // plan() pushes a piece's forward edge right before its backward one
        let forward = if ed.fwd { e } else {
            match e.checked_sub(1).map(|o| &net.edges[o]) {
                Some(o) if (o.road, o.piece) == (ed.road, ed.piece) && o.fwd => e - 1,
                _ => e,
            }
        };
        if read.as_ref().is_none_or(|r| r.0 != forward) { read = Some((forward, curves_of(net, forward))); }
        let list = if forward == e { read.as_ref().unwrap().1.clone() } else { mirrored(&read.as_ref().unwrap().1, len) };
        let mut k = 0;
        while k < list.len() {
            let mut n = k + 1;
            while n < list.len() && list[n].a - list[n - 1].b < p[14] { n += 1; }
            let group = &list[k..n];
            k = n;
            if !group.iter().any(|c| limit - c.advisory >= warn) { continue; }
            let least = group.iter().fold(f64::INFINITY, |m, c| m.min(c.advisory)).min(MAX_PLAQUE_MPH);
            let first = &group[0];
            let turn = least <= TURN_MAX_MPH;
            let rule = match (group.len(), group.len() == 2 && group[1].left != first.left, turn) {
                (1 | 2, false, true) => if first.left { TURN_LEFT } else { TURN_RIGHT },
                (1 | 2, false, false) => if first.left { CURVE_LEFT } else { CURVE_RIGHT },
                (2, true, true) => if first.left { REVERSE_TURN_LEFT } else { REVERSE_TURN_RIGHT },
                (2, true, false) => if first.left { DOUBLE_LEFT } else { DOUBLE_RIGHT },
                _ => if first.left { WINDING_LEFT } else { WINDING_RIGHT },
            };
            // the table's distance; where the piece is too short for it, on the piece leading straight on into it (the curve
            // just past a junction is warned of before the junction), else as far back as the piece allows, at least p[7] m
            // (the table's own may be less)
            let d = advance_m(limit, least);
            let plaque = Some(ADVISORY_BASE + ((least / 5.0).round() as u8).clamp(1, ADVISORY_N) - 1);
            let back = straight_before(net, e, &incoming).filter(|_| first.a - d < SIGN_AFTER_M)
                .map(|i| (i, net.len(i) - (d - first.a))).filter(|&(_, u)| u >= SIGN_AFTER_M);
            if let Some((i, u)) = back {
                let o = &net.edges[i];
                let mut c = cand(net, rule, o.road, arc_at(net, i, u), o.fwd, false);
                c.plaque = plaque;
                out.push(c);
            } else {
                let u = (first.a - d).max(SIGN_AFTER_M);
                if first.a - u >= d.min(p[7]) - 1e-6 {
                    let mut c = cand(net, rule, ed.road, arc_at(net, e, u), ed.fwd, false);
                    c.plaque = plaque;
                    out.push(c);
                }
            }
            for cv in group.iter().filter(|c| limit - c.advisory >= chevron) {
                let gap = spacing_m(cv.advisory);
                let count = (((cv.b - cv.a) / gap).round() as usize + 1).clamp(MIN_BOARDS, MAX_BOARDS);
                let mid = (cv.a + cv.b) / 2.0;
                let at: Vec<f64> = (0..count).map(|j| mid + (j as f64 - (count as f64 - 1.0) / 2.0) * gap)
                    .filter(|&u| u >= BEND_EDGE_M && u <= len - BEND_EDGE_M).collect();
                if at.len() < MIN_LEFT { continue; }
                let (rule, outer) = if cv.left { (CHEVRON_LEFT, 1.0) } else { (CHEVRON_RIGHT, -1.0) };
                for u in at {
                    // back = !fwd: a blocked spot moves up the road's arc whichever way the traffic goes, so that the two
                    // directions' boards move together and still meet on one post
                    let mut c = cand(net, rule, ed.road, arc_at(net, e, u), ed.fwd, !ed.fwd);
                    c.side = Some(outer);      // (+1 the right of the travel: the outside of a turn to the left)
                    c.alone = true;
                    c.aim = (cv.advisory * MPH_KMH / 3.6 * AIM_S).clamp(AIM_MIN_M, AIM_MAX_M);
                    out.push(c);
                }
            }
        }
    }
}
