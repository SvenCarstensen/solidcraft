//! Half-space restrictions of a trimmed bicubic height fit. The least-squares objective
//! is unchanged. Bernstein bounds separate violated inequalities on the relevant trim
//! cells, and a final outward interval test certifies the actual stored control net.

use crate::ordered_solve::Band;
use crate::spline::{invalid, SplineError, SplineResult};
use cad_geom::interval::Interval as I;
use cad_geom::prelude::*;
use cad_values::Vec3;

mod quadratic;
#[cfg(test)]
mod tests;
mod trim_enclosure;
use quadratic::{budget, ConstrainedFit, Row};
use std::collections::BTreeSet;
/// One oriented pcurve of the face as stored, with homogeneous `(u*w, v*w, w)` controls.
pub struct TrimCurve {
    /// Native knots for the projected pcurve.
    pub knots: Vec<f64>,
    /// Projective coordinates (u*w, v*w, w), w positive.
    pub controls: Vec<[f64; 3]>,
    /// Interval of the edge in its native parameters.
    pub range: [f64; 2],
    /// Whether increasing parameters traverse the loop forwards.
    pub forward: bool,
}

use trim_enclosure::{restrict, Bounds, Region};

const MAX_BATCH: usize = 96;
const MAX_ROUNDS: usize = 16;
const CERTIFY_DEPTH: usize = 10;
const FIT_DEPTH: usize = 4;
const TOLERANCE_SHARE: f64 = 0.05;
const MAX_NODES: usize = 262_144;

/// A surface meeting a plane tangentially must have a regular height chart there.
pub const MIN_HEIGHT_COS: f64 = 0.05;
/// Maximum combined number of controls of a corner's exact trim curves.
pub const MAX_TRIM_CONTROLS: usize = 16_384;
const MAX_PLANES: usize = 256;
const MAX_WORK: usize = 1 << 26;
const POLL_INTERVAL: usize = 128;

/// The shared work account includes trim construction, cell and parity searches and
/// every round of the constrained solve. A charge is a bounded row, piece or cell.
struct Work<'a> {
    remaining: usize,
    until_poll: usize,
    stopped: &'a (dyn Fn() -> bool + Sync),
}

impl<'a> Work<'a> {
    fn new(stopped: &'a (dyn Fn() -> bool + Sync)) -> Self {
        Self {
            remaining: MAX_WORK,
            until_poll: 0,
            stopped,
        }
    }

    fn spend(&mut self, amount: usize) -> SplineResult<()> {
        if amount >= self.until_poll {
            if (self.stopped)() {
                return Err(SplineError::Cancelled);
            }
            self.until_poll = POLL_INTERVAL;
        } else {
            self.until_poll -= amount;
        }
        self.remaining = self.remaining.checked_sub(amount).ok_or_else(|| {
            SplineError::Unsupported(
                "the corner fill exceeded the shared trim and solve work limit".into(),
            )
        })?;
        Ok(())
    }
}

type Basis = [[I; 4]; 4];
const HALVES: [[[f64; 4]; 4]; 2] = [
    [
        [1., 0., 0., 0.],
        [0.5, 0.5, 0., 0.],
        [0.25, 0.5, 0.25, 0.],
        [0.125, 0.375, 0.375, 0.125],
    ],
    [
        [0.125, 0.375, 0.375, 0.125],
        [0., 0.25, 0.5, 0.25],
        [0., 0., 0.5, 0.5],
        [0., 0., 0., 1.],
    ],
];

/// A plane whose negative signed side the corner must keep.
pub struct HalfSpace {
    /// A point on the plane.
    pub at: Vec3,
    /// The chart normal or the outward plane normal, as appropriate.
    pub normal: Vec3,
}

/// Placement of a polynomial height field.
pub struct Chart {
    /// The graph origin.
    pub origin: Vec3,
    /// The graph coordinate directions.
    pub axes: [Vec3; 2],
    /// The chart normal or the outward plane normal, as appropriate.
    pub normal: Vec3,
}

impl HalfSpace {
    fn signed(&self, p: Vec3) -> I {
        let q = [
            I::point(p.x).sub(I::point(self.at.x)),
            I::point(p.y).sub(I::point(self.at.y)),
            I::point(p.z).sub(I::point(self.at.z)),
        ];
        q.into_iter()
            .zip([self.normal.x, self.normal.y, self.normal.z])
            .fold(I::ZERO, |a, (q, n)| a.add(q.mul(I::point(n))))
    }
}

fn average(knots: &[f64], i: usize) -> SplineResult<f64> {
    let ks = knots.get(i + 1..=i + 3).ok_or_else(budget)?;
    Ok(ks.iter().sum::<f64>() / 3.0)
}

struct Axis {
    spans: Vec<Basis>,
    breaks: Vec<f64>,
    averages: Vec<f64>,
}
impl Axis {
    fn new(knots: &[f64], work: &mut Work<'_>) -> SplineResult<Self> {
        let count = knots.len().saturating_sub(4);
        if !(4..=131).contains(&count)
            || knots.iter().any(|u| !u.is_finite())
            || knots.windows(2).any(|p| matches!(p,[a,b] if a>b))
        {
            return invalid("invalid corner fitting knots");
        }
        let basis = std::array::from_fn::<_, 4, _>(|i| {
            std::array::from_fn(|j| I::point(f64::from(i == j)))
        });
        let mut spans = Vec::new();
        let mut breaks = Vec::new();
        for (span, pair) in knots.windows(2).enumerate().take(count).skip(3) {
            let &[a, b] = pair else {
                return Err(budget());
            };
            if a >= b {
                return invalid("the corner fitting grid has an empty cell");
            }
            let weights = restrict(knots, span, &basis, [a, b], work)?;
            spans.push(weights.try_into().map_err(|_| budget())?);
            breaks.push(a);
        }
        breaks.push(*knots.get(count).ok_or_else(budget)?);
        let averages = (0..count)
            .map(|i| average(knots, i))
            .collect::<SplineResult<_>>()?;
        Ok(Self {
            spans,
            breaks,
            averages,
        })
    }

    fn span(&self, i: usize) -> SplineResult<[f64; 2]> {
        self.breaks
            .get(i..i + 2)
            .and_then(|p| p.try_into().ok())
            .ok_or_else(budget)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CoefficientKey {
    first: usize,
    plane: usize,
    ij: [usize; 2],
    depth: usize,
    at: [usize; 2],
}
struct LocalCell {
    uv: [[I; 2]; 2],
    u: Basis,
    v: Basis,
    depth: usize,
    at: [usize; 2],
}
impl LocalCell {
    fn children(&self) -> impl Iterator<Item = Self> + '_ {
        let count = self.depth + 1;
        [(0, 0), (0, 1), (1, 0), (1, 1)]
            .into_iter()
            .map(move |(u, v)| {
                let [[a, b], [c, d]] = self.uv;
                let [x, y] = self.at;
                let (um, vm) = (a.add(b).mul(I::point(0.5)), c.add(d).mul(I::point(0.5)));
                let bounds = [
                    if u == 0 { [a, um] } else { [um, b] },
                    if v == 0 { [c, vm] } else { [vm, d] },
                ];
                Self {
                    uv: bounds,
                    u: halve(&self.u, u),
                    v: halve(&self.v, v),
                    depth: count,
                    at: [x * 2 + u, y * 2 + v],
                }
            })
    }

    fn bounds(&self) -> Bounds {
        self.uv.map(|[a, b]| [a.lo, b.hi])
    }

    fn centre(&self) -> [f64; 2] {
        self.uv.map(|[a, b]| a.midpoint().midpoint(b.midpoint()))
    }
}

fn halve(old: &Basis, side: usize) -> Basis {
    HALVES
        .get(side)
        .copied()
        .unwrap_or([[0.; 4]; 4])
        .map(|row| {
            std::array::from_fn(|k| {
                old.iter().zip(row).fold(I::ZERO, |sum, (based, step)| {
                    sum.add(
                        based
                            .get(k)
                            .copied()
                            .unwrap_or(I::WHOLE)
                            .mul(I::point(step)),
                    )
                })
            })
        })
}

struct PlaneNet {
    base: Vec<f64>,
    actual: Vec<I>,
    vertical: f64,
}

struct PreparedPlane<'a> {
    support: &'a HalfSpace,
    vertical: f64,
}

fn signed_net(
    plane: &PreparedPlane<'_>,
    controls: &[Vec3],
    lift: Vec3,
    heights: &[f64],
    work: &mut Work<'_>,
) -> SplineResult<PlaneNet> {
    let mut base = Vec::new();
    let mut actual = Vec::new();
    for (&p, &h) in controls.iter().zip(heights) {
        work.spend(1)?;
        let b = plane.support.signed(p);
        let a = plane.support.signed(p + lift * h);
        if !(a.is_finite() && b.is_finite()) {
            return invalid("non-finite corner supporting plane");
        }
        base.push(b.midpoint());
        actual.push(a);
    }
    Ok(PlaneNet {
        base,
        actual,
        vertical: plane.vertical,
    })
}

fn values(values: &[I], first: usize, stride: usize) -> SplineResult<Basis> {
    let mut result = [[I::ZERO; 4]; 4];
    for (j, row) in result.iter_mut().enumerate() {
        let start = first + j * stride;
        row.copy_from_slice(values.get(start..start + 4).ok_or_else(budget)?);
    }
    Ok(result)
}

fn coefficient(net: &Basis, u: [I; 4], v: [I; 4]) -> I {
    net.iter().zip(v).fold(I::ZERO, |sum, (row, y)| {
        let line = row
            .iter()
            .zip(u)
            .fold(I::ZERO, |sum, (p, x)| sum.add(p.mul(x)));
        sum.add(line.mul(y))
    })
}

struct Candidate {
    key: CoefficientKey,
    amount: f64,
    row: Row,
}

fn inequality(
    plane: &PlaneNet,
    first: usize,
    stride: usize,
    u: [I; 4],
    v: [I; 4],
    margin: f64,
) -> SplineResult<Row> {
    let u = u.map(I::midpoint);
    let mut projected = 0.;
    let mut values = [[0.; 4]; 4];
    for (j, (row, v)) in values.iter_mut().zip(v.map(I::midpoint)).enumerate() {
        let start = first + j * stride;
        let base = plane.base.get(start..start + 4).ok_or_else(budget)?;
        for ((w, b), u) in row.iter_mut().zip(base).zip(u) {
            let c = v * u;
            projected += b * c;
            *w = plane.vertical * c;
        }
    }
    if projected.is_finite() {
        Ok(Row {
            first,
            values,
            upper: -margin - projected,
        })
    } else {
        invalid("invalid corner plane constraint")
    }
}

struct Separation<'a> {
    region: &'a Region,
    domains: [&'a Axis; 2],
    active: &'a BTreeSet<CoefficientKey>,
    planes: &'a [PreparedPlane<'a>],
    controls: &'a [Vec3],
    lift: Vec3,
    margin: f64,
    depth: usize,
}
impl Separation<'_> {
    fn run(
        &self,
        heights: &[f64],
        checking: bool,
        work: &mut Work<'_>,
    ) -> SplineResult<Option<Vec<Candidate>>> {
        let [u, v] = self.domains;
        let stride = u.averages.len();
        let columns = u.spans.len();
        let mut selected: Vec<_> = (0..columns * v.spans.len()).map(|_| None).collect();
        let mut nodes = 0usize;
        let mut unresolved = false;
        // Hold one signed control net at a time. Each knot cell keeps its most violated
        // coefficient so traversing the planes first does not change the working set.
        for (p, plane) in self.planes.iter().enumerate() {
            let net = signed_net(plane, self.controls, self.lift, heights, work)?;
            for (j, v_basis) in v.spans.iter().copied().enumerate() {
                for (i, u_basis) in u.spans.iter().copied().enumerate() {
                    work.spend(1)?;
                    let first = j * stride + i;
                    let uv = [u.span(i)?, v.span(j)?].map(|d| d.map(I::point));
                    let ids = self.region.edges(i, j);
                    let best: &mut Option<Candidate> =
                        selected.get_mut(j * columns + i).ok_or_else(budget)?;
                    let support = values(&net.actual, first, stride)?;
                    if support.iter().flatten().all(|w| w.hi <= 0.) {
                        continue;
                    }
                    let mut todo = vec![LocalCell {
                        uv,
                        u: u_basis,
                        v: v_basis,
                        depth: 0,
                        at: [0, 0],
                    }];
                    while let Some(node) = todo.pop() {
                        work.spend(1)?;
                        nodes += 1;
                        if nodes > MAX_NODES {
                            return if checking { Ok(None) } else { Err(budget()) };
                        }
                        let coefficients = node
                            .v
                            .map(|y| node.u.map(|x| coefficient(&support, x, y).hi));
                        if coefficients.iter().flatten().all(|&h| h <= 0.) {
                            continue;
                        }
                        if !(self.region.overlaps(node.bounds(), ids, work)?
                            || self.region.inside(node.centre(), [i, j], work)?)
                        {
                            continue;
                        }
                        if node.depth < self.depth
                            && coefficients.iter().flatten().any(|&h| h <= 0.)
                        {
                            todo.extend(node.children());
                            continue;
                        }
                        if checking {
                            return Ok(None);
                        }
                        unresolved = true;
                        for (b, (row, local_v)) in coefficients.into_iter().zip(node.v).enumerate()
                        {
                            for (a, (h, local_u)) in row.into_iter().zip(node.u).enumerate() {
                                let key = CoefficientKey {
                                    first,
                                    plane: p,
                                    ij: [a, b],
                                    depth: node.depth,
                                    at: node.at,
                                };
                                if h > 0.
                                    && best.as_ref().is_none_or(|b| h > b.amount)
                                    && !self.active.contains(&key)
                                {
                                    let row = inequality(
                                        &net,
                                        first,
                                        stride,
                                        local_u,
                                        local_v,
                                        self.margin,
                                    )?;
                                    *best = Some(Candidate {
                                        key,
                                        amount: h,
                                        row,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut selected: Vec<_> = selected.into_iter().flatten().collect();
        if selected.is_empty() && unresolved {
            return Err(budget());
        }
        selected.sort_by(|a, b| b.amount.total_cmp(&a.amount).then(a.key.cmp(&b.key)));
        selected.truncate(MAX_BATCH);
        Ok(Some(selected))
    }
}

/// The unconstrained solution is first tested against the support half-spaces. If it
/// fails, the same least-squares objective is solved with a growing set of bounded
/// Bernstein rows. The inset targets leave slack for the finite solve, within the
/// existing boundary fit tolerance; only the final geometric enclosure accepts a fit.
pub fn fit(
    factor: &Band,
    original: &[f64],
    knots: [&[f64]; 2],
    chart: &Chart,
    trim: &[TrimCurve],
    planes: &[HalfSpace],
    position_tolerance: f64,
    height_room: f64,
    accepts_seams: &mut dyn FnMut(&[f64]) -> SplineResult<bool>,
    stopped: &(dyn Fn() -> bool + Sync),
) -> SplineResult<Option<Vec<f64>>> {
    let mut work = Work::new(stopped);
    work.spend(1)?;
    if planes.is_empty() {
        return Ok(accepts_seams(original)?.then(|| original.to_vec()));
    }
    if !(position_tolerance > 0. && position_tolerance.is_finite()) {
        return invalid("invalid corner fit tolerance");
    }
    if planes.len() > MAX_PLANES {
        return Err(budget());
    }
    let planes: Vec<_> = planes
        .iter()
        .map(|support| {
            let vertical = support.normal.dot(chart.normal);
            if !vertical.is_finite() {
                return invalid("non-finite corner supporting plane");
            }
            if vertical.abs() <= MIN_HEIGHT_COS {
                return Err(SplineError::Unsupported(
                    "fitting a loop beside a face that stands along the fill's normal".into(),
                ));
            }
            Ok(PreparedPlane { support, vertical })
        })
        .collect::<SplineResult<_>>()?;

    let [u, v] = knots;
    let (u, v) = (Axis::new(u, &mut work)?, Axis::new(v, &mut work)?);
    let [x, y] = chart.axes;
    work.spend(u.averages.len() * v.averages.len())?;
    let controls = v
        .averages
        .iter()
        .flat_map(|&t| {
            u.averages
                .iter()
                .map(move |&s| chart.origin + x * s + y * t)
        })
        .collect::<Vec<_>>();
    if controls.len() != original.len() || original.iter().any(|h| !h.is_finite()) {
        return invalid("invalid corner height fit");
    }
    let region = Region::new(trim, [&u.breaks, &v.breaks], &mut work)?;
    let margin = position_tolerance * TOLERANCE_SHARE;
    let active = BTreeSet::new();
    let original_bounds = Separation {
        region: &region,
        domains: [&u, &v],
        active: &active,
        planes: &planes,
        controls: &controls,
        lift: chart.normal,
        margin,
        depth: CERTIFY_DEPTH,
    };
    if original_bounds.run(original, true, &mut work)?.is_some() {
        work.spend(POLL_INTERVAL)?;
        return Ok(accepts_seams(original)?.then(|| original.to_vec()));
    }
    // All compatible half-spaces share a single inward height direction. Use part
    // of the positional seam allowance in that direction before imposing the local
    // inequalities. A constant change to the heights leaves every derivative
    // unchanged and avoids bending a face when its entire overhang fits in that
    // allowance. Center the same quadratic objective on the displaced target.
    let sign = planes.first().map_or(0.0, |p| p.vertical.signum());
    let amount = if height_room.is_finite() && planes.iter().all(|p| p.vertical * sign > 0.0) {
        -0.5 * sign * height_room.max(0.)
    } else {
        0.0
    };
    let centre: Vec<_> = original.iter().map(|h| h + amount).collect();
    if original_bounds.run(&centre, true, &mut work)?.is_some() {
        work.spend(POLL_INTERVAL)?;
        return Ok(accepts_seams(&centre)?.then_some(centre));
    }
    let mut solver = ConstrainedFit::new(factor, &centre, u.averages.len());
    let mut active = BTreeSet::new();
    let mut heights = centre.clone();
    for _ in 0..MAX_ROUNDS {
        work.spend(POLL_INTERVAL)?;
        let separation = Separation {
            active: &active,
            depth: FIT_DEPTH,
            ..original_bounds
        };
        let candidates = separation
            .run(&heights, false, &mut work)?
            .ok_or_else(budget)?;
        if candidates.is_empty() {
            work.spend(POLL_INTERVAL)?;
            return Ok(accepts_seams(&heights)?.then_some(heights));
        }
        solver.extend(
            candidates.into_iter().map(|candidate| {
                active.insert(candidate.key);
                candidate.row
            }),
            &mut work,
        )?;
        heights = solver.heights(margin * TOLERANCE_SHARE, &mut work)?;
    }
    Err(SplineError::Unsupported(
        "the corner fit did not certify the supporting planes".into(),
    ))
}

/// A neighbouring plane supports this boundary when exact positive-weight control hulls
/// are contained in one side, within the part's existing boundary uncertainty. A boundary
/// genuinely crossing the plane has no supported side. The orientation comes from the
/// boundary, so an exterior and an interior set-back corner use the same test.
pub fn supporting_half_space(
    at: Vec3,
    normal: Vec3,
    boundary: &[crate::spline::HPoint],
    position_tolerance: f64,
) -> Option<HalfSpace> {
    if boundary.is_empty() || !(position_tolerance > 0. && position_tolerance.is_finite()) {
        return None;
    }
    let cut = |h: &crate::spline::HPoint| {
        let w = I::point(h.w);
        let coord = [h.x, h.y, h.z];
        (w.lo > 0.)
            .then(|| {
                coord
                    .into_iter()
                    .zip([at.x, at.y, at.z])
                    .zip([normal.x, normal.y, normal.z])
                    .fold(I::ZERO, |s, ((a, p), n)| {
                        s.add(I::point(a).div(w).sub(I::point(p)).mul(I::point(n)))
                    })
            })
            .filter(|d| d.is_finite())
    };
    let mut bounds = cut(boundary.first()?)?;
    for p in boundary.iter().skip(1) {
        bounds = bounds.hull(cut(p)?);
    }
    // A witness outside the seam uncertainty makes the chosen side unambiguous. Where all
    // control points are within that uncertainty there is no support direction to select.
    let gap = position_tolerance * TOLERANCE_SHARE;
    let normal = if bounds.hi <= gap && bounds.lo < -gap {
        normal
    } else if bounds.lo >= -gap && bounds.hi > gap {
        -normal
    } else {
        return None;
    };
    Some(HalfSpace { at, normal })
}
