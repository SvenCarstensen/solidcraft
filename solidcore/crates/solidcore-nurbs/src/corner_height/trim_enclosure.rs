//! Conservative boxes and polygon parity for the trim of a projected corner fill.

use crate::spline::{invalid, SplineError, SplineResult};
use cad_geom::interval::Interval as I;

pub(super) type Bounds = [[f64; 2]; 2];

use super::{TrimCurve, Work, MAX_TRIM_CONTROLS};

const MAX_DEGREE: usize = 16;
const MAX_PIECES: usize = 16_384;
const MAX_SPLITS: usize = 16;
const MAX_CELLS: usize = 262_144;

fn unresolved() -> SplineError {
    SplineError::Unsupported(
        "the corner trim cannot be conservatively enclosed within the work bound".into(),
    )
}

/// The Bézier coefficients on a piece of one nonempty knot span. The blossom is the
/// de Boor recursion with the first arguments equal to the left endpoint and the rest
/// equal to the right endpoint. All bounds start from stored binary64 values.
pub(super) fn restrict<const N: usize>(
    knots: &[f64],
    span: usize,
    controls: &[[I; N]],
    [a, b]: [f64; 2],
    work: &mut Work<'_>,
) -> SplineResult<Vec<[I; N]>> {
    let degree = controls.len().checked_sub(1).ok_or_else(unresolved)?;
    let first = span.checked_sub(degree).ok_or_else(unresolved)?;
    let mut output = Vec::new();
    for right in 0..=degree {
        work.spend((degree + 1) * (degree + 1))?;
        let mut row = controls.to_vec();
        for level in 1..=degree {
            let at = I::point(if level <= degree - right { a } else { b });
            for j in (level..=degree).rev() {
                let i = first + j;
                let lo = I::point(*knots.get(i).ok_or_else(unresolved)?);
                let hi = I::point(*knots.get(i + degree + 1 - level).ok_or_else(unresolved)?);
                let t = at
                    .sub(lo)
                    .div(hi.sub(lo))
                    .intersect(I::UNIT)
                    .ok_or_else(unresolved)?;
                let s = I::point(1.0)
                    .sub(t)
                    .intersect(I::UNIT)
                    .ok_or_else(unresolved)?;
                let p = *row.get(j - 1).ok_or_else(unresolved)?;
                let q = row.get_mut(j).ok_or_else(unresolved)?;
                for (after, before) in q.iter_mut().zip(p) {
                    let hull = after.hull(before);
                    *after = after
                        .mul(t)
                        .add(before.mul(s))
                        .intersect(hull)
                        .ok_or_else(unresolved)?;
                }
            }
        }
        let result = *row.last().ok_or_else(unresolved)?;
        if result.iter().any(|t| !t.is_finite()) {
            return Err(unresolved());
        }
        output.push(result);
    }
    Ok(output)
}

fn midpoint(p: [I; 3], q: [I; 3]) -> SplineResult<[I; 3]> {
    let half = I::point(0.5);
    let [x, y, w] = std::array::from_fn(|i| {
        let a = p.get(i).copied().unwrap_or(I::WHOLE);
        let b = q.get(i).copied().unwrap_or(I::WHOLE);
        let hull = a.hull(b);
        a.mul(half).add(b.mul(half)).intersect(hull).unwrap_or(hull)
    });
    if !x.is_finite() || !y.is_finite() || w.lo <= 0. {
        return Err(unresolved());
    }
    Ok([x, y, w])
}

fn split(controls: &[[I; 3]]) -> SplineResult<[Vec<[I; 3]>; 2]> {
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut work = controls.to_vec();
    while let (Some(a), Some(b)) = (work.first(), work.last()) {
        left.push(*a);
        right.push(*b);
        work = work
            .windows(2)
            .map(|p| {
                let &[a, b] = p else {
                    return Err(unresolved());
                };
                midpoint(a, b)
            })
            .collect::<SplineResult<_>>()?;
    }
    right.reverse();
    Ok([left, right])
}

fn project([u, v, w]: [I; 3]) -> SplineResult<[I; 2]> {
    let point = [u.div(w), v.div(w)];
    if w.lo > 0.0 && point.iter().all(|i| i.is_finite()) {
        Ok(point)
    } else {
        Err(unresolved())
    }
}

#[derive(Clone, Copy)]
struct Piece {
    hull: Bounds,
    first: [I; 2],
    last: [I; 2],
}
impl Piece {
    fn new(controls: &[[I; 3]]) -> SplineResult<Self> {
        let first = project(*controls.first().ok_or_else(unresolved)?)?;
        let last = project(*controls.last().ok_or_else(unresolved)?)?;
        let mut uv = first;
        for &p in controls {
            let [u, v] = project(p)?;
            let [previous_u, previous_v] = uv;
            uv = [previous_u.hull(u), previous_v.hull(v)];
        }
        Ok(Self {
            hull: uv.map(I::pair),
            first,
            last,
        })
    }

    fn connector(first: [I; 2], last: [I; 2]) -> Self {
        let [u, v] = first;
        let [x, y] = last;
        Self {
            hull: [u.hull(x).pair(), v.hull(y).pair()],
            first,
            last,
        }
    }

    fn crossing(self, at: [f64; 2], axis: usize) -> Option<bool> {
        let [x, y] = at;
        let [u, v] = self.hull;
        let [a, b] = self.first;
        let [c, d] = self.last;
        let (x, y, [left, right], [below, above], u, v, a, b) = if axis == 0 {
            (x, y, u, v, a, b, c, d)
        } else {
            (y, x, v, u, b, a, d, c)
        };
        if right <= x || above <= y || below > y {
            return Some(false);
        }
        let above_ray = |w: I| {
            if w.lo > y {
                Some(true)
            } else if w.hi <= y {
                Some(false)
            } else {
                None
            }
        };
        if above_ray(v)? == above_ray(b)? {
            return Some(false);
        }
        if left > x {
            return Some(true);
        }
        let parameter = I::point(y).sub(v).div(b.sub(v));
        let crossing = u.add(a.sub(u).mul(parameter));
        if crossing.lo > x {
            Some(true)
        } else if crossing.hi < x {
            Some(false)
        } else {
            None
        }
    }
}

fn collect(
    curve: &TrimCurve,
    size: f64,
    pieces: &mut Vec<Piece>,
    work: &mut Work<'_>,
) -> SplineResult<()> {
    work.spend(curve.knots.len().saturating_add(curve.controls.len()))?;
    let start = pieces.len();
    let degree = curve
        .knots
        .len()
        .checked_sub(curve.controls.len().saturating_add(1))
        .ok_or_else(unresolved)?;
    if !(1..=MAX_DEGREE).contains(&degree)
        || curve.knots.iter().any(|x| !x.is_finite())
        || curve.knots.windows(2).any(|p| matches!(p,[a,b] if a>b))
        || !curve.range.iter().all(|x| x.is_finite())
        || curve.range.first() >= curve.range.last()
        || curve.range.first() < curve.knots.get(degree)
        || curve.range.last() > curve.knots.get(curve.controls.len())
        || curve
            .controls
            .iter()
            .any(|&[u, v, w]| !(u.is_finite() && v.is_finite() && w > 0.0 && w.is_finite()))
    {
        return invalid("invalid projected corner trim");
    }
    for (span, pair) in curve
        .knots
        .windows(2)
        .enumerate()
        .take(curve.controls.len())
        .skip(degree)
    {
        work.spend(1)?;
        let &[a, b] = pair else {
            return Err(unresolved());
        };
        let [lo, hi] = curve.range;
        let range = [a.max(lo), b.min(hi)];
        if range.first() >= range.last() {
            continue;
        }
        let controls = curve
            .controls
            .get(span - degree..=span)
            .ok_or_else(unresolved)?
            .iter()
            .map(|p| p.map(I::point))
            .collect::<Vec<_>>();
        let mut todo = vec![(restrict(&curve.knots, span, &controls, range, work)?, 0)];
        while let Some((controls, depth)) = todo.pop() {
            work.spend(controls.len())?;
            let piece = Piece::new(&controls)?;
            if depth == MAX_SPLITS || piece.hull.iter().all(|[a, b]| b - a <= size) {
                if pieces.len() >= MAX_PIECES {
                    return Err(unresolved());
                }
                pieces.push(piece);
            } else {
                let [left, right] = split(&controls)?;
                todo.push((right, depth + 1));
                todo.push((left, depth + 1));
            }
        }
    }
    let added = pieces.get_mut(start..).ok_or_else(unresolved)?;
    if added.is_empty() {
        return invalid("the corner trim has no extent");
    }
    if !curve.forward {
        added.reverse();
        for piece in added {
            std::mem::swap(&mut piece.first, &mut piece.last);
        }
    }
    Ok(())
}

pub(super) fn intersects(a: Bounds, b: Bounds) -> bool {
    a.into_iter()
        .zip(b)
        .all(|([af, at], [bf, bt])| af <= bt && bf <= at)
}

pub(super) struct Region {
    pieces: Vec<Piece>,
    cell_uses: Vec<Vec<usize>>,
    /// For each UV axis, the pieces spanning each knot interval along that axis.
    ray_uses: [Vec<Vec<usize>>; 2],
    columns: usize,
}
impl Region {
    pub(super) fn new(
        curves: &[TrimCurve],
        breaks: [&[f64]; 2],
        work: &mut Work<'_>,
    ) -> SplineResult<Self> {
        let count = curves
            .iter()
            .fold(0usize, |n, c| n.saturating_add(c.controls.len()));
        if count > MAX_TRIM_CONTROLS {
            return Err(SplineError::TooLarge(
                "the corner trim exceeds its control budget".into(),
            ));
        }
        let [u, v] = breaks;
        let size = u
            .windows(2)
            .chain(v.windows(2))
            .filter_map(|s| match s {
                &[a, b] if b > a => Some(b - a),
                _ => None,
            })
            .fold(f64::INFINITY, f64::min)
            * 0.125;
        let columns = u.len().saturating_sub(1);
        let cells = columns.saturating_mul(v.len().saturating_sub(1));
        if !(size.is_finite() && size > 0.) || cells == 0 || cells > MAX_CELLS {
            return Err(unresolved());
        }
        let mut pieces = Vec::new();
        for curve in curves {
            collect(curve, size, &mut pieces, work)?;
        }
        if pieces.is_empty() {
            return invalid("the corner has no trim curves");
        }
        let mut connectors = Vec::new();
        for (piece, next) in pieces.iter().zip(pieces.iter().cycle().skip(1)) {
            work.spend(1)?;
            if piece
                .last
                .iter()
                .zip(next.first)
                .any(|(a, b)| a.intersect(b).is_none())
            {
                connectors.push(Piece::connector(piece.last, next.first));
            }
        }
        pieces.extend(connectors);
        let mut cell_uses = vec![Vec::new(); cells];
        let mut ray_uses = [
            vec![Vec::new(); columns],
            vec![Vec::new(); v.len().saturating_sub(1)],
        ];
        let mut uses = 0usize;
        for (slot, piece) in pieces.iter().enumerate() {
            work.spend(1)?;
            let [[x, y], [p, q]] = piece.hull;
            let uf = u.partition_point(|k| *k < x).saturating_sub(1);
            let ut = u.partition_point(|k| *k <= y).min(columns);
            let vf = v.partition_point(|k| *k < p).saturating_sub(1);
            let vt = v
                .partition_point(|k| *k <= q)
                .min(v.len().saturating_sub(1));
            // The interval boxes enclose each chord as well as its curve. A ray
            // can cross only a piece whose box meets the perpendicular coordinate.
            for (bins, range) in ray_uses.iter_mut().zip([uf..ut, vf..vt]) {
                for at in range {
                    work.spend(1)?;
                    uses += 1;
                    if uses > MAX_CELLS {
                        return Err(unresolved());
                    }
                    bins.get_mut(at).ok_or_else(unresolved)?.push(slot);
                }
            }
            for j in vf..vt {
                for i in uf..ut {
                    work.spend(1)?;
                    uses += 1;
                    if uses > MAX_CELLS {
                        return Err(unresolved());
                    }
                    cell_uses
                        .get_mut(j * columns + i)
                        .ok_or_else(unresolved)?
                        .push(slot);
                }
            }
        }
        Ok(Self {
            pieces,
            cell_uses,
            ray_uses,
            columns,
        })
    }

    pub(super) fn edges(&self, i: usize, j: usize) -> &[usize] {
        self.cell_uses
            .get(j * self.columns + i)
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn overlaps(
        &self,
        uv: Bounds,
        ids: &[usize],
        work: &mut Work<'_>,
    ) -> SplineResult<bool> {
        for &i in ids {
            work.spend(1)?;
            if self.pieces.get(i).is_some_and(|p| intersects(p.hull, uv)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Outside every region of the boundary homotopy, the curve and its straight chord give
    /// the same winding. An ambiguous interval crossing keeps the cell in the problem.
    pub(super) fn inside(
        &self,
        at: [f64; 2],
        [i, j]: [usize; 2],
        work: &mut Work<'_>,
    ) -> SplineResult<bool> {
        let [u_bins, v_bins] = &self.ray_uses;
        for (axis, bins) in [v_bins.get(j), u_bins.get(i)].into_iter().enumerate() {
            let ids = bins.ok_or_else(unresolved)?;
            let mut inside = false;
            let mut known = true;
            for batch in ids.chunks(64) {
                work.spend(batch.len())?;
                let parity = batch.iter().try_fold(inside, |sum, &id| {
                    self.pieces.get(id)?.crossing(at, axis).map(|x| sum ^ x)
                });
                let Some(parity) = parity else {
                    known = false;
                    break;
                };
                inside = parity;
            }
            if known {
                return Ok(inside);
            }
        }
        Ok(true)
    }
}
