//! Constant rounds of two convex rim edges at a tangential knife edge.
//!
//! The two rounds take off material within their own bands. Where the opposite vertical
//! walls are an outside plane and the inside wall of a cylinder, the cap has no width at
//! their tangent vertex. The rounds run independently through the narrowing region and
//! trim each other. No spherical patch joins two edges leaving along the same tangent.
//!
//! The plan bounds the intersection of the bands in all three frame coordinates and
//! requires that it be free of other faces. Its slab check keeps the wall's rulings
//! constant through the band. The same enclosure proves the consumption of an earlier
//! round's cut edge where it is entirely on one wall between the cap and the rail and
//! ends at the original knife edge.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::blend::blend_refusal::edge_control_polygon;
use crate::blend::fillet_overflow::ContinuedWall;
use crate::blend::fillet_solver::p5::is_concave_edge;
use crate::blend::run_out::{slab_is_prism_with_check, BackingSlab};
use crate::curve::curve::{p2::CurveKind, Curve};
use crate::geom::certified::{dot, gamma, product_bounds, quotient_bounds, sum_bounds, unit_error};
use crate::geom::extent3d::Extent3d;
use crate::query::{
    api_queries::brep_is_manifold_solid, edge_turn::leaving, face::p1::proved_bounding_box,
};
use crate::surface::surface::{p2::SurfaceKind, Surface};
use crate::topology::{
    edge, face, topology_traverser::face_edges, vertex, Brep, EdgeId, FaceId, VertexId,
};
use crate::{Kernel, Point3, Result, Vec3};

const OPERATION: &str = "blend::knife_end";
// The planner checks a complete extruded profile on the original body. Keep that proof
// bounded when a pair of edges comes from a much larger body, and leave the general solver
// the other cases. A trim made by an earlier fillet may itself be a spline.
const MAX_FACES: usize = 64;
const MAX_EDGES_AND_VERTICES: usize = 256;

fn small_curve(b: &Brep, e: EdgeId) -> Result<bool> {
    Ok(match edge::curve(b, e)?.map(Curve::kind) {
        Some(CurveKind::Line(_) | CurveKind::Ellipse(_)) => true,
        Some(CurveKind::BSpline(c)) => c.number_control_points()? <= 128 && c.degree()? <= 8,
        _ => false,
    })
}

fn surface_kind(b: &Brep, f: FaceId) -> Result<Option<&SurfaceKind>> {
    Ok(face::p2::surface(b, f)?.map(Surface::kind))
}

/// The proved overlap of two rim rounds with equal radii.
#[derive(Clone, Copy, Debug)]
pub struct KnifeBand {
    /// The original knife edge's vertex on the cap.
    pub at: Point3,
    along: Vec3,
    top: Vec3,
    wall: [ContinuedWall; 2],
    radius: f64,
    reach: f64,
}

fn box_bounds(box3: Extent3d, at: Point3, axis: Vec3) -> [f64; 2] {
    let (a, z) = (box3.min(), box3.max());
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for x in [a.x, z.x] {
        for y in [a.y, z.y] {
            for z in [a.z, z.z] {
                let [from, to] = projection(at, Point3::new(x, y, z), axis);
                lo = lo.min(from);
                hi = hi.max(to);
            }
        }
    }
    [lo, hi]
}

fn leaves(k: &Kernel, b: &Brep, at: VertexId, e: EdgeId) -> Result<Option<(Vec3, Point3)>> {
    let (a, z) = edge::start_end_vertices(b, e)?;
    let far = if a == Some(at) { z } else { a };
    let Some(far) = far.filter(|v| *v != at) else {
        return Ok(None);
    };
    leaving(k, b, e, at)?
        .map(|tangent| vertex::point(b, far).map(|p| (tangent, p)))
        .transpose()
}

// The outward unit direction is part of the knife frame. Include distance from the stored
// point and rounding in the projection without relying on a global axis-aligned box.
fn projection(at: Point3, p: Point3, axis: Vec3) -> [f64; 2] {
    let v = p - at;
    let t = v.dot(axis);
    let e = gamma(12)
        * (((p.x.abs() + at.x.abs()) * axis.x.abs()
            + (p.y.abs() + at.y.abs()) * axis.y.abs()
            + (p.z.abs() + at.z.abs()) * axis.z.abs())
            + v.length());
    [sum_bounds(t, -e).0, sum_bounds(t, e).1]
}

fn planar_bounds(
    k: &Kernel,
    b: &Brep,
    face: FaceId,
    at: Point3,
    axes: [Vec3; 3],
) -> Result<Option<[[f64; 2]; 3]>> {
    let mut bounds = [[f64::INFINITY, f64::NEG_INFINITY]; 3];
    for edge in face_edges(b, face)? {
        k.check_cancelled(OPERATION)?;
        let Some(points) = edge_control_polygon(k, b, edge, b.tolerance())? else {
            return Ok(None);
        };
        let tol = edge::tolerance(b, edge)?;
        for p in points {
            for (bound, axis) in bounds.iter_mut().zip(axes) {
                let [lo, hi] = projection(at, p, axis);
                if !(lo.is_finite() && hi.is_finite()) {
                    return Ok(None);
                }
                bound[0] = bound[0].min(sum_bounds(lo, -tol).0);
                bound[1] = bound[1].max(sum_bounds(hi, tol).1);
            }
        }
    }
    Ok(bounds
        .iter()
        .flatten()
        .all(|x| x.is_finite())
        .then_some(bounds))
}

/// Locate the overlap of two convex bands at a planar and a cylindrical wall. Bound its
/// extent even if the stored analytic axis is only parallel to the cap normal within
/// rounding. A point on both bands is within `R+r+tol` of the axis, and the knife point is
/// within `R+tol`. Their transverse difference is at most `2R+r+2tol`. If this difference
/// has size `T`, the distance along the axis is at most
/// `(r+tol+T·sin(angle))/|cos(angle)|`, since both points are in the cap's band.
fn reach_on_cap(wall_r: f64, radius: f64, tol: f64, axis: Vec3, top: Vec3) -> Option<f64> {
    let parallel = dot(axis, top, unit_error(), unit_error());
    let cos_lo = sum_bounds(parallel.value.abs(), -parallel.bound).0.min(1.0);
    if !(cos_lo > 0.0) {
        return None;
    }
    let cos_sq_lo = product_bounds(cos_lo, cos_lo).0;
    let sin_hi = product_bounds(sum_bounds(1.0, -cos_sq_lo).1.sqrt(), 1.0 + gamma(3)).1;
    let depth = sum_bounds(radius, tol).1;
    let transverse = sum_bounds(product_bounds(2.0, wall_r).1, sum_bounds(depth, tol).1).1;
    let axial = quotient_bounds(
        sum_bounds(depth, product_bounds(transverse, sin_hi).1).1,
        cos_lo,
    )
    .1;
    let reach = sum_bounds(transverse, axial).1;
    reach.is_finite().then_some(reach)
}

/// Plans two equal convex rounds on a shared flat cap at a knife edge, if the two
/// bands can be proved to meet each other alone. Reads both edges and faces exactly.
///
/// # Errors
/// Those of the topology walks and surface queries. Cancellation propagates.
#[allow(clippy::too_many_lines)]
pub fn plan(k: &Kernel, b: &Brep, selected: [EdgeId; 2], radius: f64) -> Result<Option<KnifeBand>> {
    k.check_cancelled(OPERATION)?;
    let [a, z] = selected;
    if !(radius > 0.0 && radius.is_finite())
        || a == z
        || b.face_list().len() > MAX_FACES
        || b.edge_list().len() > MAX_EDGES_AND_VERTICES
        || b.vertex_list().len() > MAX_EDGES_AND_VERTICES
    {
        return Ok(None);
    }
    let (a_start, a_end) = edge::start_end_vertices(b, a)?;
    let (z_start, z_end) = edge::start_end_vertices(b, z)?;
    let ends = [a_start, a_end];
    let mut shared_ends = ends
        .into_iter()
        .flatten()
        .filter(|v| [z_start, z_end].contains(&Some(*v)));
    let Some(v) = shared_ends.next() else {
        return Ok(None);
    };
    if shared_ends.next().is_some() || a_start == a_end || z_start == z_end {
        return Ok(None);
    }
    let fan = vertex::edges(b, v, None)?;
    let mut side_edges = fan.into_iter().filter(|e| !selected.contains(e));
    let Some(knife) = side_edges.next() else {
        return Ok(None);
    };
    if side_edges.next().is_some()
        || !edge::is_manifold(b, a)?
        || !edge::is_manifold(b, z)?
        || !edge::is_manifold(b, knife)?
    {
        return Ok(None);
    }
    let af = edge::faces(b, a, None)?;
    let zf = edge::faces(b, z, None)?;
    let ([a0, a1], [z0, z1]) = (af.as_slice(), zf.as_slice()) else {
        return Ok(None);
    };
    let Some(shared) = af.iter().find(|f| zf.contains(f)).copied() else {
        return Ok(None);
    };
    let other = [
        if *a0 == shared { *a1 } else { *a0 },
        if *z0 == shared { *z1 } else { *z0 },
    ];
    if !matches!(surface_kind(b, shared)?, Some(SurfaceKind::Plane(_)))
        || !matches!(
            (surface_kind(b, other[0])?, surface_kind(b, other[1])?),
            (Some(SurfaceKind::Plane(_)), Some(SurfaceKind::Cone(_)))
                | (Some(SurfaceKind::Cone(_)), Some(SurfaceKind::Plane(_)))
        )
        || !small_curve(b, a)?
        || !small_curve(b, z)?
        || !small_curve(b, knife)?
    {
        return Ok(None);
    }
    let Some(ContinuedWall::Plane { outward: top, .. }) = ContinuedWall::of(k, b, shared)? else {
        return Ok(None);
    };
    let (Some(w0), Some(w1)) = (
        ContinuedWall::of(k, b, other[0])?,
        ContinuedWall::of(k, b, other[1])?,
    ) else {
        return Ok(None);
    };
    let (straight, curved, plane, cylinder) = match (w0, w1) {
        (
            p @ ContinuedWall::Plane { .. },
            c @ ContinuedWall::Cone {
                tan_angle: 0.0,
                material_inside: false,
                ..
            },
        ) => (a, z, p, c),
        (
            c @ ContinuedWall::Cone {
                tan_angle: 0.0,
                material_inside: false,
                ..
            },
            p @ ContinuedWall::Plane { .. },
        ) => (z, a, p, c),
        _ => return Ok(None),
    };
    let ContinuedWall::Plane {
        outward: across, ..
    } = plane
    else {
        return Ok(None);
    };
    let ContinuedWall::Cone {
        axis,
        radius: wall_r,
        ..
    } = cylinder
    else {
        return Ok(None);
    };
    let kf = edge::faces(b, knife, None)?;
    if kf.len() != 2 || !other.iter().all(|f| kf.contains(f)) {
        return Ok(None);
    }
    let at = vertex::point(b, v)?;
    let (Some((along, far_p)), Some((arc_tan, far_c)), Some((down, base))) = (
        leaves(k, b, v, straight)?,
        leaves(k, b, v, curved)?,
        leaves(k, b, v, knife)?,
    ) else {
        return Ok(None);
    };
    let Some(cylinder_out) = cylinder.outward_normal(at) else {
        return Ok(None);
    };
    let tol = b.tolerance();
    let height = (at - base).dot(top);
    if !(radius < wall_r
        && height.is_finite()
        && radius + tol < height
        && cylinder.distance(at) <= tol
        && plane.distance(at) <= tol
        && cylinder_out.dot(across) < 0.0
        && down.dot(top) < 0.0
        && along.dot(arc_tan) > 0.0
        && cylinder.signed_outward_distance(far_p) < -radius - tol
        && plane.signed_outward_distance(far_c) < -radius - tol)
    {
        return Ok(None);
    }
    let Some(reach) = reach_on_cap(wall_r, radius, tol, axis, top) else {
        return Ok(None);
    };
    // Bound the consequences of departing from the shared extrusion frame over the whole band.
    let scale = height.max(reach).max(wall_r);
    if across.cross(cylinder_out).length() * scale > tol
        || axis.cross(top).length() * scale > tol
        || down.cross(top).length() * height > tol
        || along.dot(across).abs() * scale > tol
        || along.dot(top).abs() * scale > tol
        || along.cross(arc_tan).length() * scale > tol
    {
        return Ok(None);
    }
    k.check_cancelled(OPERATION)?;
    if !brep_is_manifold_solid(b)? {
        return Ok(None);
    }
    for &e in b.edge_list() {
        k.check_cancelled(OPERATION)?;
        if !small_curve(b, e)? {
            return Ok(None);
        }
    }
    let x = along;
    let y = top.cross(along);
    let mut scratch = None;
    for &f in b.face_list() {
        k.check_cancelled(OPERATION)?;
        if f == shared || other.contains(&f) {
            continue;
        }
        let axes = [x, -across, -top];
        let bound = match surface_kind(b, f)? {
            Some(SurfaceKind::Plane(_)) => {
                let Some(bound) = planar_bounds(k, b, f, at, axes)? else {
                    return Ok(None);
                };
                bound
            }
            Some(SurfaceKind::Cone(_)) => {
                let Some(proved) = proved_bounding_box(k, b, f, &mut scratch)? else {
                    return Ok(None);
                };
                axes.map(|d| box_bounds(proved, at, d))
            }
            _ => return Ok(None),
        };
        if !bound.iter().flatten().all(|value| value.is_finite()) {
            return Ok(None);
        }
        let [[s0, s1], [h0, h1], [d0, d1]] = bound;
        if s1 >= -reach - tol
            && s0 <= reach + tol
            && h1 >= -tol
            && h0 <= radius + tol
            && d1 >= -tol
            && d0 <= radius + tol
        {
            return Ok(None);
        }
    }
    // The overlap lies in the slab just proved clear of other faces. Its side-wall
    // boundaries are translated normal to that slab, down to the cap.
    let slab = BackingSlab {
        origin: at,
        x,
        y,
        rect: [
            [-reach, -radius],
            [reach, -radius],
            [reach, radius],
            [-reach, radius],
        ],
        levels: [-height, 0.0],
        shift: top * height,
    };
    if !slab_is_prism_with_check(k, b, &slab, || k.check_cancelled(OPERATION))? {
        return Ok(None);
    }
    k.check_cancelled(OPERATION)?;
    // The convexity query prepares edge trims. It must leave the input untouched.
    let mut trial = b.clone_for_trial_keeping_definitions()?;
    if is_concave_edge(k, &mut trial, straight)? || is_concave_edge(k, &mut trial, curved)? {
        return Ok(None);
    }
    k.check_cancelled(OPERATION)?;
    Ok(Some(KnifeBand {
        at,
        along,
        top,
        wall: [w0, w1],
        radius,
        reach,
    }))
}

impl KnifeBand {
    /// The end curve lies on the shared wall of the incoming edge and extends from the
    /// incoming edge to the original knife edge at the bottom of the band's cut. Its trim's
    /// whole positive-weight control hull must be within the rectangular overlap enclosure.
    /// On that wall all the material above the bottom of the band's cut is removed.
    ///
    /// # Errors
    /// The edge's topology or trim could not be read, or the call stopped.
    pub fn consumes(
        self,
        k: &Kernel,
        b: &Brep,
        incoming: EdgeId,
        candidate: EdgeId,
    ) -> Result<bool> {
        k.check_cancelled(OPERATION)?;
        let tol = b.tolerance();
        let inf = edge::faces(b, incoming, None)?;
        let add = edge::faces(b, candidate, None)?;
        let common: Vec<_> = inf.iter().filter(|f| add.contains(f)).copied().collect();
        let [support] = common.as_slice() else {
            return Ok(false);
        };
        if !matches!(
            surface_kind(b, *support)?,
            Some(SurfaceKind::Plane(_) | SurfaceKind::Cone(_))
        ) {
            return Ok(false);
        }
        let Some(wall) = ContinuedWall::of(k, b, *support)? else {
            return Ok(false);
        };
        if !self.wall[1].same_as(&wall, tol) {
            return Ok(false);
        }
        let across = self.wall.iter().find_map(|wall| match wall {
            ContinuedWall::Plane { outward, .. } => Some(*outward),
            ContinuedWall::Cone { .. } => None,
        });
        let Some(outward) = across else {
            return Ok(false);
        };
        let (Some(a), Some(z)) = edge::start_end_vertices(b, candidate)? else {
            return Ok(false);
        };
        let (sa, sz) = edge::start_end_vertices(b, incoming)?;
        let end = if [sa, sz].contains(&Some(a)) {
            z
        } else if [sa, sz].contains(&Some(z)) {
            a
        } else {
            return Ok(false);
        };
        if (vertex::point(b, end)? - (self.at - self.top * self.radius)).length() > tol {
            return Ok(false);
        }
        if !small_curve(b, candidate)? {
            return Ok(false);
        }
        let Some(points) = edge_control_polygon(k, b, candidate, tol)? else {
            return Ok(false);
        };
        let axes = [self.along, -outward, -self.top];
        let extents = [self.reach, self.radius, self.radius];
        for p in points {
            k.check_cancelled(OPERATION)?;
            for (axis, extent) in axes.into_iter().zip(extents) {
                let [lo, hi] = projection(self.at, p, axis);
                if !(lo >= -tol && hi <= extent + tol) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}
