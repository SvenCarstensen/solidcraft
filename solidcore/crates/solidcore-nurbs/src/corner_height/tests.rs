#![allow(clippy::unwrap_used)]

use super::*;

fn square() -> Vec<TrimCurve> {
    let points = [
        [0.1, 0.1, 1.],
        [0.65, 0.1, 1.],
        [0.65, 0.65, 1.],
        [0.1, 0.65, 1.],
    ];
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(&a, &b)| TrimCurve {
            knots: vec![0., 0., 1., 1.],
            controls: vec![a, b],
            range: [0., 1.],
            forward: true,
        })
        .collect()
}
fn simple_inputs() -> (Band, [f64; 8], Chart) {
    let mut m = Band::new(16, 0).unwrap();
    for i in 0..16 {
        m.add(i, i, 1.);
    }
    let chart = Chart {
        origin: Vec3::ZERO,
        axes: [Vec3::X, Vec3::Y],
        normal: Vec3::Z,
    };
    (
        m.factor_rows().unwrap(),
        [0., 0., 0., 0., 1., 1., 1., 1.],
        chart,
    )
}
#[test]
fn overhang_outside_the_exact_trim_does_not_constrain_the_objective() {
    let (b, k, chart) = simple_inputs();
    let original = std::array::from_fn::<_, 16, _>(|i| (i % 4) as f64 / 3.0 - 0.8);
    let top = HalfSpace {
        at: Vec3::ZERO,
        normal: Vec3::Z,
    };
    let actual = fit(
        &b,
        &original,
        [&k, &k],
        &chart,
        &square(),
        &[top],
        1e-4,
        0.0,
        &mut |_| Ok(true),
        &|| false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(actual, original);
}
#[test]
fn trim_spanning_an_interior_bulge_has_to_move_before_it_certifies() {
    let (b, k, chart) = simple_inputs();
    let original = [0.1; 16];
    let actual = fit(
        &b,
        &original,
        [&k, &k],
        &chart,
        &square(),
        &[HalfSpace {
            at: Vec3::ZERO,
            normal: Vec3::Z,
        }],
        1e-4,
        0.0,
        &mut |_| Ok(true),
        &|| false,
    )
    .unwrap()
    .unwrap();
    let at = |u, v| -> f64 {
        actual
            .iter()
            .enumerate()
            .map(|(i, h)| {
                h * crate::spline::bernstein(3, i % 4, u) * crate::spline::bernstein(3, i / 4, v)
            })
            .sum()
    };
    for u in [0.1, 0.2, 0.375, 0.5, 0.65] {
        for v in [0.1, 0.2, 0.375, 0.5, 0.65] {
            assert!(at(u, v) <= 0.);
        }
    }
}
#[test]
fn a_contradictory_pair_of_half_spaces_is_not_reported_as_certified() {
    let (b, k, chart) = simple_inputs();
    let original = [0.0; 16];
    let planes = [
        HalfSpace {
            at: Vec3::new(0., 0., -0.1),
            normal: Vec3::Z,
        },
        HalfSpace {
            at: Vec3::new(0., 0., 0.1),
            normal: -Vec3::Z,
        },
    ];
    assert!(fit(
        &b,
        &original,
        [&k, &k],
        &chart,
        &square(),
        &planes,
        1e-4,
        0.0,
        &mut |_| Ok(true),
        &|| false
    )
    .is_err());
}
#[test]
fn a_projective_trim_with_nonpositive_weight_is_refused() {
    let (b, k, chart) = simple_inputs();
    let mut region = square();
    region[2].controls[0][2] = -1.0;
    let planes = [HalfSpace {
        at: Vec3::ZERO,
        normal: Vec3::Z,
    }];
    assert!(fit(
        &b,
        &[0.; 16],
        [&k, &k],
        &chart,
        &region,
        &planes,
        1e-4,
        0.0,
        &mut |_| Ok(true),
        &|| false
    )
    .is_err());
}

#[test]
fn a_supporting_plane_uses_the_side_of_the_exact_boundary() {
    use crate::spline::HPoint;
    let above = HPoint::weighted(Vec3::new(0.5, 0.5, 1.0), 2.);
    let below = HPoint::weighted(Vec3::new(0.5, 0.5, -1.0), 2.);
    assert_eq!(
        supporting_half_space(Vec3::ZERO, Vec3::Z, &[above], 1e-5)
            .unwrap()
            .normal,
        -Vec3::Z
    );
    assert_eq!(
        supporting_half_space(Vec3::ZERO, Vec3::Z, &[below], 1e-5)
            .unwrap()
            .normal,
        Vec3::Z
    );
    assert!(supporting_half_space(Vec3::ZERO, Vec3::Z, &[above, below], 1e-5).is_none());
}

#[test]
fn the_height_fit_rejects_vertical_support_before_assembling_an_inequality() {
    let (b, k, chart) = simple_inputs();
    for normal in [Vec3::X, Vec3::new(1.0, 0.0, 0.01).normalized().unwrap()] {
        // The support is on the x=0.65 trim, between two u knots. Changing the
        // heights cannot control that side of a vertical plane.
        let support = HalfSpace {
            at: Vec3::new(0.65, 0., 0.),
            normal,
        };
        let result = fit(
            &b,
            &[0.; 16],
            [&k, &k],
            &chart,
            &square(),
            &[support],
            1e-4,
            0.,
            &mut |_| Ok(true),
            &|| false,
        );
        assert!(
            matches!(result, Err(SplineError::Unsupported(ref reason)) if reason.contains("stands along the fill's normal")),
            "{result:?}"
        );
    }
}

#[test]
fn the_shared_work_account_charges_trim_parity() {
    let mut work = Work::new(&|| false);
    let region = Region::new(&square(), [&[0., 1.], &[0., 1.]], &mut work).unwrap();
    work.remaining = 0;
    assert!(matches!(
        region.inside([0.3, 0.3], [0, 0], &mut work),
        Err(SplineError::Unsupported(_))
    ));
}

#[test]
fn the_projected_trim_stops_during_construction() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let polls = AtomicUsize::new(0);
    let stopped = || polls.fetch_add(1, Ordering::Relaxed) >= 1;
    let mut work = Work::new(&stopped);
    let result = Region::new(&square(), [&[0., 1.], &[0., 1.]], &mut work);
    assert!(matches!(result, Err(SplineError::Cancelled)));
}

#[test]
fn band_factor_and_substitution_stop_inside_the_row_loops() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut matrix = Band::new(256, 1).unwrap();
    for i in 0..256 {
        matrix.add(i, i, 2.);
    }
    let polls = AtomicUsize::new(0);
    let stopped = || polls.fetch_add(1, Ordering::Relaxed) >= 2;
    assert!(matrix
        .clone()
        .factor_rows_until(&stopped)
        .unwrap()
        .is_none());
    let factor = matrix.factor_rows().unwrap();
    polls.store(0, Ordering::Relaxed);
    assert!(factor
        .substitute_until(vec![2.; 256], &stopped)
        .unwrap()
        .is_none());
    assert_eq!(
        factor.substitute_until(vec![2.; 256], &|| false).unwrap(),
        Some(factor.substitute(vec![2.; 256]).unwrap())
    );
}

#[test]
fn the_ray_index_keeps_crossings_across_all_knot_cells() {
    let mut work = Work::new(&|| false);
    let u = [0., 0.05, 0.4, 0.8, 1.];
    let v = [0., 0.3, 0.64, 0.7, 1.];
    let region = Region::new(&square(), [&u, &v], &mut work).unwrap();
    // Two perpendicular rays from each point must count the pieces in other cells.
    assert!(region.inside([0.5, 0.5], [2, 1], &mut work).unwrap());
    assert!(!region.inside([0.02, 0.5], [0, 1], &mut work).unwrap());
    assert!(!region.inside([0.5, 0.68], [2, 2], &mut work).unwrap());
}
