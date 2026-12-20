//! Two convex rim rounds meeting at a knife edge, sequenced on one tagged copy.

use solidcore::blend::knife_end::{plan, KnifeBand};
use solidcore::topology::{Brep, EdgeId};

use super::{build_turns, Asked, Blend, BlendOptions, Blended, TurnBuild, Turned};
use crate::session::{read_body, read_held, Answer};
use crate::{Body, Error, Order, Result};

struct Pair {
    band: KnifeBand,
    native: [usize; 2],
    seen: u64,
}

impl Answer for Pair {}

fn picks(b: &Brep, order: Option<&Order>, indices: [usize; 2]) -> Option<[EdgeId; 2]> {
    let list = order.map_or_else(|| b.edge_list(), |o| o.edges.as_slice());
    let [a, z] = indices.map(|i| list.get(i).copied());
    Some([a?, z?])
}

fn read(
    body: &Body,
    order: Option<&Order>,
    indices: [usize; 2],
    radius: f64,
) -> Result<Option<Pair>> {
    read_held("knife_end", body, |k, b| {
        let Some(edges) = picks(b, order, indices) else {
            return Ok(None);
        };
        let Some(band) = plan(k, b, edges, radius)? else {
            return Ok(None);
        };
        let native = edges.map(|e| b.edge_list().iter().position(|&x| x == e));
        let [Some(a), Some(z)] = native else {
            return Ok(None);
        };
        Ok(Some(Pair {
            band,
            native: [a, z],
            seen: b.edits(),
        }))
    })
}

/// Whether the second edge in `current` is consumed by the first's constant round, when
/// `original` holds the earlier rim edge first and the incoming edge second, before the
/// earlier one was rounded at that radius. Indices are in the supplied record orders. The
/// caller supplies the correspondence between the current and original edges.
///
/// # Errors
/// Those of reading the two bodies and the planning queries.
pub fn knife_end_consumes(
    original: (&Body, &Order, [usize; 2]),
    current: (&Body, &Order, [usize; 2]),
    radius: f64,
) -> Result<bool> {
    let (a, order, indices) = original;
    let Some(pair) = read(a, Some(order), indices, radius)? else {
        return Ok(false);
    };
    let (b, order, indices) = current;
    read_body("knife_end_consumes", b, |k, b| {
        let Some([incoming, edge]) = picks(b, Some(order), indices) else {
            return Ok(false);
        };
        pair.band.consumes(k, b, incoming, edge)
    })
}

/// Plan first. On this geometry a shared corner patch is impossible and there are two
/// independent cuts. The ordinary turns preserve the native edge tags and perform the same
/// solidity and round checks as any other end.
pub(super) fn rounds(
    body: &Body,
    asked: Asked<'_>,
    options: BlendOptions,
) -> Result<Option<Blended>> {
    let (&[a, z], &[r0, r1]) = (asked.edges, asked.each) else {
        return Ok(None);
    };
    if r0 != r1 {
        return Ok(None);
    }
    let Some(pair) = read(body, asked.order, [a, z], r0)? else {
        return Ok(None);
    };
    let turned = Turned {
        places: &pair.native,
        turn_of: &[Some(0), Some(1)],
        build: TurnBuild::Blend {
            kind: Blend::Round,
            each: asked.each,
            edge_turns: asked.edge_turns,
            options,
        },
        caps: None,
        whole: false,
    };
    let sequence = if pair.native[0] < pair.native[1] {
        [0, 1]
    } else {
        [1, 0]
    };
    let made = build_turns(body, turned, &sequence, true)?;
    if body.edits_now() != pair.seen {
        return Err(Error::ChangedMeanwhile);
    }
    let Some((out, made, seen)) = made else {
        let p = pair.band.at;
        return Err(Error::CornerUnsupported {
            why: Some("the two rounds could not be trimmed at their knife edge".into()),
            at: Some([p.x, p.y, p.z]),
        });
    };
    if seen != pair.seen || !body.take_from_unchanged(&out, seen) {
        return Err(Error::ChangedMeanwhile);
    }
    Ok(Some(Blended {
        dropped: vec![false; 2],
        holes: Vec::new(),
        made,
    }))
}
