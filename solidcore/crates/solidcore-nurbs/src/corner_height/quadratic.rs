//! Dual coordinate descent on selected inequalities of a banded least-squares fit.

use super::Work;
use crate::ordered_solve::Band;
use crate::spline::{SplineError, SplineResult};

pub(super) const MAX_ROWS: usize = 512;
const MAX_STEPS: usize = 8192;

pub(super) fn budget() -> SplineError {
    SplineError::Unsupported("the corner fill exceeded the bounded fit's work limit".into())
}

pub(super) struct Row {
    pub(super) first: usize,
    pub(super) values: [[f64; 4]; 4],
    pub(super) upper: f64,
}

impl Row {
    fn apply(&self, x: &[f64], stride: usize) -> SplineResult<f64> {
        let mut sum = 0.0;
        for (j, row) in self.values.iter().enumerate() {
            let at = self.first + j * stride;
            let controls = x.get(at..at + 4).ok_or_else(budget)?;
            sum += controls.iter().zip(row).map(|(x, w)| x * w).sum::<f64>();
        }
        Ok(sum)
    }

    fn add(&self, x: &mut [f64], stride: usize, scale: f64) -> SplineResult<()> {
        for (j, row) in self.values.iter().enumerate() {
            let at = self.first + j * stride;
            let controls = x.get_mut(at..at + 4).ok_or_else(budget)?;
            for (p, w) in controls.iter_mut().zip(row) {
                *p += scale * w;
            }
        }
        Ok(())
    }
}

pub(super) struct ConstrainedFit<'a> {
    factor: &'a Band,
    original: &'a [f64],
    stride: usize,
    rows: Vec<Row>,
    product: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    dual: Vec<f64>,
}

impl<'a> ConstrainedFit<'a> {
    pub(super) fn new(factor: &'a Band, original: &'a [f64], stride: usize) -> Self {
        Self {
            factor,
            original,
            stride,
            rows: Vec::new(),
            product: Vec::new(),
            rhs: Vec::new(),
            dual: Vec::new(),
        }
    }

    pub(super) fn extend(
        &mut self,
        added: impl IntoIterator<Item = Row>,
        work: &mut Work<'_>,
    ) -> SplineResult<()> {
        for row in added {
            if self.rows.len() == MAX_ROWS {
                return Err(budget());
            }
            work.spend(2 * self.original.len() + self.rows.len())?;
            let mut vector = vec![0.0; self.original.len()];
            row.add(&mut vector, self.stride, 1.0)?;
            let vector = self
                .factor
                .substitute_until(vector, work.stopped)?
                .ok_or(SplineError::Cancelled)?;
            let diagonal = row.apply(&vector, self.stride)?;
            if !(diagonal.is_finite() && diagonal > 0.0) {
                return Err(budget());
            }
            let mut column = Vec::new();
            for (other, stored) in self.rows.iter().zip(&mut self.product) {
                let value = other.apply(&vector, self.stride)?;
                if !value.is_finite() {
                    return Err(budget());
                }
                column.push(value);
                stored.push(value);
            }
            column.push(diagonal);
            self.product.push(column);
            self.rhs
                .push(row.upper - row.apply(self.original, self.stride)?);
            self.rows.push(row);
            self.dual.push(0.);
        }
        Ok(())
    }

    /// The normal equations are `H*x0 = b`. In the dual, the gradient at
    /// `lambda >= 0` is the vector of slacks `u − C*(x0 − H^-1*C' *lambda)`.
    /// The columns of `C*H^-1*C'` are obtained using one band substitution per new
    /// inequality. Only their small Gram matrix is retained. The final heights
    /// need one more substitution after all dual coordinates have converged.
    pub(super) fn heights(
        &mut self,
        tolerance: f64,
        work: &mut Work<'_>,
    ) -> SplineResult<Vec<f64>> {
        work.spend(self.rows.len() * self.rows.len())?;
        let mut gradient = self
            .product
            .iter()
            .zip(&self.rhs)
            .map(|(row, b)| b + row.iter().zip(&self.dual).map(|(w, x)| w * x).sum::<f64>())
            .collect::<Vec<_>>();
        let mut settled = false;
        for _ in 0..MAX_STEPS {
            work.spend(self.rows.len())?;
            let best = self
                .product
                .iter()
                .zip(&gradient)
                .zip(&self.dual)
                .enumerate()
                .filter_map(|(i, ((row, g), x))| {
                    let d = *row.get(i)?;
                    let change = (-g / d).max(-x);
                    (change.abs() * d > tolerance).then_some((i, change, change.abs() * d.sqrt()))
                })
                .max_by(|a, b| a.2.total_cmp(&b.2));
            let Some((i, change, _)) = best else {
                settled = true;
                break;
            };
            let column = self.product.get(i).ok_or_else(budget)?;
            let dual = self.dual.get_mut(i).ok_or_else(budget)?;
            *dual += change;
            for (g, w) in gradient.iter_mut().zip(column) {
                *g += w * change;
            }
        }
        if !settled || gradient.iter().any(|g| !g.is_finite()) {
            return Err(budget());
        }
        let mut correction = vec![0.; self.original.len()];
        for (row, lambda) in self.rows.iter().zip(&self.dual) {
            row.add(&mut correction, self.stride, -lambda)?;
        }
        work.spend(2 * self.original.len())?;
        let correction = self
            .factor
            .substitute_until(correction, work.stopped)?
            .ok_or(SplineError::Cancelled)?;
        Ok(self
            .original
            .iter()
            .zip(correction)
            .map(|(x, d)| x + d)
            .collect())
    }
}
