// SPDX-License-Identifier: Apache-2.0

//! Square matrix that stores one triangle, for pair tables where (i, j) and (j, i) are the same pair.

use std::ops::Index;

/// `order × order` matrix in which `(i, j)` and `(j, i)` are one element.
///
/// Pair potentials are symmetric, so storing one triangle halves the memory, and a
/// constructor that visits each unordered pair once can't make the two halves disagree.
/// There is no `IndexMut`: elements are fixed at construction.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricMatrix<T> {
    data: Vec<T>,
    order: usize,
}

impl<T> SymmetricMatrix<T> {
    /// Build from a function of `(i, j)`, called once per unordered pair with `i ≤ j`.
    pub fn from_fn(order: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        match Self::try_from_fn(order, |i, j| Ok::<_, std::convert::Infallible>(f(i, j))) {
            Ok(matrix) => matrix,
            Err(never) => match never {},
        }
    }

    /// As [`Self::from_fn`], stopping at the first error.
    pub(crate) fn try_from_fn<E>(
        order: usize,
        mut f: impl FnMut(usize, usize) -> Result<T, E>,
    ) -> Result<Self, E> {
        // Pushed in slot order: column `hi`, then row `lo ≤ hi`.
        let mut data = Vec::with_capacity(order * (order + 1) / 2);
        for hi in 0..order {
            for lo in 0..=hi {
                data.push(f(lo, hi)?);
            }
        }
        Ok(Self { data, order })
    }

    /// Storage index of the unordered pair. The swap compiles to conditional selects, not a branch.
    #[inline(always)]
    const fn slot(i: usize, j: usize) -> usize {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        hi * (hi + 1) / 2 + lo
    }

    /// Number of rows, which equals the number of columns.
    pub const fn order(&self) -> usize {
        self.order
    }

    #[inline]
    pub fn get(&self, (i, j): (usize, usize)) -> Option<&T> {
        if i < self.order && j < self.order {
            self.data.get(Self::slot(i, j))
        } else {
            None
        }
    }

    /// Unchecked element access for inner loops.
    ///
    /// # Safety
    /// Both `i` and `j` must be less than [`order`](Self::order).
    #[doc(hidden)] // public only for the pair-lookup benchmark
    #[inline]
    pub unsafe fn uget(&self, (i, j): (usize, usize)) -> &T {
        debug_assert!(i < self.order && j < self.order);
        // SAFETY: i, j < order (caller), so slot(i, j) < order(order + 1)/2 = data.len().
        unsafe { self.data.get_unchecked(Self::slot(i, j)) }
    }

    /// Each stored element once, i.e. one per unordered pair. Not `iter`: a square
    /// matrix's `iter` yields all `order²` cells, and the two must not be swapped silently.
    pub fn iter_unordered_pairs(&self) -> impl Iterator<Item = &T> {
        self.data.iter()
    }

    /// All `order²` cells in row-major order, for flat tables indexed `i * order + j` (e.g. on a GPU).
    pub fn iter_row_major(&self) -> impl Iterator<Item = &T> + '_ {
        (0..self.order)
            .flat_map(move |i| (0..self.order).map(move |j| &self.data[Self::slot(i, j)]))
    }
}

impl<T> Index<(usize, usize)> for SymmetricMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &T {
        assert!(
            i < self.order && j < self.order,
            "index ({i}, {j}) out of range for order {}",
            self.order
        );
        &self.data[Self::slot(i, j)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Labels each cell with its (i, j), so a test can see which pair a slot holds.
    fn labelled(order: usize) -> SymmetricMatrix<(usize, usize)> {
        SymmetricMatrix::from_fn(order, |i, j| (i, j))
    }

    // Both orders must reach the same storage, or the halves could disagree.
    #[test]
    fn transposed_lookup_is_the_same_element() {
        let m = labelled(5);
        for i in 0..5 {
            for j in 0..5 {
                assert!(std::ptr::eq(&m[(i, j)], &m[(j, i)]), "({i}, {j})");
                assert_eq!(m[(i, j)], (i.min(j), i.max(j)));
            }
        }
    }

    // A constructor that saw (j, i) as well could build an asymmetric table.
    #[test]
    fn constructor_visits_each_unordered_pair_once() {
        let mut seen = Vec::new();
        SymmetricMatrix::from_fn(4, |i, j| seen.push((i, j)));
        let mut expected: Vec<_> = (0..4).flat_map(|i| (i..4).map(move |j| (i, j))).collect();
        seen.sort_unstable();
        expected.sort_unstable();
        assert_eq!(seen, expected);
    }

    // Two pairs sharing a slot would silently swap potentials; an unused slot wastes a table.
    #[test]
    fn every_unordered_pair_has_its_own_slot() {
        for order in 0..9 {
            let m = labelled(order);
            assert_eq!(m.iter_unordered_pairs().count(), order * (order + 1) / 2);
            for i in 0..order {
                for j in i..order {
                    assert_eq!(m.get((i, j)), Some(&(i, j)));
                }
            }
        }
    }

    // One index in range must not let the other wrap into a valid slot.
    #[test]
    fn get_out_of_range_is_none() {
        let m = labelled(3);
        assert_eq!(m.get((3, 0)), None);
        assert_eq!(m.get((0, 3)), None);
        assert_eq!(m.get((3, 3)), None);
        assert_eq!(labelled(0).get((0, 0)), None);
    }

    #[test]
    fn uget_agrees_with_get() {
        let m = labelled(6);
        for i in 0..6 {
            for j in 0..6 {
                // SAFETY: i, j < order.
                assert_eq!(Some(unsafe { m.uget((i, j)) }), m.get((i, j)));
            }
        }
    }

    // The GPU kernel reads the flat table at i * order + j.
    #[test]
    fn iter_row_major_visits_every_cell_in_order() {
        let m = labelled(4);
        let cells: Vec<_> = m.iter_row_major().copied().collect();
        let expected: Vec<_> = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i.min(j), i.max(j))))
            .collect();
        assert_eq!(cells, expected);
    }

    #[test]
    fn try_from_fn_stops_at_first_error() {
        let mut failed = false;
        let result = SymmetricMatrix::try_from_fn(4, |i, j| {
            assert!(!failed, "called for ({i}, {j}) after the error");
            failed = (i, j) == (1, 2);
            if failed {
                Err((i, j))
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err((1, 2)));
    }
}
