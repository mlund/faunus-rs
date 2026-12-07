//! Pair-table lookup: full `SquareMatrix` vs one-triangle `SymmetricMatrix`.
//!
//! Same random kinds and distances for both layouts, so any difference is the index math
//! and the memory footprint.

use criterion::{
    black_box, criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId,
    Criterion,
};
use faunus::energy::{SquareMatrix, SymmetricMatrix};
use interatomic::twobody::{IsotropicTwobodyEnergy, LennardJones, SplineConfig, SplinedPotential};
use rand::{rngs::StdRng, Rng, SeedableRng};

const CUTOFF: f64 = 25.0;
const N_PARTICLES: usize = 4000;

trait PairTable<T> {
    /// # Safety
    /// `i`, `j` < order.
    unsafe fn at(&self, i: usize, j: usize) -> &T;
}

impl<T> PairTable<T> for SquareMatrix<T> {
    #[inline(always)]
    unsafe fn at(&self, i: usize, j: usize) -> &T {
        unsafe { self.uget((i, j)) }
    }
}

impl<T> PairTable<T> for SymmetricMatrix<T> {
    #[inline(always)]
    unsafe fn at(&self, i: usize, j: usize) -> &T {
        unsafe { self.uget((i, j)) }
    }
}

struct Particles {
    kinds: Vec<usize>,
    rsq: Vec<f64>,
}

fn particles(n_kinds: usize) -> Particles {
    let mut rng = StdRng::seed_from_u64(210);
    Particles {
        kinds: (0..N_PARTICLES)
            .map(|_| rng.gen_range(0..n_kinds))
            .collect(),
        rsq: (0..N_PARTICLES)
            .map(|_| rng.gen_range(3.0..CUTOFF).powi(2))
            .collect(),
    }
}

fn spline(i: usize, j: usize, n_points: usize) -> SplinedPotential {
    let sigma = 0.5 * (3.0 + 0.1 * i as f64 + 3.0 + 0.1 * j as f64);
    let config = SplineConfig {
        n_points,
        ..Default::default()
    };
    SplinedPotential::with_cutoff(&LennardJones::new(0.8, sigma), CUTOFF, config)
        .expect("valid spline")
}

/// Index math alone: cells are plain numbers.
#[inline(never)]
fn index_only(table: &impl PairTable<f64>, p: &Particles) -> f64 {
    let mut sum = 0.0;
    for w in p.kinds.windows(2) {
        // SAFETY: kinds < n_kinds = order.
        sum += unsafe { *table.at(w[0], w[1]) };
    }
    sum
}

/// Consecutive particles as pairs: kinds change on both sides every step.
#[inline(never)]
fn random_pairs(table: &impl PairTable<SplinedPotential>, p: &Particles) -> f64 {
    let mut sum = 0.0;
    for (k, w) in p.kinds.windows(2).enumerate() {
        // SAFETY: kinds < n_kinds = order.
        sum += unsafe { table.at(w[0], w[1]) }.isotropic_twobody_energy(p.rsq[k]);
    }
    sum
}

/// The hot loop's pattern (`PairProbe::energy_with`): fixed `kind_i`, sweep all `j`.
#[inline(never)]
fn probe_sweep(table: &impl PairTable<SplinedPotential>, p: &Particles, kind_i: usize) -> f64 {
    let mut sum = 0.0;
    for (&kj, &rsq) in p.kinds.iter().zip(&p.rsq) {
        // SAFETY: kinds < n_kinds = order.
        sum += unsafe { table.at(kind_i, kj) }.isotropic_twobody_energy(rsq);
    }
    sum
}

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("index_only");
    for n_kinds in [8, 33] {
        let p = particles(n_kinds);
        let square = SquareMatrix::from_fn(n_kinds, |i, j| (i.min(j) * 100 + i.max(j)) as f64);
        let symmetric = SymmetricMatrix::from_fn(n_kinds, |i, j| (i * 100 + j) as f64);
        assert_eq!(index_only(&square, &p), index_only(&symmetric, &p));
        group.bench_with_input(BenchmarkId::new("square", n_kinds), &p, |b, p| {
            b.iter(|| index_only(black_box(&square), p))
        });
        group.bench_with_input(BenchmarkId::new("symmetric", n_kinds), &p, |b, p| {
            b.iter(|| index_only(black_box(&symmetric), p))
        });
    }
    group.finish();

    for n_points in [2000, 20_000] {
        let n_kinds = 33;
        let p = particles(n_kinds);
        let symmetric = SymmetricMatrix::from_fn(n_kinds, |i, j| spline(i, j, n_points));
        let square = SquareMatrix::from_fn(n_kinds, |i, j| symmetric[(i, j)].clone());
        assert_eq!(random_pairs(&square, &p), random_pairs(&symmetric, &p));

        let mut group = c.benchmark_group(format!("spline_{n_points}pts"));
        spline_cases(&mut group, "square", &square, &p);
        spline_cases(&mut group, "symmetric", &symmetric, &p);
        group.finish();
    }
}

fn spline_cases(
    group: &mut BenchmarkGroup<'_, WallTime>,
    layout: &str,
    table: &impl PairTable<SplinedPotential>,
    p: &Particles,
) {
    let n_kinds = p.kinds.iter().max().map_or(0, |k| k + 1);
    group.bench_function(
        BenchmarkId::new(format!("random_pairs/{layout}"), n_kinds),
        |b| b.iter(|| random_pairs(black_box(table), p)),
    );
    group.bench_function(
        BenchmarkId::new(format!("probe_sweep/{layout}"), n_kinds),
        |b| {
            b.iter(|| {
                (0..n_kinds)
                    .map(|ki| probe_sweep(black_box(table), p, ki))
                    .sum::<f64>()
            })
        },
    );
}

criterion_group!(benches, bench);
criterion_main!(benches);
