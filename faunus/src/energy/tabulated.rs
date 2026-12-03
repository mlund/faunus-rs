//! Tabulated rigid-body energy from pre-computed icosphere tables.
//!
//! Supports both 6D molecule-molecule tables ([`icotable::Table6DFlat`],
//! [`icotable::Table6DAdaptive`]) and 3D molecule-atom tables
//! ([`icotable::Table3DAdaptive`]) produced by Duello.

use super::group_pair_cache::{GroupPairCache, GroupPairs, PairFn};
use super::stateful::{derived_energy, StatefulEnergy};
use crate::cell::BoundaryConditions;
use crate::ObserveContext;
use crate::{Change, GroupChange};
use anyhow::Context as _;
use icotable::lookup::{Lookup3D, Lookup6D, TabulatedInteraction};
use icotable::{f16, PointGroup, Table3DAdaptive, Table6DAdaptive, Table6DFlat, Twist, Vector3};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::Arc;

/// The two 6D table formats (flat is legacy, adaptive is current) behind a single
/// [`Lookup6D`] type, so the energy code is agnostic to the storage format.
#[derive(Clone, Debug)]
enum Table6D {
    Flat(Table6DFlat<f16>),
    Adaptive(Table6DAdaptive<f32>),
}

impl TabulatedInteraction for Table6D {
    fn r_range(&self) -> (f64, f64) {
        match self {
            Self::Flat(t) => t.r_range(),
            Self::Adaptive(t) => t.r_range(),
        }
    }
    fn metadata(&self) -> Option<&icotable::TableMetadata> {
        match self {
            Self::Flat(t) => t.metadata(),
            Self::Adaptive(t) => t.metadata(),
        }
    }
}

impl Lookup6D for Table6D {
    fn interpolate(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> icotable::lookup::Interpolated {
        match self {
            Self::Flat(t) => t.interpolate(r, omega, dir_a, dir_b, beta),
            Self::Adaptive(t) => t.interpolate(r, omega, dir_a, dir_b, beta),
        }
    }
}

impl Table6D {
    /// Validate the table's stored metadata (delegates to the active format).
    fn validate_metadata(&self) -> anyhow::Result<()> {
        match self {
            Self::Flat(t) => t.validate_metadata(),
            Self::Adaptive(t) => t.validate_metadata(),
        }
    }

    /// Identical molecules are exchange symmetric whatever the file says, so
    /// [`Lookup6D::pair_energy`] combines both lookup orders. A table already
    /// exchange symmetric keeps its point group: a HalfTurn table's
    /// coordinates differ from the legacy twist's, so relabelling it would
    /// read the wrong entries.
    fn mark_exchange(&mut self) {
        let metadata = match self {
            Self::Flat(t) => &mut t.metadata,
            Self::Adaptive(t) => &mut t.metadata,
        };
        let point_group = &mut metadata.get_or_insert_with(Default::default).point_group;
        if !point_group.is_exchange() {
            *point_group = PointGroup::Exchange;
        }
    }

    /// One-line summary for logging.
    fn summary(&self) -> String {
        match self {
            Self::Flat(t) => format!(
                "{} R-bins, {} omega-bins, {} vertices (flat 6D)",
                t.n_r, t.n_omega, t.n_vertices
            ),
            Self::Adaptive(t) => format!(
                "{} R-bins, {} omega-bins, {} levels (adaptive 6D)",
                t.n_r,
                t.n_omega,
                t.levels.len()
            ),
        }
    }
}

/// A loaded table, split by dimensionality (6D molecule-molecule vs 3D molecule-atom).
#[derive(Clone, Debug)]
enum TableKind {
    SixD(Table6D),
    ThreeD(Table3DAdaptive<f32>),
}

impl TabulatedInteraction for TableKind {
    fn r_range(&self) -> (f64, f64) {
        match self {
            Self::SixD(t) => t.r_range(),
            Self::ThreeD(t) => t.r_range(),
        }
    }
    fn metadata(&self) -> Option<&icotable::TableMetadata> {
        match self {
            Self::SixD(t) => t.metadata(),
            Self::ThreeD(t) => t.metadata(),
        }
    }
}

impl TableKind {
    /// Load a 6D table file, trying adaptive first since it's the current Duello output format;
    /// flat is legacy and only attempted as fallback.
    fn load_6d(path: &std::path::Path) -> anyhow::Result<Self> {
        match Table6DAdaptive::<f32>::load(path) {
            Ok(t) => Ok(Self::SixD(Table6D::Adaptive(t))),
            Err(_) => Ok(Self::SixD(Table6D::Flat(Table6DFlat::<f16>::load(path)?))),
        }
    }

    /// Load a 3D adaptive table file.
    fn load_3d(path: &std::path::Path) -> anyhow::Result<Self> {
        Ok(Self::ThreeD(Table3DAdaptive::<f32>::load(path)?))
    }

    fn validate_metadata(&self) -> anyhow::Result<()> {
        match self {
            Self::SixD(t) => t.validate_metadata(),
            Self::ThreeD(t) => t.validate_metadata(),
        }
    }

    /// Temperature (K) used when generating the table, if stored in metadata.
    fn generation_temperature(&self) -> Option<f64> {
        self.metadata().and_then(|m| m.temperature)
    }

    fn point_group(&self) -> &PointGroup {
        self.metadata()
            .map_or(&PointGroup::Asymmetric, |m| &m.point_group)
    }

    /// Summary string for logging.
    fn summary(&self) -> String {
        match self {
            Self::SixD(t) => t.summary(),
            Self::ThreeD(t) => {
                format!("{} R-bins, {} levels (adaptive 3D)", t.n_r, t.levels.len())
            }
        }
    }
}

/// A single molecule-pair table entry.
#[derive(Clone)]
pub(crate) struct Entry {
    mol_id_a: usize,
    mol_id_b: usize,
    /// Shared via `Arc` so cloning (e.g. VirtualTranslate) is O(1).
    table: Arc<TableKind>,
    /// User opted into one lookup order for a legacy homo-dimer table.
    single_lookup: bool,
    /// Both lookup orders are combined, so their mismatch is worth tracking.
    two_lookups: bool,
}

/// Tabulated molecule-molecule and molecule-atom energy term.
///
/// Uses pre-computed energy tables for rigid-body pairs:
/// - **6D tables**: (R, ω, θ₁φ₁, θ₂φ₂) for two rigid molecules
/// - **3D tables**: (R, θ, φ) for a rigid molecule and an atomic group
///
/// Covered molecule-type pairs are automatically excluded from the nonbonded
/// energy term to prevent double-counting.
///
/// Angular interpolation uses Boltzmann-weighted barycentric averaging to
/// avoid Jensen's inequality bias at repulsive contacts.
#[derive(Clone)]
pub struct TabulatedEnergy {
    entries: Vec<Entry>,
    /// Inverse thermal energy 1/kT in mol/kJ for Boltzmann-weighted interpolation.
    inv_thermal_energy: f64,
    cache: GroupPairCache,
    /// Tracks |exp(-βU_fwd) - exp(-βU_rev)| for 6D self-interaction lookups.
    /// Only accumulated when double-lookup is active.
    /// `Cell` because `pair_energy` takes `&self`, as the cache evaluates it during reads.
    swap_stats: Cell<(usize, f64, f64)>,
}

impl std::fmt::Debug for TabulatedEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TabulatedEnergy")
            .field("n_entries", &self.entries.len())
            .finish()
    }
}

/// Builder entry for a 6D rigid molecule-molecule table.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Tabulated6DEntryBuilder {
    pub molecules: [String; 2],
    pub file: PathBuf,
    /// Skip the second (swapped) lookup for this legacy homo-dimer table.
    /// Halves per-pair cost at the expense of a small energy drift
    /// from interpolation asymmetry. Ignored for HalfTurn tables, which
    /// take one lookup anyway.
    #[serde(default)]
    pub single_lookup: bool,
}

/// Builder entry for a 3D rigid molecule-atom table.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Tabulated3DEntryBuilder {
    /// `[rigid_molecule, atom_molecule]` — order matters: the first molecule
    /// must be the rigid body whose orientation is used for the lookup.
    pub molecules: [String; 2],
    pub file: PathBuf,
}

/// Deserializable builder for 6D table entries.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(transparent)]
pub struct Tabulated6DBuilder(pub Vec<Tabulated6DEntryBuilder>);

/// Deserializable builder for 3D table entries.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(transparent)]
pub struct Tabulated3DBuilder(pub Vec<Tabulated3DEntryBuilder>);

/// Resolve a molecule name to its type index.
fn resolve_molecule(
    topology: &crate::topology::Topology,
    name: &str,
    label: &str,
) -> anyhow::Result<usize> {
    topology
        .moleculekinds()
        .iter()
        .position(|m| m.name() == name)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Molecule '{}' in {} energy term does not exist",
                name,
                label
            )
        })
}

/// Adaptive tables classify repulsive slabs at the generation temperature. Running at a
/// lower temperature makes repulsive contacts more significant, so the classification
/// may discard angular detail that matters for correct Metropolis acceptance.
fn warn_temperature_mismatch(table: &TableKind, file: &std::path::Path, inv_thermal_energy: f64) {
    if let Some(table_temp) = table.generation_temperature() {
        let sim_temp = 1.0 / (inv_thermal_energy * crate::R_IN_KJ_PER_MOL);
        if sim_temp < table_temp * 0.95 {
            log::warn!(
                "Table '{}' was generated at {:.1} K but simulation runs at {:.1} K. \
                 Repulsive slab classification may be too aggressive at lower temperature.",
                file.display(),
                table_temp,
                sim_temp,
            );
        }
    }
}

impl Tabulated6DBuilder {
    pub(crate) fn build_entries(
        &self,
        topology: &crate::topology::Topology,
        inv_thermal_energy: f64,
    ) -> anyhow::Result<Vec<Entry>> {
        self.0
            .iter()
            .map(|eb| {
                let mol_id_a = resolve_molecule(topology, &eb.molecules[0], "tabulated6d")?;
                let mol_id_b = resolve_molecule(topology, &eb.molecules[1], "tabulated6d")?;
                let mut table = TableKind::load_6d(&eb.file)
                    .with_context(|| format!("Failed to load 6D table '{}'", eb.file.display()))?;
                if let (TableKind::SixD(t), true) = (&mut table, mol_id_a == mol_id_b) {
                    t.mark_exchange();
                }
                table
                    .validate_metadata()
                    .with_context(|| format!("Invalid table '{}'", eb.file.display()))?;
                warn_temperature_mismatch(&table, &eb.file, inv_thermal_energy);
                let sym_info = match table.point_group() {
                    PointGroup::Exchange => ", exchange-symmetric",
                    PointGroup::ExchangeHalfTurn => ", exchange-symmetric (half-turn)",
                    PointGroup::Asymmetric => "",
                };
                log::info!(
                    "Loaded 6D table for ({}, {}): {}{}",
                    &eb.molecules[0],
                    &eb.molecules[1],
                    table.summary(),
                    sym_info,
                );
                // A HalfTurn table's pair energy is one lookup already.
                let legacy_exchange =
                    mol_id_a == mol_id_b && table.point_group().twist() == Twist::Legacy;
                if eb.single_lookup && !legacy_exchange {
                    log::info!(
                        "  single_lookup ignored for ({}, {}): only legacy homo-dimer tables take two lookups",
                        eb.molecules[0], eb.molecules[1],
                    );
                }
                let single_lookup = eb.single_lookup && legacy_exchange;
                if single_lookup {
                    log::info!(
                        "  Single-lookup enabled for ({}, {}): ~2x faster, small energy drift expected",
                        &eb.molecules[0], &eb.molecules[1],
                    );
                }
                Ok(Entry {
                    mol_id_a,
                    mol_id_b,
                    single_lookup,
                    two_lookups: legacy_exchange && !single_lookup,
                    table: Arc::new(table),
                })
            })
            .collect()
    }
}

impl Tabulated3DBuilder {
    pub(crate) fn build_entries(
        &self,
        topology: &crate::topology::Topology,
        inv_thermal_energy: f64,
    ) -> anyhow::Result<Vec<Entry>> {
        self.0
            .iter()
            .map(|eb| {
                let mol_id_a = resolve_molecule(topology, &eb.molecules[0], "tabulated3d")?;
                let mol_id_b = resolve_molecule(topology, &eb.molecules[1], "tabulated3d")?;
                let table = TableKind::load_3d(&eb.file)
                    .with_context(|| format!("Failed to load 3D table '{}'", eb.file.display()))?;
                table
                    .validate_metadata()
                    .with_context(|| format!("Invalid table '{}'", eb.file.display()))?;
                warn_temperature_mismatch(&table, &eb.file, inv_thermal_energy);
                log::info!(
                    "Loaded 3D table for ({}, {}): {}",
                    &eb.molecules[0],
                    &eb.molecules[1],
                    table.summary(),
                );
                Ok(Entry {
                    mol_id_a,
                    mol_id_b,
                    single_lookup: false,
                    two_lookups: false,
                    table: Arc::new(table),
                })
            })
            .collect()
    }
}

impl TabulatedEnergy {
    /// Build from combined 6D and 3D entry lists.
    pub(crate) fn new(entries: Vec<Entry>, inv_thermal_energy: f64) -> Self {
        log::info!(
            "TabulatedEnergy: {} entries, inv_thermal_energy = {:.6} mol/kJ (kT = {:.4} kJ/mol)",
            entries.len(),
            inv_thermal_energy,
            1.0 / inv_thermal_energy
        );
        Self {
            entries,
            inv_thermal_energy,
            cache: GroupPairCache::default(),
            swap_stats: Cell::new((0, 0.0, 0.0)),
        }
    }

    /// Molecule-type index pairs covered by this term.
    pub(crate) fn molecule_pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.entries.iter().map(|e| (e.mol_id_a, e.mol_id_b))
    }

    /// Find the table entry for a pair of molecule IDs.
    /// Order-independent: returns `swapped=true` when the caller's pair is reversed
    /// relative to the table's `(mol_id_a, mol_id_b)` ordering.
    fn find_entry(&self, mol_a: usize, mol_b: usize) -> Option<(&Entry, bool)> {
        self.entries.iter().find_map(|e| {
            if e.mol_id_a == mol_a && e.mol_id_b == mol_b {
                Some((e, false))
            } else if e.mol_id_a == mol_b && e.mol_id_b == mol_a {
                Some((e, true))
            } else {
                None
            }
        })
    }

    /// Energy between two groups via table lookup.
    ///
    /// For 6D self-interaction tables (mol_a == mol_b), both A/B perspectives
    /// are combined by default (see [`Lookup6D::pair_energy`]), because
    /// `inverse_orient` maps the swapped pair to different angular grid points.
    ///
    /// For 3D tables, only one perspective is used (molecule→atom direction
    /// in the molecule's body frame).
    fn pair_energy(&self, context: &impl ObserveContext, gi: usize, gj: usize) -> f64 {
        let groups = context.groups();
        let ga = &groups[gi];
        let gb = &groups[gj];

        let Some((entry, swapped)) = self.find_entry(ga.molecule().get(), gb.molecule().get())
        else {
            return 0.0;
        };

        let (Some(com_a), Some(com_b)) = (ga.mass_center(), gb.mass_center()) else {
            return 0.0;
        };

        // The tables' own pair_energy puts a wall below and the tail beyond their range.
        let sep = context.cell().distance(com_a, com_b);
        match &*entry.table {
            TableKind::SixD(table) => self.pair_energy_6d(entry, table, swapped, &sep, ga, gb),
            TableKind::ThreeD(table) => self.pair_energy_3d(table, swapped, &sep, ga, gb),
        }
    }

    /// 3D lookup: rigid molecule orientation + separation direction.
    fn pair_energy_3d(
        &self,
        table: &Table3DAdaptive<f32>,
        swapped: bool,
        sep: &crate::Point,
        ga: &crate::group::Group,
        gb: &crate::group::Group,
    ) -> f64 {
        // mol_id_a is always the rigid molecule; when swapped, flip the
        // separation so it points molecule→atom in the correct direction.
        let (rigid_group, sign) = if swapped { (gb, -1.0) } else { (ga, 1.0) };
        table
            .pair_energy(&(sep * sign), rigid_group.quaternion(), self.inv_thermal_energy)
            .energy
    }

    /// 6D lookup: two rigid molecule orientations + separation.
    // `table` is pre-matched from `entry` by the caller to avoid re-dispatching.
    fn pair_energy_6d(
        &self,
        entry: &Entry,
        table: &Table6D,
        swapped: bool,
        sep: &crate::Point,
        ga: &crate::group::Group,
        gb: &crate::group::Group,
    ) -> f64 {
        // Reorder quaternions and negate separation so that the lookup
        // always sees the table's canonical (mol_a, mol_b) ordering.
        let (q_a, q_b, oriented_sep) = if swapped {
            (gb.quaternion(), ga.quaternion(), -sep)
        } else {
            (ga.quaternion(), gb.quaternion(), *sep)
        };

        let beta = self.inv_thermal_energy;
        if entry.single_lookup {
            let (r, omega, dir_a, dir_b) = icotable::inverse_orient(&oriented_sep, q_a, q_b);
            return table.lookup(r, omega, &dir_a, &dir_b, Some(beta));
        }
        let pair = table.pair_energy(&oriented_sep, q_a, q_b, beta);
        if entry.two_lookups {
            self.welford_update(pair.order_mismatch);
        }
        pair.energy
    }

    fn cached_pairs<'a>(&'a self, context: &'a impl ObserveContext) -> impl GroupPairs + 'a {
        PairFn {
            n_groups: context.groups().len(),
            pair: move |i: usize, j: usize| self.pair_energy(context, i, j),
        }
    }

    /// Welford online update of (count, mean, M2) statistics.
    fn welford_update(&self, value: f64) {
        let (n, mean, m2) = self.swap_stats.get();
        let n = n + 1;
        let delta = value - mean;
        let new_mean = mean + delta / n as f64;
        let new_m2 = m2 + delta * (value - new_mean);
        self.swap_stats.set((n, new_mean, new_m2));
    }

    pub(crate) fn to_yaml(&self) -> yaml_serde::Value {
        let (n, mean, m2) = self.swap_stats.get();
        let stddev = if n > 1 { (m2 / n as f64).sqrt() } else { 0.0 };
        yaml_map! {
            "boltzmann_swap_asymmetry_samples" => (n as u64),
            "boltzmann_swap_asymmetry_mean" => mean,
            "boltzmann_swap_asymmetry_stddev" => stddev,
        }
    }
}

impl super::EnergyChange for TabulatedEnergy {
    fn energy(&self, context: &impl ObserveContext, change: &Change) -> f64 {
        derived_energy(self, context, change)
    }
}

impl StatefulEnergy for TabulatedEnergy {
    fn total_energy(&self, context: &impl ObserveContext) -> f64 {
        let n = context.groups().len();
        let mut sum = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                sum += self.pair_energy(context, i, j);
            }
        }
        sum
    }

    fn partial_energy(&self, context: &impl ObserveContext, change: &Change) -> f64 {
        match change {
            Change::None => 0.0,
            Change::Everything | Change::Volume(_, _) => self.total_energy(context),
            Change::SingleGroup(gi, GroupChange::RigidBody) => {
                self.cache.group_energy(*gi, &self.cached_pairs(context))
            }
            Change::SingleGroup(gi, _) => {
                let n = context.groups().len();
                (0..n)
                    .filter(|j| j != gi)
                    .map(|j| self.pair_energy(context, *gi, j))
                    .sum()
            }
            Change::Groups(group_changes) => {
                let n = context.groups().len();
                let changed: Vec<usize> = group_changes.iter().map(|(gi, _)| *gi).collect();
                let mut sum = 0.0;
                for &gi in &changed {
                    for j in 0..n {
                        if !changed.contains(&j) && j != gi {
                            sum += self.pair_energy(context, gi, j);
                        }
                    }
                }
                for (idx_a, &gi) in changed.iter().enumerate() {
                    for &gj in &changed[idx_a + 1..] {
                        sum += self.pair_energy(context, gi, gj);
                    }
                }
                sum
            }
        }
    }

    fn refresh(&mut self, context: &impl ObserveContext, change: &Change) -> anyhow::Result<()> {
        self.cache.refresh(change, &self.cached_pairs(context));
        Ok(())
    }

    fn save_backup(&mut self, context: &impl ObserveContext, change: &Change) {
        self.cache.save_backup(change, &self.cached_pairs(context));
    }

    fn undo(&mut self) {
        self.cache.undo();
    }

    fn discard_backup(&mut self) {
        self.cache.discard_backup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icotable::{AdaptiveBuilder, TableMetadata};

    fn table(point_group: PointGroup) -> Table6D {
        let step = std::f64::consts::TAU / 4.0;
        let mut builder = AdaptiveBuilder::new(5.0, 6.0, 1.0, step, 0, 0.0, 1.0);
        for ri in 0..builder.n_r() {
            let n = builder.current_n_vertices();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &vec![0.5; n * n]);
            }
            builder.finish_r_slice(ri);
        }
        let mut t = builder.build();
        t.metadata = Some(TableMetadata {
            point_group,
            ..Default::default()
        });
        Table6D::Adaptive(t)
    }

    /// HalfTurn tables store other coordinates than the legacy twist, so
    /// marking a homo-dimer must not relabel them as legacy `Exchange`.
    #[test]
    fn mark_exchange_keeps_half_turn() {
        for (from, to) in [
            (PointGroup::Asymmetric, PointGroup::Exchange),
            (PointGroup::Exchange, PointGroup::Exchange),
            (PointGroup::ExchangeHalfTurn, PointGroup::ExchangeHalfTurn),
        ] {
            let mut t = table(from);
            t.mark_exchange();
            assert_eq!(t.metadata().unwrap().point_group, to);
        }
    }
}
