// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// SPDX-License-Identifier: Apache-2.0

//! AST and evaluator for the selection language.

use crate::group::Group;
use crate::topology::{AtomKind, Chain, IndexRange, MoleculeKind, Residue, Topology};

use super::constants::{
    ACIDIC_RESIDUES, AROMATIC_RESIDUES, BACKBONE_ATOMS, BASIC_RESIDUES, DNA_RESIDUES,
    HYDROPHOBIC_RESIDUES, POLAR_RESIDUES, PROTEIN_RESIDUES, RNA_RESIDUES,
};
use super::glob::GlobPattern;

/// Expression AST node for the selection language.
#[derive(Debug, Clone)]
pub(super) enum Expr {
    /// Match chain/segment identifier.
    Chain(Vec<GlobPattern>),
    /// Match residue name.
    Resname(Vec<GlobPattern>),
    /// Match residue number (inclusive ranges).
    Resid(Vec<(i32, i32)>),
    /// Match per-instance atom name (`MoleculeKind.atom_names`).
    Name(Vec<GlobPattern>),
    /// Match chemical element symbol (`AtomKind.element`).
    Element(Vec<GlobPattern>),
    /// Match force-field atom type name (`AtomKind.name`).
    Atomtype(Vec<GlobPattern>),
    /// Match atom kind id (inclusive ranges).
    Atomid(Vec<(i32, i32)>),
    /// Match absolute atom index (inclusive ranges).
    Index(Vec<(i32, i32)>),
    /// Match group index (inclusive ranges).
    Group(Vec<(i32, i32)>),
    /// Match molecule kind name (`MoleculeKind.name`).
    Molecule(Vec<GlobPattern>),
    /// Protein residues.
    Protein,
    /// Backbone atoms in protein residues.
    Backbone,
    /// Sidechain atoms in protein residues.
    Sidechain,
    /// Nucleic acid residues (DNA/RNA).
    Nucleic,
    /// Hydrophobic residues.
    Hydrophobic,
    /// Aromatic residues.
    Aromatic,
    /// Acidic (negatively charged) residues.
    Acidic,
    /// Basic (positively charged) residues.
    Basic,
    /// Polar (uncharged) residues.
    Polar,
    /// Charged residues (acidic or basic).
    Charged,
    /// Select all atoms.
    All,
    /// Select no atoms.
    None,
    /// Boolean AND.
    And(Box<Self>, Box<Self>),
    /// Boolean OR.
    Or(Box<Self>, Box<Self>),
    /// Boolean NOT.
    Not(Box<Self>),
}

impl Expr {
    /// Whether the outcome can change when an atom's kind changes, as a titration or speciation
    /// move does.
    ///
    /// A selection that cannot must never be re-resolved on a kind swap, or every energy
    /// evaluation during titration would pay for it. The residue-category keywords count as
    /// dependent because they fall back to the atom-type name whenever a model carries no residue
    /// records (see [`AtomContext::residue_or_atomtype_in`]).
    pub(super) fn depends_on_atom_kind(&self) -> bool {
        match self {
            // Read `atom_kind` directly.
            Self::Element(_) | Self::Atomtype(_) | Self::Atomid(_) => true,
            // Read the residue name, falling back to the atom-type name in residue-less models.
            Self::Protein
            | Self::Nucleic
            | Self::Hydrophobic
            | Self::Aromatic
            | Self::Acidic
            | Self::Basic
            | Self::Polar
            | Self::Charged => true,
            // Read only the molecule template: its residues, chains, and atom names. `name` is an
            // atom's template name, not its kind, and `backbone`/`sidechain` derive from the
            // residue plus that name — none of which a kind swap can change.
            Self::Chain(_)
            | Self::Resname(_)
            | Self::Resid(_)
            | Self::Name(_)
            | Self::Backbone
            | Self::Sidechain
            | Self::Index(_)
            | Self::Group(_)
            | Self::Molecule(_)
            | Self::All
            | Self::None => false,
            Self::And(a, b) | Self::Or(a, b) => {
                a.depends_on_atom_kind() || b.depends_on_atom_kind()
            }
            Self::Not(inner) => inner.depends_on_atom_kind(),
        }
    }
}

/// Per-atom context gathered during evaluation.
struct AtomContext<'a> {
    abs_idx: usize,
    group_index: usize,
    atom_kind: &'a AtomKind,
    atom_name: Option<&'a str>,
    residue: Option<&'a Residue>,
    chain: Option<&'a Chain>,
    mol_kind: &'a MoleculeKind,
}

impl<'a> AtomContext<'a> {
    /// Build context for an atom at `abs_idx` within `group`.
    ///
    /// `atom_kind_index` indexes `topology.atomkinds()` and is the atom's *current* kind, which a
    /// titration or speciation swap can move away from the molecule template's.
    fn new(
        abs_idx: usize,
        group: &Group,
        mol_kind: &'a MoleculeKind,
        topology: &'a Topology,
        atom_kind_index: crate::group::AtomKindId,
    ) -> Self {
        let rel_idx = abs_idx - group.start();
        let topo_rel = mol_kind.topology_index(rel_idx);
        let atom_kind = topology.atomkind(atom_kind_index);
        let atom_name = mol_kind
            .atom_names()
            .get(topo_rel)
            .and_then(|n| n.as_deref());
        let residue = mol_kind
            .residues()
            .iter()
            .find(|r| r.range().contains(&topo_rel));
        let chain = mol_kind
            .chains()
            .iter()
            .find(|c| c.range().contains(&topo_rel));
        Self {
            abs_idx,
            group_index: group.index(),
            atom_kind,
            atom_name,
            residue,
            chain,
            mol_kind,
        }
    }

    /// Check if the residue name (or atom type as fallback) is in the given list.
    /// Allows coarse-grained models without residue info to use residue-category keywords.
    fn residue_or_atomtype_in(&self, names: &[&str]) -> bool {
        self.residue.map_or_else(
            || names.contains(&self.atom_kind.name()),
            |r| names.contains(&r.name()),
        )
    }
}

/// Check if `value` falls within any of the inclusive `(lo, hi)` ranges.
fn in_ranges(value: usize, ranges: &[(i32, i32)]) -> bool {
    let v = value as i32;
    ranges.iter().any(|(lo, hi)| v >= *lo && v <= *hi)
}

impl Expr {
    /// Evaluate whether a single atom matches this expression.
    fn matches(&self, ctx: &AtomContext) -> bool {
        match self {
            Self::Chain(patterns) => ctx
                .chain
                .is_some_and(|c| patterns.iter().any(|p| p.matches(c.name()))),
            Self::Resname(patterns) => ctx
                .residue
                .is_some_and(|r| patterns.iter().any(|p| p.matches(r.name()))),
            Self::Resid(ranges) => ctx
                .residue
                .is_some_and(|r| r.number().is_some_and(|n| in_ranges(n, ranges))),
            Self::Name(patterns) => ctx
                .atom_name
                .is_some_and(|name| patterns.iter().any(|p| p.matches(name))),
            Self::Element(_) | Self::Atomtype(_) | Self::Atomid(_) => {
                self.matches_kind(ctx.atom_kind)
            }
            Self::Index(ranges) => in_ranges(ctx.abs_idx, ranges),
            Self::Group(ranges) => in_ranges(ctx.group_index, ranges),
            Self::Molecule(patterns) => patterns.iter().any(|p| p.matches(ctx.mol_kind.name())),
            Self::Backbone => ctx.residue.is_some_and(|r| {
                PROTEIN_RESIDUES.contains(&r.name())
                    && ctx
                        .atom_name
                        .is_some_and(|name| BACKBONE_ATOMS.contains(&name))
            }),
            Self::Sidechain => ctx.residue.is_some_and(|r| {
                PROTEIN_RESIDUES.contains(&r.name())
                    && ctx
                        .atom_name
                        .is_none_or(|name| !BACKBONE_ATOMS.contains(&name))
            }),
            Self::Protein
            | Self::Nucleic
            | Self::Hydrophobic
            | Self::Aromatic
            | Self::Acidic
            | Self::Basic
            | Self::Polar
            | Self::Charged => self
                .category_lists()
                .iter()
                .any(|names| ctx.residue_or_atomtype_in(names)),
            Self::All => true,
            Self::None => false,
            Self::And(a, b) => a.matches(ctx) && b.matches(ctx),
            Self::Or(a, b) => a.matches(ctx) || b.matches(ctx),
            Self::Not(a) => !a.matches(ctx),
        }
    }
}

impl Expr {
    /// Residue names a residue-category keyword matches; empty for any other
    /// keyword. One table, so atom and kind evaluation can't disagree.
    fn category_lists(&self) -> &'static [&'static [&'static str]] {
        match self {
            Self::Protein => &[PROTEIN_RESIDUES],
            Self::Nucleic => &[DNA_RESIDUES, RNA_RESIDUES],
            Self::Hydrophobic => &[HYDROPHOBIC_RESIDUES],
            Self::Aromatic => &[AROMATIC_RESIDUES],
            Self::Acidic => &[ACIDIC_RESIDUES],
            Self::Basic => &[BASIC_RESIDUES],
            Self::Polar => &[POLAR_RESIDUES],
            Self::Charged => &[ACIDIC_RESIDUES, BASIC_RESIDUES],
            _ => &[],
        }
    }

    /// The first keyword that needs per-instance context (residue, chain, atom
    /// name, index, group or molecule), which an atom kind alone can't answer.
    pub(super) fn instance_keyword(&self) -> Option<&'static str> {
        match self {
            Self::Chain(_) => Some("chain"),
            Self::Resname(_) => Some("resname"),
            Self::Resid(_) => Some("resid"),
            Self::Name(_) => Some("name"),
            Self::Index(_) => Some("index"),
            Self::Group(_) => Some("group"),
            Self::Molecule(_) => Some("molecule"),
            Self::Backbone => Some("backbone"),
            Self::Sidechain => Some("sidechain"),
            Self::And(a, b) | Self::Or(a, b) => {
                a.instance_keyword().or_else(|| b.instance_keyword())
            }
            Self::Not(a) => a.instance_keyword(),
            // Exhaustive, so a new keyword must be classified here.
            Self::Element(_)
            | Self::Atomtype(_)
            | Self::Atomid(_)
            | Self::Protein
            | Self::Nucleic
            | Self::Hydrophobic
            | Self::Aromatic
            | Self::Acidic
            | Self::Basic
            | Self::Polar
            | Self::Charged
            | Self::All
            | Self::None => None,
        }
    }

    /// Evaluate against an atom kind alone; residue categories match its
    /// name, as for a model without residue records. Callers first reject
    /// [`instance_keyword`](Self::instance_keyword)s, which read as false here.
    pub(super) fn matches_kind(&self, kind: &AtomKind) -> bool {
        match self {
            Self::Element(patterns) => kind
                .element()
                .is_some_and(|elem| patterns.iter().any(|p| p.matches(elem))),
            Self::Atomtype(patterns) => patterns.iter().any(|p| p.matches(kind.name())),
            Self::Atomid(ranges) => in_ranges(kind.id(), ranges),
            Self::All => true,
            Self::And(a, b) => a.matches_kind(kind) && b.matches_kind(kind),
            Self::Or(a, b) => a.matches_kind(kind) || b.matches_kind(kind),
            Self::Not(a) => !a.matches_kind(kind),
            other => other
                .category_lists()
                .iter()
                .any(|names| names.contains(&kind.name())),
        }
    }
}

/// Whether the active atom `abs_idx` of `group` matches.
pub(super) fn atom_matches(
    expr: &Expr,
    topology: &Topology,
    group: &Group,
    abs_idx: usize,
    get_atom_kind: &dyn Fn(usize) -> crate::group::AtomKindId,
) -> bool {
    let mol_kind = topology.moleculekind(group.molecule());
    expr.matches(&AtomContext::new(
        abs_idx,
        group,
        mol_kind,
        topology,
        get_atom_kind(abs_idx),
    ))
}

/// Whether any active atom of `group` matches.
pub(super) fn group_matches(
    expr: &Expr,
    topology: &Topology,
    group: &Group,
    get_atom_kind: &dyn Fn(usize) -> crate::group::AtomKindId,
) -> bool {
    group
        .iter_active()
        .any(|abs_idx| atom_matches(expr, topology, group, abs_idx, get_atom_kind))
}

/// Resolve an expression to absolute particle indices (sorted, deduplicated).
pub(super) fn resolve_atoms(
    expr: &Expr,
    topology: &Topology,
    groups: &[Group],
    get_atom_kind: &dyn Fn(usize) -> crate::group::AtomKindId,
) -> Vec<usize> {
    let mut result: Vec<usize> = groups
        .iter()
        .flat_map(|group| {
            group
                .iter_active()
                .filter(|&abs_idx| atom_matches(expr, topology, group, abs_idx, get_atom_kind))
        })
        .collect();

    result.sort_unstable();
    result.dedup();
    result
}

/// Resolve an expression to group indices where ANY active atom matches.
pub(super) fn resolve_groups(
    expr: &Expr,
    topology: &Topology,
    groups: &[Group],
    get_atom_kind: &dyn Fn(usize) -> crate::group::AtomKindId,
) -> Vec<usize> {
    groups
        .iter()
        .enumerate()
        .filter(|(_, group)| group_matches(expr, topology, group, get_atom_kind))
        .map(|(idx, _)| idx)
        .collect()
}
