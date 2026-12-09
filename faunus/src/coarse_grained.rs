// Copyright 2023 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// You may obtain a copy of the license at
//
//     http://www.apache.org/licenses/license-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// See the license for the specific language governing permissions and
// limitations under the license.

//! Coarse-grained proteins from [`cgkitten`], as faunus atom kinds and pair potentials.
//!
//! The model is converted directly, so no YAML lies between cgkitten and faunus;
//! [`CoarseGrained::to_yaml`] writes one for files and archives.

use crate::energy::builder::{DirectOrMixing, MixingParams, PairInteraction, PairPotentialBuilder};
use crate::energy::NonbondedMatrix;
use crate::topology::{AtomKindBuilder, Hydrophobicity, Topology};
use cgkitten::model::{CgModel, MixedDefault, PairPotential};
use serde::Serialize;

/// Atom kinds and short-range pair potentials of a coarse-grained system.
#[derive(Clone, Debug)]
pub struct CoarseGrained {
    topology: Topology,
    nonbonded: PairPotentialBuilder,
}

impl TryFrom<&CgModel> for CoarseGrained {
    type Error = anyhow::Error;

    /// A pair with an explicit potential keeps the default Coulomb unless both kinds are
    /// neutral, so the written YAML merges with an input's electrostatics.
    ///
    /// # Errors
    /// If a charged pair's potential differs in type from the mixed default: keeping
    /// Coulomb would then also keep the default, and the pair would get both.
    fn try_from(model: &CgModel) -> anyhow::Result<Self> {
        Ok(Self {
            topology: atom_kinds(model)?,
            nonbonded: pair_potentials(model)?,
        })
    }
}

fn atom_kinds(model: &CgModel) -> anyhow::Result<Topology> {
    let mut topology = Topology::default();
    for kind in model.kinds() {
        let mut atom = AtomKindBuilder::default();
        atom.name(kind.name.as_str())
            .mass(kind.mass)
            .charge(kind.charge);
        if let Some(sigma) = kind.sigma {
            atom.sigma(sigma);
        }
        if let Some(epsilon) = kind.epsilon {
            atom.epsilon(epsilon);
        }
        if let Some(lambda) = kind.lambda {
            atom.hydrophobicity(Hydrophobicity::Lambda(lambda));
        }
        topology.add_atomkind(atom.build()?);
    }
    topology.finalize_atoms()?;
    Ok(topology)
}

fn pair_potentials(model: &CgModel) -> anyhow::Result<PairPotentialBuilder> {
    let mut nonbonded = PairPotentialBuilder::default();
    let Some(pairs) = model.pairs() else {
        return Ok(nonbonded);
    };
    if let Some(default) = pairs.mixed() {
        nonbonded.push_default(mixed_default(default)?);
    }
    for pair in pairs.overrides() {
        let (a, b) = model.names(pair);
        let (i, j) = pair.kinds();
        let neutral = [i, j]
            .iter()
            .all(|&k| model.kinds()[k].charge.abs() < f64::EPSILON);
        nonbonded.insert_short_range(a, b, explicit(pair.potential())?, neutral)?;
    }
    Ok(nonbonded)
}

fn mixed_default(default: &MixedDefault) -> anyhow::Result<PairInteraction> {
    let &MixedDefault::AshbaughHatch { mixing, cutoff } = default else {
        anyhow::bail!("unsupported mixed default {default:?}");
    };
    Ok(PairInteraction::AshbaughHatch(DirectOrMixing::Mixing(
        MixingParams::new(mixing, Some(cutoff)),
    )))
}

fn explicit(potential: &PairPotential) -> anyhow::Result<PairInteraction> {
    match potential {
        PairPotential::AshbaughHatch(p) => Ok(PairInteraction::AshbaughHatch(
            DirectOrMixing::Direct(p.clone()),
        )),
        PairPotential::KimHummer(p) => Ok(PairInteraction::KimHummer(DirectOrMixing::Direct(
            p.clone(),
        ))),
        other => anyhow::bail!("unsupported pair potential {other:?}"),
    }
}

impl CoarseGrained {
    /// Atom kinds only, finalized; no molecules or system.
    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Short-range pair potentials for `topology`'s atom kinds; Coulomb is the caller's.
    ///
    /// # Errors
    /// If a kind named by a pair is missing from `topology`, or a potential can't be built.
    pub fn nonbonded(&self, topology: &Topology) -> anyhow::Result<NonbondedMatrix> {
        NonbondedMatrix::new(&self.nonbonded, topology, None)
    }

    /// Atoms plus `system.energy` with the `!Nonbonded` term, at full precision; pairs
    /// are sorted so output is reproducible.
    ///
    /// For `include:` into an input whose default holds only Coulomb: charged pairs
    /// keep the default, so a short-range default of another type is a merge error.
    ///
    /// # Errors
    /// If serialization fails.
    pub fn to_yaml(&self) -> anyhow::Result<String> {
        #[derive(Serialize)]
        struct Document<'a> {
            atoms: &'a [crate::topology::AtomKind],
            #[serde(skip_serializing_if = "Option::is_none")]
            system: Option<System<'a>>,
        }
        #[derive(Serialize)]
        struct System<'a> {
            energy: [Term<'a>; 1],
        }
        #[derive(Serialize)]
        enum Term<'a> {
            Nonbonded(&'a PairPotentialBuilder),
        }
        let has_pairs = self.nonbonded != PairPotentialBuilder::default();
        let document = Document {
            atoms: self.topology.atomkinds(),
            system: has_pairs.then_some(System {
                energy: [Term::Nonbonded(&self.nonbonded)],
            }),
        };
        Ok(yaml_serde::to_string(&document)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::builder::HamiltonianBuilder;
    use cgkitten::forcefield::{self, HydrophobicScaling};
    use cgkitten::{assemble_system, Bead, BeadType, CgSystem};
    use interatomic::twobody::IsotropicTwobodyEnergy;

    /// Neutral and charged pairs, hydrophobic pairs, sites, an ion, a charged hydrophobic
    /// residue (TYR) and a residue no force field knows.
    fn beads(virtual_sites: bool) -> Vec<Bead> {
        let mut specs = vec![
            ("ALA", BeadType::Ntr, 0.62),
            ("ALA", BeadType::Residue, 0.0),
            ("LEU", BeadType::Residue, 0.0),
            ("PHE", BeadType::Residue, 0.0),
            ("LYS", BeadType::Titratable, 0.97),
            ("TYR", BeadType::Titratable, -0.12),
            ("GLU", BeadType::Titratable, -0.93),
            ("UNK", BeadType::Residue, 0.0),
            ("GLY", BeadType::Ctr, -0.88),
            ("ZN", BeadType::Ion, 2.0),
        ];
        if virtual_sites {
            specs.push(("ASP", BeadType::Residue, 0.0));
            specs.push(("ASP", BeadType::Virtual, -0.97));
        }
        specs
            .into_iter()
            .enumerate()
            .map(|(i, (res_name, bead_type, charge))| Bead {
                x: i as f64,
                y: 0.0,
                z: 0.0,
                charge,
                mass: 50.0 + i as f64,
                res_name: res_name.to_string(),
                chain_id: "A".to_string(),
                res_seq: i as i32 + 1,
                bead_type,
            })
            .collect()
    }

    const CASES: &[(&str, &str, bool)] = &[
        ("none", "none", false),
        ("calvados3", "none", false),
        ("calvados3", "lambda:1.2", false),
        ("calvados3", "epsilon:0.8", true),
        ("kh", "none", false),
        ("kh", "epsilon:0.9", true),
        ("pasquier", "none", false),
        ("pasquier", "epsilon:1.1", false),
    ];

    fn system(model: &str, scaling: &str, virtual_sites: bool) -> CgSystem {
        let scaling = match scaling {
            "none" => HydrophobicScaling::NoScale,
            s => s.parse().unwrap(),
        };
        let ff = forcefield::from_name(model, scaling).unwrap();
        let mut beads = beads(virtual_sites);
        if model == "calvados3" {
            // Mixing needs σ on every kind; neither route can build a kind CALVADOS lacks.
            beads.retain(|b| b.res_name != "UNK");
        }
        assemble_system(&[beads], ff.as_deref(), 0.05).unwrap()
    }

    /// cgkitten 0.7's YAML for a case, frozen when cgkitten stopped writing it.
    fn frozen_yaml(model: &str, scaling: &str, virtual_sites: bool) -> String {
        let name = format!("{model}_{}_{virtual_sites}.yaml", scaling.replace(':', "-"));
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/files/coarse_grained")
            .join(name);
        std::fs::read_to_string(path).unwrap()
    }

    // Invariant I6: the typed route gives the atom kinds and pair energies that parsing
    // cgkitten's YAML gives, up to that YAML's printed precision.
    #[test]
    fn typed_route_matches_yaml_route() {
        for &(model, scaling, virtual_sites) in CASES {
            let case = format!("{model} {scaling} {virtual_sites}");
            let cg = system(model, scaling, virtual_sites);
            let typed = CoarseGrained::try_from(&cg.model).unwrap();
            let frozen = frozen_yaml(model, scaling, virtual_sites);

            let mut parsed = Topology::from_str_partial(&frozen).unwrap();
            parsed.finalize_atoms().unwrap();
            let kinds = typed.topology().atomkinds();
            assert_eq!(kinds.len(), parsed.atomkinds().len(), "{case}");
            for (t, y) in kinds.iter().zip(parsed.atomkinds()) {
                assert_eq!(t.name(), y.name(), "{case}");
                // Printed with 4 and 2 decimals.
                approx::assert_abs_diff_eq!(t.charge(), y.charge(), epsilon = 5e-5);
                approx::assert_abs_diff_eq!(t.mass(), y.mass(), epsilon = 5e-3);
                assert_eq!(t.sigma(), y.sigma(), "{case} {}", t.name());
                assert_eq!(t.epsilon(), y.epsilon(), "{case} {}", t.name());
                assert_eq!(
                    t.hydrophobicity(),
                    y.hydrophobicity(),
                    "{case} {}",
                    t.name()
                );
            }
            if cg.model.pairs().is_none() {
                assert!(!typed.to_yaml().unwrap().contains("system"), "{case}");
                continue;
            }

            // As duello does: mixing needs ε on kinds the force field doesn't know.
            crate::topology::set_missing_epsilon(parsed.atomkinds_mut(), 2.479);
            let typed = typed.nonbonded(&parsed).unwrap();
            let yaml = NonbondedMatrix::from_str(&frozen, &parsed, None).unwrap();
            let (typed, yaml) = (typed.get_potentials(), yaml.get_potentials());
            let n = kinds.len();
            for i in 0..n {
                for j in i..n {
                    for r in (8..60).map(|k| f64::from(k) * 0.5) {
                        let (ut, uy) = (
                            typed[(i, j)].isotropic_twobody_energy(r * r),
                            yaml[(i, j)].isotropic_twobody_energy(r * r),
                        );
                        // Printed ε (and scaled λ) carry 4 decimals: ≤ 1e-3 relative.
                        assert!(
                            uy.abs() > 1e3
                                || approx::relative_eq!(
                                    ut,
                                    uy,
                                    epsilon = 1e-9,
                                    max_relative = 1e-3
                                ),
                            "{case} {}–{} r={r}: {ut} vs {uy}",
                            kinds[i].name(),
                            kinds[j].name()
                        );
                    }
                }
            }
        }
    }

    // Invariant I7: written YAML parses back to the same kinds and pair potentials.
    #[test]
    fn to_yaml_round_trips_exactly() {
        for &(model, scaling, virtual_sites) in CASES {
            let case = format!("{model} {scaling} {virtual_sites}");
            let typed =
                CoarseGrained::try_from(&system(model, scaling, virtual_sites).model).unwrap();
            let yaml = typed.to_yaml().unwrap();
            let parsed = Topology::from_str_partial(&yaml).unwrap();
            assert_eq!(
                typed.topology().atomkinds().len(),
                parsed.atomkinds().len(),
                "{case}"
            );
            for (t, y) in typed.topology().atomkinds().iter().zip(parsed.atomkinds()) {
                assert_eq!(
                    (t.name(), t.charge(), t.mass(), t.sigma(), t.epsilon()),
                    (y.name(), y.charge(), y.mass(), y.sigma(), y.epsilon()),
                    "{case}"
                );
                assert_eq!(t.hydrophobicity(), y.hydrophobicity(), "{case}");
            }
            if typed.nonbonded == PairPotentialBuilder::default() {
                continue;
            }
            let builder = HamiltonianBuilder::from_str(&yaml).unwrap();
            assert_eq!(builder.nonbonded(), Some(&typed.nonbonded), "{case}");
            assert_eq!(yaml, typed.to_yaml().unwrap(), "{case}: not reproducible");
        }
    }

    // Invariant I8: merged into an input with a Coulomb default, charged pairs keep
    // Coulomb and neutral pairs drop the redundant 0×0 term. CALVADOS3 with scaling
    // covers a charged hydrophobic residue (TYR).
    #[test]
    fn charged_pairs_keep_coulomb() {
        for (model, scaling) in [("calvados3", "lambda:1.2"), ("kh", "none")] {
            let typed = CoarseGrained::try_from(&system(model, scaling, false).model).unwrap();
            let mut merged = typed.nonbonded.clone();
            merged.push_default(PairInteraction::CoulombPlain(Default::default()));
            let kind = |name: &str| typed.topology().find_atom(name).unwrap();
            let has_coulomb = |a: &str, b: &str| {
                merged
                    .resolve_interactions(kind(a), kind(b), PairInteraction::is_coulomb)
                    .len()
                    == 1
            };
            assert!(has_coulomb("ALA", "TYR"), "{model}");
            assert!(has_coulomb("LYS", "GLU"), "{model}");
            assert!(!has_coulomb("ALA", "LEU"), "{model}");
            let short_range =
                merged.resolve_interactions(kind("ALA"), kind("TYR"), |i| !i.is_coulomb());
            assert_eq!(
                short_range.len(),
                1,
                "{model}: default and override both kept"
            );
        }
    }

    // An override for a kind the topology lacks would otherwise vanish silently.
    #[test]
    fn nonbonded_rejects_topology_missing_a_paired_kind() {
        let typed = CoarseGrained::try_from(&system("kh", "none", false).model).unwrap();
        let mut partial = Topology::default();
        partial.add_atomkind(typed.topology().atomkinds()[0].clone());
        partial.finalize_atoms().unwrap();
        let err = typed.nonbonded(&partial).unwrap_err().to_string();
        assert!(err.contains("does not exist"), "{err}");
    }

    /// Writes the generated topology beside an input that includes it.
    fn include_into(typed: &CoarseGrained, input: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("topology.yaml"), typed.to_yaml().unwrap()).unwrap();
        let path = dir.path().join("input.yaml");
        std::fs::write(&path, input).unwrap();
        (dir, path)
    }

    // I8 at include time: charged pairs `append`, so an input default with a
    // short-range term besides Coulomb would add to theirs while neutral pairs drop
    // it. Including such a topology is an error, not two kinds of pair.
    #[test]
    fn including_into_a_short_range_default_is_rejected() {
        let typed = CoarseGrained::try_from(&system("kh", "none", false).model).unwrap();
        let (_dir, path) = include_into(
            &typed,
            "include: [topology.yaml]\nsystem:\n  energy:\n    - !Nonbonded\n        \
             default:\n          - !Coulomb {cutoff: 1000}\n          \
             - !HardSphere {mixing: arithmetic}\n",
        );
        let err = HamiltonianBuilder::from_file(&path)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("would add KimHummer to the default HardSphere"),
            "{err}"
        );
    }

    // The input's own `replace` for a pair the include `append`s wins rather than
    // clashing, so a charged pair can still be retuned in the input.
    #[test]
    fn input_replace_wins_over_included_charged_append() {
        let typed = CoarseGrained::try_from(&system("kh", "none", false).model).unwrap();
        let (_dir, path) = include_into(
            &typed,
            "include: [topology.yaml]\nsystem:\n  energy:\n    - !Nonbonded\n        \
             default:\n          - !Coulomb {cutoff: 1000}\n        \
             replace:\n          [LYS, GLU]:\n            \
             - !KimHummer {sigma: 6.0, epsilon: -0.1, cutoff: 30.0}\n",
        );
        let mut topology = Topology::from_file_partial(&path).unwrap();
        topology.finalize_atoms().unwrap();
        let medium = interatomic::coulomb::Medium::salt_water(
            298.15,
            interatomic::coulomb::Salt::SodiumChloride,
            0.1,
        );
        NonbondedMatrix::from_file(&path, &topology, Some(medium)).unwrap();
    }

    /// A force field whose pair rules can't be merged: KH overrides on an AH default.
    struct Mismatched;

    impl forcefield::ForceField for Mismatched {
        fn params(&self, _: &str, _: BeadType) -> Option<forcefield::BeadParams> {
            Some(forcefield::BeadParams {
                mass: 1.0,
                sigma: 5.0,
                epsilon: 0.8,
                lambda: 0.5,
                residue: None,
            })
        }
        fn kind_params(&self, p: &forcefield::BeadParams) -> forcefield::KindParams {
            forcefield::KindParams {
                sigma: Some(p.sigma),
                epsilon: Some(p.epsilon),
                lambda: Some(p.lambda),
            }
        }
        fn pair_rules(&self, kinds: &[forcefield::BeadParams]) -> forcefield::PairRules {
            let default = MixedDefault::AshbaughHatch {
                mixing: interatomic::CombinationRule::Arithmetic,
                cutoff: 20.0,
            };
            let kh = PairPotential::kim_hummer(5.0, -0.1, 20.0).unwrap();
            (
                Some(default),
                (0..kinds.len()).map(|i| ((i, i), kh.clone())).collect(),
            )
        }
    }

    // Invariant I8: a charged pair whose override differs in type from the mixed default
    // is an error, not a pair that silently gets both.
    #[test]
    fn mismatched_charged_override_is_rejected() {
        let cg = assemble_system(&[beads(false)], Some(&Mismatched), 0.05).unwrap();
        let err = CoarseGrained::try_from(&cg.model).unwrap_err().to_string();
        assert!(
            err.contains("KimHummer can't replace the default AshbaughHatch"),
            "{err}"
        );
    }
}
