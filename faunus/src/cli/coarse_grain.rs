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

//! `faunus coarse-grain`: a protein structure to Faunus atom kinds, pair potentials
//! and bead coordinates, via cgkitten.

use crate::coarse_grained::CoarseGrained;
use anyhow::{Context, Result};
use cgkitten::forcefield::HydrophobicScaling;
use cgkitten::residue::{PkaOverride, PkaOverrides};
use cgkitten::{ChargeCalc, Policy};
use std::io::BufReader;
use std::path::{Path, PathBuf};

#[derive(Debug, clap::Args)]
pub(super) struct CoarseGrainArgs {
    /// Structure file: PDB (`.pdb`), otherwise mmCIF
    structure: PathBuf,
    /// Force field: calvados3, kimhummer (kh), pasquier or none
    #[clap(long, default_value = "calvados3")]
    model: String,
    /// Scale hydrophobic pairs: lambda:<factor> (Calvados 3) or epsilon:<factor>
    #[clap(long)]
    scale_hydrophobic: Option<HydrophobicScaling>,
    /// Coarse-graining policy: multi (residue bead plus a charge site per titratable
    /// residue) or single (one bead per residue)
    #[clap(long, default_value = "multi")]
    cg: Policy,
    /// Keep only these chains (default: all). Repeatable
    #[clap(long)]
    chain: Vec<String>,
    /// pH for titration
    #[clap(long, default_value = "7.0")]
    ph: f64,
    /// Temperature (K)
    #[clap(long, default_value = "298.15")]
    temperature: f64,
    /// Ionic strength (mol/L)
    #[clap(long, default_value = "0.1")]
    ionic_strength: f64,
    /// Monte Carlo sweeps per titratable site; 0 is Henderson–Hasselbalch
    #[clap(long, default_value = "10000")]
    mc: usize,
    /// Override a pKa (side-chain name, NTR or CTR). Repeatable: --pka HIS=6.0
    #[clap(long, value_name = "NAME=PKA")]
    pka: Vec<PkaOverride>,
    /// Charge tolerance (e) for merging titratable sites into one atom kind
    #[clap(long, default_value = "0.02")]
    merge_tol: f64,
    /// Topology output: atom kinds and pair potentials, to `include:` in an input
    #[clap(long, default_value = "topology.yaml")]
    top: PathBuf,
    /// Coordinate output (default: structure name with .xyz, in the current directory)
    #[clap(long)]
    xyz: Option<PathBuf>,
}

impl CoarseGrainArgs {
    /// Topology and coordinate paths, in the order [`Self::run`] returns their text.
    ///
    /// # Errors
    /// If both name the same file, which would lose the topology.
    pub(super) fn paths(&self) -> Result<[PathBuf; 2]> {
        let xyz = self.xyz.clone().unwrap_or_else(|| {
            let stem = self.structure.file_stem().unwrap_or_default();
            PathBuf::from(stem).with_extension("xyz")
        });
        anyhow::ensure!(
            resolved(&self.top) != resolved(&xyz),
            "--top and --xyz both name '{}'",
            xyz.display()
        );
        Ok([self.top.clone(), xyz])
    }

    /// Topology YAML, headed by `header` (e.g. the command line), and XYZ text.
    pub(super) fn run(&self, header: &str) -> Result<[String; 2]> {
        let pka =
            PkaOverrides::try_from_iter(self.pka.iter().cloned()).map_err(anyhow::Error::msg)?;
        let calc = ChargeCalc::new()
            .ph(self.ph)
            .temperature(self.temperature)
            .ionic_strength(self.ionic_strength)
            .mc(self.mc)
            .with_pka_overrides(pka);
        let file = std::fs::File::open(&self.structure)
            .with_context(|| format!("Cannot open structure '{}'", self.structure.display()))?;
        let is_pdb = self
            .structure
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pdb"));
        let output = cgkitten::coarse_grain_to_strings(
            BufReader::new(file),
            is_pdb,
            &calc,
            &self.model,
            self.cg.coarse_grain(),
            self.merge_tol,
            self.scale_hydrophobic.unwrap_or_default(),
            &self.chain,
        )
        .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            !output.model.kinds().is_empty(),
            "no residues in {}",
            self.structure.display()
        );
        let topology = CoarseGrained::try_from(&output.model)?.to_yaml()?;
        Ok([format!("# {header}\n{topology}"), output.xyz])
    }
}

/// `path` with links and `..` resolved as far as it exists, so different spellings
/// of one file compare equal.
fn resolved(path: &Path) -> PathBuf {
    if let Ok(file) = std::fs::canonicalize(path) {
        return file;
    }
    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    match (std::fs::canonicalize(dir), path.file_name()) {
        (Ok(dir), Some(name)) => dir.join(name),
        _ => path.to_path_buf(),
    }
}
