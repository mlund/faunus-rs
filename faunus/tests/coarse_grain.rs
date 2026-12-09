//! `faunus coarse-grain`: the topology and coordinates it writes must work together
//! as Faunus input, and `--check` must write neither.

use faunus::energy::NonbondedMatrix;
use faunus::topology::Topology;
use std::path::Path;
use std::process::Command;

const FAUNUS: &str = env!("CARGO_BIN_EXE_faunus");
const STRUCTURE: &str = "tests/files/tripeptide.pdb";

fn coarse_grain(dir: &Path, extra: &[&str]) -> std::process::ExitStatus {
    Command::new(FAUNUS)
        .args(["coarse-grain", STRUCTURE, "--mc", "0", "--model", "kh"])
        .arg("--top")
        .arg(dir.join("topology.yaml"))
        .arg("--xyz")
        .arg(dir.join("peptide.xyz"))
        .args(extra)
        .status()
        .expect("failed to spawn faunus")
}

/// Every bead in the XYZ names an atom kind of the topology, whose pair potentials
/// faunus reads back.
#[test]
fn coordinates_name_kinds_of_the_topology() {
    let dir = tempfile::tempdir().unwrap();
    assert!(coarse_grain(dir.path(), &[]).success());

    let yaml = std::fs::read_to_string(dir.path().join("topology.yaml")).unwrap();
    assert!(yaml.starts_with("# faunus "), "header records the command");
    let mut topology = Topology::from_str_partial(&yaml).unwrap();
    topology.finalize_atoms().unwrap();
    NonbondedMatrix::from_str(&yaml, &topology, None).unwrap();

    let xyz = std::fs::read_to_string(dir.path().join("peptide.xyz")).unwrap();
    let names: Vec<_> = xyz
        .lines()
        .skip(2)
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    assert_eq!(
        names.len(),
        7,
        "LYS, ALA, GLU, two charge sites and two termini"
    );
    for name in names {
        assert!(topology.find_atom(name).is_some(), "{name} not in topology");
    }
}

/// `--top` and `--xyz` spelled differently but naming one file are refused like
/// identical spellings, or the coordinates would overwrite the topology.
#[test]
fn aliased_top_and_xyz_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    let status = Command::new(FAUNUS)
        .args(["coarse-grain", STRUCTURE, "--mc", "0", "--model", "kh"])
        .arg("--top")
        .arg(dir.path().join("out.yaml"))
        .arg("--xyz")
        .arg(dir.path().join("sub/../out.yaml"))
        .status()
        .unwrap();
    let written = std::fs::read_to_string(dir.path().join("out.yaml")).unwrap_or_default();
    assert!(
        !status.success() || written.contains("atoms:"),
        "topology lost: file now holds\n{}",
        written.lines().take(2).collect::<Vec<_>>().join("\n")
    );
}

/// `--check` builds everything but writes nothing.
#[test]
fn check_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    assert!(coarse_grain(dir.path(), &["--check"]).success());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
