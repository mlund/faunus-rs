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

use crate::{simulation::git_revision, Simulation};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use indicatif::ProgressBar;
use pretty_env_logger::env_logger::DEFAULT_FILTER_ENV;
use std::path::PathBuf;

mod coarse_grain;

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run Monte Carlo simulation
    #[clap(arg_required_else_help = true)]
    Run {
        /// Input file in YAML format
        #[clap(long, short = 'i')]
        input: PathBuf,
        /// State file for saving and restoring simulation state
        #[clap(long, short = 's')]
        state: Option<PathBuf>,
    },
    /// Replay a trajectory through a (possibly different) Hamiltonian
    #[clap(arg_required_else_help = true)]
    Rerun {
        /// Input file in YAML format (Hamiltonian + analysis config)
        #[clap(long, short = 'i')]
        input: PathBuf,
        /// XTC trajectory file
        #[clap(long)]
        traj: PathBuf,
        /// Frame state file (default: --traj with extension .aux). Without one, atom kinds come
        /// from the input, orientations are fitted, and every group must be full
        #[clap(long)]
        aux: Option<PathBuf>,
    },
    /// Multi-walker umbrella sampling with free-energy stitching
    #[clap(arg_required_else_help = true)]
    Umbrella {
        /// Input file in YAML format
        #[clap(long, short = 'i')]
        input: PathBuf,
        /// Directory for per-window state files
        #[clap(long, short = 's', default_value = "umbrella_states")]
        state_dir: PathBuf,
        /// Common starting state for all windows (seed for the drive phase;
        /// ignored for windows that already have a per-window state)
        #[clap(long)]
        state: Option<PathBuf>,
        /// PMF output file
        #[clap(long, short = 'o', default_value = "pmf.csv")]
        pmf_output: PathBuf,
        /// Max parallel threads (0 = all cores)
        #[clap(long, short = 'j', default_value = "0")]
        threads: usize,
    },
    /// Wang-Landau flat-histogram sampling
    #[clap(arg_required_else_help = true)]
    WangLandau {
        /// Input file in YAML format
        #[clap(long, short = 'i')]
        input: PathBuf,
        /// Directory for walker and histogram state files
        #[clap(long, short = 's', default_value = "wl_states")]
        state_dir: PathBuf,
        /// Free energy output file
        #[clap(long, short = 'o', default_value = "free_energy.csv")]
        output: PathBuf,
        /// Max parallel threads (0 = all cores)
        #[clap(long, short = 'j', default_value = "0")]
        threads: usize,
    },
    /// Coarse-grain a protein structure into atom kinds, pair potentials and coordinates
    #[clap(arg_required_else_help = true)]
    CoarseGrain(Box<coarse_grain::CoarseGrainArgs>),
}

#[derive(Parser)]
#[clap(version, about, long_about = None)]
struct Args {
    #[clap(subcommand)]
    pub command: Commands,

    /// Verbose output. See more with e.g. RUST_LOG=Trace
    #[clap(long, short = 'v', action)]
    pub verbose: bool,
    /// Output file in YAML format
    #[clap(long, short = 'o', default_value = "output.yaml")]
    pub output: PathBuf,
    /// Validate the input and stop before running (dry run). Works with every
    /// subcommand; may appear on either side of it.
    #[clap(long, global = true)]
    pub check: bool,
}

/// Message logged when a `--check` dry run finds no problems.
fn log_check_ok() {
    log::info!("✓ input valid (dry run — no simulation performed)");
}

/// Check that `-o` is writable before the run, so an unusable path costs nothing rather than a
/// whole simulation, and leave the filesystem exactly as found. Never truncates, so a run that
/// fails or is interrupted keeps any previous results; and removes a file the probe itself
/// created, so a `--check` dry run leaves no stray empty output behind.
fn probe_output_path(output: &std::path::Path) -> Result<()> {
    use anyhow::Context as _;
    let existed = output.exists();
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(output)
        .with_context(|| format!("Cannot write output file '{}'", output.display()))?;
    if !existed {
        let _ = std::fs::remove_file(output);
    }
    Ok(())
}

pub fn do_main() -> Result<()> {
    let args = Args::parse();
    if std::env::var(DEFAULT_FILTER_ENV).is_err() {
        // TODO: Audit that the environment access only happens in single-threaded code.
        unsafe {
            std::env::set_var(
                DEFAULT_FILTER_ENV,
                if args.verbose {
                    "Debug"
                } else {
                    "Info,cubecl_wgpu=warn"
                },
            )
        };
    }
    pretty_env_logger::init();
    log::info!(
        "faunus {} (git {})",
        env!("CARGO_PKG_VERSION"),
        git_revision()
    );

    match args.command {
        Commands::Run { input, state } => {
            // Reject an unwritable `-o` before the (potentially expensive) build.
            probe_output_path(&args.output)?;
            let mut simulation = Simulation::from_file(&input, state.as_deref())?;
            if args.check {
                log_check_ok();
                return Ok(());
            }
            let progress = ProgressBar::new(0);
            let output = simulation.run_with_progress(&mut |step, total| {
                progress.set_length(total as u64);
                progress.set_position(step as u64);
            })?;
            progress.finish();

            output.write_to(&args.output)?;
            if let Some(state_path) = state.as_deref() {
                simulation.save_state(state_path)?;
            }
        }
        Commands::Rerun { input, traj, aux } => {
            probe_output_path(&args.output)?;
            let replay = crate::simulation::Replay::prepare(&input, &traj, aux.as_deref())?;
            if args.check {
                log_check_ok();
                return Ok(());
            }
            replay.run()?.write_to(&args.output)?;
        }
        Commands::Umbrella {
            input,
            state_dir,
            state,
            pmf_output,
            threads,
        } => {
            // Reject an unwritable PMF path now, not after every window has run.
            probe_output_path(&pmf_output)?;
            let umbrella = crate::umbrella::Umbrella::prepare(&input, state.as_deref())?;
            if args.check {
                log_check_ok();
                return Ok(());
            }
            umbrella.run(&state_dir, &pmf_output, threads)?;
        }
        Commands::WangLandau {
            input,
            state_dir,
            output,
            threads,
        } => {
            // Reject an unwritable output path now, not after the whole run.
            probe_output_path(&output)?;
            let wl = crate::wang_landau::WangLandau::prepare(&input)?;
            if args.check {
                log_check_ok();
                return Ok(());
            }
            wl.run(&state_dir, &output, threads)?;
        }
        Commands::CoarseGrain(cg) => {
            let paths = cg.paths()?;
            for path in &paths {
                probe_output_path(path)?;
            }
            // Lossy, as clap accepts non-UTF-8 paths; a newline would end the comment.
            let arguments = std::env::args_os()
                .skip(1)
                .map(|a| a.to_string_lossy().replace('\n', " "))
                .collect::<Vec<_>>()
                .join(" ");
            let header = format!("faunus {} {arguments}", env!("CARGO_PKG_VERSION"));
            let output = cg.run(&header)?;
            if args.check {
                log_check_ok();
                return Ok(());
            }
            for (path, text) in paths.iter().zip(output) {
                std::fs::write(path, text)
                    .with_context(|| format!("Cannot write '{}'", path.display()))?;
                log::info!("Wrote {}", path.display());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::probe_output_path;

    /// The probe leaves the filesystem exactly as found: a missing path stays missing (so a
    /// `--check` dry run drops no stray empty file), and an existing file keeps its contents
    /// (so an interrupted run keeps its previous results — the probe must never truncate).
    #[test]
    fn probe_output_path_leaves_filesystem_unchanged() {
        let dir = tempfile::tempdir().unwrap();

        let absent = dir.path().join("new.yaml");
        probe_output_path(&absent).unwrap();
        assert!(
            !absent.exists(),
            "probe must not leave a file it created for a writability check"
        );

        let existing = dir.path().join("previous.yaml");
        std::fs::write(&existing, "earlier results\n").unwrap();
        probe_output_path(&existing).unwrap();
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "earlier results\n",
            "probe must not truncate an existing output file"
        );
    }

    #[test]
    fn probe_output_path_rejects_an_unwritable_path() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("no-such-dir").join("out.yaml");
        let error = probe_output_path(&nested).unwrap_err();
        assert!(
            format!("{error:#}").contains("out.yaml"),
            "error should name the path: {error:#}"
        );
    }
}
