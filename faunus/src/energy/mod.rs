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

//! # Energy calculation and Hamiltonian

pub(crate) mod akesson;
mod backup;
pub(crate) mod bonded;
pub(crate) mod builder;
mod celloverlap;
mod constrain;
mod contact_tessellation;
mod coulomb_self;
mod custom_external;
mod custom_pair;
mod energyterm;
pub(crate) mod ewald;
mod excluded_coulomb;
pub mod exclusions;
mod expr_helpers;
mod external_pressure;
mod group_pair_cache;
mod hamiltonian;
#[cfg(test)]
pub(crate) mod ld_case;
mod nonbonded;
#[cfg(feature = "gpu")]
pub(crate) mod nonbonded_kernel;
pub(crate) mod pairpot;
pub(crate) mod penalty;
mod polymer_depletion;
mod sasa;
pub(crate) mod slab_potential;
pub mod square_matrix;
pub(crate) mod stateful;
mod symmetric_matrix;
mod tabulated;
mod template;

pub use akesson::{Akesson, AkessonBuilder, AkessonUpdate};
pub use bonded::{IntermolecularBonded, IntramolecularBonded};
pub use celloverlap::CellOverlap;
pub use constrain::{Constrain, ConstrainBuilder, Restraint};
#[cfg(test)]
pub(crate) use coulomb_self::self_term_energy;
pub use custom_external::{CustomExternal, CustomExternalBuilder};
pub use energyterm::EnergyTerm;
#[cfg(feature = "gpu")]
pub(crate) use ewald::ReciprocalDeviceData;
pub use ewald::{EwaldBuilder, EwaldReciprocalEnergy};
pub use external_pressure::{ExternalPressure, Pressure};
pub use hamiltonian::{EnergyChange, Hamiltonian};
pub use nonbonded::{NonbondedMatrix, NonbondedMatrixSplined};
pub use pairpot::PairPot;
pub use penalty::{Penalty, PenaltyBuilder};
pub use polymer_depletion::{PolymerDepletion, PolymerDepletionBuilder};
pub use sasa::{SasaEnergy, SasaEnergyBuilder};
pub use square_matrix::SquareMatrix;
pub use symmetric_matrix::SymmetricMatrix;
pub use tabulated::{Tabulated3DBuilder, Tabulated6DBuilder, TabulatedEnergy};

// Re-export spline types from interatomic for convenience
pub use interatomic::twobody::{GridType, SplineConfig};

use crate::cell::{BoundaryConditions, Shape};

/// Convert a simulation cell to a voronota-ltr `PeriodicBox`.
/// Returns `None` for non-periodic cells.
pub(crate) fn make_periodic_box(cell: &crate::cell::Cell) -> Option<voronota_ltr::PeriodicBox> {
    cell.pbc()
        .is_some()
        .then(|| cell.bounding_box())
        .flatten()
        .map(|bb| {
            let h = bb / 2.0;
            voronota_ltr::PeriodicBox::from_corners((-h.x, -h.y, -h.z), (h.x, h.y, h.z))
        })
}
