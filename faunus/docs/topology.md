# Topology

The topology defines the static structure of the simulation system: atom types, molecule types,
bonds, and how molecules are placed in the simulation cell.
It does not include dynamic state such as positions or velocities.

---

## Atoms

Atom types define properties shared by all atoms of the same kind.
An atom need not be a chemical element — it can represent any interaction site.

```yaml
atoms:
  - name: OW
    mass: 16.0
    charge: -1.0
    element: O
    sigma: 3.4
    epsilon: 1.8
    hydrophobicity: !SurfaceTension 1.0
  - name: HW
    mass: 1.0
    sigma: 1.0
    eps: 0.5
```

| Key              | Required | Default | Description                              |
|------------------|----------|---------|------------------------------------------|
| `name`           | yes      |         | Unique atom type name                    |
| `mass`           | no       | 0       | Mass (g/mol)                             |
| `charge`         | no       | 0       | Charge (elementary charges)              |
| `element`        | no       |         | Chemical symbol (e.g., `O`, `C`, `He`)   |
| `sigma` / `σ`    | no       |         | Lennard-Jones diameter (Å)               |
| `epsilon` / `ε` / `eps` | no |      | Lennard-Jones well depth (kJ/mol)        |
| `hydrophobicity` | no       |         | See below                                |
| `activity`       | no       |         | Activity of an implicit reaction species (molar) |
| `reservoir`      | no       | `false` | Reservoir counter atom (see [Implicit Reservoirs](#implicit-reservoirs)) |
| `custom`         | no       | `{}`    | Arbitrary key-value properties           |

### Hydrophobicity

| Variant              | Example                      | Description                      |
|----------------------|------------------------------|----------------------------------|
| `Hydrophobic`        | `hydrophobicity: Hydrophobic`| Flag as hydrophobic              |
| `Hydrophilic`        | `hydrophobicity: Hydrophilic`| Flag as hydrophilic              |
| `!Gamma` / `!γ` / `!SurfaceTension` | `!Gamma 1.0` | Surface energy density, γ (kJ/mol/Å²) |
| `!Lambda` / `!λ`     | `!Lambda 0.5`               | Ashbaugh-Hatch scaling factor    |

---

## Molecules

A molecule is a collection of atoms, optionally connected by bonds, torsions, and dihedrals.

```yaml
molecules:
  - name: water
    atoms: [OW, HW, HW]
    bonds:
      - {index: [0, 1], kind: !Harmonic {k: 100.0, req: 1.0}}
      - {index: [0, 2], kind: !Harmonic {k: 100.0, req: 1.0}}
    torsions:
      - {index: [1, 0, 2], kind: !Harmonic {k: 50.0, aeq: 109.47}}
    excluded_neighbours: 1
    degrees_of_freedom: Free
```

| Key                   | Required | Default | Description                                      |
|-----------------------|----------|---------|--------------------------------------------------|
| `name`                | yes      |         | Unique molecule type name                        |
| `atoms`               | no       | `[]`    | List of atom type names (omit if using `from_structure`) |
| `from_structure`      | no       |         | Structure source: file path, inline positions, or FASTA (see below) |
| `bonds`               | no       | `[]`    | Intramolecular bonds                             |
| `torsions`            | no       | `[]`    | Three-body angle potentials                      |
| `dihedrals`           | no       | `[]`    | Four-body dihedral potentials                    |
| `excluded_neighbours` | no       | 0       | Exclude nonbonded interactions within _n_ bonds  |
| `exclusions`          | no       | `[]`    | Manual atom pair exclusions, e.g. `[[0, 4]]`     |
| `keep_excluded_coulomb` | no     | `false` | Add back Coulomb for excluded pairs (see [energy](energy.md#excluded-pair-coulomb-correction)) |
| `degrees_of_freedom`  | no       | `Free`  | See below                                        |
| `atom_names`          | no       | `[]`    | Per-atom names (use `null` to skip)              |
| `residues`            | no       | `[]`    | Protein residues                                 |
| `chains`              | no       | `[]`    | Protein chains                                   |
| `activity`            | no       |         | GCMC fugacity, or the activity of an implicit species named after this molecule (molar) |
| `has_com`             | no       | `true`  | Whether center-of-mass makes sense               |
| `atomic`              | no       | `false` | Pool all instances into a single group (see below). Auto-set for reservoir atoms |
| `custom`              | no       | `{}`    | Arbitrary key-value properties                   |

### Structure Sources (`from_structure`)

The `from_structure` field accepts multiple formats:

File path — load atom names and reference positions from a structure file (XYZ, PDB, etc.):
```yaml
molecules:
  - name: MOL1
    from_structure: "cppm-p18.xyz"
```

Inline positions — define atoms and coordinates directly (one atom per entry):
```yaml
molecules:
  - name: water
    from_structure:
      - OW: [0.0, 0.0, 0.0]
      - HW: [0.58, 0.76, 0.0]
      - HW: [-0.58, 0.76, 0.0]
```

FASTA sequence — build a linear peptide from a
[FASTA](https://doi.org/10.1073/pnas.85.8.2444) sequence with harmonic bonds
(provides atom names and bonds, but no reference positions — use `!RandomWalk` for insertion):
```yaml
molecules:
  - name: peptide
    from_structure: {sequence: "nAGGKRc", k: 80.33, req: 3.8}
    excluded_neighbours: 1
```

Each letter is mapped to a three-letter atom type name following
[IUPAC-IUB conventions](https://doi.org/10.1111/j.1432-1033.1984.tb07877.x),
and consecutive residues are connected by harmonic bonds.
The atom types must be defined in the `atoms` section (or an included force field file).

Uppercase letters follow the standard one-letter codes for the 20 amino acids.
Additional lowercase codes:

| FASTA letter | Atom type | Description        |
|:------------:|-----------|--------------------|
| `n`          | NTR       | N-terminus         |
| `c`          | CTR       | C-terminus         |
| `a`          | ANK       | Used for anchoring |

Whitespace in the sequence is ignored and `*` terminates parsing.

If `sequence` ends with `.fasta`, it is read as a FASTA file
where header lines (`>`) and comment lines (`;`) are skipped:

```yaml
molecules:
  - name: my_protein
    from_structure: {sequence: "my_protein.fasta", k: 80.33, req: 3.8}
```

For the [CALVADOS](https://doi.org/10.1073/pnas.2111696119) coarse-grained model,
use `k: 80.33` and `req: 3.8` together with the `calvados3.yaml` force field:

```yaml
include: [calvados3.yaml]
molecules:
  - name: histatin5
    from_structure: {sequence: "DSHAKRHHGYKRKFHEKHHSHRGY", k: 80.33, req: 3.8}
    excluded_neighbours: 1
system:
  blocks:
    - molecule: histatin5
      N: 1
      insert: !RandomWalk {bond_length: 3.8}
```

### Coarse-Grained Proteins

`faunus coarse-grain` turns a protein structure into atom types, pair potentials
and bead positions for a coarse-grained model:

```bash
faunus coarse-grain 2CDS.cif --model calvados3 --ph 7.0
```

Each residue becomes a bead at its centre of mass, and the termini get beads of
their own. With the default `--cg multi`, every titratable residue also gets a
bead at its charge centre; `--cg single` keeps one bead per residue. Charges come
from Monte Carlo titration at the given pH, temperature and ionic strength
(`--ph`, `--temperature`, `--ionic-strength`); `--mc 0` uses
Henderson–Hasselbalch instead, and `--pka HIS=6.0` overrides a pKa.
Titratable beads of one residue type with nearly equal charges share an atom type
and their mean charge; `--merge-tol` (default 0.02 e) is the largest gap between
neighbouring charges in such a group.

The command writes two files:

- `topology.yaml` (`--top`): atom types with charge, mass and force-field
  parameters, plus a `!Nonbonded` term with the pair potentials. The first line
  records the command.
- `2CDS.xyz` (`--xyz`): bead positions, by default in the current directory.

`--model` selects the force field:

| `--model`          | Pair potential                                    | Range | Reference |
|--------------------|---------------------------------------------------|-------|-----------|
| `calvados3`        | Ashbaugh–Hatch, mixed from per-residue σ, ε and λ | 20 Å  | [Cao et al. 2024](https://doi.org/10.1002/pro.5172) |
| `kimhummer`, `kh`  | Kim–Hummer, one ε per residue pair                | 30 Å  | [Kim & Hummer 2008](https://doi.org/10.1016/j.jmb.2007.11.063) |
| `pasquier`         | Lennard-Jones with two well depths                | 30 Å  | [Pasquier et al. 2023](https://doi.org/10.1016/j.jcis.2022.08.054) |
| `none`             | none; atom types only                             |       |           |

Every pair potential is shifted to zero at its range. The original Kim–Hummer
and Pasquier models are untruncated, so results can differ from theirs.
`--scale-hydrophobic` scales the interactions between hydrophobic residues
(ALA, ILE, LEU, MET, PHE, PRO, TRP, TYR and VAL): `lambda:1.2` multiplies λ
(`calvados3` only), and `epsilon:0.8` multiplies ε.

The topology holds no electrostatics. Include it in an input that supplies
them; the two `!Nonbonded` terms merge:

```yaml
include: [topology.yaml]
molecules:
  - name: protein
    degrees_of_freedom: Rigid
    from_structure: 2CDS.xyz
system:
  energy:
    - !Nonbonded
      default:
        - !Coulomb {cutoff: 1000}
```

Pairs with explicit potentials keep the Coulomb term whenever one of the beads
is charged. The input's `default` should therefore hold only Coulomb: a
short-range default of another type would add to those charged pairs, and
Faunus stops with an error instead. Pairs that the input lists under `replace`
or `append` take precedence over those in the included file.

### Degrees of Freedom

| Value              | Description                                          |
|--------------------|------------------------------------------------------|
| `Free`             | All degrees of freedom are active (default)          |
| `Frozen`           | All degrees of freedom are frozen                    |
| `Rigid`            | Rigid body — only translations and rotations; all intra-molecular nonbonded pairs excluded |
| `RigidAlchemical`  | Like `Rigid` but with free alchemical degrees of freedom (charges, etc.); use with `keep_excluded_coulomb` for titration |

### Atomic Molecules

Setting `atomic: true` pools all instances of a single-atom molecule into one group
instead of creating one group per atom.
This reduces per-group overhead and enables O(1) group-pair iteration for the energy.
The molecule must have exactly one atom type and no bonds.

```yaml
molecules:
  - name: Na
    atoms: [Na]
    atomic: true
  - name: Cl
    atoms: [Cl]
    atomic: true
```

When `atomic: true`:

- `has_com` is forced to `false` (no center-of-mass).
- GCMC inserts/deletes individual atoms within the group via expand/shrink.
- `TranslateAtom` works as usual; `TranslateMolecule` is not allowed.
- The `N` field in `blocks` sets the group capacity (maximum atom count).
- A one-to-one reaction (`A = B`) is not allowed, because it is read as a
  [molecular swap](moves.md#molecular-swaps): the whole group would have to move between
  full and empty, and every member of an atomic kind shares one group. Reactions with
  explicit stoichiometry, such as `2 Na = Ca`, are insertions and deletions and work.

### Bonds

Bonds connect pairs of atoms within a molecule.

```yaml
bonds:
  - {index: [0, 1], kind: !Harmonic {k: 100.0, req: 1.0}, order: Single}
  - {index: [1, 2], kind: !FENE {k: 25.0, req: 1.5, rmax: 5.0}}
  - {index: [2, 3], kind: !Morse {k: 100.0, req: 1.0, d: 10.0}}
  - {index: [3, 4]}  # unspecified kind (topology only, no energy)
```

| Bond kind       | Parameters            | Description                           |
|-----------------|-----------------------|---------------------------------------|
| `!Harmonic`     | `k`, `req`            | Harmonic spring potential             |
| `!FENE`         | `k`, `req`, `rmax`    | Finitely extensible nonlinear elastic |
| `!Morse`        | `k`, `req`, `d`       | Anharmonic Morse potential            |
| `!UreyBradley`  | `k`, `req`            | Urey-Bradley potential                |

| Parameter | Unit        |
|-----------|-------------|
| `k`       | kJ/mol/Å²   |
| `req`     | Å           |
| `rmax`    | Å           |
| `d`       | kJ/mol      |

Bond order can optionally be specified: `Single`, `Double`, `Triple`, `Aromatic`, etc.

### Torsions (Three-Body Angles)

```yaml
torsions:
  - {index: [0, 1, 2], kind: !Harmonic {k: 50.0, aeq: 109.47}}
  - {index: [1, 2, 3], kind: !Cosine {k: 50.0, aeq: 45.0}}
```

| Torsion kind | Parameters  | Description                |
|--------------|-------------|----------------------------|
| `!Harmonic`  | `k`, `aeq`  | Harmonic angle bending     |
| `!Cosine`    | `k`, `aeq`  | Cosine form (GROMOS-96)    |

| Parameter | Unit        |
|-----------|-------------|
| `k`       | kJ/mol/deg² |
| `aeq`     | degrees     |

### Dihedrals (Four-Body Angles)

```yaml
dihedrals:
  - index: [0, 1, 2, 3]
    kind: !ProperHarmonic {k: 100.0, aeq: 180.0}
    electrostatic_scaling: 0.5
    lj_scaling: 0.5
  - {index: [0, 1, 2, 3], kind: !ProperPeriodic {k: 10.0, n: 3, phi: 0.0}}
  - {index: [0, 1, 2, 3], kind: !ImproperHarmonic {k: 100.0, aeq: 90.0}}
```

| Dihedral kind        | Parameters       | Description                      |
|----------------------|------------------|----------------------------------|
| `!ProperHarmonic`    | `k`, `aeq`       | Proper harmonic dihedral         |
| `!ProperPeriodic`    | `k`, `n`, `phi`  | Proper periodic dihedral         |
| `!ImproperHarmonic`  | `k`, `aeq`       | Improper harmonic dihedral       |
| `!ImproperPeriodic`  | `k`, `n`, `phi`  | Improper periodic dihedral       |

| Parameter | Unit                                    |
|-----------|-----------------------------------------|
| `k`       | kJ/mol/deg² (harmonic) or kJ/mol (periodic) |
| `aeq`     | degrees                                 |
| `n`       | integer                                 |
| `phi`     | degrees                                 |

Optional 1-4 scaling factors: `electrostatic_scaling` and `lj_scaling`.

### Residues and Chains

For protein structures, residues and chains describe contiguous atom ranges:

```yaml
residues:
  - {name: ALA, number: 2, range: [0, 3]}
  - {name: GLY, number: 3, range: [3, 6]}
chains:
  - {name: A, range: [0, 50]}
```

Ranges are half-open intervals `[start, end)`. Residues and chains must not overlap.

---

## System

The `system` section defines the simulation cell, molecule blocks, and optionally intermolecular bonded interactions.

```yaml
system:
  medium:
    permittivity: !Vacuum
    temperature: 298.15

  cell: !Cuboid [30.0, 30.0, 30.0]

  blocks:
    - {molecule: water, N: 256, insert: !RandomCOM {rotate: true}}
    - {molecule: Na, N: 10, insert: !RandomAtomPos {}}
```

### Simulation Cell

The `cell` field selects the geometry and boundary conditions.

| Cell | PBC | Parameters | Description |
|------|-----|------------|-------------|
| `!Cuboid` | XYZ | `[x, y, z]` | Orthorhombic box with side lengths x, y, z |
| `!HexagonalPrism` | XYZ | `{side, height}` | Hexagonal cross-section prism |
| `!Slit` | XY | `[x, y, z]` | Cuboidal box, hard walls in Z |
| `!Cylinder` | Z | `{radius, height}` | Cylindrical cell, hard walls in XY |
| `!Sphere` | — | `{radius}` | Spherical cell, hard walls |
| `!Endless` | — | | Infinite, open cell |

Examples:

```yaml
cell: !Cuboid [30.0, 30.0, 30.0]
cell: !HexagonalPrism {side: 15.0, height: 30.0}
cell: !Cylinder {radius: 10.0, height: 50.0}
```

### Molecule Blocks

Blocks specify how many copies of each molecule to create and how to initialize their positions.

| Key        | Required | Default | Description                                       |
|------------|----------|---------|---------------------------------------------------|
| `molecule` | yes      |         | Name of the molecule type                         |
| `N`        | yes      |         | Number of molecules                               |
| `active`   | no       | `all`   | Initially active molecules: a count, or `all`     |
| `insert`   | no       |         | Insertion policy (see below)                      |

### Insertion Policies

| Policy           | Example                                              | Description                                    |
|------------------|------------------------------------------------------|------------------------------------------------|
| `!RandomCOM`     | `{rotate: true, min_distance: 2.0}`                  | Random center-of-mass placement                |
| `!RandomAtomPos` | `{directions: xy}`                                   | Random position per atom (geometry-free kinds) |
| `!FixedCOM`      | `{position: [0, 0, 0]}`                              | Place at specific position                     |
| `!FromFile`      | `structure.xyz` or `{file: structure.xyz, origin: center}` | Read all positions from file             |
| `!Manual`        | `[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]`                | Explicit coordinates for all atoms             |
| `!RandomWalk`    | `{bond_length: 3.8}`                                 | Self-avoiding walk; respects cell boundaries   |
| `!GridCOM`       | `{rotate: true}`                                     | Simple cubic grid; cuboidal cells only         |

`!FromFile` reads coordinates with the origin at a box corner (`origin: corner`, the default, as in
trajectory output) and shifts them by −½ box; use `origin: center` for a box-centred file. A position
beyond a wall is an error; an overhang across a periodic boundary is kept.

The `directions` field controls which axes are randomized: `xyz` (default), `xy`, `xz`, `yz`, `x`, `y`, or `z`.
`!RandomAtomPos` places every atom independently, discarding any conformation; it is meant for atomic
species (salt, ions). A multi-atom kind that carries geometry — one that tracks a center of mass or declares
`from_structure` reference positions — is therefore rejected. Place such a kind with a COM-based policy
(`!RandomCOM`, `!FixedCOM`, `!GridCOM`) using its reference positions. Only a geometry-free kind may use
`!RandomAtomPos`: one with no `from_structure` and `has_com: false`.
`!RandomCOM`, `!FixedCOM`, and `!GridCOM` use reference positions from the molecule's `from_structure` field.
The optional `min_distance` field (Å) in `!RandomCOM` uses bounding sphere rejection to avoid molecular overlaps in dense systems.
`!GridCOM` places molecules on a simple cubic lattice with auto-calculated spacing; requires `!Cuboid` or `!Slit` cells.

### Intermolecular Bonded Interactions

Bonds, torsions, and dihedrals between atoms in _different_ molecules use global atom indices:

```yaml
system:
  intermolecular:
    bonds:
      - {index: [0, 220], kind: !Harmonic {k: 50.0, req: 3.0}}
    torsions:
      - {index: [1, 75, 128], kind: !Harmonic {k: 100.0, aeq: 120.0}}
    dihedrals:
      - {index: [1, 35, 75, 128], kind: !ProperHarmonic {k: 27.5, aeq: 105.0}}
```

---

## Including Files

Topology files can include other YAML files, and included files can include
further files. Paths are relative to the including file. Files are read
depth-first: the main file first, then each listed file followed by the files
that it includes. The first definition of an atom, molecule or energy term wins,
and a later one is ignored with a warning. A file that is included twice is read
once, and an include cycle is an error.

```yaml
include: [forcefield.yaml, overrides.yaml]
```

### Implicit Reservoirs

Reservoir counter atoms (`reservoir: true`) represent a finite amount of substance in another phase
(e.g., a solid) that is never spatially represented in the simulation cell.
A molecule containing a reservoir atom automatically becomes a pooled atomic group
whose active count tracks the reservoir size.

This is distinct from `activity` (infinite bath at fixed chemical potential).
Reservoirs have a finite, fluctuating count driven by speciation reactions,
and the entropy bias is excluded entirely (solid activity = 1).
A molecule cannot have both `reservoir` and `activity`.
State persistence is automatic via group sizes.

Example: Ca(OH)₂ solubility ($K_{sp} = 10^{-5.19}$):

```yaml
atoms:
  - {name: ca(oh)₂, mass: 0.0,  reservoir: true} # <-- this is a reservoir!
  - {name: ca²⁺,    mass: 40.0, charge: 2.0}
  - {name: oh⁻,     mass: 17.0, charge: -1.0}
molecules:
  - {name: Ca(OH)₂, atoms: [ca(oh)₂]} # auto implicit; never in simulation cell
  - {name: Ca²⁺,    atoms: [ca²⁺], atomic: true}
  - {name: OH⁻,     atoms: [oh⁻],  atomic: true}
system:
  blocks:
    - {molecule: Ca(OH)₂, N: 400} # finite reservoir; solid phase
    - {molecule: Ca²⁺, N: 800, active: 0, insert: !RandomAtomPos {}}
    - {molecule: OH⁻,  N: 800, active: 0, insert: !RandomAtomPos {}}
```

With the [speciation move](moves.md#speciation-move-reaction-ensemble):
```yaml
reactions:
  - ["Ca(OH)₂ = Ca²⁺ + OH⁻ + OH⁻", !pK 5.19]
```
At equilibrium: $[Ca^{2+}] \approx 0.012\;\text{M}$, $[OH^-] \approx 0.023\;\text{M}$.

---

## Chemical Reactions

Chemical reactions are used for [speciation moves](moves.md#speciation-move-reaction-ensemble)
in the grand canonical and semi-grand canonical ensembles.
A participant is either an atom, a molecule, or an implicit participant.
When parsing a reaction, atoms are prefixed with a dot or an atom sign, e.g. _.Na_ or _⚛Na_.
Implicit participants are prefixed with a tilde or a ghost, e.g. _~H_ or _👻H_.
Molecules are not prefixed, e.g. _Cl_.

Participant | Example                |  Notes
------------|----------------------- | ------------------------------------
Molecular   | `A + A ⇌ D`            | Possible arrows: `=`, `⇌`, `⇄`, `→`
Implicit    | `RCOO- + 👻H+ ⇌ RCOOH` | Mark with `👻` or `~`
Atomic      | `⚛Pb ⇄ ⚛Au`            | Mark with `⚛` or `.`

An implicit participant takes its activity from the `activity` field of the atom type of
that name, or, if no atom type carries it, of the molecule type — so an implicit molecular
reservoir such as `~H2O` is legal.

When a reaction has one molecular reactant and one molecular product with equal
atom counts (e.g. `A = B + ~H+`), it is treated as a molecular swap:
the source group is deactivated and a target group is activated with aligned positions.
Both types must be non-atomic, and their intramolecular energy is left out of $\Delta U$
(see [Molecular swaps](moves.md#molecular-swaps)) — so if the two states differ in it, add
`exclusions` covering their intramolecular pairs.
Unicode names are supported in reactions and molecule definitions.

The following are rejected when the reaction is parsed, rather than silently sampled as a
different reaction: an atom or molecule name matching no type; unbalanced atom
stoichiometry, e.g. `⚛A + ⚛A = ⚛B`; an equilibrium constant that is not positive and
finite; and a reaction naming a molecule for which no `blocks:` entry allocates groups.
