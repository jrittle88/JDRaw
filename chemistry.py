from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, inchi, rdDepictor, rdMolDescriptors

from model import (
    ELEMENT_SYMBOLS, FUNCTIONAL_GROUPS, AromaticCycle, Atom, Bond, Molecule,
)


class ChemistryExportError(ValueError):
    pass


class ChemistryInputError(ValueError):
    pass


OPSIN_JAVA_DIR = Path("/usr/share/java")
OPSIN_JARS = (
    "opsin-cli.jar", "opsin-core.jar", "automaton.jar", "commons-io.jar",
    "log4j-api.jar", "log4j-core.jar", "woodstox-core.jar",
    "stax2-api.jar", "commons-cli.jar",
)


def molecule_from_input(text: str, input_type: str) -> Molecule:
    text = text.strip()
    if not text:
        raise ChemistryInputError("Enter a SMILES string or chemical name.")
    if "\n" in text or "\r" in text:
        raise ChemistryInputError("Enter one molecule at a time.")
    if input_type == "name":
        java = shutil.which("java")
        jars = [OPSIN_JAVA_DIR / name for name in OPSIN_JARS]
        if java is None or any(not jar.is_file() for jar in jars):
            raise ChemistryInputError(
                "IUPAC name input requires Java and the Ubuntu libopsin-java package."
            )
        try:
            result = subprocess.run(
                [java, "-cp", ":".join(str(jar) for jar in jars),
                 "uk.ac.cam.ch.wwmm.opsin.Cli", "-o", "smi"],
                input=text + "\n", capture_output=True, text=True,
                timeout=20, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ChemistryInputError(f"Could not run OPSIN: {error}") from error
        if result.returncode != 0:
            raise ChemistryInputError(
                f"OPSIN failed to run: {result.stderr.strip() or 'unknown error'}"
            )
        text = result.stdout.strip()
        if not text:
            raise ChemistryInputError("OPSIN could not interpret that chemical name.")
    elif input_type != "smiles":
        raise ChemistryInputError(f"Unknown molecule input type: {input_type}")

    params = Chem.SmilesParserParams()
    params.parseName = False
    source = Chem.MolFromSmiles(text, params)
    if source is None or source.GetNumAtoms() == 0:
        raise ChemistryInputError("Could not interpret the SMILES string.")
    Chem.AssignStereochemistry(source, cleanIt=True, force=True)
    if any(atom.GetIsotope() or atom.GetAtomicNum() == 0 or atom.GetAtomMapNum()
           for atom in source.GetAtoms()):
        raise ChemistryInputError(
            "Isotopes, wildcard atoms, and atom maps are not supported in drawings."
        )
    if any(bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in source.GetBonds()):
        raise ChemistryInputError(
            "Double-bond stereochemistry is not yet supported in imported drawings."
        )
    if any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
           and not atom.HasProp("_CIPCode") for atom in source.GetAtoms()):
        raise ChemistryInputError("This atom stereochemistry is not supported.")

    source_smiles = Chem.MolToSmiles(source, isomericSmiles=True)
    cycles = [
        AromaticCycle(tuple(ring), "kekule")
        for ring in Chem.GetSymmSSSR(source)
        if all(
            source.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)]).GetIsAromatic()
            for i in range(len(ring))
        )
    ]
    drawing = Chem.Mol(source)
    try:
        Chem.Kekulize(drawing, clearAromaticFlags=True)
        rdDepictor.Compute2DCoords(drawing)
    except (RuntimeError, ValueError) as error:
        raise ChemistryInputError(f"Could not draw this molecule: {error}") from error

    result = Molecule()
    conformer = drawing.GetConformer()
    for atom in drawing.GetAtoms():
        point = conformer.GetAtomPosition(atom.GetIdx())
        original = source.GetAtomWithIdx(atom.GetIdx())
        result.atoms.append(
            Atom(
                atom.GetSymbol(), point.x * 28, -point.y * 28,
                formal_charge=atom.GetFormalCharge(),
                radical_electrons=atom.GetNumRadicalElectrons(),
                explicit_hydrogens=atom.GetNumExplicitHs(),
                chirality=original.GetProp("_CIPCode") if original.HasProp("_CIPCode") else None,
            )
        )
    orders = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
    }
    for bond in drawing.GetBonds():
        if bond.GetBondType() not in orders:
            raise ChemistryInputError("This molecule contains an unsupported bond type.")
        result.bonds.append(
            Bond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), orders[bond.GetBondType()])
        )
    result.aromatic_cycles = cycles
    try:
        round_trip = canonical_smiles(result)
    except ChemistryExportError as error:
        raise ChemistryInputError(f"This molecule cannot be represented: {error}") from error
    if round_trip != source_smiles:
        raise ChemistryInputError(
            "This molecule contains hydrogen or stereochemical details "
            "that the sketcher cannot represent."
        )
    return result


@dataclass(frozen=True)
class MolecularAnalysis:
    formula: str
    exact_mass: float
    molecular_weight: float
    elemental_percentages: tuple[tuple[str, float], ...]


def _base_explicit_hydrogen_count(atom: Atom) -> int:
    # Heteroatom template hydrogens describe the neutral valence state.
    if atom.formal_charge and atom.symbol != "C":
        return 0
    return atom.explicit_hydrogens


def explicit_hydrogen_count(atom: Atom) -> int:
    return max(0, _base_explicit_hydrogen_count(atom) - atom.hydrogen_reduction)


def _sketch_rdkit_atom(atom: Atom) -> Chem.Atom:
    rdkit_atom = Chem.Atom(atom.symbol)
    rdkit_atom.SetFormalCharge(atom.formal_charge)
    rdkit_atom.SetNumRadicalElectrons(atom.radical_electrons)
    explicit_hydrogens = _base_explicit_hydrogen_count(atom)
    rdkit_atom.SetNumExplicitHs(explicit_hydrogens)
    if atom.symbol == "C":
        rdkit_atom.SetNoImplicit(
            atom.radical_electrons != 0
            or (atom.lone_pairs != 0 and atom.formal_charge == 0)
        )
    if explicit_hydrogens:
        rdkit_atom.SetNoImplicit(True)
    return rdkit_atom


def _add_sketch_atoms(
    editable: Chem.RWMol, molecule: Molecule, indices: list[int],
    allow_detached_groups: bool = False,
) -> list[int]:
    fragments: list[tuple[int, Chem.Mol]] = []
    extra_anchors: list[int] = []
    for index in indices:
        issue = molecule.atom_label_issue(index)
        detached_group = (
            allow_detached_groups and molecule.atoms[index].label_kind == "group"
            and not any(index in (bond.first, bond.second) for bond in molecule.bonds)
        )
        if issue and not detached_group:
            raise ChemistryExportError(f"Atom {index + 1}: {issue}")
        atom = molecule.atoms[index]
        if atom.label_kind == "group":
            fragment = Chem.MolFromSmiles(FUNCTIONAL_GROUPS[atom.symbol][1])
            if fragment is None:
                raise ChemistryExportError(f"Cannot expand functional group {atom.symbol}.")
            attached_hydrogens = None
            if detached_group:
                attached = Chem.RWMol(fragment)
                dummy = attached.AddAtom(Chem.Atom(0))
                attached.AddBond(0, dummy, Chem.BondType.SINGLE)
                attached_molecule = attached.GetMol()
                Chem.SanitizeMol(attached_molecule)
                attached_hydrogens = attached_molecule.GetAtomWithIdx(0).GetTotalNumHs()
            Chem.Kekulize(fragment, clearAromaticFlags=True)
            root = Chem.Atom(fragment.GetAtomWithIdx(0))
            if attached_hydrogens is not None:
                root.SetNumExplicitHs(attached_hydrogens)
                root.SetNoImplicit(True)
            editable.AddAtom(root)
            fragments.append((len(editable.GetAtoms()) - 1, fragment))
        else:
            editable.AddAtom(_sketch_rdkit_atom(atom))
    for root, fragment in fragments:
        fragment_indices = [root]
        for fragment_atom in list(fragment.GetAtoms())[1:]:
            fragment_indices.append(editable.AddAtom(Chem.Atom(fragment_atom)))
            extra_anchors.append(indices[root])
        for bond in fragment.GetBonds():
            editable.AddBond(
                fragment_indices[bond.GetBeginAtomIdx()],
                fragment_indices[bond.GetEndAtomIdx()],
                bond.GetBondType(),
            )
    return extra_anchors


def add_benzene_fused_to_bond(
    molecule: Molecule,
    bond_index: int,
    color: str = "black",
    side_point: tuple[float, float] | None = None,
) -> None:
    if not 0 <= bond_index < len(molecule.bonds):
        raise IndexError("Attachment bond does not exist")
    if molecule.bonds[bond_index].stereo != "plain":
        raise ValueError("A stereochemical bond cannot be part of a benzene ring.")
    before = molecule.snapshot()
    preview = Molecule()
    preview.default_vertex_dots = molecule.default_vertex_dots
    preview._restore(before)
    preview.add_ring_fused_to_bond(bond_index, "benzene", color, side_point)

    cycle_edges = [
        {
            tuple(sorted((vertex, cycle.atom_indices[(i + 1) % len(cycle.atom_indices)])))
            for i, vertex in enumerate(cycle.atom_indices)
        }
        for cycle in preview.aromatic_cycles
    ]
    affected_edges = cycle_edges[-1].copy()
    while True:
        expanded = affected_edges | set().union(
            *(edges for edges in cycle_edges if edges & affected_edges)
        )
        if expanded == affected_edges:
            break
        affected_edges = expanded
    aromatic_edges = set().union(*cycle_edges)
    aromatic_atoms = {index for edge in aromatic_edges for index in edge}
    original_hydrogens = implicit_hydrogen_counts(molecule)
    component = {preview.bonds[bond_index].first}
    while True:
        expanded = component | {
            endpoint
            for bond in preview.bonds
            if bond.first in component or bond.second in component
            for endpoint in (bond.first, bond.second)
        }
        if expanded == component:
            break
        component = expanded
    indices = sorted(component)
    index_map = {index: position for position, index in enumerate(indices)}
    editable = Chem.RWMol()
    _add_sketch_atoms(editable, preview, indices)
    for index in indices:
        atom = preview.atoms[index]
        rdkit_atom = editable.GetAtomWithIdx(index_map[index])
        if (
            index in aromatic_atoms and index < len(original_hydrogens)
            and atom.label_kind == "element" and atom.symbol == "N" and not atom.formal_charge
            and not atom.explicit_hydrogens and original_hydrogens[index]
        ):
            rdkit_atom.SetNumExplicitHs(original_hydrogens[index])
            rdkit_atom.SetNoImplicit(True)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for bond in preview.bonds:
        if bond.first not in component or bond.second not in component:
            continue
        edge = tuple(sorted((bond.first, bond.second)))
        first, second = index_map[bond.first], index_map[bond.second]
        if edge in aromatic_edges:
            editable.GetAtomWithIdx(first).SetIsAromatic(True)
            editable.GetAtomWithIdx(second).SetIsAromatic(True)
            editable.AddBond(first, second, Chem.BondType.AROMATIC)
        else:
            editable.AddBond(first, second, orders[bond.order])
    _apply_hydrogen_reductions(editable, preview, indices)
    try:
        rdkit_molecule = editable.GetMol()
        Chem.SanitizeMol(rdkit_molecule)
        Chem.Kekulize(rdkit_molecule, clearAromaticFlags=True)
    except (RuntimeError, ValueError) as error:
        raise ValueError(
            f"Cannot form a valid benzene ring on this bond: {error}"
        ) from error
    for bond in preview.bonds:
        if tuple(sorted((bond.first, bond.second))) in affected_edges:
            rdkit_bond = rdkit_molecule.GetBondBetweenAtoms(
                index_map[bond.first], index_map[bond.second]
            )
            order = int(rdkit_bond.GetBondTypeAsDouble())
            if bond.stereo != "plain" and order != 1:
                raise ValueError("A stereochemical bond cannot become a double bond.")
            bond.order = order
    molecule._restore(preview.snapshot())
    molecule.commit(before)


def _charged_delocalized_edges(molecule: Molecule) -> set[tuple[int, int]]:
    partial_bonds = [bond for bond in molecule.bonds if bond.order == 1 and bond.partial]
    if not partial_bonds or not any(
        atom.label_kind == "element" and atom.symbol == "C" and atom.formal_charge
        for atom in molecule.atoms
    ):
        return set()
    graph = Chem.RWMol()
    for _ in molecule.atoms:
        graph.AddAtom(Chem.Atom(0))
    for bond in partial_bonds:
        graph.AddBond(bond.first, bond.second, Chem.BondType.SINGLE)
    edges = set()
    for ring in Chem.GetSymmSSSR(graph.GetMol()):
        if not any(
            molecule.atoms[index].label_kind == "element"
            and molecule.atoms[index].symbol == "C"
            and molecule.atoms[index].formal_charge
            for index in ring
        ):
            continue
        edges.update(
            tuple(sorted((first, ring[(index + 1) % len(ring)])))
            for index, first in enumerate(ring)
        )
    return edges


def _sketch_bond_type(
    bond: Bond, *, fractional: bool, aromatic_edges: set[tuple[int, int]]
) -> Chem.BondType:
    if tuple(sorted((bond.first, bond.second))) in aromatic_edges:
        return Chem.BondType.AROMATIC
    if fractional and bond.partial:
        return {
            1: Chem.BondType.ONEANDAHALF,
            2: Chem.BondType.TWOANDAHALF,
        }[bond.order]
    return {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }[bond.order]


def _prepare_delocalized_hydrogens(
    editable: Chem.RWMol, molecule: Molecule, aromatic_edges: set[tuple[int, int]]
) -> set[int]:
    synthetic_hydrogens = set()
    aromatic_atoms = {index for edge in aromatic_edges for index in edge}
    for index in aromatic_atoms:
        atom = editable.GetAtomWithIdx(index)
        source = molecule.atoms[index]
        if (
            source.label_kind == "element" and source.symbol == "C"
            and abs(source.formal_charge) == 1 and not source.radical_electrons
            and not atom.GetNoImplicit()
            and not atom.GetNumExplicitHs() and atom.GetDegree() == 2
            and all(bond.GetBondType() == Chem.BondType.AROMATIC for bond in atom.GetBonds())
        ):
            # RDKit needs [cH+] / [cH-] specified explicitly for these rings.
            atom.SetNumExplicitHs(1)
            atom.SetNoImplicit(True)
            synthetic_hydrogens.add(index)
    return synthetic_hydrogens


def implicit_hydrogen_counts(molecule: Molecule) -> list[int]:
    editable = Chem.RWMol()
    for atom in molecule.atoms:
        if atom.label_kind != "element" or atom.symbol not in ELEMENT_SYMBOLS:
            editable.AddAtom(Chem.Atom(0))
        else:
            editable.AddAtom(_sketch_rdkit_atom(atom))
    aromatic_edges = _charged_delocalized_edges(molecule)
    for bond in molecule.bonds:
        editable.AddBond(
            bond.first, bond.second,
            _sketch_bond_type(bond, fractional=True, aromatic_edges=aromatic_edges),
        )
    synthetic_hydrogens = _prepare_delocalized_hydrogens(editable, molecule, aromatic_edges)
    result = editable.GetMol()
    result.UpdatePropertyCache(strict=False)
    return [
        max(
            0,
            atom.GetNumImplicitHs() + (atom.GetIdx() in synthetic_hydrogens)
            - max(
                0,
                molecule.atoms[atom.GetIdx()].hydrogen_reduction
                - _base_explicit_hydrogen_count(molecule.atoms[atom.GetIdx()]),
            ),
        )
        for atom in result.GetAtoms()
    ]


def _apply_hydrogen_reductions(
    editable: Chem.RWMol, molecule: Molecule, indices: list[int]
) -> None:
    if not any(molecule.atoms[index].hydrogen_reduction for index in indices):
        return
    implicit = implicit_hydrogen_counts(molecule)
    for rdkit_index, index in enumerate(indices):
        atom = molecule.atoms[index]
        if atom.label_kind == "element" and atom.hydrogen_reduction:
            target = editable.GetAtomWithIdx(rdkit_index)
            target.SetNumExplicitHs(explicit_hydrogen_count(atom) + implicit[index])
            target.SetNoImplicit(True)


def build_rdkit_molecule(
    molecule: Molecule, *, _allow_detached_groups: bool = False,
    _fractional_bonds: bool = False,
) -> Chem.Mol:
    if not molecule.atoms:
        raise ChemistryExportError("Draw a molecule before exporting it.")

    editable = Chem.RWMol()
    chiral_atoms = []
    try:
        extra_anchors = _add_sketch_atoms(
            editable, molecule, list(range(len(molecule.atoms))),
            allow_detached_groups=_allow_detached_groups,
        )
        for index, atom in enumerate(molecule.atoms):
            if atom.chirality is not None:
                chiral_atoms.append((index, atom.chirality))
        aromatic_edges = _charged_delocalized_edges(molecule) if _fractional_bonds else set()
        for bond in molecule.bonds:
            if bond.first >= len(molecule.atoms) or bond.second >= len(molecule.atoms):
                raise ChemistryExportError("A bond refers to a missing atom.")
            editable.AddBond(
                bond.first, bond.second,
                _sketch_bond_type(
                    bond, fractional=_fractional_bonds, aromatic_edges=aromatic_edges
                ),
            )
        _prepare_delocalized_hydrogens(editable, molecule, aromatic_edges)
        _apply_hydrogen_reductions(editable, molecule, list(range(len(molecule.atoms))))
        result = editable.GetMol()
        conformer = Chem.Conformer(editable.GetNumAtoms())
        for index, atom in enumerate(molecule.atoms):
            conformer.SetAtomPosition(index, (atom.x / 64, -atom.y / 64, 0.0))
        for offset, anchor in enumerate(extra_anchors, start=len(molecule.atoms)):
            atom = molecule.atoms[anchor]
            conformer.SetAtomPosition(offset, (atom.x / 64, -atom.y / 64, 0.0))
        result.AddConformer(conformer, assignId=True)
        Chem.SanitizeMol(result)
        for bond in molecule.bonds:
            result.GetBondBetweenAtoms(bond.first, bond.second).SetBondDir(
                {
                    "plain": Chem.BondDir.NONE,
                    "wedge": Chem.BondDir.BEGINWEDGE,
                    "hashed": Chem.BondDir.BEGINDASH,
                    "wavy": Chem.BondDir.NONE,
                }[bond.stereo]
            )
        Chem.AssignChiralTypesFromBondDirs(result, replaceExistingTags=True)
        Chem.AssignStereochemistry(result, cleanIt=True, force=True)
        for index, desired in chiral_atoms:
            rdkit_atom = result.GetAtomWithIdx(index)
            rdkit_atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            Chem.AssignStereochemistry(result, cleanIt=True, force=True)
            if not rdkit_atom.HasProp("_CIPCode") or rdkit_atom.GetProp("_CIPCode") != desired:
                rdkit_atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                Chem.AssignStereochemistry(result, cleanIt=True, force=True)
            if (
                not rdkit_atom.HasProp("_CIPCode")
                or rdkit_atom.GetProp("_CIPCode") != desired
            ):
                raise ChemistryExportError(
                    f"Atom {index + 1} is not a valid stereocenter for {desired} chirality."
                )
        return result
    except ChemistryExportError:
        raise
    except (RuntimeError, ValueError, KeyError) as error:
        raise ChemistryExportError(
            f"RDKit could not interpret this structure: {error}"
        ) from error


def analyze_molecule(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> MolecularAnalysis | None:
    if not molecule.atoms:
        return None

    selection_requested = selected_atoms is not None or selected_bonds is not None
    requested_atoms = {
        index for index in (selected_atoms or set())
        if 0 <= index < len(molecule.atoms)
    }
    requested_bonds = {
        index for index in (selected_bonds or set())
        if 0 <= index < len(molecule.bonds)
    }
    if selection_requested:
        atom_indices = requested_atoms.copy()
        for bond_index in requested_bonds:
            bond = molecule.bonds[bond_index]
            atom_indices.update((bond.first, bond.second))
        if not atom_indices:
            return None
        bond_indices = requested_bonds | {
            index
            for index, bond in enumerate(molecule.bonds)
            if bond.first in atom_indices and bond.second in atom_indices
        }
        source_indices = sorted(atom_indices)
        for index in source_indices:
            issue = molecule.atom_label_issue(index)
            if issue:
                raise ChemistryExportError(f"Atom {index + 1}: {issue}")
        index_map = {
            source_index: index for index, source_index in enumerate(source_indices)
        }
    else:
        source_indices = list(range(len(molecule.atoms)))
        bond_indices = set(range(len(molecule.bonds)))
        index_map = {index: index for index in source_indices}

    analysis_molecule = Molecule()
    analysis_molecule.atoms = [
        replace(molecule.atoms[index], chirality=None)
        for index in source_indices
    ]
    analysis_molecule.bonds = [
        Bond(
            index_map[molecule.bonds[index].first],
            index_map[molecule.bonds[index].second],
            molecule.bonds[index].order,
            molecule.bonds[index].color,
            "plain",
            partial=molecule.bonds[index].partial,
        )
        for index in sorted(bond_indices)
    ]

    rdkit_molecule = build_rdkit_molecule(
        analysis_molecule, _allow_detached_groups=selection_requested,
        _fractional_bonds=True,
    )
    formula = rdMolDescriptors.CalcMolFormula(rdkit_molecule)
    exact_mass = Descriptors.ExactMolWt(rdkit_molecule)
    molecular_weight = Descriptors.MolWt(rdkit_molecule)

    element_counts: dict[str, int] = {}
    for atom in rdkit_molecule.GetAtoms():
        symbol = atom.GetSymbol()
        element_counts[symbol] = element_counts.get(symbol, 0) + 1
        hydrogen_count = atom.GetTotalNumHs()
        if hydrogen_count:
            element_counts["H"] = element_counts.get("H", 0) + hydrogen_count

    periodic_table = Chem.GetPeriodicTable()
    elemental_masses = {
        symbol: periodic_table.GetAtomicWeight(
            periodic_table.GetAtomicNumber(symbol)
        ) * count
        for symbol, count in element_counts.items()
    }
    total_elemental_mass = sum(elemental_masses.values())
    ordered_symbols = sorted(element_counts)
    if "C" in element_counts:
        ordered_symbols = ["C"]
        if "H" in element_counts:
            ordered_symbols.append("H")
        ordered_symbols.extend(
            sorted(symbol for symbol in element_counts if symbol not in ("C", "H"))
        )
    elemental_percentages = tuple(
        (symbol, elemental_masses[symbol] / total_elemental_mass * 100)
        for symbol in ordered_symbols
    )
    return MolecularAnalysis(
        formula,
        exact_mass,
        molecular_weight,
        elemental_percentages,
    )


def export_source(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> tuple[Molecule, bool]:
    """Return the molecule to export and whether it is a partial selection."""
    selection_requested = bool(selected_atoms or selected_bonds)
    if not selection_requested:
        return molecule, False
    atom_indices = {
        index for index in (selected_atoms or set()) if 0 <= index < len(molecule.atoms)
    }
    for bond_index in selected_bonds or set():
        if 0 <= bond_index < len(molecule.bonds):
            bond = molecule.bonds[bond_index]
            atom_indices.update((bond.first, bond.second))
    if not atom_indices:
        return molecule, False
    source_indices = sorted(atom_indices)
    for index in source_indices:
        issue = molecule.atom_label_issue(index)
        if issue:
            raise ChemistryExportError(f"Atom {index + 1}: {issue}")
    index_map = {source: position for position, source in enumerate(source_indices)}
    complete = {
        index
        for index in source_indices
        if all(
            (bond.second if bond.first == index else bond.first) in atom_indices
            for bond in molecule.bonds
            if index in (bond.first, bond.second)
        )
    }
    subset = Molecule()
    subset.atoms = [
        replace(
            molecule.atoms[index],
            chirality=molecule.atoms[index].chirality if index in complete else None,
        )
        for index in source_indices
    ]
    subset.bonds = [
        Bond(
            index_map[bond.first], index_map[bond.second], bond.order, bond.color,
            bond.stereo,
        )
        for bond in molecule.bonds
        if bond.first in atom_indices and bond.second in atom_indices
    ]
    return subset, True


def canonical_smiles(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> str:
    source, partial = export_source(molecule, selected_atoms, selected_bonds)
    rdkit_mol = build_rdkit_molecule(source, _allow_detached_groups=partial)
    try:
        return Chem.MolToSmiles(rdkit_mol, canonical=True)
    except (RuntimeError, ValueError) as error:
        raise ChemistryExportError(
            f"Could not generate canonical SMILES: {error}"
        ) from error


def inchi_string(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> str:
    source, partial = export_source(molecule, selected_atoms, selected_bonds)
    rdkit_mol = build_rdkit_molecule(source, _allow_detached_groups=partial)
    if getattr(inchi, "INCHI_AVAILABLE", False):
        try:
            result = inchi.MolToInchi(rdkit_mol)
        except (RuntimeError, ValueError) as error:
            raise ChemistryExportError(f"Could not generate InChI: {error}") from error
    else:
        executable = shutil.which("obabel")
        if executable is None:
            raise ChemistryExportError(
                "This RDKit build has no InChI support. Install Open Babel to enable InChI export."
            )
        try:
            output = subprocess.run(
                [executable, "-ismi", "-oinchi"],
                input=Chem.MolToSmiles(
                    rdkit_mol, canonical=True, isomericSmiles=True
                ),
                text=True,
                capture_output=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            detail = (
                error.stderr.strip()
                if isinstance(error, subprocess.CalledProcessError)
                else str(error)
            )
            raise ChemistryExportError(f"Could not generate InChI: {detail}") from error
        except (RuntimeError, ValueError) as error:
            raise ChemistryExportError(f"Could not generate InChI: {error}") from error
        result = next(
            (line.strip() for line in output.stdout.splitlines() if line.startswith("InChI=")),
            "",
        )
    if not result:
        raise ChemistryExportError("No available InChI converter produced a result.")
    return result


def xyz_coordinates(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> str:
    source, partial = export_source(molecule, selected_atoms, selected_bonds)
    try:
        rdkit_mol = Chem.AddHs(
            build_rdkit_molecule(source, _allow_detached_groups=partial)
        )
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = 24301
        parameters.numThreads = 1
        if AllChem.EmbedMolecule(rdkit_mol, parameters) < 0:
            raise ChemistryExportError(
                "RDKit could not generate 3D coordinates for this structure."
            )
        if AllChem.MMFFHasAllMoleculeParams(rdkit_mol):
            AllChem.MMFFOptimizeMolecule(rdkit_mol, maxIters=1000)
        elif AllChem.UFFHasAllMoleculeParams(rdkit_mol):
            AllChem.UFFOptimizeMolecule(rdkit_mol, maxIters=1000)
        else:
            raise ChemistryExportError(
                "RDKit has no MMFF or UFF parameters for one or more atoms."
            )
    except ChemistryExportError:
        raise
    except (RuntimeError, ValueError) as error:
        raise ChemistryExportError(
            f"Could not generate XYZ coordinates: {error}"
        ) from error

    conformer = rdkit_mol.GetConformer()
    lines = [
        str(rdkit_mol.GetNumAtoms()),
        "Generated by JDRaw using RDKit ETKDG/MMFF-UFF (angstrom)",
    ]
    for atom in rdkit_mol.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"{atom.GetSymbol():<2} {position.x: .6f} {position.y: .6f} {position.z: .6f}"
        )
    return "\n".join(lines)
