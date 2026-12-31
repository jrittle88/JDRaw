from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import Chem
from rdkit.Chem import (
    AllChem, Descriptors, inchi, rdDepictor, rdForceFieldHelpers, rdMolDescriptors,
    rdMolTransforms,
)

from model import (
    ELEMENT_SYMBOLS, AromaticCycle, Atom, Bond, Molecule, group_definition,
    is_group_atom,
)
from vsepr import assign_sites, ideal_directions, rotation_onto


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


def _smiles_from_inchi(text: str) -> str:
    if getattr(inchi, "INCHI_AVAILABLE", False):
        source = inchi.MolFromInchi(text, sanitize=True, removeHs=True, logLevel=None)
        if source is None or source.GetNumAtoms() == 0:
            raise ChemistryInputError("Could not interpret the pasted InChI string.")
        return Chem.MolToSmiles(source, isomericSmiles=True)
    executable = shutil.which("obabel")
    if executable is None:
        raise ChemistryInputError(
            "This RDKit build has no InChI support. Install Open Babel to paste InChI."
        )
    try:
        output = subprocess.run(
            [executable, "-iinchi", "-osmi"], input=text + "\n", text=True,
            capture_output=True, timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ChemistryInputError(f"Could not run Open Babel: {error}") from error
    smiles = output.stdout.split()[0] if output.stdout.split() else ""
    if output.returncode != 0 or not smiles or Chem.MolFromSmiles(smiles) is None:
        raise ChemistryInputError("Could not interpret the pasted InChI string.")
    return smiles


def molecule_from_clipboard_text(text: str) -> Molecule:
    """Convert pasted SMILES or InChI text (one structure, optional trailing name)."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ChemistryInputError("The clipboard text is empty.")
    if len(lines) > 1:
        raise ChemistryInputError("Paste one SMILES or InChI string at a time.")
    token = lines[0].split()[0]
    if re.fullmatch(r"(InChIKey=)?[A-Z]{14}-[A-Z]{10}-[A-Z]", token):
        raise ChemistryInputError(
            "An InChIKey cannot be converted to a structure; paste the full InChI."
        )
    if token.startswith("InChI="):
        token = _smiles_from_inchi(token)
    elif Chem.MolFromSmiles(token) is None:
        raise ChemistryInputError(
            "The clipboard text is not a recognizable SMILES or InChI string."
        )
    return molecule_from_input(token, "smiles")


def _opsin_smiles(name: str) -> str:
    """Convert a chemical name to SMILES with the locally installed OPSIN."""
    java = shutil.which("java")
    jars = [OPSIN_JAVA_DIR / jar for jar in OPSIN_JARS]
    if java is None or any(not jar.is_file() for jar in jars):
        raise ChemistryInputError(
            "IUPAC name input requires Java and the Ubuntu libopsin-java package."
        )
    try:
        result = subprocess.run(
            [java, "-cp", ":".join(str(jar) for jar in jars),
             "uk.ac.cam.ch.wwmm.opsin.Cli", "-o", "smi"],
            input=name + "\n", capture_output=True, text=True,
            timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ChemistryInputError(f"Could not run OPSIN: {error}") from error
    if result.returncode != 0:
        raise ChemistryInputError(
            f"OPSIN failed to run: {result.stderr.strip() or 'unknown error'}"
        )
    smiles = result.stdout.strip()
    if not smiles:
        raise ChemistryInputError("OPSIN could not interpret that chemical name.")
    return smiles


def molecule_from_input(text: str, input_type: str) -> Molecule:
    text = text.strip()
    if not text:
        raise ChemistryInputError("Enter a SMILES string or chemical name.")
    if "\n" in text or "\r" in text:
        raise ChemistryInputError("Enter one molecule at a time.")
    if input_type == "name":
        text = _opsin_smiles(text)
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
        # Dative bonds are drawn as plain bonds; export infers them again from valence.
        Chem.BondType.DATIVE: 1,
    }
    for bond in drawing.GetBonds():
        if bond.GetBondType() not in orders:
            raise ChemistryInputError("This molecule contains an unsupported bond type.")
        result.bonds.append(
            Bond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), orders[bond.GetBondType()])
        )
    result.aromatic_cycles = cycles
    try:
        drawn = _stereo_export_molecule(result, False)
        # Alkenes the SMILES left unspecified are drawn with some geometry; ignore it here.
        for bond in drawn.GetBonds():
            original = source.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            if original is not None and original.GetStereo() == Chem.BondStereo.STEREONONE:
                bond.SetStereo(Chem.BondStereo.STEREONONE)
        round_trip = Chem.MolToSmiles(drawn, canonical=True)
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
            allow_detached_groups and is_group_atom(molecule.atoms[index])
            and not any(index in (bond.first, bond.second) for bond in molecule.bonds)
        )
        if issue and not detached_group:
            raise ChemistryExportError(f"Atom {index + 1}: {issue}")
        atom = molecule.atoms[index]
        if is_group_atom(atom):
            fragment = Chem.MolFromSmiles(group_definition(atom.symbol).smiles)
            if fragment is None:
                raise ChemistryExportError(f"Cannot expand functional group {atom.symbol}.")
            # The root keeps its one-attachment H count (NH2 stays NH2 when it also binds a metal).
            attached = Chem.RWMol(fragment)
            dummy = attached.AddAtom(Chem.Atom(0))
            attached.AddBond(0, dummy, Chem.BondType.SINGLE)
            attached_molecule = attached.GetMol()
            Chem.SanitizeMol(attached_molecule)
            attached_hydrogens = attached_molecule.GetAtomWithIdx(0).GetTotalNumHs()
            Chem.Kekulize(fragment, clearAromaticFlags=True)
            root = Chem.Atom(fragment.GetAtomWithIdx(0))
            root.SetNumExplicitHs(attached_hydrogens)
            root.SetNoImplicit(True)
            # Free valence on a standalone root (CH2) is for sketch bonds, not radicals.
            root.SetNumRadicalElectrons(0)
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
    if bond.stereo == "haptic":
        return Chem.BondType.DATIVE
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


def _prepare_haptic_ligands(editable: Chem.RWMol, molecule: Molecule) -> dict[int, int]:
    """Give η-bonded ligand atoms (e.g. Cp carbons) their sp² hydrogen count.

    Each such atom shares one electron with the delocalized π system bound to the metal,
    so a Cp ring carbon with two ring bonds carries one hydrogen. Returns the hydrogens
    added per atom so callers can report them as implicit.
    """
    donors = {bond.first for bond in molecule.bonds if bond.stereo == "haptic"}
    added = {}
    table = Chem.GetPeriodicTable()
    for index in donors:
        source = molecule.atoms[index]
        atom = editable.GetAtomWithIdx(index)
        if source.label_kind != "element" or atom.GetNoImplicit() or not atom.GetAtomicNum():
            continue
        bonds = [bond for bond in atom.GetBonds() if bond.GetBondType() != Chem.BondType.DATIVE]
        valence = sum(bond.GetBondTypeAsDouble() for bond in bonds)
        multiple = any(bond.GetBondTypeAsDouble() > 1 for bond in bonds)
        default = table.GetDefaultValence(atom.GetAtomicNum())
        if default < 0:
            continue
        hydrogens = max(0, int(round(
            default - valence - (0 if multiple else 1)
            - atom.GetNumRadicalElectrons() - abs(atom.GetFormalCharge())
        )))
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + hydrogens)
        atom.SetNoImplicit(True)
        added[index] = hydrogens
    return added


_DONOR_ELEMENTS = frozenset({7, 8, 9, 15, 16, 17, 33, 34, 35, 51, 52, 53})
_LEWIS_ACIDS = frozenset({5, 13, 31, 49, 81})


def _donor_valence(number: int) -> int:
    return {15: 3, 16: 2, 17: 1}[Chem.GetPeriodicTable().GetNOuterElecs(number) + 10]


def _bonded_valence(atom: Chem.Atom) -> float:
    total = float(atom.GetNumExplicitHs())
    for bond in atom.GetBonds():
        if bond.GetBondType() == Chem.BondType.DATIVE:
            total += bond.GetEndAtomIdx() == atom.GetIdx()
        else:
            total += bond.GetBondTypeAsDouble()
    return total


def _is_metal(atom: Chem.Atom) -> bool:
    return -1 in Chem.GetPeriodicTable().GetValenceList(atom.GetAtomicNum())


def _resolve_coordination(editable: Chem.RWMol, implied: list[str] | None = None) -> None:
    """Reinterpret over-valent donors as dative ligands or Lewis acid-base adducts.

    A neutral N, O, S, P or halogen drawn with one bond too many is a donor: its bonds to
    metals become dative, and a bond to a four-coordinate B/Al/Ga/In/Tl becomes a
    charge-separated adduct (D+ -> A-). When ``implied`` is given, remaining atoms that
    exceed every allowed valence get the obvious formal charge, which is recorded there.
    """
    table = Chem.GetPeriodicTable()

    def overvalent_donor(atom: Chem.Atom) -> bool:
        return (atom.GetAtomicNum() in _DONOR_ELEMENTS and atom.GetFormalCharge() == 0
                and _bonded_valence(atom) > _donor_valence(atom.GetAtomicNum()))

    for donor in list(editable.GetAtoms()):
        for bond in list(donor.GetBonds()):
            if not overvalent_donor(donor):
                break
            metal = bond.GetOtherAtom(donor)
            if bond.GetBondType() != Chem.BondType.SINGLE or not _is_metal(metal):
                continue
            first, second = donor.GetIdx(), metal.GetIdx()
            editable.RemoveBond(first, second)
            editable.AddBond(first, second, Chem.BondType.DATIVE)
            donor = editable.GetAtomWithIdx(first)
    for acid in editable.GetAtoms():
        if (acid.GetAtomicNum() not in _LEWIS_ACIDS or acid.GetFormalCharge()
                or _bonded_valence(acid) != 4):
            continue
        donor = next((bond.GetOtherAtom(acid) for bond in acid.GetBonds()
                      if bond.GetBondType() == Chem.BondType.SINGLE
                      and overvalent_donor(bond.GetOtherAtom(acid))), None)
        if donor is not None:
            donor.SetFormalCharge(1)
            acid.SetFormalCharge(-1)
    if implied is None:
        return
    for atom in editable.GetAtoms():
        number = atom.GetAtomicNum()
        valences = list(table.GetValenceList(number)) if number else [-1]
        if atom.GetFormalCharge() or -1 in valences:
            continue
        if _bonded_valence(atom) != max(valences) + 1:
            continue
        if number in _LEWIS_ACIDS:
            atom.SetFormalCharge(-1)
        elif number in _DONOR_ELEMENTS:
            atom.SetFormalCharge(1)
        else:
            continue
        note = f"{atom.GetSymbol()}{'-' if atom.GetFormalCharge() < 0 else '+'}"
        if note not in implied:
            implied.append(note)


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
    haptic_hydrogens = _prepare_haptic_ligands(editable, molecule)
    _resolve_coordination(editable)
    result = editable.GetMol()
    result.UpdatePropertyCache(strict=False)
    return [
        max(
            0,
            atom.GetNumImplicitHs() + (atom.GetIdx() in synthetic_hydrogens)
            + haptic_hydrogens.get(atom.GetIdx(), 0)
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
    _fractional_bonds: bool = False, _implied_charges: list[str] | None = None,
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
        _prepare_haptic_ligands(editable, molecule)
        _apply_hydrogen_reductions(editable, molecule, list(range(len(molecule.atoms))))
        _resolve_coordination(editable, _implied_charges)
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
                }.get(bond.stereo, Chem.BondDir.NONE)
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
            "haptic" if molecule.bonds[index].stereo == "haptic" else "plain",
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
    rdkit_mol = _stereo_export_molecule(source, partial)
    try:
        return Chem.MolToSmiles(rdkit_mol, canonical=True)
    except (RuntimeError, ValueError) as error:
        raise ChemistryExportError(
            f"Could not generate canonical SMILES: {error}"
        ) from error


def _stereo_export_molecule(source: Molecule, partial: bool) -> Chem.Mol:
    """Build an export molecule whose E/Z double bonds follow the drawn geometry."""
    rdkit_mol = build_rdkit_molecule(source, _allow_detached_groups=partial)
    try:
        _assign_drawn_double_bond_stereo(rdkit_mol, source)
    except (RuntimeError, ValueError) as error:
        raise ChemistryExportError(f"Could not read alkene geometry: {error}") from error
    return rdkit_mol


def inchi_string(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
) -> str:
    source, partial = export_source(molecule, selected_atoms, selected_bonds)
    return _rdkit_inchi(_stereo_export_molecule(source, partial))


def _rdkit_inchi(rdkit_mol: Chem.Mol) -> str:
    if getattr(inchi, "INCHI_AVAILABLE", False):
        try:
            result = inchi.MolToInchi(rdkit_mol)
        except (RuntimeError, ValueError) as error:
            raise ChemistryExportError(f"Could not generate InChI: {error}") from error
    else:
        try:
            smiles = Chem.MolToSmiles(
                _without_metal_dative_bonds(rdkit_mol), canonical=True, isomericSmiles=True
            )
        except (RuntimeError, ValueError) as error:
            raise ChemistryExportError(f"Could not generate InChI: {error}") from error
        result = next(
            (line.strip() for line in _open_babel(smiles, "-ismi", "-oinchi").splitlines()
             if line.startswith("InChI=")),
            "",
        )
    if not result:
        raise ChemistryExportError("No available InChI converter produced a result.")
    return result


def _without_metal_dative_bonds(rdkit_mol: Chem.Mol) -> Chem.Mol:
    """Disconnect dative metal bonds, as standard InChI does; Open Babel cannot read them."""
    bonds = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in rdkit_mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.DATIVE
        and (_is_metal(bond.GetBeginAtom()) or _is_metal(bond.GetEndAtom()))
    ]
    if not bonds:
        return rdkit_mol
    editable = Chem.RWMol(rdkit_mol)
    for begin, end in bonds:
        editable.RemoveBond(begin, end)
    return editable.GetMol()


def _open_babel(text: str, *formats: str) -> str:
    executable = shutil.which("obabel")
    if executable is None:
        raise ChemistryExportError(
            "This RDKit build has no InChI support. Install Open Babel to enable InChI export."
        )
    try:
        output = subprocess.run(
            [executable, *formats], input=text, text=True,
            capture_output=True, check=True, timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        raise ChemistryExportError(f"Could not generate InChI: {detail}") from error
    return output.stdout


def inchi_key(inchi_text: str) -> str:
    if getattr(inchi, "INCHI_AVAILABLE", False):
        key = inchi.InchiToInchiKey(inchi_text) or ""
    else:
        key = _open_babel(inchi_text + "\n", "-iinchi", "-oinchikey").strip().split()
        key = key[0] if key else ""
    if not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
        raise ChemistryExportError("Could not generate an InChIKey for this structure.")
    return key


PUBCHEM_NAME_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{key}/property/IUPACName/JSON"
)


class IupacNameError(ValueError):
    pass


@dataclass(frozen=True)
class IupacName:
    name: str
    cid: int | None
    verified: bool


def pubchem_iupac_name(key: str, timeout: float = 15.0) -> tuple[str, int | None]:
    """Return PubChem's computed IUPAC name for an InChIKey."""
    import json
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        PUBCHEM_NAME_URL.format(key=key), headers={"User-Agent": "JDRaw"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise IupacNameError(
                "PubChem has no compound matching this structure, so no IUPAC name "
                "could be generated."
            ) from error
        raise IupacNameError(f"PubChem returned an error (HTTP {error.code}).") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise IupacNameError(
            f"Could not reach PubChem ({reason}). IUPAC naming needs an internet connection."
        ) from error
    except ValueError as error:
        raise IupacNameError("PubChem returned an unreadable response.") from error
    properties = payload.get("PropertyTable", {}).get("Properties", [])
    for entry in properties:
        name = str(entry.get("IUPACName", "")).strip()
        if name:
            return name, entry.get("CID")
    raise IupacNameError("PubChem has this compound but no IUPAC name for it.")


def iupac_name(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
    *,
    lookup=pubchem_iupac_name,
    name_to_smiles=_opsin_smiles,
) -> IupacName:
    """Look up the IUPAC name of the drawing and check it with OPSIN.

    The name is only accepted if OPSIN parses it back to the same standard InChI.
    """
    try:
        drawn = inchi_string(molecule, selected_atoms, selected_bonds)
        key = inchi_key(drawn)
    except ChemistryExportError as error:
        raise IupacNameError(str(error)) from error
    name, cid = lookup(key)
    try:
        smiles = name_to_smiles(name)
    except ChemistryInputError:
        return IupacName(name, cid, verified=False)
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None:
        return IupacName(name, cid, verified=False)
    try:
        named = _rdkit_inchi(parsed)
    except ChemistryExportError:
        return IupacName(name, cid, verified=False)
    if named != drawn:
        raise IupacNameError(
            f"PubChem suggested \"{name}\", but that name does not describe exactly the "
            "drawn structure (for example, its stereochemistry differs), so it was rejected."
        )
    return IupacName(name, cid, verified=True)


def has_3d_cleanup(molecule: Molecule, atoms: set[int] | None = None) -> bool:
    """Whether the bonded atoms (all, or those in ``atoms``) carry a 3D-cleanup geometry.

    Atoms drawn in 2D sit at exactly z = 0, so any such atom (e.g. one added after a
    cleanup) or an implausible 3D bond length means the drawing needs a fresh cleanup.
    """
    chosen = set(range(len(molecule.atoms))) if atoms is None else set(atoms)
    bonds = [bond for bond in molecule.bonds
             if bond.first in chosen and bond.second in chosen and bond.stereo != "haptic"]
    if not bonds:
        return False
    bonded = {index for bond in bonds for index in (bond.first, bond.second)}
    if any(molecule.atoms[index].z == 0.0 for index in bonded):
        return False
    lengths = sorted(
        hypot(*(getattr(molecule.atoms[bond.first], axis)
                - getattr(molecule.atoms[bond.second], axis) for axis in "xyz"))
        for bond in bonds
    )
    median = lengths[len(lengths) // 2]
    return median > 1e-6 and all(0.6 <= length / median <= 1.7 for length in lengths)


XYZ_BOND_LENGTH = 1.45


def _drawn_3d_conformer(rdkit_mol: Chem.Mol, source: Molecule) -> None:
    """Replace the 2D conformer with the drawing's 3D-cleanup coordinates (in angstrom).

    The cleanup is a uniformly scaled real geometry, so the scale is the median ratio of
    covalent-radius bond lengths to drawn bond lengths.
    """
    table = Chem.GetPeriodicTable()
    ratios = []
    for bond in source.bonds:
        if bond.stereo == "haptic":
            continue
        drawn = hypot(*(getattr(source.atoms[bond.first], axis)
                        - getattr(source.atoms[bond.second], axis) for axis in "xyz"))
        if drawn > 1e-6:
            ideal = sum(
                table.GetRcovalent(rdkit_mol.GetAtomWithIdx(index).GetAtomicNum())
                for index in (bond.first, bond.second))
            ratios.append(ideal / drawn)
    ratios.sort()
    scale = ratios[len(ratios) // 2] if ratios else XYZ_BOND_LENGTH / 42.0
    conformer = rdkit_mol.GetConformer()
    for index, atom in enumerate(source.atoms):
        conformer.SetAtomPosition(index, (atom.x * scale, -atom.y * scale, -atom.z * scale))


def xyz_coordinates(
    molecule: Molecule,
    selected_atoms: set[int] | None = None,
    selected_bonds: set[int] | None = None,
    *,
    drawn_3d: bool = False,
) -> str:
    """XYZ file text; ``drawn_3d`` uses the drawing's 3D-cleanup geometry as the start."""
    source, partial = export_source(molecule, selected_atoms, selected_bonds)
    try:
        heavy = build_rdkit_molecule(source, _allow_detached_groups=partial)
        drawn_3d = drawn_3d and heavy.GetNumAtoms() == len(source.atoms)
        if drawn_3d:
            _drawn_3d_conformer(heavy, source)
            rdkit_mol = Chem.AddHs(heavy, addCoords=True)
            _relax_drawn_3d(rdkit_mol, heavy.GetNumAtoms())
        else:
            rdkit_mol = Chem.AddHs(heavy)
            parameters = AllChem.ETKDGv3()
            parameters.randomSeed = 24301
            parameters.numThreads = 1
            if AllChem.EmbedMolecule(rdkit_mol, parameters) < 0:
                raise ChemistryExportError(
                    "RDKit could not generate 3D coordinates for this structure."
                )
            _optimize_conformers(rdkit_mol, [rdkit_mol.GetConformer().GetId()])
    except ChemistryExportError:
        raise
    except (RuntimeError, ValueError) as error:
        raise ChemistryExportError(
            f"Could not generate XYZ coordinates: {error}"
        ) from error

    conformer = rdkit_mol.GetConformer()
    lines = [
        str(rdkit_mol.GetNumAtoms()),
        "Generated by JDRaw from its 3D cleanup (angstrom)" if drawn_3d
        else "Generated by JDRaw using RDKit ETKDG/MMFF-UFF (angstrom)",
    ]
    for atom in rdkit_mol.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"{atom.GetSymbol():<2} {position.x: .6f} {position.y: .6f} {position.z: .6f}"
        )
    return "\n".join(lines)


def _relax_drawn_3d(rdkit_mol: Chem.Mol, heavy_count: int) -> None:
    """Settle bond lengths and hydrogens without leaving the drawn conformation.

    Metal complexes keep their cleanup (VSEPR) heavy-atom geometry; only hydrogens move.
    """
    try:
        _, force_field, _, _ = _build_force_field(rdkit_mol, -1)
    except ChemistryExportError:
        return
    if any(atom.GetAtomicNum() not in _FORCE_FIELD_ELEMENTS
           for atom in rdkit_mol.GetAtoms()):
        for index in range(heavy_count):
            force_field.AddFixedPoint(index)
    force_field.Initialize()
    force_field.Minimize(maxIts=2000)


def _is_carbene(atom: Chem.Atom) -> bool:
    return atom.GetAtomicNum() == 6 and atom.GetTotalValence() == 2


def _is_conjugated_ring_atom(atom: Chem.Atom) -> bool:
    return (atom.GetIsAromatic() or _is_carbene(atom) or atom.GetHybridization() in (
        Chem.HybridizationType.SP, Chem.HybridizationType.SP2))


def _requires_planar_nitrogen(molecule: Chem.Mol, atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 7 or atom.GetDegree() != 3:
        return False
    if atom.GetIsAromatic() or any(_is_carbene(n) for n in atom.GetNeighbors()):
        return True
    if atom.GetFormalCharge() == 0 and any(n.GetIsAromatic() for n in atom.GetNeighbors()):
        return True
    # Heteroaromatic-like rings (e.g. NHCs, pyridones) that RDKit does not flag aromatic.
    return any(
        len(ring) in (5, 6) and atom.GetIdx() in ring
        and all(_is_conjugated_ring_atom(molecule.GetAtomWithIdx(i)) for i in ring)
        for ring in molecule.GetRingInfo().AtomRings()
    )


def _planar_nitrogen_torsions(molecule: Chem.Mol) -> list[tuple[int, int, int, int]]:
    """Torsions that hold conjugated or heteroaromatic three-coordinate nitrogens planar."""
    torsions = []
    for atom in molecule.GetAtoms():
        if _requires_planar_nitrogen(molecule, atom):
            first, second, third = (n.GetIdx() for n in atom.GetNeighbors())
            # The nitrogen lies inside its neighbor triangle, so coplanarity is 0 degrees.
            torsions.append((first, second, third, atom.GetIdx()))
            torsions.append((second, third, first, atom.GetIdx()))
    return torsions


def _build_force_field(molecule: Chem.Mol, conformer_id: int, *, interfragment: bool = False):
    """Return (method, force field, distance-constraint adder, torsion-constraint adder)."""
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
        force_field = AllChem.MMFFGetMoleculeForceField(
            molecule, properties, confId=conformer_id,
            ignoreInterfragInteractions=not interfragment,
        )
        return ("MMFF", force_field, force_field.MMFFAddDistanceConstraint,
                force_field.MMFFAddTorsionConstraint)
    if AllChem.UFFHasAllMoleculeParams(molecule):
        force_field = AllChem.UFFGetMoleculeForceField(
            molecule, confId=conformer_id, ignoreInterfragInteractions=not interfragment,
        )
        return ("UFF", force_field, force_field.UFFAddDistanceConstraint,
                force_field.UFFAddTorsionConstraint)
    raise ChemistryExportError("No MMFF or UFF parameters for this molecule.")


STALL_TIME_LIMIT = 60.0
_CONFORMER_BATCH = 8
NON_IDEALIZED_WARNING = (
    "Non-idealized geometry: 3D optimization stalled, so the best geometry found is shown."
)


class _SearchBudget:
    """Stops a conformer search once no better geometry has appeared for stall_limit seconds."""

    def __init__(self, stall_limit: float = STALL_TIME_LIMIT):
        self.stall_limit = stall_limit
        self.mark = monotonic()
        self.stalled = False
        self.unconverged = False

    def improved(self) -> None:
        self.mark = monotonic()

    def expired(self) -> bool:
        if not self.stalled and monotonic() - self.mark >= self.stall_limit:
            self.stalled = True
        return self.stalled


def _minimize(force_field, budget: _SearchBudget | None, total: int = 2000,
              chunk: int = 1000) -> int:
    """Minimize in chunks so a stalled search can stop between them."""
    status, done = 1, 0
    while done < total:
        step = min(chunk, total - done)
        status = force_field.Minimize(maxIts=step)
        done += step
        if not status or (budget is not None and budget.expired()):
            break
    return status


def _optimize_conformers(
    molecule: Chem.Mol, conformer_ids, budget: _SearchBudget | None = None,
) -> tuple[str, list[tuple[int, float]]]:
    """Optimize conformers in parallel with MMFF94s (or UFF), keeping conjugated N planar."""
    conformer_ids = list(conformer_ids)
    if not conformer_ids:
        return "MMFF", []
    method, force_field, _, add_torsion = _build_force_field(molecule, conformer_ids[0])
    for torsion in _planar_nitrogen_torsions(molecule):
        add_torsion(*torsion, False, 0.0, 0.0, 100.0)
    force_field.Initialize()
    # The force field (with its constraints) is applied to every conformer in C++ threads.
    by_id = {}
    for _ in range(2):
        results = rdForceFieldHelpers.OptimizeMoleculeConfs(
            molecule, force_field, numThreads=0, maxIters=1000
        )
        by_id = {conformer.GetId(): result
                 for conformer, result in zip(molecule.GetConformers(), results)}
        if all(not by_id[i][0] for i in conformer_ids) or (
            budget is not None and budget.expired()
        ):
            break
    return method, [by_id[i] for i in conformer_ids]


_FORCE_FIELD_ELEMENTS = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 52, 53})
# Drawn lone pairs are stereochemically active only for p-block VSEPR centers.
_P_BLOCK = frozenset((*range(5, 11), *range(13, 19), *range(31, 37), *range(49, 55),
                      *range(81, 87)))
_VSEPR_CONSTRAINT = 1000.0
_POLYHEDRAL_STEREO = frozenset({
    Chem.StereoType.Atom_SquarePlanar, Chem.StereoType.Atom_TrigonalBipyramidal,
    Chem.StereoType.Atom_Octahedral,
})


def _vsepr_conformer(
    molecule: Chem.Mol, atoms: list[Atom], centers: set[int],
    budget: _SearchBudget | None = None,
) -> tuple[str, Chem.Conformer, list[str]]:
    """Build a conformer with ideal VSEPR polyhedra at atoms outside the force fields.

    Ligand fragments are optimized with MMFF94s/UFF while each center is a free point held
    by ideal bond lengths and site-site distances. Contiguous neighbors (eta-n ligands)
    count as one site directed through their centroid.
    """
    table = Chem.GetPeriodicTable()
    count = molecule.GetNumAtoms()

    def radius(index: int) -> float:
        return table.GetRcovalent(molecule.GetAtomWithIdx(index).GetAtomicNum())

    drawn = np.zeros((count, 3))
    for index, atom in enumerate(atoms[:count]):
        drawn[index] = (atom.x * 1.5 / 42, -atom.y * 1.5 / 42, -atom.z * 1.5 / 42)
    for index in range(len(atoms), count):
        drawn[index] = drawn[molecule.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()]

    sites: dict[int, list[tuple[int, ...]]] = {}
    for center in sorted(centers):
        neighbors = [n.GetIdx() for n in molecule.GetAtomWithIdx(center).GetNeighbors()]
        ligand = [n for n in neighbors if n not in centers]
        groups: list[tuple[int, ...]] = []
        unseen = set(ligand)
        for start in ligand:
            if start not in unseen:
                continue
            group, queue = {start}, [start]
            unseen.discard(start)
            for index in queue:
                for other in molecule.GetAtomWithIdx(index).GetNeighbors():
                    if other.GetIdx() in unseen:
                        unseen.discard(other.GetIdx())
                        group.add(other.GetIdx())
                        queue.append(other.GetIdx())
            groups.append(tuple(sorted(group)))
        sites[center] = [(n,) for n in neighbors if n in centers] + groups

    notes = []
    directions: dict[int, np.ndarray] = {}
    slot_vectors: dict[int, np.ndarray] = {}
    for center, center_sites in sites.items():
        symbol = molecule.GetAtomWithIdx(center).GetSymbol()
        if not center_sites:
            raise ChemistryExportError(f"3D cleanup needs a ligand bonded to {symbol}.")
        lone_pairs = (atoms[center].lone_pairs if center < len(atoms)
                      and molecule.GetAtomWithIdx(center).GetAtomicNum() in _P_BLOCK else 0)
        vectors = np.array([drawn[list(site)].mean(axis=0) - drawn[center]
                            for site in center_sites])
        oriented, slots, shape = assign_sites(vectors, lone_pairs)
        directions[center] = oriented
        slot_vectors[center] = np.array(ideal_directions(len(center_sites) + lone_pairs))[slots]
        note = f"VSEPR geometry used for {symbol} ({shape})."
        if note not in notes:
            notes.append(note)

    editable = Chem.RWMol(molecule)
    for atom in editable.GetAtoms():
        atom.SetNoImplicit(True)
    for center in sorted(centers, reverse=True):
        editable.RemoveAtom(center)
    kept = [i for i in range(count) if i not in centers]
    if not kept:
        raise ChemistryExportError("3D cleanup needs force-field atoms bonded to the metal.")
    local = {old: new for new, old in enumerate(kept)}
    fragment_mol = editable.GetMol()
    Chem.SanitizeMol(fragment_mol, catchErrors=True)
    # Removing a metal leaves sigma donors as radicals; keep their bound hybridization
    # (e.g. sp3 methyl, sp carbonyl carbon) so the force field types them correctly.
    # Metal-bound P/S look hypervalent (sp3d) to RDKit, so cap at sp3.
    hybrid = Chem.HybridizationType
    sigma_donors = {site[0] for c in centers for site in sites[c]
                    if len(site) == 1 and site[0] not in centers}
    for donor in sigma_donors:
        bound = molecule.GetAtomWithIdx(donor).GetHybridization()
        if bound in (hybrid.SP3D, hybrid.SP3D2):
            bound = hybrid.SP3
        fragment_mol.GetAtomWithIdx(local[donor]).SetHybridization(bound)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 24301
    parameters.numThreads = 1
    conformers = list(AllChem.EmbedMultipleConfs(fragment_mol, 4, parameters))
    if not conformers:
        raise ChemistryExportError("RDKit could not generate a 3D conformer.")
    for conformer_id in conformers:
        _, relaxed, _, _ = _build_force_field(fragment_mol, conformer_id)
        relaxed.Initialize()
        _minimize(relaxed, budget, 1000)
        relaxed_positions = np.array(relaxed.Positions()).reshape(-1, 3)
        conformer = fragment_mol.GetConformer(conformer_id)
        for index, position in enumerate(relaxed_positions):
            conformer.SetAtomPosition(index, position.tolist())

    center_list = sorted(centers)
    if len(center_list) == 1:
        center_positions = {center_list[0]: np.zeros(3)}
    else:
        center_positions = {c: drawn[c] - drawn[center_list].mean(axis=0) for c in center_list}
    ideal = {(c, n): radius(c) + radius(n) for c in center_list
             for site in sites[c] for n in site}
    torsions = _planar_nitrogen_torsions(fragment_mol)
    bonded_centers = {
        n: [c for c in center_list if any(n in site for site in sites[c])] for n in kept
    }
    best = None
    method = "MMFF"
    for conformer_id in conformers:
        conformer = fragment_mol.GetConformer(conformer_id)
        positions = np.array(conformer.GetPositions())
        original = positions.copy()
        haptic = {}
        for c in center_list:
            for site_index, site in enumerate(sites[c]):
                if len(site) > 1:
                    points = original[[local[n] for n in site]]
                    ring = float(np.mean(np.linalg.norm(points - points.mean(axis=0), axis=1)))
                    bond = float(np.mean([ideal[c, n] for n in site]))
                    haptic[c, site_index] = (ring, sqrt(max(bond * bond - ring * ring, 0.25)))

        # Rigidly place each ligand fragment at its idealized coordination sites.
        for fragment in Chem.GetMolFrags(fragment_mol):
            source, target, weights, anchors = [], [], [], []
            for c in center_list:
                for site_index, site in enumerate(sites[c]):
                    if not all(n in local and local[n] in fragment for n in site):
                        continue
                    direction = directions[c][site_index]
                    if len(site) == 1:
                        source.append(positions[local[site[0]]])
                        target.append(center_positions[c] + ideal[c, site[0]] * direction)
                    else:
                        source.append(positions[[local[n] for n in site]].mean(axis=0))
                        target.append(center_positions[c] + haptic[c, site_index][1] * direction)
                    weights.append(1.0)
                    anchors.append(center_positions[c])
            if not source:
                continue
            source, target = np.array(source), np.array(target)
            points = positions[list(fragment)]
            outward = np.mean(target, axis=0) - np.mean(anchors, axis=0)
            reach = np.linalg.norm(points.mean(axis=0) - source.mean(axis=0))
            if reach > 0.1 and np.linalg.norm(outward) > 1e-6:
                source = np.vstack([source, points.mean(axis=0)])
                target = np.vstack([target, target.mean(axis=0)
                                    + outward / np.linalg.norm(outward) * reach])
                weights.append(0.5)
            weights = np.array(weights)
            source_center = np.average(source, axis=0, weights=weights)
            target_center = np.average(target, axis=0, weights=weights)
            rotation = (rotation_onto(source - source_center, target - target_center, weights)
                        if len(source) > 1 else np.eye(3))
            positions[list(fragment)] = (points - source_center) @ rotation.T + target_center
        for index, position in enumerate(positions):
            conformer.SetAtomPosition(index, position.tolist())

        method, force_field, add_distance, add_torsion = _build_force_field(
            fragment_mol, conformer_id, interfragment=True
        )
        point = {}
        for c in center_list:
            point[c] = force_field.AddExtraPoint(*center_positions[c], fixed=False) - 1
        for (c, site_index), (_, height) in haptic.items():
            point[c, site_index] = force_field.AddExtraPoint(
                *(center_positions[c] + height * directions[c][site_index]), fixed=False
            ) - 1
        force_field.Initialize()

        def hold(first: int, second: int, length: float) -> None:
            add_distance(first, second, False, length, length, _VSEPR_CONSTRAINT)

        for c in center_list:
            site_points = []
            for site_index, site in enumerate(sites[c]):
                if len(site) == 1:
                    n = site[0]
                    index = point[n] if n in centers else local[n]
                    hold(point[c], index, ideal[c, n])
                    site_points.append((index, ideal[c, n]))
                    continue
                ring, height = haptic[c, site_index]
                for n in site:
                    hold(point[c], local[n], ideal[c, n])
                    hold(point[c, site_index], local[n], ring)
                hold(point[c], point[c, site_index], height)
                site_points.append((point[c, site_index], height))
            for i, (first, a) in enumerate(site_points):
                for j in range(i + 1, len(site_points)):
                    second, b = site_points[j]
                    cosine = float(slot_vectors[c][i] @ slot_vectors[c][j])
                    hold(first, second, sqrt(max(a * a + b * b - 2 * a * b * cosine, 0.0)))

        # Point each sigma donor's free valence (e.g. a phosphine lone pair) at its center.
        for n, owners in bonded_centers.items():
            if len(owners) != 1 or not any(site == (n,) for site in sites[owners[0]]):
                continue
            c = owners[0]
            atom = fragment_mol.GetAtomWithIdx(local[n])
            others = [m.GetIdx() for m in atom.GetNeighbors()]
            if not others:
                continue
            bonds = [original[m] - original[local[n]] for m in others]
            units = [bond / np.linalg.norm(bond) for bond in bonds]
            free = -np.sum(units, axis=0)
            if np.linalg.norm(free) < 0.3:
                # Planar donors (e.g. an sp2 atom with three substituents) bind perpendicular.
                if len(units) < 2:
                    continue
                free = np.cross(units[0], units[1])
            free /= np.linalg.norm(free)
            r = ideal[c, n]
            for m, bond, unit in zip(others, bonds, units):
                length, cosine = float(np.linalg.norm(bond)), float(unit @ free)
                hold(point[c], m, sqrt(max(r * r + length * length - 2 * r * length * cosine, 0)))
        for torsion in torsions:
            add_torsion(*torsion, False, 0.0, 0.0, 100.0)
        status = _minimize(force_field, budget, 8000, 2000)
        energy = force_field.CalcEnergy()
        if best is None or (status, energy) < best[0]:
            flat = np.array(force_field.Positions()).reshape(-1, 3)
            best = ((status, energy), flat)
            if budget is not None:
                budget.improved()
        if budget is not None and budget.expired():
            break
    (status, _), flat = best
    if status and budget is not None:
        budget.unconverged = True
    elif status:
        raise ChemistryExportError(f"{method} optimization did not converge.")
    result = Chem.Conformer(count)
    result.Set3D(True)
    for old in range(count):
        position = flat[point[old]] if old in centers else flat[local[old]]
        result.SetAtomPosition(old, position.tolist())
    return method, result, notes


def _cyclohexane_rings(molecule: Chem.Mol) -> list[tuple[int, ...]]:
    return [
        ring for ring in molecule.GetRingInfo().AtomRings()
        if len(ring) == 6 and all(
            molecule.GetAtomWithIdx(i).GetAtomicNum() == 6
            and molecule.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP3
            and molecule.GetBondBetweenAtoms(i, ring[j - 1]).GetBondType() == Chem.BondType.SINGLE
            for j, i in enumerate(ring)
        )
    ]


def _is_chair(conformer: Chem.Conformer, ring: tuple[int, ...]) -> bool:
    # Chairs have six alternating gauche torsions; boats and half-chairs do not.
    cycle = ring + ring[:3]
    torsions = [rdMolTransforms.GetDihedralDeg(conformer, *cycle[i:i + 4])
                for i in range(6)]
    return all(25 <= abs(angle) <= 85 and angle * torsions[i - 1] < 0
               for i, angle in enumerate(torsions))


def _projected_chair(coords: list[tuple[float, float, float]], ring: tuple[int, ...]) -> bool:
    points = [coords[i] for i in ring]

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    turns = []
    for i, b in enumerate(points):
        a, c = points[i - 1], points[(i + 1) % 6]
        turn = cross(a, b, c)
        if abs(turn) <= 0.1 * hypot(b[0] - a[0], b[1] - a[1]) * hypot(c[0] - b[0], c[1] - b[1]):
            return False
        turns.append(turn > 0)
    if sum(turns) not in (2, 4):
        return False
    corners = [i for i, turn in enumerate(turns) if turn == (sum(turns) == 2)]
    if corners[1] - corners[0] != 3:
        return False
    for i, b in enumerate(points):
        a = points[i - 1]
        for j in range(i + 2, min(i + 5, 6)):
            c, d = points[j - 1], points[j]
            if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                return False
    return True


def _cap_donor_hydrogens(molecule: Chem.Mol, centers: set[int]) -> Chem.Mol:
    """Stop metal bonds from expanding donor valence (e.g. PMe3 becoming HPMe3)."""
    stripped = Chem.RWMol(molecule)
    for center in sorted(centers, reverse=True):
        stripped.RemoveAtom(center)
    stripped = stripped.GetMol()
    stripped.UpdatePropertyCache(strict=False)
    kept = [i for i in range(molecule.GetNumAtoms()) if i not in centers]
    editable = Chem.RWMol(molecule)
    changed = False
    for new, old in enumerate(kept):
        atom = editable.GetAtomWithIdx(old)
        if not any(n.GetIdx() in centers for n in atom.GetNeighbors()):
            continue
        free = stripped.GetAtomWithIdx(new).GetTotalNumHs()
        if atom.GetTotalNumHs() > free:
            atom.SetNumExplicitHs(free)
            atom.SetNoImplicit(True)
            changed = True
    if not changed:
        return molecule
    result = editable.GetMol()
    Chem.SanitizeMol(result)
    return result


def _reportable_unspecified_stereo(molecule: Chem.Mol, item, centers: set[int]) -> bool:
    """Ignore polyhedral stereo and metal-bound atoms, which VSEPR places from the sketch."""
    if item.specified != Chem.StereoSpecified.Unspecified or item.type in _POLYHEDRAL_STEREO:
        return False
    if item.type != Chem.StereoType.Atom_Tetrahedral or not centers:
        return True
    atom = molecule.GetAtomWithIdx(item.centeredOn)
    return item.centeredOn not in centers and not any(
        n.GetIdx() in centers for n in atom.GetNeighbors()
    )


def _force_field_conformer(
    rdkit_mol: Chem.Mol, rings: list[tuple[int, ...]], fused_chair_target: bool,
    budget: _SearchBudget | None = None,
) -> tuple[str, Chem.Conformer, int, list[tuple[int, ...]]]:
    budget = budget or _SearchBudget()
    parameters = AllChem.ETKDGv3()
    parameters.numThreads = 0
    plans = [(24301, 16 if fused_chair_target else 4)]
    if rings:
        plans.append((24302, 24))
    best = None
    method = "MMFF"
    for seed, total in plans:
        if best is not None and best[0][:2] == (False, 0):
            break
        # Fixed-size batches keep long searches interruptible on any number of cores.
        for start in range(0, total, _CONFORMER_BATCH):
            if best is not None and budget.expired():
                break
            parameters.randomSeed = seed + 1009 * start
            conformers = list(AllChem.EmbedMultipleConfs(
                rdkit_mol, min(_CONFORMER_BATCH, total - start), parameters
            ))
            method, results = _optimize_conformers(rdkit_mol, conformers, budget)
            for conformer_id, (status, energy) in zip(conformers, results):
                conformer = rdkit_mol.GetConformer(conformer_id)
                chairs = [ring for ring in rings if _is_chair(conformer, ring)]
                score = (status != 0, len(rings) - len(chairs), energy)
                if best is None or score < best[0]:
                    best = (score, Chem.Conformer(conformer), chairs)
                    budget.improved()
    if best is None:
        raise ChemistryExportError("RDKit could not generate a 3D conformer.")
    (unconverged, missing_chairs, _), conformer, chairs = best
    budget.unconverged = budget.unconverged or unconverged
    return method, conformer, missing_chairs, chairs


def cleanup_3d_coordinates(
    molecule: Molecule, selected: set[int] | None = None, *,
    stall_limit: float = STALL_TIME_LIMIT,
) -> tuple[dict[int, tuple[float, float, float]], list[str]]:
    """Generate coordinates for selected atoms using their complete components."""
    allowed = set(range(len(molecule.atoms))) if selected is None else set(selected)
    adjacency = {i: set() for i in range(len(molecule.atoms))}
    for bond in molecule.bonds:
        adjacency[bond.first].add(bond.second)
        adjacency[bond.second].add(bond.first)
    remaining = set(allowed)
    positions: dict[int, tuple[float, float, float]] = {}
    warnings: list[str] = []
    budget = _SearchBudget(stall_limit)
    while remaining:
        budget.improved()
        root = min(remaining)
        component = {root}
        queue = [root]
        for index in queue:
            for other in sorted(adjacency[index] - component):
                component.add(other)
                queue.append(other)
        remaining.difference_update(component)
        moving = component & allowed
        if not any(adjacency[index] for index in component):
            continue
        indices = sorted(component)
        local = {index: i for i, index in enumerate(indices)}
        source = Molecule()
        source.atoms = [replace(molecule.atoms[i]) for i in indices]
        source.bonds = [
            replace(bond, first=local[bond.first], second=local[bond.second])
            for bond in molecule.bonds
            if bond.first in component and bond.second in component
        ]
        if any(bond.partial for bond in source.bonds):
            raise ChemistryExportError(
                "3D cleanup cannot reliably model partial bond orders."
            )
        source.aromatic_cycles = [
            replace(cycle, atom_indices=tuple(local[i] for i in cycle.atom_indices))
            for cycle in molecule.aromatic_cycles if set(cycle.atom_indices) <= component
        ]
        try:
            implied: list[str] = []
            rdkit_mol = build_rdkit_molecule(source, _implied_charges=implied)
            for charge in implied:
                note = f"Treated {charge[:-1]} as {charge} (charge implied by its bonds)."
                if note not in warnings:
                    warnings.append(note)
            _assign_drawn_double_bond_stereo(rdkit_mol, source)
            centers = {atom.GetIdx() for atom in rdkit_mol.GetAtoms()
                       if atom.GetAtomicNum() not in _FORCE_FIELD_ELEMENTS}
            if centers:
                rdkit_mol = _cap_donor_hydrogens(rdkit_mol, centers)
            unspecified = any(
                _reportable_unspecified_stereo(rdkit_mol, item, centers)
                for item in Chem.FindPotentialStereo(rdkit_mol)
            )
            rings = [] if centers else _cyclohexane_rings(rdkit_mol)
            fused_chair_target = any(
                sum(rdkit_mol.GetRingInfo().NumAtomRings(i) > 1 for i in ring) >= 2
                for ring in rings
            )
            rdkit_mol = Chem.AddHs(rdkit_mol)
            if centers:
                method, conformer, notes = _vsepr_conformer(
                    rdkit_mol, source.atoms, centers, budget
                )
                warnings.extend(note for note in notes if note not in warnings)
                missing_chairs, chairs = 0, []
            else:
                method, conformer, missing_chairs, chairs = _force_field_conformer(
                    rdkit_mol, rings, fused_chair_target, budget
                )
        except ChemistryExportError:
            raise
        except (RuntimeError, ValueError) as error:
            raise ChemistryExportError(f"3D cleanup failed: {error}") from error
        coords = []
        for i in range(len(indices)):
            p = conformer.GetAtomPosition(i)
            coords.append((p.x, -p.y, -p.z))
        projections = []
        angles = (tuple(step * pi / 12 for step in range(-6, 7)) if chairs
                  else (0, pi / 6, -pi / 6, pi / 3, -pi / 3, pi / 2))
        for ax in angles:
            for ay in angles:
                cx, sx, cy, sy = cos(ax), sin(ax), cos(ay), sin(ay)
                rotated = []
                for x, y, z in coords:
                    y, z = y * cx - z * sx, y * sx + z * cx
                    rotated.append((x * cy + z * sy, y, -x * sy + z * cy))
                score = min(
                    hypot(a[0] - b[0], a[1] - b[1])
                    for i, a in enumerate(rotated) for b in rotated[i + 1:]
                )
                projections.append((score, rotated))
        best_spacing = max(score for score, _ in projections)
        # Favor readable chairs without trading away too much projected atom separation.
        _, coords = max(
            ((score, rotated) for score, rotated in projections if score >= 2 * best_spacing / 3),
            key=lambda item: (sum(_projected_chair(item[1], ring) for ring in chairs), item[0]),
        )
        lengths = [
            hypot(*(coords[b.first][axis] - coords[b.second][axis] for axis in range(3)))
            for b in source.bonds
        ]
        scale = 42.0 / (sum(lengths) / len(lengths))
        fresh = [tuple(value * scale for value in p) for p in coords]
        old = [(molecule.atoms[i].x, molecule.atoms[i].y, molecule.atoms[i].z)
               for i in indices]
        center = tuple(sum(p[axis] for p in fresh) / len(fresh) for axis in range(3))
        target = tuple(sum(p[axis] for p in old) / len(old) for axis in range(3))
        csum = ssum = 0.0
        for p, q in zip(fresh, old):
            px, py = p[0] - center[0], p[1] - center[1]
            qx, qy = q[0] - target[0], q[1] - target[1]
            csum += px * qx + py * qy
            ssum += px * qy - py * qx
        angle = atan2(ssum, csum)
        c, s = cos(angle), sin(angle)
        for index, p in zip(indices, fresh):
            if index in moving:
                px, py = p[0] - center[0], p[1] - center[1]
                positions[index] = (
                    target[0] + px * c - py * s,
                    target[1] + px * s + py * c,
                    target[2] + p[2] - center[2],
                )
        if unspecified and "Unspecified stereochemistry was chosen." not in warnings:
            warnings.append("Unspecified stereochemistry was chosen.")
        if moving != component and "Attachment geometry or stereochemistry may be distorted." not in warnings:
            warnings.append("Attachment geometry or stereochemistry may be distorted.")
        if method == "UFF" and "UFF geometry may be approximate." not in warnings:
            warnings.append("UFF geometry may be approximate.")
        if missing_chairs and "No all-chair conformer was found for one or more components." not in warnings:
            warnings.append("No all-chair conformer was found for one or more components.")
    if budget.stalled or budget.unconverged:
        warnings.insert(0, NON_IDEALIZED_WARNING)
    return positions, warnings


def _assign_drawn_double_bond_stereo(rdkit_mol: Chem.Mol, source: Molecule) -> None:
    probe = Chem.Mol(rdkit_mol)
    conformer = probe.GetConformer()
    conformer.Set3D(True)
    for index, atom in enumerate(source.atoms):
        conformer.SetAtomPosition(index, (atom.x, -atom.y, -atom.z))
    Chem.AssignStereochemistryFrom3D(probe, replaceExistingTags=False)
    for bond in probe.GetBonds():
        if bond.GetStereo() not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            continue
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin >= len(source.atoms) or end >= len(source.atoms):
            continue
        neighbors = tuple(bond.GetStereoAtoms())
        if len(neighbors) != 2 or any(i >= len(source.atoms) for i in neighbors):
            continue
        if any(
            adjacent.stereo == "wavy"
            for adjacent in source.bonds
            if begin in (adjacent.first, adjacent.second) or end in (adjacent.first, adjacent.second)
        ):
            continue
        axis = tuple(getattr(source.atoms[end], dim) - getattr(source.atoms[begin], dim)
                     for dim in ("x", "y", "z"))
        axis_length = hypot(*axis)
        valid = axis_length > 1e-9
        for endpoint, neighbor in zip((begin, end), neighbors):
            vector = tuple(getattr(source.atoms[neighbor], dim) - getattr(source.atoms[endpoint], dim)
                           for dim in ("x", "y", "z"))
            cross = (axis[1] * vector[2] - axis[2] * vector[1],
                     axis[2] * vector[0] - axis[0] * vector[2],
                     axis[0] * vector[1] - axis[1] * vector[0])
            if hypot(*cross) < 0.1 * axis_length * hypot(*vector) or hypot(*vector) < 1e-9:
                valid = False
        if valid:
            target = rdkit_mol.GetBondWithIdx(bond.GetIdx())
            target.SetStereoAtoms(*neighbors)
            target.SetStereo(bond.GetStereo())


def _cleanup_stereo_molecule(source: Molecule) -> Chem.Mol:
    copy = Molecule()
    copy._restore(source.snapshot())
    for atom in copy.atoms:
        atom.chirality = None
    result = build_rdkit_molecule(copy)
    _assign_drawn_double_bond_stereo(result, copy)
    return result


def validate_cleanup_stereochemistry(before: Molecule, after: Molecule) -> None:
    if not any(bond.stereo in {"wedge", "hashed"} or bond.order == 2
               for bond in before.bonds):
        return
    molecules = [_cleanup_stereo_molecule(source) for source in (before, after)]
    signatures = [Chem.MolToSmiles(mol, isomericSmiles=True) for mol in molecules]
    if signatures[0] != signatures[1]:
        raise ChemistryExportError(
            "Cleanup would change drawn stereochemistry; the drawing was not changed."
        )


def preserve_cleanup_stereochemistry(before: Molecule, after: Molecule) -> None:
    """Reorient wedge marks when needed to preserve their original meaning."""
    if not any(bond.stereo in {"wedge", "hashed"} for bond in before.bonds):
        validate_cleanup_stereochemistry(before, after)
        return
    original = _cleanup_stereo_molecule(before)
    changed = _cleanup_stereo_molecule(after)
    replacements = []
    for index in range(len(before.atoms)):
        source_atom, target_atom = original.GetAtomWithIdx(index), changed.GetAtomWithIdx(index)
        source_cip = source_atom.GetProp("_CIPCode") if source_atom.HasProp("_CIPCode") else None
        target_cip = target_atom.GetProp("_CIPCode") if target_atom.HasProp("_CIPCode") else None
        if source_cip is None or target_cip is None or source_cip == target_cip:
            continue
        for bond in after.bonds:
            if bond.first == index and bond.stereo in {"wedge", "hashed"}:
                replacements.append((bond, bond.stereo))
                bond.stereo = "hashed" if bond.stereo == "wedge" else "wedge"
    try:
        validate_cleanup_stereochemistry(before, after)
    except ChemistryExportError:
        for bond, stereo in replacements:
            bond.stereo = stereo
        raise
