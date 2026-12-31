import itertools
import math
import unittest
import time
from math import dist
from unittest.mock import patch

from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from main import JDRawApp, MoleculeWindow
from gi.repository import Gio, GLib, Gtk
import chemistry
from chemistry import (
    NON_IDEALIZED_WARNING,
    ChemistryExportError,
    ChemistryInputError,
    add_benzene_fused_to_bond,
    analyze_molecule,
    build_rdkit_molecule,
    canonical_smiles,
    cleanup_3d_coordinates,
    explicit_hydrogen_count,
    implicit_hydrogen_counts,
    IupacNameError,
    inchi_string,
    iupac_name,
    molecule_from_input,
    preserve_cleanup_stereochemistry,
    validate_cleanup_stereochemistry,
    xyz_coordinates,
    has_3d_cleanup,
)
from model import AromaticCycle, Molecule


def fused_tricycle_from_sketch():
    molecule = Molecule()
    coordinates = [
        (32, 152), (69, 131), (105, 152), (105, 194), (69, 215), (32, 194),
        (142, 131), (178, 152), (178, 194), (142, 215), (142, 89), (178, 68),
        (214, 89), (214, 131), (105, 110), (69, 255), (32, 236), (250, 68),
        (250, 26), (287, 89),
    ]
    for index, (x, y) in enumerate(coordinates):
        atom = molecule.add_atom("COOH" if index == 15 else "C", x, y)
        if index == 15:
            molecule.atoms[atom].label_kind = "group"
    edges = [
        (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1),
        (2, 6, 1), (6, 7, 2), (7, 8, 1), (8, 9, 1), (9, 3, 1), (6, 10, 1),
        (10, 11, 2), (11, 12, 1), (12, 13, 2), (13, 7, 1), (2, 14, 1),
        (4, 15, 1), (4, 16, 1), (12, 17, 1), (17, 18, 1), (17, 19, 1),
    ]
    for first, second, order in edges:
        stereo = ("wedge" if (first, second) == (2, 14)
                  else "hashed" if (first, second) == (4, 15) else "plain")
        molecule.add_bond(first, second, order, stereo=stereo)
    molecule.aromatic_cycles = [AromaticCycle((6, 10, 11, 12, 13, 7), "kekule")]
    molecule.clear_selection()
    return molecule


class ChemistryExportTests(unittest.TestCase):
    def assert_chair_torsions(self, conformer, ring):
        cycle = ring + ring[:3]
        torsions = [rdMolTransforms.GetDihedralDeg(conformer, *cycle[i:i + 4])
                    for i in range(6)]
        self.assertTrue(all(30 < abs(angle) < 80 and angle * torsions[i - 1] < 0
                            for i, angle in enumerate(torsions)), torsions)

    def test_3d_cleanup_generates_chair_and_respects_specified_chirality(self):
        molecule = molecule_from_input("C1CCCCC1", "smiles")
        positions, warnings = cleanup_3d_coordinates(molecule)
        self.assertEqual(len(positions), 6)
        self.assertFalse(warnings)
        self.assertGreater(max(p[2] for p in positions.values())
                           - min(p[2] for p in positions.values()), 5)
        lengths = [dist(positions[b.first], positions[b.second]) for b in molecule.bonds]
        self.assertAlmostEqual(sum(lengths) / len(lengths), 42)
        before = molecule.snapshot()
        for index, (x, y, z) in positions.items():
            molecule.atoms[index].x, molecule.atoms[index].y, molecule.atoms[index].z = x, y, z
        projection = [(a.x, a.y) for a in molecule.atoms]
        molecule.rotate_atoms(set(range(6)), "y", 90)
        self.assertNotEqual([(a.x, a.y) for a in molecule.atoms], projection)
        self.assertNotEqual(before, molecule.snapshot())

        for smiles in ("C[C@H](F)Cl", "C[C@@H](F)Cl"):
            with self.subTest(smiles=smiles):
                molecule = molecule_from_input(smiles, "smiles")
                positions, warnings = cleanup_3d_coordinates(molecule)
                self.assertFalse(warnings)
                rdkit_mol = build_rdkit_molecule(molecule)
                conformer = Chem.Conformer(len(molecule.atoms))
                conformer.Set3D(True)
                for index, (x, y, z) in positions.items():
                    conformer.SetAtomPosition(index, (x, -y, -z))
                rdkit_mol.RemoveAllConformers()
                rdkit_mol.AddConformer(conformer)
                for atom in rdkit_mol.GetAtoms():
                    atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                Chem.AssignAtomChiralTagsFromStructure(rdkit_mol)
                Chem.AssignStereochemistry(rdkit_mol, cleanIt=True, force=True)
                self.assertEqual(rdkit_mol.GetAtomWithIdx(1).GetProp("_CIPCode"),
                                 molecule.atoms[1].chirality)

    def test_3d_cleanup_warns_about_ambiguity_and_partial_selection(self):
        molecule = molecule_from_input("CC(F)Cl", "smiles")
        positions, warnings = cleanup_3d_coordinates(molecule, {1, 2})
        self.assertEqual(set(positions), {1, 2})
        self.assertTrue(any("Unspecified" in warning for warning in warnings))
        self.assertTrue(any("Attachment" in warning for warning in warnings))
        positions, _ = cleanup_3d_coordinates(molecule_from_input("CC(C)(C)C", "smiles"))
        projected = [dist(positions[a][:2], positions[b][:2])
                     for a in positions for b in positions if a < b]
        self.assertGreater(min(projected), 20)

    def test_3d_cleanup_finds_chairs_for_all_three_fused_cyclohexanes(self):
        source = molecule_from_input("C1CCC2CCC3CCCCC3C2C1", "smiles")
        positions, warnings = cleanup_3d_coordinates(source)
        self.assertNotIn("No all-chair conformer was found for one or more components.", warnings)
        molecule = build_rdkit_molecule(source)
        conformer = molecule.GetConformer()
        for i, position in positions.items():
            conformer.SetAtomPosition(i, position)
        rings = molecule.GetRingInfo().AtomRings()
        self.assertEqual(len(rings), 3)
        for ring in rings:
            self.assert_chair_torsions(conformer, ring)

    def test_dehydroabietic_acid_shows_chair_and_retains_planar_aromatic_junction(self):
        source = molecule_from_input(
            "CC(C)C1=CC2=C(C=C1)[C@]3(CCC[C@@]([C@@H]3CC2)(C)C(=O)O)C", "smiles"
        )
        positions, warnings = cleanup_3d_coordinates(source)
        self.assertFalse(warnings)
        molecule = build_rdkit_molecule(source)
        conformer = molecule.GetConformer()
        conformer.Set3D(True)
        for i, (x, y, z) in positions.items():
            conformer.SetAtomPosition(i, (x, -y, -z))
        cip = {atom.GetIdx(): atom.GetProp("_CIPCode") for atom in molecule.GetAtoms()
               if atom.HasProp("_CIPCode")}
        self.assertEqual(len(cip), 3)
        for i in cip:
            atom = molecule.GetAtomWithIdx(i)
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.ClearProp("_CIPCode")
        Chem.AssignStereochemistryFrom3D(molecule)
        self.assertEqual({i: molecule.GetAtomWithIdx(i).GetProp("_CIPCode") for i in cip}, cip)

        rings = sorted(molecule.GetRingInfo().AtomRings(),
                       key=lambda ring: sum(molecule.GetAtomWithIdx(i).GetIsAromatic() for i in ring))
        chair, half_chair, _ = rings
        cycle = half_chair + half_chair[:3]
        torsions = [rdMolTransforms.GetDihedralDeg(conformer, *cycle[i:i + 4]) for i in range(6)]
        junction = next(i for i in range(6)
                        if all(molecule.GetAtomWithIdx(j).GetIsAromatic() for j in cycle[i + 1:i + 3]))
        self.assertLess(abs(torsions[junction]), 15)
        self.assertGreater(max(map(abs, torsions)), 40)

        self.assert_chair_torsions(conformer, chair)
        cycle = chair + chair[:2]
        turns = []
        for a, b, c in zip(cycle, cycle[1:], cycle[2:]):
            x, y, _ = positions[a]
            u, v, _ = positions[b]
            s, t, _ = positions[c]
            turns.append((u - x) * (t - v) - (v - y) * (s - u) > 0)
        self.assertIn(sum(turns), (2, 4))
        corners = [i for i, turn in enumerate(turns) if turn == (sum(turns) == 2)]
        self.assertEqual(corners[1] - corners[0], 3)

    def test_3d_cleanup_makes_conjugated_and_heterocyclic_nitrogen_planar(self):
        def angle_sum(positions, center, neighbors):
            total = 0.0
            for i, first in enumerate(neighbors):
                for second in neighbors[i + 1:]:
                    u = [positions[first][k] - positions[center][k] for k in range(3)]
                    v = [positions[second][k] - positions[center][k] for k in range(3)]
                    cosine = sum(a * b for a, b in zip(u, v)) / (
                        dist(u, (0, 0, 0)) * dist(v, (0, 0, 0)))
                    total += math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            return total

        for smiles, planar in (("c1ccc(cc1)N1CCCCC1", True), ("CN(C)c1ccccc1", True),
                               ("CN1C=CN(C)[C]1", True), ("CN1CCN(C)[C]1", True),
                               ("CN(C)C", False), ("CN1CCCC1", False)):
            with self.subTest(smiles=smiles):
                molecule = molecule_from_input(smiles, "smiles")
                positions, warnings = cleanup_3d_coordinates(molecule)
                self.assertFalse(warnings)
                for nitrogen, atom in enumerate(molecule.atoms):
                    if atom.symbol != "N":
                        continue
                    neighbors = [bond.second if bond.first == nitrogen else bond.first
                                 for bond in molecule.bonds
                                 if nitrogen in (bond.first, bond.second)]
                    total = angle_sum(positions, nitrogen, neighbors)
                    if planar:
                        self.assertGreater(total, 359.0)
                    else:
                        self.assertLess(total, 345.0)

    def test_3d_cleanup_warns_when_bridged_ring_system_cannot_form_chairs(self):
        source = molecule_from_input("C1CC2CCC1CC2", "smiles")
        positions, warnings = cleanup_3d_coordinates(source)
        self.assertEqual(len(positions), len(source.atoms))
        self.assertIn("No all-chair conformer was found for one or more components.", warnings)

    def test_3d_cleanup_preserves_drawn_alkene_geometry(self):
        for reflect in (False, True):
            molecule = molecule_from_input("FC=CF", "smiles")
            if reflect:
                first, second, end = molecule.atoms[1:4]
                dx, dy = second.x - first.x, second.y - first.y
                x, y = end.x - second.x, end.y - second.y
                along = (x * dx + y * dy) / (dx * dx + dy * dy)
                end.x, end.y = (second.x + 2 * along * dx - x,
                                second.y + 2 * along * dy - y)

            def same_side(points):
                a, b, c, d = points
                axis = tuple(c[i] - b[i] for i in range(3))
                left = tuple(a[i] - b[i] for i in range(3))
                right = tuple(d[i] - c[i] for i in range(3))
                axis_sq = sum(v * v for v in axis)
                return (sum(left[i] * right[i] for i in range(3))
                        - sum(left[i] * axis[i] for i in range(3))
                        * sum(right[i] * axis[i] for i in range(3)) / axis_sq) > 0

            initial = [(a.x, a.y, a.z) for a in molecule.atoms]
            positions, warnings = cleanup_3d_coordinates(molecule)
            self.assertFalse(warnings)
            self.assertEqual(same_side(initial), same_side([positions[i] for i in range(4)]))
            result = Molecule()
            result._restore(molecule.snapshot())
            for index, (x, y, z) in positions.items():
                result.atoms[index].x, result.atoms[index].y, result.atoms[index].z = x, y, z
            validate_cleanup_stereochemistry(molecule, result)

    def test_3d_cleanup_rejects_bare_metal_and_failed_optimization(self):
        with self.assertRaisesRegex(ChemistryExportError, "force-field atoms bonded"):
            cleanup_3d_coordinates(molecule_from_input("[Fe][Fe]", "smiles"))
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        molecule.add_atom_and_bond(first, "C", 42, 0, partial=True)
        with self.assertRaisesRegex(ChemistryExportError, "partial bond"):
            cleanup_3d_coordinates(molecule)
        molecule = molecule_from_input("CCC", "smiles")
        with patch("chemistry._optimize_conformers",
                   return_value=("MMFF", [(1, 1.0)] * 4)):
            positions, warnings = cleanup_3d_coordinates(molecule)
        self.assertEqual(len(positions), 3)
        self.assertIn(NON_IDEALIZED_WARNING, warnings)
        with patch("chemistry.AllChem.EmbedMultipleConfs", return_value=[]):
            with self.assertRaisesRegex(ChemistryExportError, "could not generate"):
                cleanup_3d_coordinates(molecule)
        with patch("chemistry.AllChem.MMFFHasAllMoleculeParams", return_value=False):
            _, warnings = cleanup_3d_coordinates(molecule)
            self.assertTrue(any("UFF" in warning for warning in warnings))

    def test_3d_cleanup_stops_stalled_search_with_best_geometry(self):
        molecule = molecule_from_input("C1CCC2CCCCC2C1", "smiles")
        with patch("chemistry.monotonic", side_effect=itertools.count(0, 100)), \
                patch("chemistry._is_chair", return_value=False), \
                patch("chemistry.AllChem.EmbedMultipleConfs",
                      wraps=chemistry.AllChem.EmbedMultipleConfs) as embed:
            positions, warnings = cleanup_3d_coordinates(molecule, stall_limit=60)
        self.assertEqual(len(positions), len(molecule.atoms))
        self.assertEqual(warnings[0], NON_IDEALIZED_WARNING)
        self.assertEqual(embed.call_count, 1)
        _, warnings = cleanup_3d_coordinates(molecule)
        self.assertNotIn(NON_IDEALIZED_WARNING, warnings)

    def test_donor_groups_and_adducts_become_dative_or_charge_separated(self):
        molecule = Molecule()
        cobalt = molecule.add_atom("Co", 0, 0)
        first, second = molecule.add_atom("C", -30, -30), molecule.add_atom("C", 30, -30)
        left, right = molecule.add_atom("C", -15, -60), molecule.add_atom("C", 15, -60)
        for pair in ((cobalt, first), (cobalt, second), (first, left), (left, right),
                     (right, second)):
            molecule.add_bond(*pair)
        for x, y in ((-30, 30), (0, 40), (30, 30)):
            molecule.add_bond(cobalt, molecule.add_atom("H", x, y))
        for nitrogen in (first, second):
            molecule.set_atom_label(nitrogen, "NH2", "group")
        self.assertIsNone(molecule.atom_label_issue(first))
        self.assertEqual(analyze_molecule(molecule).formula, "C2H11CoN2")
        self.assertEqual(canonical_smiles(molecule).count("->") + canonical_smiles(
            molecule).count("<-"), 2)
        positions, warnings = cleanup_3d_coordinates(molecule)
        self.assertEqual(len(positions), len(molecule.atoms))
        self.assertIn("VSEPR geometry used for Co (trigonal bipyramidal).", warnings)

        for smiles in ("C[P+](C)(C)[BH3-]", "C[N+](C)(C)[BH3-]"):
            with self.subTest(smiles=smiles):
                adduct = molecule_from_input(smiles, "smiles")
                for atom in adduct.atoms:
                    atom.formal_charge = 0
                donor = next(i for i, a in enumerate(adduct.atoms) if a.symbol in "NP")
                self.assertEqual(implicit_hydrogen_counts(adduct)[donor], 0)
                self.assertEqual(canonical_smiles(adduct), Chem.CanonSmiles(smiles))

        ammonium = molecule_from_input("C[N+](C)(C)C", "smiles")
        ammonium.atoms[1].formal_charge = 0
        with self.assertRaises(ChemistryExportError):
            canonical_smiles(ammonium)
        positions, warnings = cleanup_3d_coordinates(ammonium)
        self.assertEqual(len(positions), 5)
        self.assertIn("Treated N as N+ (charge implied by its bonds).", warnings)

    def test_3d_cleanup_uses_vsepr_geometry_for_unparameterized_centers(self):
        def angles(positions, molecule, center):
            neighbors = [b.second if b.first == center else b.first for b in molecule.bonds
                         if center in (b.first, b.second)]
            return sorted(round((rdMolTransforms.GetAngleDeg(
                *(positions_conformer(positions, molecule)), a, center, b)))
                for i, a in enumerate(neighbors) for b in neighbors[i + 1:])

        def positions_conformer(positions, molecule):
            conformer = Chem.Conformer(len(molecule.atoms))
            for index, position in positions.items():
                conformer.SetAtomPosition(index, position)
            return (conformer,)

        cases = (
            ("C[Hg]C", "Hg", 0, "linear", [180]),
            ("[Ni](C#[O+])(C#[O+])(C#[O+])C#[O+]", "Ni", 0, "tetrahedral", [109] * 6),
            ("F[Xe](F)(F)F", "Xe", 2, "square planar", [90] * 4 + [180] * 2),
            ("CP(C)(C)->[Fe](C#[O+])(C#[O+])(C#[O+])C#[O+]", "Fe", 0,
             "trigonal bipyramidal", [90] * 6 + [120] * 3 + [180]),
        )
        for smiles, symbol, lone_pairs, shape, expected in cases:
            with self.subTest(smiles=smiles):
                molecule = molecule_from_input(smiles, "smiles")
                center = next(i for i, a in enumerate(molecule.atoms) if a.symbol == symbol)
                molecule.atoms[center].lone_pairs = lone_pairs
                positions, warnings = cleanup_3d_coordinates(molecule)
                self.assertIn(f"VSEPR geometry used for {symbol} ({shape}).", warnings)
                for actual, ideal in zip(angles(positions, molecule, center), expected):
                    self.assertAlmostEqual(actual, ideal, delta=6)
        # The phosphine lone pair points at Fe rather than gaining a hypervalent P-H.
        phosphorus = next(i for i, a in enumerate(molecule.atoms) if a.symbol == "P")
        conformer, = positions_conformer(positions, molecule)
        for carbon in (0, 2, 3):
            self.assertAlmostEqual((rdMolTransforms.GetAngleDeg(
                conformer, center, phosphorus, carbon)), 118, delta=8)

        ferrocene = Molecule()
        iron = ferrocene.add_atom("Fe", 0, 0)
        rings = []
        for offset in (-40, 40):
            ring = [ferrocene.add_atom("C", 30 * math.cos(2 * math.pi * k / 5),
                                       offset + 8 * math.sin(2 * math.pi * k / 5))
                    for k in range(5)]
            for k in range(5):
                ferrocene.add_bond(ring[k], ring[(k + 1) % 5], order=2 if k in (0, 2) else 1)
                ferrocene.add_bond(iron, ring[k])
            rings.append(ring)
        positions, warnings = cleanup_3d_coordinates(ferrocene)
        self.assertIn("VSEPR geometry used for Fe (linear).", warnings)
        centroids = [[sum(positions[i][axis] for i in ring) / 5 for axis in range(3)]
                     for ring in rings]
        conformer, = positions_conformer(positions, ferrocene)
        conformer.SetAtomPosition(rings[0][0], centroids[0])
        conformer.SetAtomPosition(rings[1][0], centroids[1])
        self.assertAlmostEqual((rdMolTransforms.GetAngleDeg(
            conformer, rings[0][0], iron, rings[1][0])), 180, delta=5)

    def test_cleanup_rejects_reversed_wedge_stereochemistry(self):
        molecule = Molecule()
        center = molecule.add_atom("C", 0, 0)
        for index, (symbol, position) in enumerate(
            (("F", (0, -40)), ("Cl", (-40, 40)), ("Br", (40, 40)))
        ):
            atom = molecule.add_atom(symbol, *position)
            molecule.add_bond(center, atom, stereo="wedge" if index == 0 else "plain")
        mirrored = Molecule()
        mirrored._restore(molecule.snapshot())
        for atom in mirrored.atoms:
            atom.x = -atom.x
        with self.assertRaisesRegex(ChemistryExportError, "stereochemistry"):
            validate_cleanup_stereochemistry(molecule, mirrored)
        preserve_cleanup_stereochemistry(molecule, mirrored)
        self.assertEqual(canonical_smiles(mirrored), canonical_smiles(molecule))
        self.assertEqual(mirrored.bonds[0].stereo, "hashed")

    def test_fused_tricycle_chair_and_3d_cleanup_preserve_stereochemistry(self):
        source = fused_tricycle_from_sketch()
        original_smiles = canonical_smiles(source)
        for mode in ("chair", "3d"):
            with self.subTest(mode=mode):
                molecule = Molecule()
                molecule._restore(source.snapshot())
                if mode == "chair":
                    molecule.standardize_geometry(chairs=True)
                    self.assertTrue(all(atom.z == 0 for atom in molecule.atoms))
                    ring = (0, 1, 2, 3, 4, 5)
                    turns = []
                    for i, index in enumerate(ring):
                        a, b, c = (molecule.atoms[ring[i - 1]], molecule.atoms[index],
                                   molecule.atoms[ring[(i + 1) % 6]])
                        turns.append((b.x - a.x) * (c.y - b.y)
                                     - (b.y - a.y) * (c.x - b.x))
                    self.assertEqual(min(sum(turn > 0 for turn in turns),
                                         sum(turn < 0 for turn in turns)), 2)
                    def cross(p, q, r):
                        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)

                    for i, bond in enumerate(molecule.bonds):
                        for other in molecule.bonds[:i]:
                            if {bond.first, bond.second} & {other.first, other.second}:
                                continue
                            a, b = molecule.atoms[bond.first], molecule.atoms[bond.second]
                            c, d = molecule.atoms[other.first], molecule.atoms[other.second]
                            self.assertFalse(cross(a, b, c) * cross(a, b, d) < 0
                                             and cross(c, d, a) * cross(c, d, b) < 0)
                else:
                    positions, _ = cleanup_3d_coordinates(molecule)
                    for index, (x, y, z) in positions.items():
                        molecule.atoms[index].x = x
                        molecule.atoms[index].y = y
                        molecule.atoms[index].z = z
                    self.assertGreater(max(a.z for a in molecule.atoms)
                                       - min(a.z for a in molecule.atoms), 5)
                    reference = build_rdkit_molecule(source)
                    actual = Chem.Mol(reference)
                    conformer = actual.GetConformer()
                    conformer.Set3D(True)
                    for index, (x, y, z) in positions.items():
                        conformer.SetAtomPosition(index, (x, -y, -z))
                    for atom in actual.GetAtoms():
                        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                    Chem.AssignAtomChiralTagsFromStructure(actual)
                    Chem.AssignStereochemistry(actual, cleanIt=True, force=True)
                    for index in (2, 4):
                        self.assertEqual(actual.GetAtomWithIdx(index).GetProp("_CIPCode"),
                                         reference.GetAtomWithIdx(index).GetProp("_CIPCode"))
                preserve_cleanup_stereochemistry(source, molecule)
                self.assertEqual(canonical_smiles(molecule), original_smiles)

    def test_fused_tricycle_3d_projection_reorients_wedges_when_needed(self):
        source = fused_tricycle_from_sketch()
        for atom in source.atoms:
            atom.x = -atom.x
        original_smiles = canonical_smiles(source)
        positions, _ = cleanup_3d_coordinates(source)
        result = Molecule()
        result._restore(source.snapshot())
        for index, (x, y, z) in positions.items():
            result.atoms[index].x, result.atoms[index].y, result.atoms[index].z = x, y, z
        if canonical_smiles(result) == original_smiles:
            # Use the mirror-image projection so the drawn wedges must be reoriented.
            for atom in result.atoms:
                atom.x, atom.z = -atom.x, -atom.z
        self.assertNotEqual(canonical_smiles(result), original_smiles)
        preserve_cleanup_stereochemistry(source, result)
        self.assertEqual(canonical_smiles(result), original_smiles)
        self.assertNotEqual([bond.stereo for bond in source.bonds],
                            [bond.stereo for bond in result.bonds])

    def test_fused_tricycle_cleanup_actions_are_undoable(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.FusedCleanupTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.molecule = fused_tricycle_from_sketch()
            before = window.molecule.snapshot()
            smiles = canonical_smiles(window.molecule)
            window._clean_up("chair")
            self.assertEqual(window.status_text.get_text(), "Cleanup complete")
            self.assertEqual(canonical_smiles(window.molecule), smiles)
            self.assertTrue(window.molecule.undo())
            self.assertEqual(window.molecule.snapshot(), before)
            window._clean_up("3d")
            deadline = time.monotonic() + 10
            while (window.status_text.get_text() == "Generating 3D conformer…"
                   and time.monotonic() < deadline):
                GLib.MainContext.default().iteration(False)
                time.sleep(0.005)
            self.assertTrue(window.status_text.get_text().startswith("Cleanup complete"))
            self.assertEqual(canonical_smiles(window.molecule), smiles)
            self.assertGreater(max(a.z for a in window.molecule.atoms)
                               - min(a.z for a in window.molecule.atoms), 5)
            # The 3D rotate tool is activated with the cleaned atoms selected.
            after = window.molecule.snapshot()[:8]
            self.assertTrue(window.molecule.undo())
            self.assertEqual(window.molecule.snapshot(), before)
            self.assertTrue(window.molecule.redo())
            self.assertEqual(window.molecule.snapshot()[:8], after)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_inversion_changes_inferred_and_explicit_stereochemistry(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                molecule = Molecule()
                center = molecule.add_atom("C", 0, 0)
                for index, (symbol, position) in enumerate(
                    (("F", (0, -40)), ("Cl", (-40, 40)), ("Br", (40, 40)))
                ):
                    atom = molecule.add_atom(symbol, *position)
                    molecule.add_bond(center, atom, stereo="wedge" if index == 0 else "plain")
                if explicit:
                    molecule.set_atom_properties(center, 0, 0, 0, "R")
                original = canonical_smiles(molecule)
                molecule.invert_selection(set(range(4)), set(), (0, 0))
                self.assertEqual(molecule.bonds[0].stereo, "hashed")
                if explicit:
                    self.assertEqual(molecule.atoms[center].chirality, "S")
                self.assertNotEqual(canonical_smiles(molecule), original)
                molecule.undo()
                self.assertEqual(canonical_smiles(molecule), original)

    def test_flip_complete_stereocenter_mirrors_chemical_configuration(self):
        molecule = Molecule()
        center = molecule.add_atom("C", 100, 100)
        for symbol, x, y in (("F", 60, 100), ("Cl", 140, 100), ("Br", 100, 60)):
            molecule.add_atom_and_bond(center, symbol, x, y)
        molecule.set_atom_properties(center, 0, 0, 0, "R")
        original = canonical_smiles(molecule)
        molecule.resize_or_flip_selection(set(range(4)), set(), (100, 80), flip="horizontal")
        self.assertEqual(molecule.atoms[center].chirality, "S")
        self.assertNotEqual(canonical_smiles(molecule), original)
        molecule.undo()
        self.assertEqual(canonical_smiles(molecule), original)

    def setUp(self):
        self.molecule = Molecule()
        first = self.molecule.add_atom("C", 0, 0)
        self.molecule.add_atom_and_bond(first, "O", 64, 0)

    def test_smiles_input_preserves_connectivity_charges_and_stereochemistry(self):
        examples = (
            ("OCC", "CCO", "C2H6O"),
            ("c1ccc2[nH]ccc2c1", "c1ccc2[nH]ccc2c1", "C8H7N"),
            ("C[N+](=O)[O-]", "C[N+](=O)[O-]", "CH3NO2"),
            ("C[C@H](O)F", "C[C@H](O)F", "C2H5FO"),
        )
        for text, expected, formula in examples:
            with self.subTest(text=text):
                molecule = molecule_from_input(text, "smiles")
                self.assertEqual(canonical_smiles(molecule), expected)
                self.assertEqual(analyze_molecule(molecule).formula, formula)

    def test_functional_groups_expand_for_analysis_and_chemical_export(self):
        examples = (
            ("Me", "CC", "C2H6", "CH3"),
            ("iPr", "CC(C)C", "C4H10", "C3H7"),
            ("Ph", "Cc1ccccc1", "C7H8", "C6H5"),
            ("OMe", "COC", "C2H6O", "CH3O"),
            ("Ac", "CC(C)=O", "C3H6O", "C2H3O"),
            ("NO2", "C[N+](=O)[O-]", "CH3NO2", "NO2"),
        )
        for label, smiles, formula, group_formula in examples:
            with self.subTest(label=label):
                molecule = Molecule()
                first = molecule.add_atom("C", 0, 0)
                second = molecule.add_atom("C", 64, 0)
                molecule.add_bond(first, second)
                molecule.set_atom_label(second, label, "group")
                self.assertEqual(canonical_smiles(molecule), smiles)
                self.assertEqual(analyze_molecule(molecule).formula, formula)
                self.assertEqual(
                    analyze_molecule(molecule, selected_atoms={second}).formula,
                    group_formula,
                )
                self.assertTrue(inchi_string(molecule).startswith("InChI="))

    def test_condensed_formula_labels_expand_to_their_atoms(self):
        examples = (
            ("PEt2", "C4H10P"), ("P(iPr)2", "C6H14P"), ("P(i-Pr)2", "C6H14P"),
            ("PtBu2", "C8H18P"), ("NiPr2", "C6H14N"), ("Et2P", "C4H10P"),
            ("SiMe3", "C3H9Si"), ("CH2OMe", "C2H5O"), ("COPh", "C7H5O"),
            ("MeO2C", "C2H3O2"), ("SO2Ph", "C6H5O2S"), ("(CH2)3OH", "C3H7O"),
            ("C2H5", "C2H5"), ("P(OMe)2", "C2H6O2P"), ("PBz2", "C14H10O2P"),
            ("PBn2", "C14H14P"),
        )
        for label, group_formula in examples:
            with self.subTest(label=label):
                molecule = Molecule()
                first = molecule.add_atom("C", 0, 0)
                second = molecule.add_atom("C", 64, 0)
                molecule.add_bond(first, second)
                molecule.set_atom_label(second, label, "group")
                self.assertIsNone(molecule.atom_label_issue(second))
                self.assertEqual(
                    analyze_molecule(molecule, selected_atoms={second}).formula, group_formula,
                )
        molecule = Molecule()
        index = molecule.add_atom("C", 0, 0)
        for label in ("Xyz", "P(", "Ph)2"):
            molecule.set_atom_label(index, label, "undefined")
            self.assertEqual(molecule.atom_label_issue(index), f"Unknown atom label: {label}")
        # A CH2 label bridges two atoms.
        bridge = molecule.add_atom_and_bond(index, "C", 64, 0)
        molecule.add_atom_and_bond(bridge, "C", 128, 0)
        molecule.set_atom_label(bridge, "CH2", "group")
        molecule.set_atom_label(index, "C", "element")
        self.assertEqual(canonical_smiles(molecule), "CCC")

    def test_unknown_and_incompatible_groups_are_reported(self):
        molecule = Molecule()
        index = molecule.add_atom("C", 0, 0)
        molecule.set_atom_label(index, "Unobtainium", "undefined")
        with self.assertRaisesRegex(ChemistryExportError, "Unknown atom label"):
            canonical_smiles(molecule)
        molecule.set_atom_label(index, "Me", "group")
        with self.assertRaisesRegex(ChemistryExportError, "one single attachment"):
            analyze_molecule(molecule)
        first = molecule.add_atom("C", 64, 0)
        molecule.add_bond(index, first, 2)
        with self.assertRaisesRegex(ChemistryExportError, "one single attachment"):
            canonical_smiles(molecule)
        molecule.add_bond(index, first, 1)
        molecule.add_atom_and_bond(index, "C", 0, 64)
        with self.assertRaisesRegex(ChemistryExportError, "one single attachment"):
            canonical_smiles(molecule)

    def test_benzene_fusion_preserves_attached_abbreviation(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        index = molecule.add_atom_and_bond(0, "C", 0, -85)
        molecule.set_atom_label(index, "Me", "group")
        add_benzene_fused_to_bond(molecule, 2)
        self.assertEqual(analyze_molecule(molecule).formula, "C11H10")

    def test_smiles_input_reports_invalid_and_unsupported_structures(self):
        for text in ("not smiles", "[13CH4]", "C\nO"):
            with self.subTest(text=text), self.assertRaises(ChemistryInputError):
                molecule_from_input(text, "smiles")

    def test_double_bond_geometry_is_imported_and_exported(self):
        for text, expected in (("C/C=C/C", "C/C=C/C"), ("C/C=C\\C", "C/C=C\\C"),
                               ("OC(=O)/C=C/c1ccccc1", "O=C(O)/C=C/c1ccccc1"),
                               ("CC=CC", "C/C=C/C")):
            with self.subTest(text=text):
                molecule = molecule_from_input(text, "smiles")
                self.assertEqual(canonical_smiles(molecule), expected)
        molecule = molecule_from_input("C/C=C\\C", "smiles")
        first = next(b for b in molecule.bonds if b.order == 2)
        end = molecule.atoms[first.second]
        methyl = next(b.first if b.second == first.second else b.second
                      for b in molecule.bonds if first.second in (b.first, b.second)
                      and b is not first)
        atom = molecule.atoms[methyl]
        # Reflecting one methyl across the C=C axis turns the drawn Z alkene into E.
        ax, ay = end.x - molecule.atoms[first.first].x, end.y - molecule.atoms[first.first].y
        px, py = atom.x - end.x, atom.y - end.y
        scale = 2 * (px * ax + py * ay) / (ax * ax + ay * ay)
        atom.x, atom.y = end.x - px + scale * ax, end.y - py + scale * ay
        self.assertEqual(canonical_smiles(molecule), "C/C=C/C")

    def test_iupac_input_reports_missing_opsin(self):
        with patch("chemistry.shutil.which", return_value=None):
            with self.assertRaisesRegex(ChemistryInputError, "libopsin-java"):
                molecule_from_input("ethanol", "name")

    def test_iupac_input_uses_local_opsin_output(self):
        from pathlib import Path
        from subprocess import CompletedProcess

        with (
            patch("chemistry.shutil.which", return_value="/usr/bin/java"),
            patch.object(Path, "is_file", return_value=True),
            patch("chemistry.subprocess.run", return_value=CompletedProcess(
                [], 0, stdout="C(C)O\n", stderr=""
            )) as run,
        ):
            molecule = molecule_from_input("ethanol", "name")
        self.assertEqual(canonical_smiles(molecule), "CCO")
        self.assertEqual(run.call_args.kwargs["input"], "ethanol\n")
        self.assertNotIn("shell", run.call_args.kwargs)

    def test_iupac_input_reports_unrecognized_name(self):
        from pathlib import Path
        from subprocess import CompletedProcess

        with (
            patch("chemistry.shutil.which", return_value="/usr/bin/java"),
            patch.object(Path, "is_file", return_value=True),
            patch("chemistry.subprocess.run", return_value=CompletedProcess(
                [], 0, stdout="\n", stderr="unrecognized"
            )),
        ):
            with self.assertRaisesRegex(ChemistryInputError, "could not interpret"):
                molecule_from_input("not a chemical name", "name")

    def test_smiles_is_canonical_and_inchi_is_generated(self):
        self.assertEqual(canonical_smiles(self.molecule), "CO")
        self.assertTrue(inchi_string(self.molecule).startswith("InChI=1S/"))

    def test_iupac_name_is_looked_up_by_inchikey_and_verified_with_opsin(self):
        alanine = molecule_from_input("C[C@H](N)C(=O)O", "smiles")
        keys = []

        def lookup(key):
            keys.append(key)
            return "(2S)-2-aminopropanoic acid", 5950

        opsin = {"(2S)-2-aminopropanoic acid": "C[C@H](N)C(=O)O",
                 "(2R)-2-aminopropanoic acid": "C[C@@H](N)C(=O)O"}
        result = iupac_name(alanine, lookup=lookup, name_to_smiles=opsin.__getitem__)
        self.assertEqual((result.name, result.cid, result.verified),
                         ("(2S)-2-aminopropanoic acid", 5950, True))
        self.assertEqual(keys, ["QNAYBMKLOCPYGJ-REOHCLBHSA-N"])
        with self.assertRaisesRegex(IupacNameError, "does not describe exactly"):
            iupac_name(alanine, lookup=lambda _key: ("(2R)-2-aminopropanoic acid", 1),
                       name_to_smiles=opsin.__getitem__)

        def unparseable(_name):
            raise ChemistryInputError("OPSIN could not interpret that chemical name.")

        result = iupac_name(alanine, lookup=lookup, name_to_smiles=unparseable)
        self.assertFalse(result.verified)

        def missing(_key):
            raise IupacNameError("PubChem has no compound matching this structure")

        with self.assertRaisesRegex(IupacNameError, "no compound"):
            iupac_name(alanine, lookup=missing)
        with self.assertRaises(IupacNameError):
            iupac_name(Molecule(), lookup=lookup)

    def test_xyz_from_3d_cleanup_keeps_the_drawn_conformation(self):
        molecule = molecule_from_input("C1CCCCC1", "smiles")
        self.assertFalse(has_3d_cleanup(molecule))
        positions, _ = cleanup_3d_coordinates(molecule)
        for index, (x, y, z) in positions.items():
            atom = molecule.atoms[index]
            atom.x, atom.y, atom.z = x, y, z
        self.assertTrue(has_3d_cleanup(molecule))
        lines = xyz_coordinates(molecule, drawn_3d=True).splitlines()
        self.assertEqual(lines[0], "18")
        points = [tuple(map(float, line.split()[1:])) for line in lines[2:8]]
        for bond in molecule.bonds:
            self.assertAlmostEqual(dist(points[bond.first], points[bond.second]), 1.53, delta=0.03)
        # Same shape as the drawing (a chair), up to scale: compare pairwise distance ratios.
        drawn = [(atom.x, atom.y, atom.z) for atom in molecule.atoms]
        ratio = dist(points[0], points[3]) / dist(drawn[0], drawn[3])
        for i in range(6):
            for j in range(i + 1, 6):
                self.assertAlmostEqual(dist(points[i], points[j]),
                                       dist(drawn[i], drawn[j]) * ratio, delta=0.15)
        # A 2D edit after cleanup means a fresh cleanup is needed.
        molecule.add_atom_and_bond(0, "C", molecule.atoms[0].x + 42, molecule.atoms[0].y)
        self.assertFalse(has_3d_cleanup(molecule))

    def test_xyz_has_valid_header_and_generated_hydrogen_coordinates(self):
        lines = xyz_coordinates(self.molecule).splitlines()

        self.assertEqual(int(lines[0]), len(lines) - 2)
        self.assertIn("Generated by JDRaw", lines[1])
        self.assertEqual(sum(line.startswith("H ") for line in lines[2:]), 4)
        coordinates = [
            tuple(float(value) for value in line.split()[1:4]) for line in lines[2:]
        ]
        self.assertTrue(1.3 <= dist(coordinates[0], coordinates[1]) <= 1.6)

    def test_formal_charge_and_radicals_are_encoded_in_smiles(self):
        ammonium = Molecule()
        nitrogen = ammonium.add_atom("N", 0, 0)
        ammonium.set_atom_properties(nitrogen, 1, 0, 0, None)
        self.assertEqual(canonical_smiles(ammonium), "[NH4+]")

        methyl = Molecule()
        carbon = methyl.add_atom("C", 0, 0)
        methyl.set_atom_properties(carbon, 0, 0, 1, None)
        self.assertEqual(canonical_smiles(methyl), "[C]")

    def test_carbon_implicit_hydrogens_are_inferred_automatically(self):
        methane = Molecule()
        carbon = methane.add_atom("C", 0, 0)
        self.assertEqual(build_rdkit_molecule(methane).GetAtomWithIdx(carbon).GetTotalNumHs(), 4)
        self.assertEqual(canonical_smiles(methane), "C")

        for properties in ((0, 0, 1), (0, 1, 0)):
            with self.subTest(properties=properties):
                molecule = Molecule()
                carbon = molecule.add_atom("C", 0, 0)
                molecule.set_atom_properties(carbon, *properties, None)
                rdkit_atom = build_rdkit_molecule(molecule).GetAtomWithIdx(carbon)
                self.assertEqual(rdkit_atom.GetTotalNumHs(), 0)

    def test_fractional_bonds_contribute_to_implicit_hydrogens_and_analysis(self):
        ring = Molecule()
        ring.add_ring(0, 0, template="cyclohexane")
        for index in range(len(ring.bonds)):
            ring.set_bond_properties(index, 1, "plain", partial=True)
        self.assertEqual(implicit_hydrogen_counts(ring), [1] * 6)
        self.assertEqual(analyze_molecule(ring).formula, "C6H6")
        self.assertEqual(
            analyze_molecule(ring, selected_atoms=set(range(6))).formula, "C6H6"
        )
        self.assertAlmostEqual(analyze_molecule(ring).molecular_weight, 78.114, places=3)
        ring.set_atom_label(0, "N", "element")
        self.assertEqual(implicit_hydrogen_counts(ring), [0, 1, 1, 1, 1, 1])
        self.assertEqual(analyze_molecule(ring).formula, "C5H5N")

        for order, formula, hydrogens in ((1, "C2H4", 2), (2, "C2H2", 1)):
            with self.subTest(order=order):
                molecule = Molecule()
                first = molecule.add_atom("C", 0, 0)
                molecule.add_atom_and_bond(first, "C", 40, 0, order, partial=True)
                self.assertEqual(implicit_hydrogen_counts(molecule), [hydrogens] * 2)
                self.assertEqual(analyze_molecule(molecule).formula, formula)
                self.assertEqual(
                    analyze_molecule(molecule, selected_bonds={0}).formula, formula
                )

    def test_charged_delocalized_ring_analysis(self):
        for explicit_hydrogens in (False, True):
            with self.subTest(explicit_hydrogens=explicit_hydrogens):
                molecule = Molecule()
                molecule.add_ring(0, 0, template="cycloheptane")
                molecule.set_atom_properties(0, 1, 0, 0, None)
                for index in range(7):
                    molecule.set_bond_properties(index, 1, "plain", partial=True)
                if explicit_hydrogens:
                    for index in range(7):
                        atom = molecule.atoms[index]
                        molecule.add_atom_and_bond(index, "H", atom.x + 20, atom.y + 20)
                before = molecule.snapshot()
                self.assertEqual(
                    implicit_hydrogen_counts(molecule)[:7],
                    [0] * 7 if explicit_hydrogens else [1] * 7,
                )
                analysis = analyze_molecule(molecule)
                self.assertEqual(analysis.formula, "C7H7+")
                self.assertAlmostEqual(analysis.molecular_weight, 91.133, places=3)
                self.assertEqual(
                    analyze_molecule(
                        molecule, selected_atoms=set(range(len(molecule.atoms)))
                    ).formula,
                    "C7H7+",
                )
                self.assertEqual(molecule.snapshot(), before)

        molecule = Molecule()
        molecule.add_ring(0, 0, template="cyclopentane")
        molecule.set_atom_properties(0, -1, 1, 0, None)
        for index in range(5):
            molecule.set_bond_properties(index, 1, "plain", partial=True)
        self.assertEqual(implicit_hydrogen_counts(molecule), [1] * 5)
        self.assertEqual(analyze_molecule(molecule).formula, "C5H5-")

    def test_charged_delocalized_ring_respects_substituents_and_valence(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="cycloheptane")
        molecule.set_atom_properties(0, 1, 0, 0, None)
        for index in range(7):
            molecule.set_bond_properties(index, 1, "plain", partial=True)
        molecule.add_atom_and_bond(0, "F", 100, 100)
        self.assertEqual(implicit_hydrogen_counts(molecule)[0], 0)
        self.assertEqual(analyze_molecule(molecule).formula, "C7H6F+")
        molecule.add_atom_and_bond(0, "H", 120, 100)
        with self.assertRaises(ChemistryExportError):
            analyze_molecule(molecule)

    def test_charged_carbons_infer_hydrogens_for_analysis_and_smiles(self):
        for charge in (-1, 1):
            with self.subTest(charge=charge):
                molecule = Molecule()
                first = molecule.add_atom("C", 0, 0)
                carbon = molecule.add_atom_and_bond(first, "C", 42, 0)
                molecule.set_atom_properties(carbon, charge, 0, 0, None)

                self.assertEqual(implicit_hydrogen_counts(molecule)[carbon], 2)
                self.assertEqual(
                    build_rdkit_molecule(molecule).GetAtomWithIdx(carbon).GetTotalNumHs(),
                    2,
                )
                self.assertEqual(
                    analyze_molecule(molecule).formula,
                    "C2H5-" if charge < 0 else "C2H5+",
                )
                self.assertIn("[CH2-]" if charge < 0 else "[CH2+]", canonical_smiles(molecule))

    def test_heteroatom_implicit_hydrogens_follow_bonding_and_charge(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        nitrogen = molecule.add_atom("N", 120, 0)
        molecule.add_bond(0, nitrogen)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 2)

        molecule.add_atom_and_bond(nitrogen, "C", 160, 0)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 1)

        molecule.set_atom_properties(nitrogen, 1, 0, 0, None)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 2)

    def test_hydrogen_reduction_updates_analysis_and_smiles(self):
        examples = (
            ("P", ("C",) * 4, "C4H13P", "C4H12P"),
            ("S", ("C",) * 3, "C3H10S", "C3H9S"),
            ("Si", ("C",) * 5, "C5H16Si", "C5H15Si"),
        )
        for symbol, neighbors, initial_formula, reduced_formula in examples:
            with self.subTest(symbol=symbol):
                molecule = Molecule()
                center = molecule.add_atom(symbol, 0, 0)
                for index, neighbor in enumerate(neighbors):
                    atom = molecule.add_atom(neighbor, 50 * (index + 1), 0)
                    molecule.add_bond(center, atom)
                self.assertEqual(implicit_hydrogen_counts(molecule)[center], 1)
                self.assertEqual(analyze_molecule(molecule).formula, initial_formula)

                molecule.set_atom_hydrogen_reduction(center, 1)
                self.assertEqual(implicit_hydrogen_counts(molecule)[center], 0)
                self.assertEqual(analyze_molecule(molecule).formula, reduced_formula)
                smiles = canonical_smiles(molecule)
                self.assertEqual(
                    canonical_smiles(molecule, selected_atoms=set(range(len(molecule.atoms)))),
                    smiles,
                )
                rdkit_molecule = Chem.MolFromSmiles(smiles)
                rdkit_center = next(a for a in rdkit_molecule.GetAtoms()
                                    if a.GetSymbol() == symbol)
                self.assertEqual(rdkit_center.GetTotalNumHs(), 0)
                self.assertTrue(all(b.GetBondType() == Chem.BondType.SINGLE
                                    for b in rdkit_center.GetBonds()))
                self.assertEqual(
                    canonical_smiles(molecule_from_input(smiles, "smiles")), smiles,
                )
                self.assertTrue(molecule.undo())
                self.assertEqual(analyze_molecule(molecule).formula, initial_formula)
                self.assertTrue(molecule.redo())
                self.assertEqual(analyze_molecule(molecule).formula, reduced_formula)

    def test_hydrogen_reduction_tracks_bonding_and_template_hydrogens(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 0, 0)
        first = molecule.add_atom("C", 50, 0)
        molecule.add_bond(nitrogen, first)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 2)
        molecule.set_atom_hydrogen_reduction(nitrogen, 1)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 1)
        exported = Chem.MolFromSmiles(canonical_smiles(molecule))
        self.assertEqual(next(atom for atom in exported.GetAtoms()
                              if atom.GetSymbol() == "N").GetTotalNumHs(), 1)
        molecule.set_atom_properties(nitrogen, 1, 0, 0, None)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 2)
        molecule.set_atom_properties(nitrogen, 0, 0, 0, None)
        second = molecule.add_atom("C", -50, 0)
        molecule.add_bond(nitrogen, second)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 0)
        self.assertEqual(build_rdkit_molecule(molecule).GetAtomWithIdx(nitrogen)
                         .GetTotalNumHs(), 0)
        molecule.remove_atom(second)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 1)
        molecule.set_atom_hydrogen_reduction(nitrogen, 2)
        self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], 0)

        pyrrole = Molecule()
        pyrrole.add_ring(0, 0, template="pyrrole")
        self.assertEqual(explicit_hydrogen_count(pyrrole.atoms[0]), 1)
        pyrrole.set_atom_hydrogen_reduction(0, 1)
        self.assertEqual(explicit_hydrogen_count(pyrrole.atoms[0]), 0)
        self.assertEqual(implicit_hydrogen_counts(pyrrole)[0], 0)
        self.assertEqual(analyze_molecule(pyrrole).formula, "C4H4N")
        self.assertEqual(build_rdkit_molecule(pyrrole).GetAtomWithIdx(0)
                         .GetTotalNumHs(), 0)

    def test_charging_indole_nitrogen_removes_its_template_hydrogen(self):
        indole = Molecule()
        indole.add_ring(0, 0, template="indole")
        nitrogen = 6

        self.assertEqual(analyze_molecule(indole).formula, "C8H7N")
        indole.set_atom_properties(nitrogen, -1, 0, 0, None)
        self.assertEqual(indole.atoms[nitrogen].explicit_hydrogens, 1)
        self.assertEqual(explicit_hydrogen_count(indole.atoms[nitrogen]), 0)
        self.assertEqual(analyze_molecule(indole).formula, "C8H6N-")
        self.assertEqual(canonical_smiles(indole), "c1ccc2[n-]ccc2c1")

        indole.set_atom_properties(nitrogen, 0, 0, 0, None)
        self.assertEqual(analyze_molecule(indole).formula, "C8H7N")

    def test_analysis_reports_aniline_formula_mass_and_elemental_percentages(self):
        aniline = Molecule()
        aniline.add_ring(0, 0, template="benzene")
        nitrogen = aniline.add_atom("N", 120, 0)
        aniline.add_bond(0, nitrogen)

        analysis = analyze_molecule(aniline)

        self.assertEqual(analysis.formula, "C6H7N")
        self.assertAlmostEqual(analysis.exact_mass, 93.0578, places=4)
        self.assertAlmostEqual(analysis.molecular_weight, 93.1290, places=4)
        percentages = dict(analysis.elemental_percentages)
        self.assertEqual(tuple(percentages), ("C", "H", "N"))
        self.assertAlmostEqual(percentages["C"], 77.38, places=2)
        self.assertAlmostEqual(percentages["H"], 7.58, places=2)
        self.assertAlmostEqual(percentages["N"], 15.04, places=2)

    def test_analysis_accepts_tetravalent_nitrogen_after_charge_is_applied(self):
        ammonium = Molecule()
        nitrogen = ammonium.add_atom("N", 0, 0)
        for index in range(4):
            carbon = ammonium.add_atom("C", 64 * (index + 1), 0)
            ammonium.add_bond(nitrogen, carbon)

        with self.assertRaises(ChemistryExportError):
            analyze_molecule(ammonium)

        ammonium.set_atom_properties(nitrogen, 1, 0, 0, None)

        self.assertEqual(analyze_molecule(ammonium).formula, "C4H12N+")

    def test_analysis_uses_selected_atoms_instead_of_the_whole_sketch(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        nitrogen = molecule.add_atom("N", 120, 0)
        molecule.add_bond(0, nitrogen)
        nitrogen_bond = len(molecule.bonds) - 1
        aniline_atom_indices = set(range(len(molecule.atoms)))
        molecule.add_atom("O", 200, 200)

        whole_analysis = analyze_molecule(molecule)
        selected_analysis = analyze_molecule(
            molecule, selected_atoms=aniline_atom_indices
        )
        selected_bond_analysis = analyze_molecule(
            molecule, selected_bonds={nitrogen_bond}
        )

        self.assertEqual(selected_analysis.formula, "C6H7N")
        self.assertNotEqual(whole_analysis.formula, selected_analysis.formula)
        self.assertEqual(selected_bond_analysis.formula, "CH5N")

    def test_ring_templates_export_expected_aromatic_and_anionic_smiles(self):
        benzene = Molecule()
        benzene.add_ring(0, 0, template="benzene")
        self.assertEqual(canonical_smiles(benzene), "c1ccccc1")

        pyridine = Molecule()
        pyridine.add_ring(0, 0, template="pyridine")
        self.assertEqual(canonical_smiles(pyridine), "c1ccncc1")

        cyclopentadienyl = Molecule()
        cyclopentadienyl.add_ring(0, 0, template="cyclopentadienyl-anion")
        self.assertEqual(canonical_smiles(cyclopentadienyl), "c1cc[cH-]c1")

        pyrrole = Molecule()
        pyrrole.add_ring(0, 0, template="pyrrole")
        self.assertEqual(canonical_smiles(pyrrole), "c1cc[nH]c1")

        indole = Molecule()
        indole.add_ring(0, 0, template="indole")
        self.assertEqual(canonical_smiles(indole), "c1ccc2[nH]ccc2c1")

    def test_exports_use_only_the_selected_atoms_when_a_selection_exists(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        oxygen = molecule.add_atom_and_bond(0, "O", 100, 20)
        molecule.add_atom_and_bond(oxygen, "N", 140, 0)
        self.assertEqual(canonical_smiles(molecule, set(range(6))), "c1ccccc1")
        self.assertEqual(canonical_smiles(molecule, {oxygen}), "O")
        self.assertIn("N", canonical_smiles(molecule))
        self.assertEqual(canonical_smiles(molecule, None, None), canonical_smiles(molecule))
        self.assertEqual(
            xyz_coordinates(molecule, set(range(6))).splitlines()[0], "12"
        )

    def test_cp_metal_fragment_exports_as_aromatic_cyclopentadienyl(self):
        molecule = Molecule()
        molecule.add_cp_metal_fragment(0, 0, "Fe")

        self.assertEqual(canonical_smiles(molecule), "[Fe][c-]1cccc1")

    def test_attached_and_fused_rings_export_connected_structures(self):
        attached = Molecule()
        oxygen = attached.add_atom("O", 0, 0)
        attached.add_ring_attached_to_atom(oxygen, "benzene")
        self.assertEqual(canonical_smiles(attached), "Oc1ccccc1")

        fused = Molecule()
        fused.add_ring(0, 0, template="benzene")
        fused.add_ring_fused_to_bond(0, "benzene")
        self.assertEqual(canonical_smiles(fused), "c1ccc2ccccc2c1")

    def test_shared_ring_atoms_produce_expected_chemistry(self):
        for template, formula in (
            ("cyclohexane", "C7H14"),
            ("cyclohexane-chair-a", "C7H14"),
            ("benzene", "C7H8"),
            ("indole", "C9H9N"),
        ):
            with self.subTest(template=template):
                molecule = Molecule()
                anchor = molecule.add_atom("C", 0, 0)
                neighbor = molecule.add_atom("C", -42, 0)
                molecule.add_bond(anchor, neighbor)
                molecule.add_ring_attached_to_atom(anchor, template)
                self.assertEqual(analyze_molecule(molecule).formula, formula)

        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 0, 0)
        molecule.add_ring_attached_to_atom(nitrogen, "pyridine")
        self.assertEqual(analyze_molecule(molecule).formula, "C5H5N")

    def test_benzene_tool_fuses_at_each_aromatic_bond_and_undoes(self):
        for index in range(6):
            with self.subTest(bond=index):
                molecule = Molecule()
                molecule.add_ring(0, 0, template="benzene")
                before = molecule.snapshot()
                add_benzene_fused_to_bond(molecule, index)
                after = molecule.snapshot()
                self.assertEqual(canonical_smiles(molecule), "c1ccc2ccccc2c1")
                self.assertEqual(analyze_molecule(molecule).formula, "C10H8")
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), before)
                self.assertTrue(molecule.redo())
                self.assertEqual(molecule.snapshot(), after)

    def test_benzene_fusion_rejects_invalid_bonds_without_modification(self):
        for structure in ("CC#C", "CO", "CC(C)(C)C"):
            with self.subTest(structure=structure):
                molecule = molecule_from_input(structure, "smiles")
                before = molecule.snapshot()
                with self.assertRaises(ValueError):
                    add_benzene_fused_to_bond(molecule, 0 if structure != "CC#C" else 1)
                self.assertEqual(molecule.snapshot(), before)

    def test_benzene_fusion_preserves_imported_pyrrole_hydrogen(self):
        molecule = molecule_from_input("c1cc[nH]c1", "smiles")
        add_benzene_fused_to_bond(molecule, 0)
        self.assertEqual(canonical_smiles(molecule), "c1ccc2c[nH]cc2c1")
        self.assertEqual(analyze_molecule(molecule).formula, "C8H7N")

    def test_benzene_fusion_ignores_invalid_disconnected_structure(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        center = molecule.add_atom("N", 500, 500)
        for index in range(4):
            atom = molecule.add_atom("C", 550 + 40 * index, 500)
            molecule.add_bond(center, atom)
        add_benzene_fused_to_bond(molecule, 1)
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (15, 15))

    def test_decalin_from_fused_chair_templates_has_expected_formula(self):
        decalin = Molecule()
        decalin.add_ring(100, 100, template="cyclohexane-chair-a")
        decalin.add_ring_fused_to_bond(0, "cyclohexane-chair-a")

        self.assertEqual(analyze_molecule(decalin).formula, "C10H18")

    def test_r_and_s_chirality_are_preserved_by_rdkit_and_smiles(self):
        smiles_by_chirality = {}
        inchi_by_chirality = {}
        for chirality in ("R", "S"):
            molecule = Molecule()
            center = molecule.add_atom("C", 0, 0)
            for index, symbol in enumerate(("N", "O", "F", "Cl"), start=1):
                other = molecule.add_atom(symbol, index * 20, 0)
                molecule.add_bond(center, other)
            molecule.set_atom_properties(center, 0, 0, 0, chirality)
            rdkit_mol = build_rdkit_molecule(molecule)

            self.assertEqual(
                rdkit_mol.GetAtomWithIdx(center).GetProp("_CIPCode"), chirality
            )
            smiles_by_chirality[chirality] = canonical_smiles(molecule)
            inchi_by_chirality[chirality] = inchi_string(molecule)

        self.assertNotEqual(smiles_by_chirality["R"], smiles_by_chirality["S"])
        self.assertNotEqual(inchi_by_chirality["R"], inchi_by_chirality["S"])
        self.assertTrue(all("@" in smiles for smiles in smiles_by_chirality.values()))

    def test_lone_pair_annotation_is_not_mistaken_for_smiles_connectivity(self):
        molecule = Molecule()
        oxygen = molecule.add_atom("O", 0, 0)
        before = canonical_smiles(molecule)
        molecule.set_atom_properties(oxygen, 0, 2, 0, None)

        self.assertEqual(canonical_smiles(molecule), before)

    def test_chirality_on_non_stereogenic_atom_is_reported(self):
        molecule = Molecule()
        carbon = molecule.add_atom("C", 0, 0)
        molecule.set_atom_properties(carbon, 0, 0, 0, "R")

        with self.assertRaisesRegex(ChemistryExportError, "not a valid stereocenter"):
            canonical_smiles(molecule)

    def test_wedge_and_hashed_bonds_encode_opposite_stereochemistry(self):
        cip_by_style = {}
        smiles_by_style = {}
        inchi_by_style = {}
        for style in ("wedge", "hashed"):
            molecule = Molecule()
            center = molecule.add_atom("C", 0, 0)
            for index, (symbol, position) in enumerate(
                (("F", (0, -40)), ("Cl", (-40, 40)), ("Br", (40, 40)))
            ):
                atom = molecule.add_atom(symbol, *position)
                molecule.add_bond(
                    center,
                    atom,
                    stereo=style if index == 0 else "plain",
                )
            rdkit_mol = build_rdkit_molecule(molecule)
            cip_by_style[style] = rdkit_mol.GetAtomWithIdx(center).GetProp("_CIPCode")
            smiles_by_style[style] = canonical_smiles(molecule)
            inchi_by_style[style] = inchi_string(molecule)

        self.assertNotEqual(cip_by_style["wedge"], cip_by_style["hashed"])
        self.assertNotEqual(smiles_by_style["wedge"], smiles_by_style["hashed"])
        self.assertNotEqual(inchi_by_style["wedge"], inchi_by_style["hashed"])

    def test_wavy_bond_does_not_assign_stereochemistry(self):
        molecule = Molecule()
        carbon = molecule.add_atom("C", 0, 0)
        fluorine = molecule.add_atom("F", 40, 0)
        molecule.add_bond(carbon, fluorine, stereo="wavy")

        rdkit_mol = build_rdkit_molecule(molecule)

        self.assertEqual(
            rdkit_mol.GetBondBetweenAtoms(carbon, fluorine).GetBondDir(),
            Chem.BondDir.NONE,
        )
        self.assertEqual(canonical_smiles(molecule), "CF")


if __name__ == "__main__":
    unittest.main()
