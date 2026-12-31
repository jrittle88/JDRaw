import unittest
from math import cos, hypot, radians, sin
from types import SimpleNamespace

from main import MoleculeWindow
from model import Molecule


class BondPlacementTests(unittest.TestCase):
    def test_click_bonds_form_three_directions_and_are_individually_undoable(self):
        molecule = Molecule()
        molecule.default_vertex_dots = True
        molecule.add_click_bond(100, 100, 2, "red")
        for expected in ((100, 58), (100 + 21 * 3 ** 0.5, 121),
                         (100 - 21 * 3 ** 0.5, 121)):
            endpoint = molecule.atoms[-1]
            self.assertAlmostEqual(endpoint.x, expected[0])
            self.assertAlmostEqual(endpoint.y, expected[1])
            if len(molecule.bonds) < 3:
                molecule.add_click_bond(100, 100, 2, "red")
        self.assertTrue(all(bond.order == 2 and bond.color == "red"
                            for bond in molecule.bonds))
        self.assertTrue(all(atom.show_vertex and atom.color == "red"
                            for atom in molecule.atoms))
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "No available"):
            molecule.add_click_bond(100, 100)
        self.assertEqual(molecule.snapshot(), before)
        for count in (2, 1, 0):
            self.assertTrue(molecule.undo())
            self.assertEqual(len(molecule.bonds), count)
        self.assertEqual(len(molecule.atoms), 0)
        for count in (1, 2, 3):
            self.assertTrue(molecule.redo())
            self.assertEqual(len(molecule.bonds), count)
        self.assertEqual(molecule.snapshot(), before)

    def test_click_at_existing_atom_and_connect_to_existing_endpoint(self):
        molecule = Molecule()
        anchor = molecule.add_atom("P", 100, 100)
        neighbor = molecule.add_atom("C", 150, 100)
        molecule.add_bond(anchor, neighbor)
        endpoint = molecule.add_atom("Fe", 75, 100 + 25 * 3 ** 0.5)
        before = molecule.snapshot()
        molecule.add_click_bond(100, 100, 1, "blue", "wedge")
        self.assertEqual(len(molecule.atoms), 3)
        bond = molecule.bonds[-1]
        self.assertEqual((bond.first, bond.second, bond.color, bond.stereo),
                         (anchor, endpoint, "blue", "wedge"))
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(molecule.redo())
        molecule.add_click_bond(100, 100, 1, "green", partial=True)
        self.assertAlmostEqual(molecule.atoms[-1].x, 75)
        self.assertAlmostEqual(molecule.atoms[-1].y, 100 - 25 * 3 ** 0.5)
        self.assertTrue(molecule.bonds[-1].partial)

    def test_click_bonds_use_alternate_reference_for_nonideal_geometry(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        for angle in (0, 100, -100):
            neighbor = molecule.add_atom(
                "C", 100 + 42 * cos(radians(angle)), 100 + 42 * sin(radians(angle))
            )
            molecule.add_bond(anchor, neighbor)
        molecule.add_click_bond(100, 100)
        endpoint = molecule.atoms[-1]
        self.assertAlmostEqual(endpoint.x, 100 + 42 * cos(radians(220)))
        self.assertAlmostEqual(endpoint.y, 100 + 42 * sin(radians(220)))

    def test_click_bond_rejects_degenerate_existing_bond(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom("C", 100, 100)
        molecule.add_bond(first, second)
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "zero-length"):
            molecule.add_click_bond(100, 100)
        self.assertEqual(molecule.snapshot(), before)

    def test_unattached_bond_snaps_to_nearest_fifteen_degrees(self):
        for standard in (False, True):
            for start_existing in (False, True):
                for step in range(24):
                    with self.subTest(standard=standard, start_existing=start_existing, step=step):
                        molecule = Molecule()
                        first = molecule.add_atom("C", 100, 100) if start_existing else None
                        window = SimpleNamespace(
                            molecule=molecule, standard_bond_placement=standard
                        )
                        angle = radians(15 * step + 3)
                        target = (100 + 80 * cos(angle), 100 + 80 * sin(angle))
                        endpoint = MoleculeWindow._bond_endpoint(
                            window, first, (100, 100), target
                        )
                        expected = radians(15 * step)
                        length = 42 if standard else 80
                        self.assertAlmostEqual(endpoint[0], 100 + length * cos(expected))
                        self.assertAlmostEqual(endpoint[1], 100 + length * sin(expected))

    def test_freeform_unattached_bond_preserves_length_and_snaps_angle(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        window = SimpleNamespace(molecule=molecule, standard_bond_placement=False)
        endpoint = MoleculeWindow._bond_endpoint(window, first, (100, 100), (170, 127))
        length = hypot(70, 27)
        self.assertAlmostEqual(endpoint[0], 100 + length * cos(radians(15)))
        self.assertAlmostEqual(endpoint[1], 100 + length * sin(radians(15)))
        self.assertEqual(
            MoleculeWindow._bond_endpoint(window, first, (100, 100), (100, 100)),
            (100, 100),
        )

    def test_attached_bond_snaps_in_standard_and_freeform_modes(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom("C", 50, 0)
        molecule.add_bond(first, second)
        window = SimpleNamespace(
            molecule=molecule,
            standard_bond_placement=True,
        )

        for standard in (False, True):
            window.standard_bond_placement = standard
            for step in range(24):
                with self.subTest(standard=standard, step=step):
                    target_angle = radians(15 * step + 3)
                    target = (100 * cos(target_angle), 100 * sin(target_angle))
                    endpoint = MoleculeWindow._bond_endpoint(window, first, (0, 0), target)
                    length = 50 if standard else 100
                    self.assertAlmostEqual(endpoint[0], length * cos(radians(15 * step)))
                    self.assertAlmostEqual(endpoint[1], length * sin(radians(15 * step)))


if __name__ == "__main__":
    unittest.main()
