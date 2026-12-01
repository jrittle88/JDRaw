import unittest
from math import cos, hypot, radians, sin
from types import SimpleNamespace

from main import MoleculeWindow
from model import Molecule


class BondPlacementTests(unittest.TestCase):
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
