import unittest
from types import MethodType, SimpleNamespace

from main import MoleculeWindow
from model import Molecule


class RingPreviewTests(unittest.TestCase):
    def build_preview(self, molecule, template, point):
        window = SimpleNamespace(
            molecule=molecule,
            ring_template=template,
            cp_metal="Fe",
        )
        window._fusion_preview_side_point = MethodType(
            MoleculeWindow._fusion_preview_side_point, window
        )
        return MoleculeWindow._build_ring_preview(window, point)

    def test_empty_canvas_preview_is_a_ring_and_does_not_change_the_model(self):
        molecule = Molecule()

        result = self.build_preview(molecule, "benzene", (100, 100))

        self.assertIsNotNone(result)
        preview, atom_indices, bond_indices, cycle_indices = result
        self.assertEqual(len(preview.atoms), 6)
        self.assertEqual(len(preview.bonds), 6)
        self.assertEqual(atom_indices, set(range(6)))
        self.assertEqual(bond_indices, set(range(6)))
        self.assertEqual(cycle_indices, {0})
        self.assertEqual(molecule.atoms, [])
        self.assertEqual(molecule.bonds, [])

    def test_ring_and_benzene_previews_use_the_new_vertex_default(self):
        molecule = Molecule()
        molecule.default_vertex_dots = True
        preview, atoms, _, _ = self.build_preview(molecule, "benzene", (100, 100))
        self.assertTrue(all(preview.atoms[index].show_vertex for index in atoms))
        preview, atoms, _, _ = MoleculeWindow._build_benzene_preview(
            SimpleNamespace(molecule=molecule), (100, 100)
        )
        self.assertTrue(all(preview.atoms[index].show_vertex for index in atoms))
        self.assertEqual(molecule.atoms, [])
        molecule.default_vertex_dots = False
        molecule.add_ring(100, 100, template="benzene")
        molecule.default_vertex_dots = True
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        point = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        preview, atoms, _, _ = MoleculeWindow._build_benzene_preview(
            SimpleNamespace(molecule=molecule), point
        )
        self.assertTrue(all(preview.atoms[index].show_vertex for index in atoms))
        self.assertFalse(any(atom.show_vertex for atom in preview.atoms[:6]))

    def test_benzene_preview_matches_placement_for_canvas_atom_and_bond(self):
        molecules = []
        empty = Molecule()
        molecules.append((empty, (100, 100)))
        attached = Molecule()
        attached.add_atom("C", 100, 100)
        attached.add_atom("O", 160, 100)
        attached.add_bond(0, 1)
        molecules.append((attached, (100, 100)))
        fused = Molecule()
        fused.add_ring(100, 100, template="benzene")
        bond = fused.bonds[1]
        first, second = fused.atoms[bond.first], fused.atoms[bond.second]
        molecules.append((fused, ((first.x + second.x) / 2, (first.y + second.y) / 2)))
        for molecule, point in molecules:
            with self.subTest(point=point, atoms=len(molecule.atoms)):
                before = molecule.snapshot()
                window = SimpleNamespace(molecule=molecule)
                preview, atoms, bonds, cycles = MoleculeWindow._build_benzene_preview(
                    window, point
                )
                self.assertEqual(molecule.snapshot(), before)
                atom_index = molecule.nearest_atom(*point, radius=12.0)
                bond_index = molecule.nearest_bond(*point)
                if atom_index is not None:
                    molecule.add_ring_attached_to_atom(atom_index, "benzene")
                elif bond_index is not None:
                    from chemistry import add_benzene_fused_to_bond
                    add_benzene_fused_to_bond(molecule, bond_index, side_point=point)
                else:
                    molecule.add_ring(*point, template="benzene")
                self.assertEqual(preview.atoms, molecule.atoms)
                self.assertEqual(preview.bonds, molecule.bonds)
                self.assertEqual(preview.aromatic_cycles, molecule.aromatic_cycles)
                self.assertTrue(atoms)
                self.assertTrue(bonds)
                self.assertTrue(cycles)

    def test_benzene_preview_rejects_full_valence(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        for x, y in ((142, 100), (58, 100), (100, 142), (100, 58)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        self.assertIsNone(
            MoleculeWindow._build_benzene_preview(
                SimpleNamespace(molecule=molecule), (100, 100)
            )
        )

    def test_bond_preview_fuses_a_ring_without_mutating_the_molecule(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)

        result = self.build_preview(molecule, "benzene", midpoint)

        self.assertIsNotNone(result)
        preview, atom_indices, bond_indices, cycle_indices = result
        self.assertEqual(len(preview.atoms), 10)
        self.assertEqual(len(preview.bonds), 11)
        self.assertEqual(atom_indices, set(range(6, 10)))
        self.assertEqual(bond_indices, set(range(6, 11)) | {0})
        self.assertEqual(cycle_indices, {1})
        actual = Molecule()
        actual.add_ring(100, 100, template="benzene")
        actual.add_ring_fused_to_bond(0, "benzene", side_point=midpoint)
        for preview_index in atom_indices:
            actual_atom = actual.atoms[preview_index]
            self.assertAlmostEqual(preview.atoms[preview_index].x, actual_atom.x)
            self.assertAlmostEqual(preview.atoms[preview_index].y, actual_atom.y)
        self.assertEqual(len(molecule.atoms), 6)
        self.assertEqual(len(molecule.bonds), 6)

    def test_fusion_preview_avoids_placing_ring_inside_cyclooctane(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclooctane")
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        dx, dy = second.x - first.x, second.y - first.y
        length = (dx * dx + dy * dy) ** 0.5
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        point = (midpoint[0] - dy / length, midpoint[1] + dx / length)

        result = self.build_preview(molecule, "benzene", point)

        self.assertIsNotNone(result)
        preview, atom_indices, _, _ = result
        preview_atoms = [preview.atoms[index] for index in atom_indices]
        center_x = sum(atom.x for atom in preview_atoms) / len(preview_atoms)
        center_y = sum(atom.y for atom in preview_atoms) / len(preview_atoms)
        inside_side = dx * (point[1] - midpoint[1]) - dy * (
            point[0] - midpoint[0]
        )
        placed_side = dx * (center_y - midpoint[1]) - dy * (center_x - midpoint[0])
        self.assertLess(inside_side * placed_side, 0)
        actual = Molecule()
        actual.add_ring(100, 100, template="cyclooctane")
        actual.add_ring_fused_to_bond(0, "benzene", side_point=point)
        for preview_index in atom_indices:
            self.assertAlmostEqual(
                preview.atoms[preview_index].x, actual.atoms[preview_index].x
            )
            self.assertAlmostEqual(
                preview.atoms[preview_index].y, actual.atoms[preview_index].y
            )

    def test_fused_chair_preview_matches_decalin_placement(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexane-chair-a")
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        point = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        dx, dy = second.x - first.x, second.y - first.y
        center = (
            sum(atom.x for atom in molecule.atoms) / len(molecule.atoms),
            sum(atom.y for atom in molecule.atoms) / len(molecule.atoms),
        )
        inside_side = dx * (center[1] - point[1]) - dy * (center[0] - point[0])

        result = self.build_preview(
            molecule, "cyclohexane-chair-a", point
        )

        self.assertIsNotNone(result)
        preview, atom_indices, _, _ = result
        added = [preview.atoms[index] for index in atom_indices]
        preview_center = (
            sum(atom.x for atom in added) / len(added),
            sum(atom.y for atom in added) / len(added),
        )
        preview_side = dx * (preview_center[1] - point[1]) - dy * (
            preview_center[0] - point[0]
        )
        self.assertLess(inside_side * preview_side, 0)

        actual = Molecule()
        actual.add_ring(100, 100, template="cyclohexane-chair-a")
        actual.add_ring_fused_to_bond(
            0, "cyclohexane-chair-a", side_point=point
        )
        for index in atom_indices:
            self.assertAlmostEqual(preview.atoms[index].x, actual.atoms[index].x)
            self.assertAlmostEqual(preview.atoms[index].y, actual.atoms[index].y)

    def test_atom_preview_uses_existing_neighbors_for_ring_orientation(self):
        molecule = Molecule()
        anchor = molecule.add_atom("O", 100, 100)
        neighbor = molecule.add_atom("C", 142, 100)
        molecule.add_bond(anchor, neighbor)

        result = self.build_preview(molecule, "benzene", (100, 100))

        self.assertIsNotNone(result)
        preview, atom_indices, bond_indices, cycle_indices = result
        self.assertEqual(len(atom_indices), 6)
        self.assertEqual(len(bond_indices), 7)
        self.assertEqual(cycle_indices, {0})
        self.assertEqual(len(molecule.atoms), 2)
        self.assertEqual(len(molecule.bonds), 1)

    def test_shared_atom_preview_matches_placement_for_ring_templates(self):
        for template in ("cyclopropane", "cyclohexane", "cyclohexane-chair-a",
                         "indole", "benzene", "adamantyl"):
            with self.subTest(template=template):
                molecule = Molecule()
                neighbor = molecule.add_atom("C", 30, 100, "red")
                anchor = molecule.add_atom("C", 100, 100, "red")
                molecule.add_bond(neighbor, anchor, color="red")
                molecule.atoms[anchor].font_italic = True
                molecule.default_vertex_dots = True
                before = molecule.snapshot()

                preview, atoms, bonds, cycles = self.build_preview(
                    molecule, template, (100, 100)
                )
                self.assertEqual(molecule.snapshot(), before)
                molecule.add_ring_attached_to_atom(anchor, template)
                self.assertEqual(preview.atoms, molecule.atoms)
                self.assertEqual(preview.bonds, molecule.bonds)
                self.assertEqual(preview.aromatic_cycles, molecule.aromatic_cycles)
                self.assertEqual(atoms, set(range(2, len(molecule.atoms))))
                self.assertEqual(bonds, set(range(1, len(molecule.bonds))))
                self.assertEqual(cycles, set(range(len(molecule.aromatic_cycles))))

    def test_atom_preview_handles_incompatible_and_invalid_anchors(self):
        molecule = Molecule()
        oxygen = molecule.add_atom("O", 100, 100)
        preview, atoms, bonds, _ = self.build_preview(
            molecule, "cyclohexane", (100, 100)
        )
        self.assertEqual(len(atoms), 6)
        self.assertEqual(len(bonds), 7)
        molecule.add_ring_attached_to_atom(oxygen, "cyclohexane")
        self.assertEqual(preview.atoms, molecule.atoms)
        self.assertEqual(preview.bonds, molecule.bonds)

        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        for x, y in ((142, 100), (58, 100), (100, 142), (100, 58)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        self.assertIsNone(self.build_preview(molecule, "cyclohexane", (100, 100)))

    def test_cp_metal_preview_is_available_on_empty_canvas_only(self):
        molecule = Molecule()

        result = self.build_preview(molecule, "cp-metal-fragment", (100, 100))

        self.assertIsNotNone(result)
        preview, atom_indices, bond_indices, cycle_indices = result
        self.assertEqual(len(preview.atoms), 6)
        self.assertEqual(len(atom_indices), 6)
        self.assertEqual(len(bond_indices), 6)
        self.assertEqual(cycle_indices, {0})
        molecule.add_atom("C", 100, 100)
        self.assertIsNone(
            self.build_preview(molecule, "cp-metal-fragment", (100, 100))
        )


if __name__ == "__main__":
    unittest.main()
