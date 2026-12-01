import unittest
from math import dist
from unittest.mock import patch

from rdkit import Chem

from chemistry import (
    ChemistryExportError,
    ChemistryInputError,
    add_benzene_fused_to_bond,
    analyze_molecule,
    build_rdkit_molecule,
    canonical_smiles,
    explicit_hydrogen_count,
    implicit_hydrogen_counts,
    inchi_string,
    molecule_from_input,
    xyz_coordinates,
)
from model import Molecule


class ChemistryExportTests(unittest.TestCase):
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
        for text in ("not smiles", "C/C=C/C", "[13CH4]", "C\nO"):
            with self.subTest(text=text), self.assertRaises(ChemistryInputError):
                molecule_from_input(text, "smiles")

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
            ("P", ("C", "C", "C", "Fe"), "C3H10FeP", "C3H9FeP"),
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
