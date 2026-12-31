import unittest
import json
from math import acos, atan2, cos, degrees, hypot, pi, sin

from model import BRACKET_KINDS, Molecule, RING_TEMPLATES, bracket_paths, cmyk_to_rgb_hex
from sketch_clipboard import copy_selection, decode, encode, paste_selection


class MoleculeTests(unittest.TestCase):
    def test_vertex_style_history_and_clipboard(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        molecule.select_atoms(set(range(6)))
        self.assertTrue(molecule.set_vertex_dots({0, 2}, True))
        self.assertEqual([atom.show_vertex for atom in molecule.atoms],
                         [True, False, True, False, False, False])
        molecule.undo()
        self.assertFalse(any(atom.show_vertex for atom in molecule.atoms))
        molecule.redo()
        self.assertTrue(molecule.atoms[0].show_vertex)
        molecule.select_atoms(set(range(6)))
        encoded = encode(copy_selection(molecule, set(), set()))
        target = Molecule()
        paste_selection(target, decode(encoded), 0)
        self.assertEqual([atom.show_vertex for atom in target.atoms],
                         [True, False, True, False, False, False])
        payload = json.loads(encoded)
        del payload["selection"]["atoms"][0]["show_vertex"]
        self.assertFalse(decode(json.dumps(payload).encode()).atoms[0].show_vertex)

    def test_new_atoms_follow_vertex_default_without_restyling_existing_atoms(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        molecule.default_vertex_dots = True
        molecule.add_atom_and_bond(first, "C", 42, 0)
        self.assertEqual([atom.show_vertex for atom in molecule.atoms], [False, True])
        molecule.add_ring(200, 200, template="benzene")
        self.assertTrue(all(atom.show_vertex for atom in molecule.atoms[2:]))

        attached = Molecule()
        attached.add_atom("C", 0, 0)
        attached.default_vertex_dots = True
        attached.add_ring_attached_to_atom(0, "cyclopentane")
        self.assertFalse(attached.atoms[0].show_vertex)
        self.assertTrue(all(atom.show_vertex for atom in attached.atoms[1:]))

        fused = Molecule()
        fused.add_ring(0, 0, template="benzene")
        fused.default_vertex_dots = True
        from chemistry import add_benzene_fused_to_bond
        add_benzene_fused_to_bond(fused, 0)
        self.assertFalse(any(atom.show_vertex for atom in fused.atoms[:6]))
        self.assertTrue(all(atom.show_vertex for atom in fused.atoms[6:]))

        fragment = Molecule()
        fragment.default_vertex_dots = True
        fragment.add_cp_metal_fragment(0, 0)
        self.assertTrue(all(atom.show_vertex for atom in fragment.atoms))

    def test_cmyk_conversion(self):
        self.assertEqual(cmyk_to_rgb_hex(0, 0, 0, 0), "#ffffff")
        self.assertEqual(cmyk_to_rgb_hex(0, 100, 100, 0), "#ff0000")
        self.assertEqual(cmyk_to_rgb_hex(100, 0, 0, 0), "#00ffff")
        self.assertEqual(cmyk_to_rgb_hex(0, 0, 0, 50), "#808080")
        for value in (-1, 101, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cmyk_to_rgb_hex(value, 0, 0, 0)

    def test_hydrogen_reduction_survives_history_and_clipboard(self):
        molecule = Molecule()
        atom = molecule.add_atom("P", 0, 0)
        molecule.set_atom_hydrogen_reduction(atom, 1)
        molecule.select_atoms({atom})
        selection = copy_selection(molecule, set(), set())
        payload = encode(selection)
        pasted = Molecule()
        paste_selection(pasted, decode(payload), 20)
        self.assertEqual(pasted.atoms[0].hydrogen_reduction, 1)
        self.assertTrue(pasted.undo())
        self.assertTrue(pasted.redo())
        self.assertEqual(pasted.atoms[0].hydrogen_reduction, 1)

        old_payload = json.loads(payload)
        del old_payload["selection"]["atoms"][0]["hydrogen_reduction"]
        self.assertEqual(decode(json.dumps(old_payload).encode())
                         .atoms[0].hydrogen_reduction, 0)

        for change in (
            lambda: molecule.set_atom_element(atom, "S"),
            lambda: molecule.set_symbol(atom, "S"),
            lambda: molecule.set_atom_label(atom, "S", "element"),
        ):
            change()
            self.assertEqual(molecule.atoms[atom].hydrogen_reduction, 0)
            self.assertTrue(molecule.undo())
            self.assertEqual(molecule.atoms[atom].hydrogen_reduction, 1)

    def test_custom_colors_survive_clipboard_and_history(self):
        molecule = Molecule()
        color = "#3399cc"
        atom = molecule.add_atom("C", 0, 0, color)
        molecule.add_atom_and_bond(atom, "O", 40, 0, color=color)
        molecule.add_arrow(0, 80, 40, 80, "reaction")
        molecule.set_arrow_color(0, color)
        molecule.add_bracket(50, 20, 90, 80, color)
        molecule.add_stroke([(0, 100), (40, 100)], color)
        molecule.select_atoms({0, 1})
        objects = {("arrow", 0), ("bracket", 0), ("stroke", 0)}
        selection = decode(encode(copy_selection(molecule, set(), objects)))
        pasted = Molecule()
        paste_selection(pasted, selection, 10)
        self.assertEqual([a.color for a in pasted.atoms], [color, color])
        self.assertEqual(pasted.bonds[0].color, color)
        self.assertEqual((pasted.arrows[0].color, pasted.brackets[0].color,
                          pasted.strokes[0].color), (color, color, color))
        molecule.set_bond_color(0, "gray-120")
        molecule.undo()
        self.assertEqual(molecule.bonds[0].color, color)
        molecule.redo()
        self.assertEqual(molecule.bonds[0].color, "gray-120")
        for invalid in ("#123", "#gg0000", "#12345678", "not-a-color"):
            with self.subTest(color=invalid), self.assertRaises(ValueError):
                molecule.set_bond_color(0, invalid)
        selection.bonds[0].color = "#bad"
        with self.assertRaises(ValueError):
            encode(selection)

    def test_stacking_mixed_selection_preserves_order_history_and_clipboard(self):
        molecule = Molecule()
        extra = molecule.add_atom("H", 300, 300)
        a = molecule.add_atom("O", 0, 0)
        b = molecule.add_atom_and_bond(a, "C", 40, 0)
        molecule.set_atom_properties(a, 1, 1, 0, None)
        molecule.add_text("label", 100, 40)
        molecule.add_arrow(0, 80, 40, 80, "reaction")
        molecule.add_stroke([(0, 100), (40, 100)])
        self.assertTrue(molecule.reorder_selection(set(), set(), {("arrow", 0)}, front=True))
        before = molecule.snapshot()
        self.assertTrue(molecule.reorder_selection(
            {a, b}, set(), {("text", 0), ("arrow", 0)}, front=False
        ))
        self.assertLess(molecule.atoms[a].layer, molecule.arrows[0].layer)
        self.assertLess(molecule.arrows[0].layer, molecule.strokes[0].layer)
        self.assertEqual(molecule.bonds[0].layer, molecule.atoms[a].layer)
        self.assertEqual(molecule.atoms[a].charge_layer, molecule.atoms[a].layer)
        after = molecule.snapshot()
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        molecule.redo()
        self.assertEqual(molecule.snapshot(), after)
        molecule.select_atoms({a, b})
        selection = decode(encode(copy_selection(molecule, set(), {("text", 0), ("arrow", 0)})))
        pasted = Molecule()
        paste_selection(pasted, selection, 10)
        self.assertLess(pasted.atoms[0].layer, pasted.arrows[0].layer)
        self.assertEqual(pasted.atoms[0].charge_layer, molecule.atoms[a].charge_layer)
        self.assertEqual(pasted.bonds[0].layer, molecule.bonds[0].layer)
        molecule.remove_atom(extra)
        self.assertEqual(molecule.bonds[0].layer, after[1][0].layer)
        self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].second), (0, 1))
        molecule.remove_atom(b - 1)
        molecule.undo()
        self.assertEqual(molecule.bonds[0].layer, after[1][0].layer)

    def test_independent_annotation_layer_and_legacy_clipboard(self):
        molecule = Molecule()
        index = molecule.add_atom("N", 50, 50)
        molecule.set_atom_properties(index, -1, 0, 0, None)
        molecule.add_text("x", 100, 100)
        molecule.clear_selection()
        molecule.reorder_selection(set(), set(), {("charge", index)}, front=True)
        selection = copy_selection(molecule, set(), {("charge", index)})
        decoded = decode(encode(selection))
        target = Molecule()
        target_index = target.add_atom("C", 20, 20)
        target.select_atoms({target_index})
        paste_selection(target, decoded, 0)
        self.assertEqual(target.atoms[target_index].charge_layer, molecule.atoms[index].charge_layer)
        payload = json.loads(encode(selection))
        del payload["selection"]["annotations"][0]["layer"]
        del payload["selection"]["annotations"][0]["offsets"]
        self.assertEqual(decode(json.dumps(payload).encode()).annotations[0].layer, 0)
        molecule.select_atoms({index})
        payload = json.loads(encode(copy_selection(molecule, set(), {("text", 0)})))
        for field in ("layer", "charge_layer", "lone_pair_layer", "radical_layer",
                      "lone_pair_offsets"):
            del payload["selection"]["atoms"][0][field]
        del payload["selection"]["texts"][0]["layer"]
        legacy = decode(json.dumps(payload).encode())
        self.assertEqual((legacy.atoms[0].layer, legacy.atoms[0].charge_layer,
                          legacy.texts[0].layer), (0, 0, 0))

    def test_invert_selection_rotates_and_reverses_depth_and_stereo(self):
        molecule = Molecule()
        center = molecule.add_atom("C", 0, 0)
        neighbors = [
            molecule.add_atom("C", x, y)
            for x, y in ((40, 0), (0, 40), (-40, 0), (0, -40), (80, 0))
        ]
        for index, neighbor in enumerate(neighbors):
            molecule.add_bond(center, neighbor, stereo=(
                "plain", "wedge", "hashed", "wavy", "wedge"
            )[index])
        selected = {center, *neighbors[:4]}
        molecule.atoms[neighbors[1]].z = 20
        molecule.atoms[neighbors[2]].z = -10
        molecule.add_text("label", 100, 100)
        before = molecule.snapshot()
        self.assertTrue(molecule.invert_selection(selected, {("text", 0)}, (0, 0)))
        self.assertEqual([bond.stereo for bond in molecule.bonds],
                         ["plain", "hashed", "wedge", "wavy", "wedge"])
        self.assertAlmostEqual(molecule.atoms[neighbors[0]].x, -40)
        self.assertAlmostEqual(molecule.atoms[neighbors[1]].y, -40)
        self.assertAlmostEqual(molecule.atoms[neighbors[1]].z, -16)
        self.assertAlmostEqual(molecule.atoms[neighbors[2]].z, 14)
        self.assertEqual((molecule.atoms[neighbors[4]].x, molecule.atoms[neighbors[4]].y),
                         (80, 0))
        self.assertAlmostEqual(molecule.texts[0].x, -100)
        self.assertAlmostEqual(molecule.texts[0].y, -100)
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        molecule.redo()
        self.assertEqual(molecule.bonds[1].stereo, "hashed")

    def test_flip_and_scale_mixed_objects_survive_undo_and_clipboard(self):
        molecule = Molecule()
        molecule.add_text("Test", 80, 80, font_size=20)
        molecule.add_arrow(120, 80, 180, 80, "curved", 0.4)
        molecule.add_bracket(200, 30, 250, 130, kind="curly-left")
        molecule.add_orbital("p", 300, 80)
        molecule.add_stroke([(350, 60), (370, 100)])
        objects = {(kind, 0) for kind in ("text", "arrow", "bracket", "orbital", "stroke")}
        molecule.resize_or_flip_selection(set(), objects, (200, 80), flip="horizontal")
        self.assertTrue(molecule.texts[0].mirrored)
        self.assertEqual(molecule.brackets[0].kind, "curly-right")
        self.assertEqual(molecule.orbitals[0].appearance, "white-black")
        self.assertEqual(molecule.arrows[0].curvature, -0.4)
        note = molecule.texts[0]
        self.assertEqual(molecule.nearest_text(note.x - 10, note.y - 5, radius=1), 0)
        molecule.resize_or_flip_selection(set(), objects, (200, 80), scale=2)
        self.assertEqual(molecule.texts[0].font_size, 40)
        self.assertEqual(molecule.arrows[0].size_scale, 2)
        self.assertEqual(molecule.brackets[0].size_scale, 2)
        self.assertEqual(molecule.orbitals[0].width, 144)
        self.assertEqual(molecule.strokes[0].points[0], (-100, 40))
        copied = decode(encode(copy_selection(molecule, set(), objects)))
        self.assertTrue(copied.texts[0].mirrored)
        self.assertEqual(copied.brackets[0].size_scale, 2)
        self.assertEqual(copied.arrows[0].size_scale, 2)
        molecule.undo()
        self.assertEqual(molecule.texts[0].font_size, 20)
        molecule.undo()
        self.assertFalse(molecule.texts[0].mirrored)
        self.assertEqual(molecule.brackets[0].kind, "curly-left")
        molecule.redo()
        self.assertTrue(molecule.texts[0].mirrored)

    def test_scale_rejects_out_of_range_text_without_changing_selection(self):
        molecule = Molecule()
        molecule.add_text("Test", 0, 0, font_size=20)
        before = molecule.snapshot()
        with self.assertRaises(ValueError):
            molecule.resize_or_flip_selection(set(), {("text", 0)}, (0, 0), scale=100)
        self.assertEqual(molecule.snapshot(), before)

    def test_scale_molecular_formatting_is_optional_and_undoable(self):
        molecule = Molecule()
        a = molecule.add_atom("N", 0, 0)
        b = molecule.add_atom_and_bond(a, "O", 40, 0)
        c = molecule.add_atom_and_bond(b, "C", 80, 0)
        molecule.set_atom_properties(a, 1, 1, 1, None)
        molecule.bond_width = 3
        molecule.resize_or_flip_selection({a, b}, set(), (20, 0), scale=2)
        self.assertEqual(molecule.atoms[a].label_scale, 1)
        self.assertEqual(molecule.bond_line_width(0), 3)
        molecule.undo()
        molecule.resize_or_flip_selection(
            {a, b}, set(), (20, 0), scale=2, scale_formatting=True
        )
        atom = molecule.atoms[a]
        self.assertEqual((atom.label_scale, atom.charge_scale, atom.lone_pair_scale,
                          atom.radical_scale), (2, 2, 2, 2))
        self.assertEqual(molecule.bonds[0].width, 6)
        self.assertEqual(molecule.bonds[1].width, 0)
        self.assertEqual(molecule.atoms[c].label_scale, 1)
        molecule.select_atoms({a, b})
        selection = decode(encode(copy_selection(molecule, set(), set())))
        self.assertEqual(selection.atoms[0].charge_scale, 2)
        self.assertEqual(selection.bonds[0].width, 6)
        molecule.select_atoms(set())
        selection = decode(encode(copy_selection(molecule, set(), {("charge", a)})))
        self.assertEqual(selection.annotations[0].size_scale, 2)
        target = Molecule()
        target.add_atom("O", 0, 0)
        target.select_atoms({0})
        paste_selection(target, selection, 0)
        self.assertEqual(target.atoms[0].charge_scale, 2)
        molecule.undo()
        self.assertEqual(molecule.atoms[a].label_scale, 1)
        self.assertEqual(molecule.bonds[0].width, 0)

    def test_bracket_variants_survive_history_clipboard_and_hit_testing(self):
        for kind in BRACKET_KINDS:
            with self.subTest(kind=kind):
                molecule = Molecule()
                molecule.add_bracket(0, 0, 100, 80, kind=kind)
                bracket = molecule.brackets[0]
                point = bracket_paths(bracket)[0][0]
                self.assertEqual(molecule.nearest_bracket(*point, radius=2), 0)
                if kind in ("square-left", "curly-left"):
                    self.assertIsNone(molecule.nearest_bracket(100, 40, radius=5))
                selection = copy_selection(molecule, set(), {("bracket", 0)})
                pasted = Molecule()
                paste_selection(pasted, decode(encode(selection)), 0)
                self.assertEqual(pasted.brackets[0].kind, kind)
                molecule.undo()
                molecule.redo()
                self.assertEqual(molecule.brackets[0].kind, kind)
                self.assertTrue(molecule.remove_annotation_near(*point, radius=2))

    def test_old_clipboard_brackets_default_to_square_pair(self):
        molecule = Molecule()
        molecule.add_bracket(0, 0, 100, 80)
        selection = copy_selection(molecule, set(), {("bracket", 0)})
        data = json.loads(encode(selection))
        del data["selection"]["brackets"][0]["kind"]
        decoded = decode(json.dumps(data).encode())
        self.assertEqual(decoded.brackets[0].kind, "square-pair")

    def test_text_and_bond_formatting_apply_undo_and_survive_copy_paste(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        molecule.add_atom_and_bond(first, "C", 40, 0)
        molecule.add_text("line one\nline two", 10, 50)
        self.assertTrue(molecule.set_text_format(
            {0}, font_family="Serif", font_size=24.0, bold=True, align="justify"
        ))
        note = molecule.texts[0]
        self.assertEqual((note.font_family, note.font_size, note.bold, note.align),
                         ("Serif", 24.0, True, "justify"))
        self.assertGreater(molecule.text_box(note)[2], 24)
        with self.assertRaises(ValueError):
            molecule.set_text_format({0}, align="diagonal")
        self.assertEqual(molecule.bond_line_width(0), molecule.bond_width)
        self.assertTrue(molecule.set_bond_width({0}, 4.0))
        self.assertEqual(molecule.bond_line_width(0), 4.0)
        selection = copy_selection(molecule, {0}, {("text", 0)})
        pasted = Molecule()
        paste_selection(pasted, decode(encode(selection)), 20.0)
        self.assertEqual((pasted.texts[0].text, pasted.texts[0].align, pasted.bonds[0].width),
                         ("line one\nline two", "justify", 4.0))
        molecule.undo()
        self.assertEqual(molecule.bonds[0].width, 0.0)
        molecule.undo()
        self.assertEqual(molecule.texts[0].align, "left")

    def test_clipboard_mixed_selection_preserves_objects_and_undo(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        molecule.atoms[0].formal_charge = -1
        molecule.atoms[0].charge_offset = (12, -9)
        molecule.atoms[0].charge_rotation = 35
        molecule.add_text("H2O α", 20, 30, 20, True, False, True, ((1, 2, "subscript"),))
        molecule.texts[0].rotation = 25
        molecule.add_arrow(0, 0, 40, 0, "curved", 0.6)
        molecule.arrows[0].color = "red"
        molecule.add_bracket(10, 10, 60, 70, "blue")
        molecule.brackets[0].rotation = 15
        molecule.add_stroke([(1, 2), (5, 6)], "green", 3)
        molecule.add_orbital("p", 80, 90, "white-black", "solid")
        molecule.orbitals[0].rotation = 45
        molecule.select_atoms(set(range(6)))
        objects = {(kind, 0) for kind in ("text", "arrow", "bracket", "stroke", "orbital", "charge")}

        selection = decode(encode(copy_selection(molecule, set(), objects)))
        self.assertEqual(selection.annotations, [])
        before = molecule.snapshot()
        atoms, pasted_objects = paste_selection(molecule, selection, 24)

        self.assertEqual(atoms, set(range(6, 12)))
        self.assertEqual(len(pasted_objects), 5)
        self.assertEqual(len(molecule.bonds), 12)
        self.assertEqual(molecule.aromatic_cycles[1].atom_indices, tuple(i + 6 for i in molecule.aromatic_cycles[0].atom_indices))
        self.assertEqual(molecule.atoms[6].charge_offset, (12, -9))
        self.assertEqual(molecule.atoms[6].charge_rotation, 35)
        self.assertEqual(molecule.texts[1].script_spans, ((1, 2, "subscript"),))
        self.assertEqual(molecule.texts[1].rotation, 25)
        self.assertEqual(molecule.arrows[1].color, "red")
        self.assertEqual(molecule.brackets[1].rotation, 15)
        self.assertEqual(molecule.strokes[1].points, [(25, 26), (29, 30)])
        self.assertEqual(molecule.orbitals[1].rotation, 45)
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        molecule.redo()
        self.assertEqual(len(molecule.atoms), 12)
        self.assertEqual(molecule.texts[1].script_spans, ((1, 2, "subscript"),))

    def test_copy_bond_includes_endpoints_and_atom_properties(self):
        molecule = Molecule()
        a = molecule.add_atom("N", 0, 0)
        b = molecule.add_atom("C", 40, 0)
        molecule.add_bond(a, b, 1, stereo="wedge")
        molecule.atoms[a].label_kind = "undefined"
        molecule.atoms[a].symbol = "Custom"
        molecule.atoms[a].z = 4
        molecule.select_atoms(set())
        selection = decode(encode(copy_selection(molecule, {0}, set())))
        self.assertEqual([atom.symbol for atom in selection.atoms], ["Custom", "C"])
        self.assertEqual(selection.atoms[0].label_kind, "undefined")
        self.assertEqual(selection.atoms[0].z, 4)
        self.assertEqual(selection.bonds[0].stereo, "wedge")

    def test_copy_preserves_imported_large_charge_and_radical(self):
        from chemistry import molecule_from_input

        molecule = molecule_from_input("[He+9]", "smiles")
        molecule.select_atoms({0})
        selection = decode(encode(copy_selection(molecule, set(), set())))
        self.assertEqual((selection.atoms[0].formal_charge,
                          selection.atoms[0].radical_electrons), (9, 9))
        target = Molecule()
        paste_selection(target, selection, 24)
        self.assertEqual((target.atoms[0].formal_charge,
                          target.atoms[0].radical_electrons), (9, 9))

    def test_imported_chiral_aromatic_structure_keeps_chemistry_when_pasted(self):
        from chemistry import canonical_smiles, molecule_from_input

        molecule = molecule_from_input("C[C@H](O)c1ccccc1", "smiles")
        expected = canonical_smiles(molecule)
        molecule.select_atoms(set(range(len(molecule.atoms))))
        selection = decode(encode(copy_selection(molecule, set(), set())))
        target = Molecule()
        paste_selection(target, selection, 24)
        self.assertEqual(canonical_smiles(target), expected)
        self.assertEqual(target.aromatic_cycles[0].style, "kekule")

    def test_bond_only_selection_does_not_copy_unselected_ring_closure(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        molecule.select_atoms(set())
        selection = copy_selection(molecule, set(range(5)), set())
        self.assertEqual(len(selection.atoms), 6)
        self.assertEqual(len(selection.bonds), 5)
        self.assertEqual(selection.cycles, [])

    def test_independent_annotations_require_target_and_never_overwrite(self):
        molecule = Molecule()
        source = molecule.add_atom("N", 0, 0)
        target = molecule.add_atom("O", 50, 0)
        molecule.set_atom_properties(source, -1, 2, 1, None)
        molecule.atoms[source].charge_offset = (15, -20)
        molecule.atoms[source].charge_rotation = 42
        molecule.select_atoms(set())
        selected = {("charge", source), ("lone_pairs", source), ("radical_electrons", source)}
        selection = decode(encode(copy_selection(molecule, set(), selected)))
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "target atom"):
            paste_selection(molecule, selection, 24)
        self.assertEqual(molecule.snapshot(), before)
        molecule.select_atoms({target})
        before = molecule.snapshot()
        _, objects = paste_selection(molecule, selection, 24)
        self.assertEqual(objects, {(kind, target) for kind, _ in selected})
        atom = molecule.atoms[target]
        self.assertEqual((atom.formal_charge, atom.lone_pairs, atom.radical_electrons), (-1, 2, 1))
        self.assertEqual((atom.charge_offset, atom.charge_rotation), ((15, -20), 42))
        self.assertEqual(len(set(atom.lone_pair_offsets)), 2)
        self.assertEqual(atom.lone_pair_offsets, molecule.atoms[source].lone_pair_offsets)
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        molecule.redo()
        molecule.select_atoms({target})
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "already has"):
            paste_selection(molecule, selection, 24)
        self.assertEqual(molecule.snapshot(), before)

    def test_invalid_clipboard_rejected_before_paste(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 0, 0)
        b = molecule.add_atom("C", 40, 0)
        molecule.add_bond(a, b)
        molecule.select_atoms({a, b})
        payload = json.loads(encode(copy_selection(molecule, set(), set())))
        payload["selection"]["bonds"][0]["second"] = 99
        with self.assertRaisesRegex(ValueError, "bond"):
            decode(json.dumps(payload).encode())
        payload["selection"]["atoms"][0]["x"] = float("nan")
        with self.assertRaises(ValueError):
            decode(json.dumps(payload).encode())
        with self.assertRaises(ValueError):
            decode(b"not json")

    def test_text_scripts_trim_and_survive_edits_undo_and_rotation(self):
        molecule = Molecule()
        molecule.add_text(" H2O ", 20, 30, script_spans=((2, 3, "subscript"),))
        self.assertEqual(molecule.texts[0].script_spans, ((1, 2, "subscript"),))
        molecule.update_text(0, "SO42-", 20, False, False, False,
                             ((2, 3, "subscript"), (3, 5, "superscript")))
        molecule.undo()
        self.assertEqual(molecule.texts[0].script_spans, ((1, 2, "subscript"),))
        molecule.redo()
        self.assertEqual(molecule.texts[0].script_spans,
                         ((2, 3, "subscript"), (3, 5, "superscript")))
        self.assertEqual(molecule._text_distance(molecule.texts[0], 20, 36), 0)
        with self.assertRaises(ValueError):
            molecule.update_text(0, "abc", 16, False, False, False,
                                 ((0, 2, "subscript"), (1, 3, "superscript")))

    def test_ring_adds_six_atoms_and_closing_bond(self):
        molecule = Molecule()

        molecule.add_ring(100, 100)

        self.assertEqual(len(molecule.atoms), 6)
        self.assertEqual(len(molecule.bonds), 6)
        self.assertEqual(molecule.bonds[-1].second, 0)

    def test_atom_label_type_and_undefined_text_survive_undo_redo(self):
        molecule = Molecule()
        atom = molecule.add_atom("C", 0, 0)
        molecule.set_atom_label(atom, "Ac", "element")
        molecule.set_atom_label(atom, "Ac", "group")
        molecule.set_atom_label(atom, "Unknown", "undefined")
        self.assertIn("Unknown", molecule.atom_label_issue(atom))
        molecule.undo()
        self.assertEqual((molecule.atoms[atom].symbol, molecule.atoms[atom].label_kind),
                         ("Ac", "group"))
        molecule.undo()
        self.assertEqual((molecule.atoms[atom].symbol, molecule.atoms[atom].label_kind),
                         ("Ac", "element"))
        molecule.redo()
        molecule.redo()
        self.assertEqual((molecule.atoms[atom].symbol, molecule.atoms[atom].label_kind),
                         ("Unknown", "undefined"))

    def test_standard_bond_endpoint_uses_average_length_and_snapped_angle(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom("C", 40, 0)
        third = molecule.add_atom("C", 40, 60)
        molecule.add_bond(first, second)
        molecule.add_bond(second, third)

        endpoint = molecule.standardized_bond_endpoint(
            (0, 0), (0, 100), start_atom=first
        )

        self.assertAlmostEqual(molecule.average_bond_length(), 50)
        self.assertAlmostEqual(hypot(*endpoint), 50)
        self.assertAlmostEqual(endpoint[0], 0)
        self.assertAlmostEqual(endpoint[1], 50)

    def test_standard_bond_endpoint_without_existing_bonds_uses_default_length(self):
        molecule = Molecule()

        endpoint = molecule.standardized_bond_endpoint((10, 20), (10, 100))

        self.assertAlmostEqual(molecule.average_bond_length(), 42)
        self.assertAlmostEqual(hypot(endpoint[0] - 10, endpoint[1] - 20), 42)
        self.assertAlmostEqual(endpoint[0], 10)

    def test_cyclohexane_chairs_are_mirrors_and_boat_is_single(self):
        layout = RING_TEMPLATES["cyclohexane-chair-a"].layout
        mirror = RING_TEMPLATES["cyclohexane-chair-b"].layout
        self.assertEqual(mirror, tuple((-x, y) for x, y in layout))
        self.assertAlmostEqual(layout[1][1], layout[3][1])
        self.assertAlmostEqual(layout[0][1], layout[4][1])
        self.assertIn("cyclohexane-boat", RING_TEMPLATES)
        self.assertNotIn("cyclohexane-boat-b", RING_TEMPLATES)
        boat_layout = RING_TEMPLATES["cyclohexane-boat"].layout
        self.assertAlmostEqual(boat_layout[0][1], boat_layout[3][1], delta=0.1)
        self.assertAlmostEqual(boat_layout[1][1], boat_layout[2][1])
        self.assertAlmostEqual(boat_layout[4][1], boat_layout[5][1])
        self.assertGreater(boat_layout[4][1], boat_layout[1][1])

        for key in ("cyclohexane-chair-a", "cyclohexane-boat"):
            layout = RING_TEMPLATES[key].layout
            edge_lengths = [
                hypot(
                    layout[index][0] - layout[(index + 1) % len(layout)][0],
                    layout[index][1] - layout[(index + 1) % len(layout)][1],
                )
                for index in range(len(layout))
            ]
            self.assertGreaterEqual(min(edge_lengths), 0.7)
            maximum_length = 1.4 if key == "cyclohexane-chair-a" else 1.5
            self.assertLessEqual(max(edge_lengths), maximum_length)
            maximum_ratio = 1.12 if key == "cyclohexane-chair-a" else 1.5
            self.assertLess(max(edge_lengths) / min(edge_lengths), maximum_ratio)
            vertex_separations = [
                hypot(first[0] - second[0], first[1] - second[1])
                for first_index, first in enumerate(layout)
                for second_index, second in enumerate(layout)
                if second_index > first_index + 1
                and (first_index, second_index) != (0, len(layout) - 1)
            ]
            self.assertGreater(min(vertex_separations), 0.3)
            molecule = Molecule()
            molecule.add_ring(100, 100, template=key)
            self.assertEqual(len(molecule.atoms), 6)
            self.assertEqual(len(molecule.bonds), 6)

    def test_indole_template_has_equal_perimeter_and_fusion_bond_lengths(self):
        template = RING_TEMPLATES["indole"]
        layout = template.layout
        lengths = [
            hypot(
                layout[index][0] - layout[(index + 1) % len(layout)][0],
                layout[index][1] - layout[(index + 1) % len(layout)][1],
            )
            for index in range(len(layout))
        ]
        lengths.extend(
            hypot(
                layout[first][0] - layout[second][0],
                layout[first][1] - layout[second][1],
            )
            for first, second, _order in template.extra_bonds
        )
        self.assertLess(max(lengths) - min(lengths), 1e-6)

    def test_cyclohexane_conformations_can_attach_and_fuse(self):
        attached = Molecule()
        anchor = attached.add_atom("O", 0, 0)
        attached.add_ring_attached_to_atom(anchor, "cyclohexane-chair-a")
        self.assertAlmostEqual(
            hypot(attached.atoms[0].x - attached.atoms[1].x,
                  attached.atoms[0].y - attached.atoms[1].y),
            42,
        )

        fused = Molecule()
        first = fused.add_atom("C", 0, 0)
        second = fused.add_atom("C", 42, 0)
        fused.add_bond(first, second)
        fused.add_ring_fused_to_bond(0, "cyclohexane-boat")
        self.assertEqual(len(fused.atoms), 6)
        self.assertEqual(len(fused.bonds), 6)

    def test_fused_chairs_form_decalin_and_extend_to_a_tricyclic_system(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexane-chair-a")
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        dx, dy = second.x - first.x, second.y - first.y
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        center = (
            sum(atom.x for atom in molecule.atoms) / len(molecule.atoms),
            sum(atom.y for atom in molecule.atoms) / len(molecule.atoms),
        )
        inside_side = dx * (center[1] - midpoint[1]) - dy * (
            center[0] - midpoint[0]
        )

        molecule.add_ring_fused_to_bond(0, "cyclohexane-chair-a")

        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (10, 11))
        fused_atoms = molecule.atoms[6:]
        fused_center = (
            sum(atom.x for atom in fused_atoms) / len(fused_atoms),
            sum(atom.y for atom in fused_atoms) / len(fused_atoms),
        )
        fused_side = dx * (fused_center[1] - midpoint[1]) - dy * (
            fused_center[0] - midpoint[0]
        )
        self.assertLess(inside_side * fused_side, 0)

        molecule.add_ring_fused_to_bond(2, "cyclohexane-chair-b")

        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (14, 16))
        bonded_pairs = {
            tuple(sorted((bond.first, bond.second))) for bond in molecule.bonds
        }
        nonbonded_distances = [
            hypot(first.x - second.x, first.y - second.y)
            for first_index, first in enumerate(molecule.atoms)
            for second_index, second in enumerate(molecule.atoms)
            if second_index > first_index
            and (first_index, second_index) not in bonded_pairs
        ]
        self.assertGreater(min(nonbonded_distances), 15)

    def test_cp_metal_fragment_adds_aromatic_ring_and_metal_atom(self):
        molecule = Molecule()

        molecule.add_cp_metal_fragment(100, 100, "Fe")

        self.assertEqual(
            [atom.symbol for atom in molecule.atoms], ["C", "C", "C", "C", "C", "Fe"]
        )
        self.assertEqual(
            [bond.order for bond in molecule.bonds[:5]], [1, 2, 1, 2, 1]
        )
        self.assertEqual(molecule.atoms[0].formal_charge, -1)
        self.assertEqual(molecule.aromatic_cycles[0].atom_indices, (0, 1, 2, 3, 4))
        molecule.undo()
        self.assertEqual(molecule.atoms, [])
        self.assertEqual(molecule.aromatic_cycles, [])
        molecule.redo()
        self.assertEqual(molecule.atoms[-1].symbol, "Fe")

    def test_ring_templates_create_correct_atoms_bonds_and_charges(self):
        for key, template in RING_TEMPLATES.items():
            with self.subTest(template=key):
                molecule = Molecule()
                molecule.add_ring(100, 100, template=key)

                self.assertEqual(
                    [atom.symbol for atom in molecule.atoms],
                    list(template.atom_symbols),
                )
                self.assertEqual(
                    [bond.order for bond in molecule.bonds],
                    [order for order in template.bond_orders if order]
                    + [order for _, _, order in template.extra_bonds],
                )
                if key == "cyclopentadienyl-anion":
                    self.assertEqual(molecule.atoms[0].formal_charge, -1)
                    self.assertEqual(molecule.atoms[0].lone_pairs, 1)
                    self.assertEqual(molecule.atoms[0].explicit_hydrogens, 1)
                    molecule.undo()
                    self.assertEqual(molecule.atoms, [])
                    molecule.redo()
                    self.assertEqual(molecule.atoms[0].explicit_hydrogens, 1)

    def test_pyrrole_and_indole_templates_include_aromatic_cycles(self):
        pyrrole = Molecule()
        pyrrole.add_ring(100, 100, template="pyrrole")
        self.assertEqual(len(pyrrole.atoms), 5)
        self.assertEqual(len(pyrrole.bonds), 5)
        self.assertEqual(pyrrole.atoms[0].symbol, "N")
        self.assertEqual(pyrrole.atoms[0].explicit_hydrogens, 1)
        self.assertEqual(pyrrole.aromatic_cycles[0].atom_indices, (0, 1, 2, 3, 4))

        indole = Molecule()
        indole.add_ring(100, 100, template="indole")
        self.assertEqual(len(indole.atoms), 9)
        self.assertEqual(len(indole.bonds), 10)
        self.assertEqual(sum(atom.symbol == "N" for atom in indole.atoms), 1)
        self.assertEqual(indole.atoms[6].explicit_hydrogens, 1)
        self.assertEqual(
            [len(cycle.atom_indices) for cycle in indole.aromatic_cycles], [6, 5]
        )

    def test_fused_indole_template_attaches_and_fuses_with_extra_bond(self):
        attached = Molecule()
        carbon = attached.add_atom("C", 0, 0)
        attached.add_ring_attached_to_atom(carbon, "indole")
        self.assertEqual(len(attached.atoms), 9)
        self.assertEqual(len(attached.bonds), 10)
        self.assertEqual([len(cycle.atom_indices) for cycle in attached.aromatic_cycles], [6, 5])

        fused = Molecule()
        first = fused.add_atom("C", 0, 0)
        second = fused.add_atom("C", 42, 0)
        fused.add_bond(first, second)
        fused.add_ring_fused_to_bond(0, "indole")
        self.assertEqual(len(fused.atoms), 9)
        self.assertEqual(len(fused.bonds), 10)
        self.assertEqual([len(cycle.atom_indices) for cycle in fused.aromatic_cycles], [6, 5])

    def test_adamantyl_attaches_through_tertiary_carbon_and_never_fuses(self):
        from collections import Counter
        molecule = Molecule()
        anchor = molecule.add_atom("O", 100, 100)
        molecule.add_ring_attached_to_atom(anchor, "adamantyl")
        degrees = Counter()
        for bond in molecule.bonds:
            degrees[bond.first] += 1
            degrees[bond.second] += 1
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (11, 13))
        self.assertEqual(degrees[1], 4)
        self.assertEqual(sorted(degrees[i] for i in range(2, 11)), [2] * 6 + [3] * 3)
        self.assertEqual(molecule.atoms[1].y, 100 - 42)
        self.assertEqual(molecule.atoms[0].y, 100)
        molecule.add_atom("C", 300, 100)
        molecule.add_atom("C", 350, 100)
        molecule.add_bond(11, 12)
        with self.assertRaises(ValueError):
            molecule.add_ring_fused_to_bond(len(molecule.bonds) - 1, "adamantyl")

    def test_ring_templates_attach_to_atoms_and_fuse_to_bonds(self):
        molecule = Molecule()
        anchor = molecule.add_atom("O", 0, 0)
        molecule.add_ring_attached_to_atom(anchor, "benzene")

        self.assertEqual(len(molecule.atoms), 7)
        self.assertEqual(len(molecule.bonds), 7)
        self.assertEqual(molecule.bonds[-1].first, anchor)
        molecule.undo()
        self.assertEqual(len(molecule.atoms), 1)

        molecule = Molecule()
        molecule.add_ring(0, 0, template="benzene")
        shared = molecule.bonds[0]
        first = molecule.atoms[shared.first]
        second = molecule.atoms[shared.second]
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        molecule.add_ring_fused_to_bond(0, "benzene", side_point=midpoint)

        self.assertEqual(len(molecule.atoms), 10)
        self.assertEqual(len(molecule.bonds), 11)
        self.assertEqual(
            [cycle.style for cycle in molecule.aromatic_cycles],
            ["kekule", "kekule"],
        )
        molecule.undo()
        self.assertEqual(
            [cycle.style for cycle in molecule.aromatic_cycles], ["kekule"]
        )
        molecule.redo()
        self.assertEqual(
            [cycle.style for cycle in molecule.aromatic_cycles],
            ["kekule", "kekule"],
        )

    def test_ring_templates_share_compatible_atom_and_preserve_its_style(self):
        for key in ("cyclopropane", "cyclopentadiene", "cyclohexane",
                    "cyclohexane-chair-a", "cyclohexane-chair-b",
                    "cyclohexane-boat", "cyclooctane", "benzene", "indole"):
            with self.subTest(template=key):
                molecule = Molecule()
                neighbor = molecule.add_atom("C", 0, 0, "red")
                anchor = molecule.add_atom("C", 70, 0, "red")
                molecule.add_bond(neighbor, anchor, color="red")
                molecule.atoms[anchor].font_italic = True
                molecule.atoms[anchor].show_vertex = True
                original_anchor = molecule.snapshot()[0][anchor]
                before = molecule.snapshot()

                molecule.add_ring_attached_to_atom(anchor, key)
                ring = RING_TEMPLATES[key]
                self.assertEqual(len(molecule.atoms), len(ring.atom_symbols) + 1)
                self.assertEqual(len(molecule.bonds),
                                 1 + sum(bool(order) for order in ring.bond_orders)
                                 + len(ring.extra_bonds))
                self.assertEqual(molecule.atoms[anchor], original_anchor)
                self.assertEqual(sum(anchor in (b.first, b.second)
                                     for b in molecule.bonds), 3)
                self.assertAlmostEqual(
                    hypot(molecule.atoms[2].x - 70, molecule.atoms[2].y), 70
                )
                self.assertGreater(
                    sum(atom.x for atom in molecule.atoms[2:]) / (len(ring.atom_symbols) - 1),
                    70,
                )
                after = molecule.snapshot()
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), before)
                self.assertTrue(molecule.redo())
                self.assertEqual(molecule.snapshot(), after)

    def test_ring_chooses_a_compatible_template_vertex_and_fallback(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 0, 0)
        for x, y in ((-42, 0), (0, -42)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        molecule.add_ring_attached_to_atom(anchor, "cyclopentadiene")
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 7))
        self.assertEqual(sum(b.order for b in molecule.bonds
                             if anchor in (b.first, b.second)), 4)

        molecule = Molecule()
        anchor = molecule.add_atom("N", 0, 0)
        molecule.add_ring_attached_to_atom(anchor, "pyridine")
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (6, 6))
        self.assertEqual(molecule.atoms[anchor].symbol, "N")
        self.assertIn(anchor, molecule.aromatic_cycles[0].atom_indices)

        molecule = Molecule()
        anchor = molecule.add_atom("O", 0, 0)
        molecule.add_ring_attached_to_atom(anchor, "cyclohexane")
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 7))
        self.assertIn(anchor, (molecule.bonds[-1].first, molecule.bonds[-1].second))

        molecule = Molecule()
        anchor = molecule.add_atom("C", 0, 0)
        for x, y in ((-42, 0), (0, -42)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        molecule.add_ring_attached_to_atom(anchor, "benzene")
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (9, 9))
        self.assertIn(anchor, (molecule.bonds[-1].first, molecule.bonds[-1].second))

    def test_ring_rejects_full_valence_and_zero_length_without_mutation(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 0, 0)
        for x, y in ((42, 0), (-42, 0), (0, 42), (0, -42)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "cannot accept"):
            molecule.add_ring_attached_to_atom(anchor, "cyclohexane")
        self.assertEqual(molecule.snapshot(), before)

        molecule = Molecule()
        anchor = molecule.add_atom("H", 0, 0)
        neighbor = molecule.add_atom("C", 42, 0)
        molecule.add_bond(anchor, neighbor)
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "cannot accept"):
            molecule.add_ring_attached_to_atom(anchor, "benzene")
        self.assertEqual(molecule.snapshot(), before)

        molecule = Molecule()
        anchor = molecule.add_atom("C", 0, 0)
        neighbor = molecule.add_atom("C", 0, 0)
        molecule.add_bond(anchor, neighbor)
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "zero-length"):
            molecule.add_ring_attached_to_atom(anchor, "cyclohexane")
        self.assertEqual(molecule.snapshot(), before)

    def test_ring_fusion_matches_endpoint_elements_in_reverse_order(self):
        molecule = Molecule()
        carbon = molecule.add_atom("C", 0, 0)
        nitrogen = molecule.add_atom("N", 42, 0)
        molecule.add_bond(carbon, nitrogen)

        molecule.add_ring_fused_to_bond(0, "pyridine")

        self.assertEqual(
            [molecule.atoms[index].symbol for index in (carbon, nitrogen)],
            ["C", "N"],
        )
        self.assertEqual(len(molecule.atoms), 6)
        self.assertEqual(len(molecule.bonds), 6)

    def test_ring_fusion_rejects_mismatched_endpoint_elements(self):
        molecule = Molecule()
        oxygen = molecule.add_atom("O", 0, 0)
        carbon = molecule.add_atom("C", 42, 0)
        molecule.add_bond(oxygen, carbon)

        with self.assertRaisesRegex(ValueError, "does not match the elements"):
            molecule.add_ring_fused_to_bond(0, "benzene")

        self.assertEqual(len(molecule.atoms), 2)
        self.assertEqual(len(molecule.bonds), 1)

    def test_ring_fusion_avoids_overlapping_an_existing_ring(self):
        molecule = Molecule()
        molecule.add_ring(0, 0, template="cyclooctane")
        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        dx, dy = second.x - first.x, second.y - first.y
        length = hypot(dx, dy)
        inside_point = (
            midpoint[0] - dy / length,
            midpoint[1] + dx / length,
        )
        inside_side = dx * (inside_point[1] - midpoint[1]) - dy * (
            inside_point[0] - midpoint[0]
        )

        molecule.add_ring_fused_to_bond(0, "benzene", side_point=inside_point)

        added = molecule.atoms[8:]
        center_x = sum(atom.x for atom in added) / len(added)
        center_y = sum(atom.y for atom in added) / len(added)
        placed_side = dx * (center_y - midpoint[1]) - dy * (center_x - midpoint[0])
        self.assertLess(inside_side * placed_side, 0)

    def test_atom_annotation_positions_move_and_are_undoable(self):
        molecule = Molecule()
        atom = molecule.add_atom("O", 10, 20)
        molecule.set_atom_properties(atom, -1, 2, 1, None)
        default = molecule.atom_annotation_position(atom, "charge")
        moved = (default[0] + 35, default[1] + 18)

        molecule.set_atom_annotation_position(atom, "charge", *moved)

        self.assertEqual(molecule.atom_annotation_position(atom, "charge"), moved)
        self.assertEqual(molecule.nearest_atom_annotation(*moved), (atom, "charge"))
        molecule.undo()
        self.assertEqual(molecule.atom_annotation_position(atom, "charge"), default)
        molecule.redo()
        self.assertEqual(molecule.atom_annotation_position(atom, "charge"), moved)

    def test_aromatic_charge_defaults_outward_and_can_be_repositioned(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="indole")
        nitrogen = 6
        atom = molecule.atoms[nitrogen]
        molecule.set_atom_properties(nitrogen, -1, 0, 0, None)
        cycle = molecule.aromatic_cycles[1]
        center_x = sum(molecule.atoms[i].x for i in cycle.atom_indices) / len(cycle.atom_indices)
        center_y = sum(molecule.atoms[i].y for i in cycle.atom_indices) / len(cycle.atom_indices)
        x, y = molecule.atom_annotation_position(nitrogen, "charge")

        self.assertGreater((x - atom.x) * (atom.x - center_x) + (y - atom.y) * (atom.y - center_y), 0)
        self.assertTrue(10 < hypot(x - atom.x, y - atom.y) < 20)
        molecule.set_atom_annotation_position(nitrogen, "charge", x + 5, y + 7)
        self.assertEqual(molecule.atom_annotation_position(nitrogen, "charge"), (x + 5, y + 7))
        molecule.undo()
        self.assertEqual(molecule.atom_annotation_position(nitrogen, "charge"), (x, y))

    def test_wedge_bond_style_is_undoable_and_only_valid_for_single_bonds(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom("F", 30, 0)
        molecule.add_bond(first, second, stereo="wedge")
        self.assertEqual(molecule.bonds[0].stereo, "wedge")

        molecule.undo()
        self.assertEqual(molecule.bonds, [])
        with self.assertRaisesRegex(ValueError, "must be single bonds"):
            molecule.add_bond(first, second, order=2, stereo="hashed")

    def test_existing_bond_properties_can_be_changed_and_undone(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "O", 30, 0)

        molecule.set_bond_properties(0, 2, "plain")
        self.assertEqual((molecule.bonds[0].order, molecule.bonds[0].stereo), (2, "plain"))
        molecule.undo()
        self.assertEqual((molecule.bonds[0].order, molecule.bonds[0].stereo), (1, "plain"))

        molecule.set_bond_properties(0, 1, "hashed")
        self.assertEqual((molecule.bonds[0].order, molecule.bonds[0].stereo), (1, "hashed"))
        molecule.undo()
        self.assertEqual((molecule.bonds[0].order, molecule.bonds[0].stereo), (1, "plain"))
        with self.assertRaisesRegex(ValueError, "must be single bonds"):
            molecule.set_bond_properties(0, 2, "wedge")

        molecule.set_bond_properties(0, 1, "wavy")
        self.assertEqual(molecule.bonds[0].stereo, "wavy")
        molecule.undo()
        self.assertEqual(molecule.bonds[0].stereo, "plain")

    def test_brackets_and_freeform_strokes_are_undoable_and_erasable(self):
        molecule = Molecule()
        molecule.add_bracket(0, 0, 100, 80)
        molecule.add_stroke([(10, 10), (40, 35), (70, 20)], "blue")

        self.assertEqual(len(molecule.brackets), 1)
        self.assertEqual(molecule.strokes[0].color, "blue")
        molecule.undo()
        self.assertEqual(molecule.strokes, [])
        self.assertTrue(molecule.remove_annotation_near(0, 40))
        self.assertEqual(molecule.brackets, [])

    def test_selected_atoms_rotate_into_depth_and_rotation_is_undoable(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom("O", 0, 10)
        outside = molecule.add_atom("N", 20, 0)

        self.assertTrue(molecule.rotate_atoms({first, second}, "x", 90))

        self.assertAlmostEqual(molecule.atoms[first].z, -5)
        self.assertAlmostEqual(molecule.atoms[second].z, 5)
        self.assertEqual(molecule.atoms[outside].z, 0)
        molecule.undo()
        self.assertAlmostEqual(molecule.atoms[first].y, 0)
        self.assertAlmostEqual(molecule.atoms[second].y, 10)
        self.assertEqual(molecule.atoms[first].z, 0)
        with self.assertRaisesRegex(ValueError, "axis must be"):
            molecule.rotate_atoms({first}, "q", 30)

    def test_orbital_annotations_move_resize_and_undo(self):
        molecule = Molecule()
        orbital = molecule.add_orbital("p", 50, 60)
        molecule.set_orbital_geometry(orbital, 80, 90, 100, 70)

        moved = molecule.orbitals[orbital]
        self.assertEqual((moved.x, moved.y, moved.width, moved.height), (80, 90, 100, 70))
        self.assertEqual(molecule.nearest_orbital(80, 90), orbital)
        self.assertTrue(molecule.orbital_resize_handle(orbital, 130, 125))
        molecule.undo()
        self.assertEqual(
            (molecule.orbitals[orbital].x, molecule.orbitals[orbital].y),
            (50, 60),
        )
        molecule.redo()
        self.assertEqual(molecule.orbitals[orbital].width, 100)
        molecule.remove_orbital(orbital)
        self.assertEqual(molecule.orbitals, [])
        molecule.undo()
        self.assertEqual(molecule.orbitals[0].kind, "p")

    def test_s_and_dz2_orbitals_use_circular_and_distinct_models(self):
        molecule = Molecule()
        spherical = molecule.add_orbital("s", 10, 20, "white-black")
        dz2 = molecule.add_orbital("dz2", 30, 40)

        self.assertEqual(
            (molecule.orbitals[spherical].width, molecule.orbitals[spherical].height),
            (64, 64),
        )
        self.assertEqual(molecule.orbitals[spherical].appearance, "white-black")
        self.assertEqual(molecule.orbitals[spherical].phase_style, "solid")
        self.assertEqual(molecule.orbitals[dz2].phase_style, "shaded")
        molecule.set_orbital_geometry(spherical, 10, 20, 100, 70)
        self.assertEqual(
            (molecule.orbitals[spherical].width, molecule.orbitals[spherical].height),
            (70, 70),
        )
        self.assertEqual(molecule.orbitals[dz2].kind, "dz2")

    def test_lobe_and_hybrid_orbitals_start_at_the_nucleus(self):
        from sketch_clipboard import copy_selection, decode, encode, paste_selection

        molecule = Molecule()
        lobe = molecule.orbitals[molecule.add_orbital("lobe", 50, 100)]
        hybrid = molecule.orbitals[molecule.add_orbital("hybrid", 50, 100)]
        edge = molecule.orbitals[molecule.add_orbital("dz2-edge", 50, 100)]
        self.assertAlmostEqual(lobe.y + lobe.height / 2, 100)
        self.assertAlmostEqual(hybrid.y - hybrid.height / 2 + 0.7 * hybrid.height, 100)
        self.assertEqual((edge.x, edge.y), (50, 100))
        self.assertGreater(edge.width, edge.height)
        with self.assertRaises(ValueError):
            molecule.add_orbital("sp2", 0, 0)
        pasted = Molecule()
        paste_selection(pasted, decode(encode(copy_selection(
            molecule, set(), {("orbital", i) for i in range(3)}))), 0)
        self.assertEqual([o.kind for o in pasted.orbitals], ["lobe", "hybrid", "dz2-edge"])

    def test_orbital_phase_style_survives_undo_and_redo(self):
        molecule = Molecule()
        orbital = molecule.add_orbital("p", 20, 30, phase_style="solid")
        molecule.set_orbital_geometry(orbital, 30, 40, 100, 80)

        molecule.undo()
        self.assertEqual(molecule.orbitals[orbital].phase_style, "solid")
        molecule.redo()
        self.assertEqual(molecule.orbitals[orbital].phase_style, "solid")

    def test_orbital_rotation_and_handles_are_transformed_and_undoable(self):
        molecule = Molecule()
        orbital = molecule.add_orbital("d", 20, 30)
        molecule.set_orbital_geometry(
            orbital, 20, 30, 72, 54, rotation=90
        )

        self.assertEqual(molecule.orbitals[orbital].rotation, 90)
        self.assertEqual(molecule.nearest_orbital_rotation_handle(65, 30), orbital)
        self.assertTrue(molecule.orbital_resize_handle(orbital, -7, 66))
        molecule.undo()
        self.assertEqual(molecule.orbitals[orbital].rotation, 0)

    def test_removing_atom_reindexes_remaining_bonds(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        middle = molecule.add_atom("O", 10, 0)
        last = molecule.add_atom("N", 20, 0)
        molecule.add_bond(first, middle)
        molecule.add_bond(middle, last)

        molecule.remove_atom(middle)

        self.assertEqual(len(molecule.atoms), 2)
        self.assertEqual(molecule.bonds, [])
        self.assertEqual(molecule.selected, 1)

    def test_undo_and_redo_restore_edits(self):
        molecule = Molecule()
        molecule.add_atom("C", 0, 0)
        molecule.add_atom("O", 10, 0)
        molecule.add_bond(0, 1, 2)

        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.bonds, [])
        self.assertTrue(molecule.redo())
        self.assertEqual(molecule.bonds[0].order, 2)

    def test_undo_removes_new_bond_endpoint_and_bond_together(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        molecule.add_atom_and_bond(first, "C", 20, 0)

        molecule.undo()

        self.assertEqual(len(molecule.atoms), 1)
        self.assertEqual(molecule.bonds, [])

    def test_new_edit_discards_redo_history(self):
        molecule = Molecule()
        molecule.add_atom("C", 0, 0)
        molecule.add_atom("O", 10, 0)
        molecule.undo()

        molecule.add_atom("N", 20, 0)

        self.assertFalse(molecule.can_redo)
        self.assertEqual([atom.symbol for atom in molecule.atoms], ["C", "N"])

    def test_geometry_cleanup_standardizes_bond_lengths_and_is_undoable(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "C", 120, 10)
        molecule.add_atom_and_bond(second, "O", 180, 110)

        self.assertTrue(molecule.standardize_geometry())
        lengths = [
            hypot(
                molecule.atoms[bond.first].x - molecule.atoms[bond.second].x,
                molecule.atoms[bond.first].y - molecule.atoms[bond.second].y,
            )
            for bond in molecule.bonds
        ]
        self.assertTrue(all(abs(length - 42) < 1e-6 for length in lengths), lengths)
        first = molecule.atoms[0]
        center = molecule.atoms[1]
        last = molecule.atoms[2]
        first_vector = (first.x - center.x, first.y - center.y)
        last_vector = (last.x - center.x, last.y - center.y)
        cosine = sum(a * b for a, b in zip(first_vector, last_vector)) / (
            hypot(*first_vector) * hypot(*last_vector)
        )
        angle = degrees(acos(max(-1.0, min(1.0, cosine))))
        self.assertTrue(105 <= angle <= 135, angle)

        molecule.undo()
        self.assertAlmostEqual(molecule.atoms[0].x, 0)
        self.assertAlmostEqual(molecule.atoms[1].x, 120)

    def _bond_lengths_and_angles(self, molecule):
        lengths = [
            hypot(molecule.atoms[b.first].x - molecule.atoms[b.second].x,
                  molecule.atoms[b.first].y - molecule.atoms[b.second].y)
            for b in molecule.bonds
        ]
        angles = []
        for center in range(len(molecule.atoms)):
            vectors = [
                (molecule.atoms[b.second if b.first == center else b.first].x - molecule.atoms[center].x,
                 molecule.atoms[b.second if b.first == center else b.first].y - molecule.atoms[center].y)
                for b in molecule.bonds if center in (b.first, b.second)
            ]
            for i, u in enumerate(vectors):
                for v in vectors[i + 1:]:
                    cosine = (u[0] * v[0] + u[1] * v[1]) / (hypot(*u) * hypot(*v))
                    angles.append(degrees(acos(max(-1.0, min(1.0, cosine)))))
        return lengths, angles

    def test_cleanup_handles_spirocycles_without_enlarging(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, radius=30, template="cyclopentane")
        ring = [0]
        for index in range(4):
            ring.append(molecule.add_atom("C", 100 + 25 * (index - 1.5), 40 - 15 * (index % 2)))
        for first, second in zip(ring, ring[1:] + ring[:1]):
            molecule.add_bond(first, second)
        self.assertTrue(molecule.standardize_geometry())
        lengths, angles = self._bond_lengths_and_angles(molecule)
        self.assertTrue(all(abs(length - 42) < 1e-6 for length in lengths), lengths)
        self.assertGreater(min(angles), 60)
        positions = {(round(a.x, 3), round(a.y, 3)) for a in molecule.atoms}
        self.assertEqual(len(positions), 9)

    def test_cleanup_of_selected_subset_moves_only_those_atoms(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        first = molecule.add_atom_and_bond(0, "O", 300, 300)
        second = molecule.add_atom_and_bond(first, "C", 330, 420)
        others = [(a.x, a.y) for a in molecule.atoms[:first]]
        self.assertTrue(molecule.standardize_geometry(atoms={first, second}))
        self.assertEqual([(a.x, a.y) for a in molecule.atoms[:first]], others)
        a, b = molecule.atoms[first], molecule.atoms[second]
        self.assertAlmostEqual(hypot(a.x - b.x, a.y - b.y), 42)

    def test_flat_and_chair_cleanup_produce_distinct_flat_layouts(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexane-chair-a")
        for atom in molecule.atoms:
            atom.z = 12
        before = molecule.snapshot()
        self.assertTrue(molecule.standardize_geometry())
        flat = [(atom.x, atom.y) for atom in molecule.atoms]
        lengths, angles = self._bond_lengths_and_angles(molecule)
        self.assertTrue(all(abs(length - 42) < 1e-6 for length in lengths))
        self.assertTrue(all(abs(angle - 120) < 1e-6 for angle in angles))
        self.assertTrue(all(atom.z == 0 for atom in molecule.atoms))
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(molecule.standardize_geometry(chairs=True))
        chair = [(atom.x, atom.y) for atom in molecule.atoms]
        lengths, angles = self._bond_lengths_and_angles(molecule)
        self.assertTrue(any(abs(angle - 120) > 10 for angle in angles))
        self.assertNotEqual(flat, chair)
        self.assertTrue(all(atom.z == 0 for atom in molecule.atoms))
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)

    def test_chair_cleanup_draws_both_fused_cyclohexanes_as_chairs(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexane")
        molecule.add_ring_fused_to_bond(0, "cyclohexane")
        molecule.clear_selection()
        before = molecule.snapshot()
        self.assertTrue(molecule.standardize_geometry(chairs=True))
        self.assertTrue(all(atom.z == 0 for atom in molecule.atoms))
        for ring in ((0, 1, 2, 3, 4, 5), (0, 1, 6, 7, 8, 9)):
            turns = []
            for i, index in enumerate(ring):
                a, b, c = (molecule.atoms[ring[i - 1]], molecule.atoms[index],
                           molecule.atoms[ring[(i + 1) % 6]])
                turns.append((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x))
            self.assertEqual(min(sum(turn > 0 for turn in turns),
                                 sum(turn < 0 for turn in turns)), 2)
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

    def test_chair_cleanup_rejects_spiro_ring_without_partial_changes(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexane")
        ring = [0]
        for index in range(5):
            ring.append(molecule.add_atom("C", 100 + 20 * index, 40))
        for first, second in zip(ring, ring[1:] + ring[:1]):
            molecule.add_bond(first, second)
        before = molecule.snapshot()
        with self.assertRaisesRegex(ValueError, "spiro"):
            molecule.standardize_geometry(chairs=True)
        self.assertEqual(molecule.snapshot(), before)

    def test_ring_atoms_offer_snapped_exocyclic_directions(self):
        for template in ("cyclopentane", "cyclopropane", "cyclohexane", "cycloheptane"):
            molecule = Molecule()
            molecule.add_ring(0, 0, template=template)
            ring_atom = molecule.atoms[0]
            for step in (0, 1, 3, 6, 12, 18):
                with self.subTest(template=template, step=step):
                    target_angle = (step * 15 + 3) * pi / 180
                    point = (
                        ring_atom.x + 80 * cos(target_angle),
                        ring_atom.y + 80 * sin(target_angle),
                    )
                    x, y = molecule.standardized_bond_endpoint((0, 0), point, start_atom=0)
                    angle = atan2(y - ring_atom.y, x - ring_atom.x)
                    self.assertAlmostEqual(cos(angle), cos(step * pi / 12))
                    self.assertAlmostEqual(sin(angle), sin(step * pi / 12))

    def test_text_and_arrow_annotations_participate_in_undo(self):
        molecule = Molecule()
        molecule.add_text("heat", 10, 20)
        molecule.add_arrow(0, 0, 100, 0, "equilibrium")

        molecule.undo()
        self.assertEqual(molecule.arrows, [])
        self.assertEqual([note.text for note in molecule.texts], ["heat"])
        molecule.undo()
        self.assertEqual(molecule.texts, [])

    def test_arrow_types_and_curvature_are_stored_and_undoable(self):
        molecule = Molecule()
        molecule.add_arrow(0, 0, 100, 0, "curved", -0.75)
        self.assertEqual(molecule.arrows[0].kind, "curved")
        self.assertEqual(molecule.arrows[0].curvature, -0.75)
        self.assertEqual(molecule.arrows[0].color, "black")
        molecule.undo()
        self.assertEqual(molecule.arrows, [])

        molecule.add_arrow(0, 0, 100, 0, "biased-equilibrium")
        molecule.add_arrow(0, 0, 100, 0, "hypothetical")
        molecule.add_arrow(0, 0, 100, 0, "retrosynthetic")
        self.assertEqual(
            [arrow.kind for arrow in molecule.arrows],
            ["biased-equilibrium", "hypothetical", "retrosynthetic"],
        )
        with self.assertRaisesRegex(ValueError, "Unknown arrow type"):
            molecule.add_arrow(0, 0, 100, 0, "electron-pair")
        molecule.add_arrow(0, 0, 100, 0, "curved", -4.0)  # strongly bent arrows are allowed
        with self.assertRaisesRegex(ValueError, "curvature must be between"):
            molecule.add_arrow(0, 0, 100, 0, "curved", 4.1)

    def test_metallocene_is_eta5_bonded_editable_and_keeps_its_perspective(self):
        from chemistry import analyze_molecule

        molecule = Molecule()
        metal = molecule.add_metallocene(200, 200, "staggered")
        self.assertEqual(analyze_molecule(molecule).formula, "C10H10Fe")
        groups = molecule.haptic_groups()
        self.assertEqual(sorted(len(ligand) for _metal, ligand, _bonds in groups), [5, 5])
        self.assertEqual(sum(bond.stereo == "front" for bond in molecule.bonds), 5)
        half = Molecule()
        half.add_metallocene(0, 0, "half-sandwich")
        self.assertEqual(analyze_molecule(half).formula, "C5H5Fe")

        molecule.set_symbol(metal, "Ru")
        methyl = molecule.add_atom("C", molecule.atoms[2].x - 30, molecule.atoms[2].y - 25)
        molecule.add_bond(2, methyl)
        self.assertEqual(analyze_molecule(molecule).formula, "C11H12Ru")

        # The centroid-to-metal line is hit as one bond and erased as a whole η5 group.
        _metal, ring, _bonds = groups[0]
        center = (sum(molecule.atoms[i].x for i in ring) / 5,
                  sum(molecule.atoms[i].y for i in ring) / 5)
        hit = molecule.nearest_bond((center[0] + molecule.atoms[metal].x) / 2,
                                    (center[1] + molecule.atoms[metal].y) / 2)
        self.assertEqual(molecule.bonds[hit].stereo, "haptic")
        molecule.remove_selection(set(), {hit}, set())
        self.assertEqual(len(molecule.haptic_groups()), 1)
        molecule.undo()

        molecule.remove_atom(ring[0])
        self.assertEqual(sorted(len(ligand) for _m, ligand, _b in molecule.haptic_groups()), [4, 5])
        molecule.undo()

        positions = [(atom.x, atom.y) for atom in molecule.atoms]
        molecule.standardize_geometry()
        self.assertEqual([(atom.x, atom.y) for atom in molecule.atoms][:11], positions[:11])

        molecule.select_atoms(set(range(len(molecule.atoms))))
        target = Molecule()
        paste_selection(target, decode(encode(copy_selection(
            molecule, set(range(len(molecule.bonds))), set()))), 0)
        self.assertEqual(analyze_molecule(target).formula, "C11H12Ru")

    def test_curved_arrow_maximum_bend_sweeps_270_degrees(self):
        import math
        from model import MAX_ARROW_CURVATURE, curved_arrow_points, curved_arrow_sweep
        self.assertAlmostEqual(math.degrees(curved_arrow_sweep(100, MAX_ARROW_CURVATURE)), 270)
        self.assertAlmostEqual(math.degrees(curved_arrow_sweep(100, -MAX_ARROW_CURVATURE)), 270)
        points = curved_arrow_points(0, 0, 100, 0, MAX_ARROW_CURVATURE)
        self.assertAlmostEqual(points[0][0], 0, places=6)
        self.assertAlmostEqual(points[-1][0], 100, places=6)
        # Positive bends bulge toward +y for a left-to-right arrow; negative toward -y.
        self.assertGreater(max(y for _x, y in points), 100)
        flipped = curved_arrow_points(0, 0, 100, 0, -MAX_ARROW_CURVATURE)
        self.assertLess(min(y for _x, y in flipped), -100)
        # Gentle bends keep their original apex height (0.75 x the Bezier control height).
        gentle = curved_arrow_points(0, 0, 200, 0, 0.4)
        self.assertAlmostEqual(max(y for _x, y in gentle), 0.4 * 60 * 0.75, delta=0.5)

    def test_arrow_color_is_undoable_and_curved_arrow_can_be_selected(self):
        molecule = Molecule()
        molecule.add_arrow(0, 0, 100, 0, "curved", 0.8)

        self.assertEqual(molecule.nearest_arrow(50, 27), 0)
        self.assertIsNone(molecule.nearest_arrow(50, 0))
        molecule.set_arrow_color(0, "red")
        self.assertEqual(molecule.arrows[0].color, "red")
        molecule.undo()
        self.assertEqual(molecule.arrows[0].color, "black")
        molecule.redo()
        self.assertEqual(molecule.arrows[0].color, "red")

        with self.assertRaisesRegex(ValueError, "Unknown color"):
            molecule.set_arrow_color(0, "purple")

    def test_eraser_can_remove_a_nearby_annotation(self):
        molecule = Molecule()
        molecule.add_arrow(0, 0, 100, 0, "reaction")

        self.assertTrue(molecule.remove_annotation_near(50, 5))
        self.assertEqual(molecule.arrows, [])
        molecule.undo()
        self.assertEqual(len(molecule.arrows), 1)

    def test_group_selection_color_and_delete_preserve_indexing(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "N", 20, 0)
        molecule.add_atom_and_bond(second, "O", 40, 0)
        molecule.select_atoms({first, second}, second)

        molecule.set_atom_color(molecule.selected_atoms, "magenta")

        self.assertEqual([atom.color for atom in molecule.atoms], ["magenta", "magenta", "black"])
        self.assertEqual([bond.color for bond in molecule.bonds], ["black", "black"])
        molecule.remove_atom(first)
        self.assertEqual(molecule.selected_atoms, {0})
        self.assertEqual(molecule.selected, 0)
        molecule.undo()
        self.assertEqual(molecule.selected_atoms, {0, 1})
        self.assertEqual(molecule.atoms[0].color, "magenta")

    def test_deleting_a_group_is_one_undoable_action(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "N", 20, 0)
        third = molecule.add_atom_and_bond(second, "O", 40, 0)
        molecule.select_atoms({first, second})

        molecule.remove_atoms({first, second})

        self.assertEqual([atom.symbol for atom in molecule.atoms], ["O"])
        self.assertEqual(molecule.bonds, [])
        molecule.undo()
        self.assertEqual([atom.symbol for atom in molecule.atoms], ["C", "N", "O"])
        self.assertEqual(molecule.selected_atoms, {0, 1})

    def test_text_style_is_undoable(self):
        molecule = Molecule()
        molecule.add_text("heat", 10, 20)
        molecule.update_text(0, "reflux", 28, True, True, True)

        note = molecule.texts[0]
        self.assertEqual((note.text, note.font_size), ("reflux", 28))
        self.assertTrue(note.bold and note.italic and note.underline)
        molecule.undo()
        self.assertEqual((molecule.texts[0].text, molecule.texts[0].font_size), ("heat", 16))

    def test_atom_charge_lone_pairs_radical_and_chirality_are_undoable(self):
        molecule = Molecule()
        atom = molecule.add_atom("N", 0, 0)
        molecule.set_atom_properties(atom, 1, 1, 1, "R")

        self.assertEqual(
            (
                molecule.atoms[atom].formal_charge,
                molecule.atoms[atom].lone_pairs,
                molecule.atoms[atom].radical_electrons,
                molecule.atoms[atom].chirality,
            ),
            (1, 1, 1, "R"),
        )
        molecule.undo()
        self.assertEqual(
            (
                molecule.atoms[atom].formal_charge,
                molecule.atoms[atom].lone_pairs,
                molecule.atoms[atom].radical_electrons,
                molecule.atoms[atom].chirality,
            ),
            (0, 0, 0, None),
        )

    def test_atom_properties_reject_missing_atom(self):
        molecule = Molecule()
        with self.assertRaisesRegex(IndexError, "Atom does not exist"):
            molecule.set_atom_properties(0, 0, 0, 0, None)

    def test_atom_properties_survive_undo_and_redo_of_later_edits(self):
        molecule = Molecule()
        atom = molecule.add_atom("N", 0, 0)
        molecule.set_atom_properties(atom, -1, 2, 1, "S")
        molecule.add_atom("O", 20, 0)

        molecule.undo()
        restored = molecule.atoms[atom]
        self.assertEqual(
            (
                restored.formal_charge,
                restored.lone_pairs,
                restored.radical_electrons,
                restored.chirality,
            ),
            (-1, 2, 1, "S"),
        )

        molecule.redo()
        restored = molecule.atoms[atom]
        self.assertEqual(
            (
                restored.formal_charge,
                restored.lone_pairs,
                restored.radical_electrons,
                restored.chirality,
            ),
            (-1, 2, 1, "S"),
        )

    def test_partial_bonds_and_atom_fonts_survive_history_and_clipboard(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "N", 40, 0, partial=True)
        molecule.set_atom_format({second}, font_family="Serif", font_size=24, italic=True)
        self.assertTrue(molecule.bonds[0].partial)
        self.assertEqual(
            (molecule.atoms[second].font_family, molecule.atoms[second].font_size),
            ("Serif", 24),
        )
        molecule.set_bond_properties(0, 2, "plain", True)
        with self.assertRaises(ValueError):
            molecule.set_bond_properties(0, 3, "plain", True)
        with self.assertRaises(ValueError):
            molecule.set_bond_properties(0, 1, "wedge", True)
        molecule.select_atoms({first, second})
        pasted = Molecule()
        paste_selection(pasted, decode(encode(copy_selection(molecule, set(), set()))), 0)
        self.assertEqual((pasted.bonds[0].order, pasted.bonds[0].partial), (2, True))
        self.assertTrue(pasted.atoms[1].font_italic)
        molecule.undo()
        self.assertEqual(molecule.bonds[0].order, 1)
        with self.assertRaises(ValueError):
            molecule.set_atom_format({second}, font_size=3)

    def test_text_box_width_wraps_estimated_height(self):
        molecule = Molecule()
        molecule.add_text("word " * 40, 10, 20, 12, box_width=100)
        narrow = Molecule.text_box(molecule.texts[0])
        molecule.add_text("word " * 40, 10, 20, 12)
        self.assertEqual(narrow[0], 100)
        self.assertGreater(narrow[2], Molecule.text_box(molecule.texts[1])[2])


if __name__ == "__main__":
    unittest.main()
