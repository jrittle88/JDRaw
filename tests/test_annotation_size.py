import unittest
from types import SimpleNamespace

import cairo

from main import JDRawApp, MoleculeWindow, draw_molecule, set_selected_objects
from gi.repository import Gio, Gtk
from model import Molecule
from session_file import decode_session, encode_session
from sketch_clipboard import copy_selection, decode, encode, paste_selection


class AnnotationSizeTests(unittest.TestCase):
    def setUp(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        self.app = JDRawApp()
        self.app.set_application_id(f"org.jdraw.JDRaw.MarkSize.{self._testMethodName}")
        self.app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(self.app.register(None))
        self.window = MoleculeWindow(self.app)

    def tearDown(self):
        self.window.input_executor.shutdown(wait=True)
        self.window.destroy()

    def test_selected_marks_resize_independently_and_round_trip(self):
        window = self.window
        molecule = window.molecule
        first = molecule.add_atom("N", 100, 100)
        second = molecule.add_atom("O", 300, 100)
        molecule.set_atom_properties(first, 1, 1, 1, None)
        molecule.set_atom_properties(second, -1, 0, 0, None)
        molecule.clear_selection()
        window.tool_buttons["select"].set_active(True)
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        for kind, atom_index, field, percent in (
            ("charge", first, "charge_scale", 150),
            ("lone_pairs", first, "lone_pair_scale", 60),
            ("radical_electrons", first, "radical_scale", 200),
            ("charge", second, "charge_scale", 80),
        ):
            x, y = molecule.atom_annotation_position(atom_index, kind)
            window._canvas_clicked(gesture, 1, x, y)
            self.assertEqual(window.selected_objects, {(kind, atom_index)})
            self.assertTrue(window.annotation_size_spin.get_sensitive())
            previous = molecule.snapshot()
            window.annotation_size_spin.set_value(percent)
            self.assertEqual(getattr(molecule.atoms[atom_index], field), percent / 100)
            self.assertEqual(molecule.atom_annotation_position(atom_index, kind), (x, y))
            self.assertTrue(molecule.undo())
            self.assertEqual(molecule.snapshot(), previous)
            self.assertTrue(molecule.redo())
            window._update_ui()
            self.assertEqual(window.annotation_size_spin.get_value(), percent)
        self.assertEqual((molecule.atoms[first].charge_scale, molecule.atoms[first].lone_pair_scale,
                          molecule.atoms[first].radical_scale), (1.5, 0.6, 2.0))
        restored = decode_session(encode_session(window._capture_session())).molecule()
        self.assertEqual(restored.snapshot(), molecule.snapshot())
        molecule.select_atoms(set())
        selection = decode(encode(copy_selection(molecule, set(), {("charge", first)})))
        target = Molecule()
        target.add_atom("C", 0, 0)
        paste_selection(target, selection, 0)
        self.assertEqual(target.atoms[0].charge_scale, 1.5)

    def test_multiple_marks_set_to_one_size_without_affecting_atoms(self):
        window = self.window
        molecule = window.molecule
        atom = molecule.add_atom("N", 100, 100)
        molecule.set_atom_properties(atom, 1, 1, 1, None)
        molecule.select_atoms({atom})
        set_selected_objects(window, {("charge", atom), ("lone_pairs", atom)})
        molecule.atoms[atom].lone_pair_scale = 2
        before = molecule.snapshot()
        window._update_ui()
        spin = window.annotation_size_spin
        self.assertIn("mixed", spin.get_tooltip_text())
        spin.emit("activate")
        self.assertEqual(molecule.atoms[atom].charge_scale, 1)
        self.assertEqual(molecule.atoms[atom].lone_pair_scale, 1)
        self.assertEqual(molecule.atoms[atom].radical_scale, 1)
        self.assertEqual(molecule.atoms[atom].label_scale, 1)
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)
        set_selected_objects(window, set())
        window._update_ui()
        self.assertFalse(spin.get_sensitive())

    def test_invalid_size_or_annotation_does_not_change_model(self):
        molecule = Molecule()
        atom = molecule.add_atom("N", 20, 20)
        molecule.set_atom_properties(atom, -1, 0, 0, None)
        before = molecule.snapshot()
        for selection, size in (
            ({("charge", atom)}, 0),
            ({("charge", atom)}, float("nan")),
            ({("charge", atom), ("lone_pairs", atom)}, 2),
        ):
            with self.assertRaises(ValueError):
                molecule.set_atom_annotation_size(selection, size)
            self.assertEqual(molecule.snapshot(), before)

    def test_selected_marks_are_rendered_larger_after_resize(self):
        window = self.window
        molecule = window.molecule
        atom = molecule.add_atom("N", 100, 100)
        molecule.set_atom_properties(atom, 1, 1, 1, None)
        molecule.select_atoms(set())
        for kind in ("charge", "lone_pairs", "radical_electrons"):
            set_selected_objects(window, {(kind, atom)})
            window._update_ui()

            def bounds():
                source = window._svg_source()
                surface = cairo.RecordingSurface(cairo.CONTENT_COLOR_ALPHA, None)
                draw_molecule(cairo.Context(surface), 400, 400, source, grid=False,
                              show_selection=False, paint_background=False,
                              hidden_atom_labels=source._export_hidden_atom_labels)
                return surface.ink_extents()[2:]

            small = bounds()
            window.annotation_size_spin.set_value(250)
            large = bounds()
            self.assertGreater(large[0], small[0], kind)
            self.assertGreater(large[1], small[1], kind)

