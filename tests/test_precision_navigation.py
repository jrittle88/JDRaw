import json
import unittest

import cairo

from main import JDRawApp, MoleculeWindow, set_selected_objects
from gi.repository import Gdk, Gio, Gtk
from session_file import decode_session, encode_session


class PrecisionNavigationTests(unittest.TestCase):
    def setUp(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        self.app = JDRawApp()
        self.app.set_application_id(f"org.jdraw.JDRaw.Navigation.{self._testMethodName}")
        self.app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(self.app.register(None))
        self.window = MoleculeWindow(self.app)

    def tearDown(self):
        self.window.input_executor.shutdown(wait=True)
        self.window.destroy()

    def key(self, keyval, modifiers=0):
        return self.window._key_pressed(None, keyval, 0, modifiers)

    def test_atom_and_bond_nudges_keep_connections_and_support_undo(self):
        window = self.window
        molecule = window.molecule
        first = molecule.add_atom("C", 10, 10)
        second = molecule.add_atom_and_bond(first, "C", 50, 10)
        third = molecule.add_atom_and_bond(second, "O", 90, 10)
        molecule.select_atoms({second})
        self.assertTrue(self.key(Gdk.KEY_Up))
        self.assertEqual([(a.x, a.y) for a in molecule.atoms], [(10, 10), (50, 9), (90, 10)])
        self.assertEqual([(b.first, b.second) for b in molecule.bonds], [(0, 1), (1, 2)])
        molecule.undo()
        self.assertEqual(molecule.atoms[second].y, 10)
        molecule.redo()
        self.assertEqual(molecule.atoms[second].y, 9)

        molecule.select_atoms(set())
        window._select_bond(0)
        self.assertTrue(self.key(Gdk.KEY_Right))
        self.assertEqual([(a.x, a.y) for a in molecule.atoms], [(11, 10), (51, 9), (90, 10)])
        self.assertEqual([(b.first, b.second) for b in molecule.bonds], [(0, 1), (1, 2)])
        molecule.undo()
        self.assertEqual([(a.x, a.y) for a in molecule.atoms], [(10, 10), (50, 9), (90, 10)])
        self.assertEqual(third, 2)

    def test_annotation_nudges_independently_of_its_atom(self):
        window = self.window
        molecule = window.molecule
        atom = molecule.add_atom("N", 50, 50)
        molecule.set_atom_properties(atom, 1, 1, 1, None)
        molecule.select_atoms(set())
        set_selected_objects(window, {("charge", atom)})
        original_charge = molecule.atom_annotation_position(atom, "charge")
        original_pair = molecule.atom_annotation_position(atom, "lone_pairs")
        self.assertTrue(self.key(Gdk.KEY_Left))
        self.assertEqual(molecule.atom_annotation_position(atom, "charge"),
                         (original_charge[0] - 1, original_charge[1]))
        self.assertEqual(molecule.atom_annotation_position(atom, "lone_pairs"), original_pair)
        self.assertEqual((molecule.atoms[atom].x, molecule.atoms[atom].y), (50, 50))
        molecule.undo()
        self.assertEqual(molecule.atom_annotation_position(atom, "charge"), original_charge)

    def test_arrow_keys_do_not_move_selection_while_editing(self):
        window = self.window
        atom = window.molecule.add_atom("N", 50, 50)
        window._update_ui()
        window.set_focus(window.charge_spin)
        self.assertFalse(self.key(Gdk.KEY_Right))
        self.assertEqual(window.molecule.atoms[atom].x, 50)

    def test_nudges_mixed_objects_once_and_ignores_modified_keys(self):
        window = self.window
        molecule = window.molecule
        atom = molecule.add_atom("N", 50, 50)
        molecule.set_atom_properties(atom, 1, 0, 0, None)
        molecule.add_text("note", 100, 100)
        molecule.add_arrow(110, 110, 140, 110, "reaction")
        molecule.add_bracket(160, 100, 180, 130)
        molecule.add_stroke([(200, 100), (210, 110)])
        molecule.add_orbital("p", 250, 100)
        molecule.select_atoms({atom})
        objects = {("charge", atom), ("text", 0), ("arrow", 0), ("bracket", 0),
                   ("stroke", 0), ("orbital", 0)}
        set_selected_objects(window, objects)
        charge = molecule.atom_annotation_position(atom, "charge")
        before = molecule.snapshot()
        self.assertFalse(self.key(Gdk.KEY_Down, Gdk.ModifierType.CONTROL_MASK))
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(self.key(Gdk.KEY_Down))
        self.assertEqual(molecule.atoms[atom].y, 51)
        self.assertEqual(molecule.atom_annotation_position(atom, "charge"), (charge[0], charge[1] + 1))
        self.assertEqual(molecule.texts[0].y, 101)
        self.assertEqual((molecule.arrows[0].y1, molecule.arrows[0].y2), (111, 111))
        self.assertEqual((molecule.brackets[0].y1, molecule.brackets[0].y2), (101, 131))
        self.assertEqual(molecule.strokes[0].points, [(200, 101), (210, 111)])
        self.assertEqual(molecule.orbitals[0].y, 101)
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)

    def test_pan_moves_view_not_model_and_maps_pointer_at_zoom(self):
        window = self.window
        molecule = window.molecule
        atom = molecule.add_atom("N", 100, 100)
        window.zoom = 2.0
        width, height = window.canvas.get_width(), window.canvas.get_height()
        screen = (width / 2 + (100 - width / 2) * 2,
                  height / 2 + (100 - height / 2) * 2)
        before = molecule.snapshot()
        history_index = molecule._history_index
        window._pan_begin(None, *screen)
        window._pan_update(None, 35, -22)
        self.assertEqual((window.pan_x, window.pan_y), (35, -22))
        self.assertEqual(window._point(screen[0] + 35, screen[1] - 22), (100, 100))
        self.assertEqual(molecule.nearest_atom(*window._point(screen[0] + 35, screen[1] - 22)), atom)
        window._pan_end(None, 40, -20)
        self.assertEqual((window.pan_x, window.pan_y), (40, -20))
        self.assertEqual(molecule.snapshot(), before)
        self.assertEqual(molecule._history_index, history_index)
        self.assertIsNone(window._pan_origin)
        center = window._point(width / 2, height / 2)
        window._change_zoom(-0.5)
        self.assertEqual(window._point(width / 2, height / 2), center)
        self.assertEqual(molecule.snapshot(), before)

    def test_middle_button_gesture_is_connected(self):
        window = self.window
        controllers = window.canvas.observe_controllers()
        gestures = [controllers.get_item(i) for i in range(controllers.get_n_items())]
        pan = next(gesture for gesture in gestures
                   if isinstance(gesture, Gtk.GestureDrag)
                   and gesture.get_button() == Gdk.BUTTON_MIDDLE)
        pan.emit("drag-begin", 20.0, 30.0)
        pan.emit("drag-update", 12.0, 8.0)
        pan.emit("drag-end", 12.0, 8.0)
        self.assertEqual((window.pan_x, window.pan_y), (12, 8))
        self.assertIsNone(window._pan_origin)

    def test_mouse_wheel_zooms_around_pointer_without_editing(self):
        window = self.window
        molecule = window.molecule
        molecule.add_atom("N", 100, 100)
        before = molecule.snapshot()
        controllers = window.canvas.observe_controllers()
        scroll = next(controller for controller in
                      (controllers.get_item(i) for i in range(controllers.get_n_items()))
                      if isinstance(controller, Gtk.EventControllerScroll))
        screen = (140.0, 90.0)
        window._canvas_motion(None, *screen)
        anchor = window._point(*screen)
        scroll.emit("scroll", 0.0, -1.0)
        self.assertAlmostEqual(window.zoom, 1.1)
        self.assertEqual(window.zoom_label.get_text(), "110%")
        for value, expected in zip(window._point(*screen), anchor):
            self.assertAlmostEqual(value, expected)
        for _ in range(30):
            scroll.emit("scroll", 0.0, 1.0)
        self.assertEqual(window.zoom, 0.5)
        for value, expected in zip(window._point(*screen), anchor):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(molecule.snapshot(), before)

    def test_pan_translates_rendered_content_and_preserves_sessions(self):
        window = self.window
        window.molecule.add_atom("N", 80, 80)
        window.molecule.clear_selection()

        def pixels():
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 300, 240)
            window._draw(None, cairo.Context(surface), 300, 240)
            data = bytes(surface.get_data())
            stride = surface.get_stride()
            return {(x, y) for y in range(240) for x in range(300)
                    if max(data[y * stride + x * 4:y * stride + x * 4 + 3]) < 100}

        initial = pixels()
        self.assertTrue(initial)
        window.pan_x, window.pan_y = 32, -15
        shifted = pixels()
        self.assertEqual(shifted, {(x + 32, y - 15) for x, y in initial})
        encoded = encode_session(window._capture_session())
        saved = decode_session(encoded)
        window.pan_x = window.pan_y = 0
        window._restore_session(saved)
        self.assertEqual((window.pan_x, window.pan_y), (32, -15))
        payload = json.loads(encoded)
        del payload["session"]["settings"]["pan_x"]
        del payload["session"]["settings"]["pan_y"]
        old = decode_session(json.dumps(payload).encode())
        self.assertEqual((old.settings.pan_x, old.settings.pan_y), (0, 0))
        payload["session"]["settings"]["pan_x"] = float("nan")
        payload["session"]["settings"]["pan_y"] = 0
        with self.assertRaises(ValueError):
            decode_session(json.dumps(payload).encode())

    def test_grid_remains_visible_after_large_pan(self):
        window = self.window
        window.pan_x, window.pan_y = 5000, -5000
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 240, 240)
        window._draw(None, cairo.Context(surface), 240, 240)
        data, stride = bytes(surface.get_data()), surface.get_stride()
        for left in (0, 120):
            for top in (0, 120):
                dark = sum(
                    max(data[y * stride + x * 4:y * stride + x * 4 + 3]) < 245
                    for y in range(top, top + 120) for x in range(left, left + 120)
                )
                self.assertGreater(dark, 10)

