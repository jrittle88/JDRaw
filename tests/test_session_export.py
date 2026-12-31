import io
import json
import struct
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cairo

from main import JDRawApp, MoleculeWindow, render_drawing
from gi.repository import Gio, GLib, Gtk
from model import Molecule
from session_file import Session, SessionSettings, decode_session, encode_session


def settings(**overrides):
    values = dict(
        tool="bond", element="C", atom_modifier="positive", bond_order=1,
        bond_partial=False, bond_stereo="plain", standard_bond_placement=True,
        ring_template="cyclohexane", cp_metal="Fe", arrow_type="reaction",
        bracket_kind="square-pair", arrow_curvature=0.4, orbital_kind="p",
        orbital_appearance="black-white", orbital_phase_style="shaded",
        active_color="black", custom_cmyk=(0.0, 0.0, 0.0, 100.0),
        custom_color="#000000", selection_mode="rectangle", zoom=1.0,
        font_family="Sans", font_size=18.0, font_bold=False, font_italic=False,
        font_underline=False, text_align="left", selected_bond=None,
        selected_bonds=[], selected_objects=[], selected_arrow=None,
        selected_orbital=None, bond_start=None,
    )
    values.update(overrides)
    return SessionSettings(**values)


class SessionFileTests(unittest.TestCase):
    def test_click_bond_setting_round_trips_and_defaults_for_old_sessions(self):
        session = Session.capture(Molecule(), settings(click_bond_placement=True))
        encoded = encode_session(session)
        self.assertTrue(decode_session(encoded).settings.click_bond_placement)
        old = json.loads(encoded)
        del old["session"]["settings"]["click_bond_placement"]
        self.assertFalse(decode_session(json.dumps(old).encode())
                         .settings.click_bond_placement)

    def test_empty_and_history_round_trip(self):
        empty = Molecule()
        self.assertEqual(decode_session(encode_session(Session.capture(empty, settings())))
                         .molecule().snapshot(), empty.snapshot())
        molecule = Molecule()
        molecule.default_vertex_dots = True
        molecule.bond_width = 4.0
        first = molecule.add_atom("P", 10, 20)
        molecule.add_atom_and_bond(first, "Fe", 52, 20)
        molecule.atoms[first].z = 17.5
        molecule.atoms[first].hydrogen_reduction = 1
        molecule.atoms[first].font_family = "Serif"
        molecule.atoms[first].layer = 3
        molecule.commit(molecule._history[molecule._history_index])
        molecule.add_text("redo", 100, 100)
        molecule.undo()
        molecule.select_atoms({first})
        original = Session.capture(molecule, settings(zoom=1.5, active_color="red"))
        restored = decode_session(encode_session(original))
        self.assertEqual(original, restored)
        target = restored.molecule()
        self.assertEqual(target.snapshot(), molecule.snapshot())
        self.assertEqual(target._history, molecule._history)
        self.assertEqual(target._history_index, molecule._history_index)
        self.assertTrue(target.can_redo)
        target.redo()
        self.assertEqual(target.texts[0].text, "redo")
        target.undo()
        self.assertEqual(target.atoms[first].z, 17.5)
        self.assertEqual(target.atoms[first].hydrogen_reduction, 1)
        self.assertEqual(target.bond_width, 4)
        self.assertTrue(target.default_vertex_dots)

    def test_invalid_sessions_are_rejected(self):
        valid = json.loads(encode_session(Session.capture(Molecule(), settings())))
        for mutate in (
            lambda data: data.update(version=2),
            lambda data: data["session"].update(history_index=12),
            lambda data: data["session"]["settings"].update(zoom=float("nan")),
            lambda data: data["session"]["state"].update(selected_atoms=[3], selected=3),
            lambda data: data["session"]["settings"].update(selected_objects=[["text", 0]]),
            lambda data: data["session"]["settings"].update(click_bond_placement="yes"),
        ):
            payload = json.loads(json.dumps(valid))
            mutate(payload)
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                decode_session(json.dumps(payload).encode())
        with self.assertRaises(ValueError):
            decode_session(b"not json")

    def test_cannot_save_a_session_decoder_cannot_read(self):
        molecule = Molecule()
        molecule.add_atom("C", 10_000_001, 0)
        with self.assertRaises(ValueError):
            encode_session(Session.capture(molecule, settings()))

    def test_long_text_is_not_limited_by_clipboard_limits(self):
        molecule = Molecule()
        molecule.add_text("x" * 10001, 0, 0)
        restored = decode_session(encode_session(Session.capture(molecule, settings())))
        self.assertEqual(len(restored.state.texts[0].text), 10001)


class DrawingExportTests(unittest.TestCase):
    def test_vector_output_and_png_size_dpi_and_framing(self):
        molecule = Molecule()
        start = molecule.add_atom("C", 12000, 18000)
        molecule.add_atom_and_bond(start, "O", 12100, 18000)
        molecule.clear_selection()
        svg = render_drawing(molecule, "svg")
        pdf = render_drawing(molecule, "pdf")
        self.assertIn(b"<svg", svg)
        self.assertNotIn(b"<image", svg)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        png = render_drawing(molecule, "png", 400, 200, 150)
        self.assertEqual(struct.unpack(">II", png[16:24]), (400, 200))
        self.assertEqual(png[37:41], b"pHYs")
        self.assertEqual(struct.unpack(">IIB", png[41:50]), (5906, 5906, 1))
        image = cairo.ImageSurface.create_from_png(io.BytesIO(png))
        data, stride = bytes(image.get_data()), image.get_stride()
        pixels = [(x, y) for y in range(200) for x in range(400)
                  if data[y * stride + x * 4:y * stride + x * 4 + 3] != b"\xff\xff\xff"]
        left, right = min(x for x, _ in pixels), max(x for x, _ in pixels)
        top, bottom = min(y for _, y in pixels), max(y for _, y in pixels)
        self.assertGreater(left, 0)
        self.assertLess(right, 399)
        self.assertGreater(top, 0)
        self.assertLess(bottom, 199)
        self.assertAlmostEqual((left + right) / 2, 200, delta=4)
        self.assertAlmostEqual((top + bottom) / 2, 100, delta=4)

    def test_empty_and_invalid_dimensions_fail(self):
        with self.assertRaises(ValueError):
            render_drawing(Molecule(), "svg")
        molecule = Molecule()
        molecule.add_atom("O", 0, 0)
        with self.assertRaises(ValueError):
            render_drawing(molecule, "png", 20000, 100, 300)
        with self.assertRaises(ValueError):
            render_drawing(molecule, "png", 100, 100, 0)

    def test_annotation_selection_does_not_export_other_content(self):
        molecule = Molecule()
        index = molecule.add_atom("N", 50, 50)
        molecule.set_atom_properties(index, 1, 1, 1, None)
        molecule.add_text("excluded", 1000, 1000)
        molecule.clear_selection()
        window = SimpleNamespace(
            molecule=molecule, selected_bonds=set(), selected_objects={("charge", index)},
            selected_arrow=None, selected_orbital=None,
        )
        source = MoleculeWindow._svg_source(window)
        self.assertEqual(len(source.texts), 0)
        self.assertEqual(source.atoms[0].lone_pairs, 0)
        self.assertEqual(source.atoms[0].radical_electrons, 0)
        self.assertEqual(source._export_hidden_atom_labels, {0})
        self.assertIn(b"<svg", render_drawing(source, "svg"))
        window.selected_objects = {("charge", 99)}
        with self.assertRaises(ValueError):
            MoleculeWindow._svg_source(window)


class SessionWindowTests(unittest.TestCase):
    def setUp(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        self.app = JDRawApp()
        self.app.set_application_id(f"org.jdraw.JDRaw.SessionTests.{self._testMethodName}")
        self.app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(self.app.register(None))
        self.window = MoleculeWindow(self.app)

    def tearDown(self):
        self.window.input_executor.shutdown(wait=True)
        self.window.destroy()

    def test_cleanup_menu_generates_undoable_and_persistent_3d(self):
        window = self.window
        window.molecule.add_ring(100, 100, template="cyclohexane")
        window.molecule.clear_selection()
        before = window.molecule.snapshot()
        options = window.cleanup_button.get_popover().get_child()
        labels = []
        option = options.get_first_child()
        while option is not None:
            labels.append(option.get_label())
            option = option.get_next_sibling()
        self.assertEqual(labels, ["2D standard (flat rings)", "2D cyclohexane chairs",
                                  "3D optimized conformer"])
        options.get_last_child().emit("clicked")
        deadline = time.monotonic() + 10
        while window.status_text.get_text() == "Generating 3D conformer…" and time.monotonic() < deadline:
            GLib.MainContext.default().iteration(False)
            time.sleep(0.005)
        self.assertEqual(window.status_text.get_text(),
                         "Cleanup complete · 3D rotate active: drag the selection to turn it")
        self.assertEqual(window.tool, "rotate-3d")
        self.assertTrue(window.tool_buttons["rotate-3d"].get_active())
        self.assertEqual(window.molecule.selected_atoms, set(range(6)))
        self.assertEqual(window.selected_bonds, set(range(6)))
        self.assertGreater(max(a.z for a in window.molecule.atoms)
                           - min(a.z for a in window.molecule.atoms), 5)
        after = window.molecule.snapshot()
        self.assertEqual(decode_session(encode_session(window._capture_session())).state.to_state(),
                         after)
        self.assertTrue(window.molecule.undo())
        self.assertEqual(window.molecule.snapshot(), before)
        self.assertTrue(window.molecule.redo())
        self.assertEqual(window.molecule.snapshot()[:8], after[:8])

    def test_select_tool_selects_the_last_drawn_object(self):
        window = self.window
        first = window.molecule.add_atom("C", 0, 0)
        second = window.molecule.add_atom_and_bond(first, "C", 60, 0)
        window.molecule.clear_selection()
        window.tool_buttons["bond"].set_active(True)
        window.tool_buttons["select"].set_active(True)
        self.assertEqual(window.molecule.selected_atoms, {first, second})
        self.assertEqual(window.selected_bonds, {0})
        window.tool_buttons["arrow"].set_active(True)
        window.molecule.add_arrow(0, 50, 100, 50, "reaction")
        window.tool_buttons["select"].set_active(True)
        self.assertEqual(window.selected_objects, {("arrow", 0)})
        self.assertEqual(window.molecule.selected_atoms, set())
        self.assertEqual(window.selected_arrow, 0)

    def test_3d_cleanup_does_not_replace_edits_made_while_running(self):
        window = self.window
        window.molecule.add_ring(100, 100, template="cyclohexane")
        window.molecule.clear_selection()
        future = Future()
        with patch.object(window.input_executor, "submit", return_value=future):
            window._clean_up("3d")
        window.molecule.add_text("new edit", 200, 200)
        edited = window.molecule.snapshot()
        future.set_result(({0: (1, 2, 3)}, []))
        deadline = time.monotonic() + 2
        while window.status_text.get_text() == "Generating 3D conformer…" and time.monotonic() < deadline:
            GLib.MainContext.default().iteration(False)
            time.sleep(0.005)
        self.assertEqual(window.molecule.snapshot(), edited)
        self.assertIn("drawing changed", window.status_text.get_text())

    def test_xyz_export_runs_3d_cleanup_first_and_reuses_it(self):
        window = self.window
        window.molecule.add_ring(100, 100, template="cyclohexane")
        window.molecule.clear_selection()
        written = []
        with patch.object(window, "_show_file_chooser",
                          side_effect=lambda chooser, _callback, content: written.append(content)):
            window._export_xyz()
            deadline = time.monotonic() + 30
            while not written and time.monotonic() < deadline:
                GLib.MainContext.default().iteration(False)
                time.sleep(0.005)
            self.assertTrue(written)
            self.assertIn("3D cleanup", written[0].splitlines()[1])
            self.assertTrue(any(atom.z for atom in window.molecule.atoms))
            self.assertEqual(window.tool, "bond")
            # Already cleaned: exporting again leaves the drawing untouched.
            cleaned = window.molecule.snapshot()
            with patch.object(window.input_executor, "submit") as submit:
                window._export_xyz()
            submit.assert_not_called()
            self.assertEqual(window.molecule.snapshot(), cleaned)
            self.assertEqual(len(written), 2)

    def test_2d_cleanup_moves_only_selected_atoms(self):
        window = self.window
        molecule = window.molecule
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "C", 90, 0)
        third = molecule.add_atom_and_bond(second, "C", 150, 100)
        molecule.select_atoms({second, third})
        before = molecule.snapshot()
        window._clean_up("flat")
        self.assertEqual(molecule.atoms[first], before[0][first])
        self.assertNotEqual(molecule.atoms[second], before[0][second])
        self.assertIn("Attachment", window.status_text.get_text())
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

    def test_restore_preserves_document_history_and_controls(self):
        window = self.window
        window.molecule.add_ring(100, 100, template="benzene")
        window.molecule.select_atoms({0, 1})
        window.molecule.set_atom_color({0}, "red")
        window.molecule.add_orbital("p", 300, 100)
        window.molecule.add_text("later", 200, 200)
        window.molecule.undo()
        window.molecule.select_atoms({0, 1})
        window.tool_buttons["rotate-3d"].set_active(True)
        window.molecule.select_atoms({0, 1})
        window.selected_orbital = 0
        window.bond_buttons[1.5].set_active(True)
        window.click_bond_button.set_active(True)
        window.zoom = 1.5
        saved = decode_session(encode_session(window._capture_session()))
        before = saved.molecule().snapshot()
        window.click_bond_button.set_active(False)
        self.assertFalse(window.click_bond_placement)
        window._restore_session(saved)
        self.assertEqual(window.molecule.snapshot(), before)
        self.assertEqual(window._capture_session(), saved)
        self.assertTrue(window.tool_buttons["rotate-3d"].get_active())
        self.assertTrue(window.bond_buttons[1.5].get_active())
        self.assertTrue(window.click_bond_button.get_active())
        self.assertEqual(window.selected_orbital, 0)
        self.assertEqual(window.zoom_label.get_text(), "150%")
        self.assertTrue(window.molecule.can_redo)

    def test_click_bond_toggle_cancels_pending_two_click_start(self):
        window = self.window
        window.bond_start = window.molecule.add_atom("C", 100, 100)
        window.click_bond_button.set_active(True)
        self.assertIsNone(window.bond_start)
        self.assertTrue(window.click_bond_placement)
        window.click_bond_button.set_active(False)
        self.assertFalse(window.click_bond_placement)

    def test_invalid_open_does_not_replace_current_session(self):
        window = self.window
        window.molecule.add_atom("N", 50, 50)
        old = window.molecule.snapshot()
        messages = []
        window._show_error = messages.append
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.jdr"
            path.write_bytes(b"not a session")
            chooser = SimpleNamespace(
                get_file=lambda: SimpleNamespace(get_path=lambda: str(path)),
                destroy=lambda: None,
            )
            window._open_session_response(chooser, Gtk.ResponseType.ACCEPT)
        self.assertEqual(window.molecule.snapshot(), old)
        self.assertIsNone(window.session_path)
        self.assertTrue(messages)

    def test_save_and_unsaved_confirmation(self):
        window = self.window
        window.molecule.add_atom("N", 50, 50)
        actions = []
        with patch("main.Adw.AlertDialog") as dialog_class:
            dialog = dialog_class.return_value
            window._confirm_replacement(lambda: actions.append("discarded"))
            self.assertEqual(actions, [])
            callback = dialog.connect.call_args.args[1]
            callback(dialog, "cancel")
            self.assertEqual(actions, [])
            callback(dialog, "discard")
            self.assertEqual(actions, ["discarded"])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "saved.jdr")
            window._write_session(path)
            self.assertEqual(decode_session(Path(path).read_bytes()).state.to_state(),
                             window.molecule.snapshot())
            window._confirm_replacement(lambda: actions.append("saved"))
            self.assertEqual(actions[-1], "saved")
            saved = window._capture_session()
            window.molecule.add_atom("O", 150, 150)
            chooser = SimpleNamespace(
                get_file=lambda: SimpleNamespace(get_path=lambda: path),
                destroy=lambda: None,
            )
            window._open_session_response(chooser, Gtk.ResponseType.ACCEPT)
            self.assertEqual(window._capture_session(), saved)
            self.assertEqual(window.session_path, path)

    def test_failed_save_keeps_existing_file_and_session_path(self):
        window = self.window
        window.molecule.add_atom("N", 50, 50)
        messages = []
        window._show_error = messages.append
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.jdr"
            path.write_bytes(b"previous contents")
            with patch("main.os.replace", side_effect=OSError("write failed")):
                window._write_session(str(path))
            self.assertEqual(path.read_bytes(), b"previous contents")
            self.assertEqual(list(Path(directory).iterdir()), [path])
        self.assertIsNone(window.session_path)
        self.assertTrue(messages)
