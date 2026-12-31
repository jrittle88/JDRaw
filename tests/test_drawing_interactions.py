import math
import unittest
import shutil
import time
import io
from math import cos, dist, hypot, pi, sin
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import cairo
from rdkit.Chem import inchi
from chemistry import (
    analyze_molecule, canonical_smiles, implicit_hydrogen_counts,
    molecule_from_input,
)
from main import (
    fitted_window_height,
    partial_bond_chain_sides,
    BRACKET_CHOICES, DOUBLE_BOND_SPACING, SHAPE_CHOICES, JDRawApp, double_bond_lines, MoleculeWindow, atom_label_layout, draw_molecule,
    ring_bond_inward_directions, selection_rotation_geometry, stacked_hit,
)
from model import Molecule, RING_TEMPLATES, cmyk_to_rgb_hex
from gi.repository import Gdk, Gio, GLib, GObject, Gtk


class TextRecordingContext:
    def __init__(self, context):
        self.context = context
        self.font_size = 0
        self.position = (0, 0)
        self.text_runs = []
        self.dashes = []

    def __getattr__(self, name):
        return getattr(self.context, name)

    def set_font_size(self, size):
        self.font_size = size
        self.context.set_font_size(size)

    def move_to(self, x, y):
        self.position = (x, y)
        self.context.move_to(x, y)

    def show_text(self, text):
        self.text_runs.append((text, self.font_size, self.position))
        self.context.show_text(text)

    def set_dash(self, dashes, offset=0):
        self.dashes.append((tuple(dashes), self.context.get_source().get_rgba()))
        self.context.set_dash(dashes, offset)


class DrawingInteractionTests(unittest.TestCase):
    def test_vertex_dots_are_optional_and_use_atom_colors(self):
        class VertexRecordingContext(TextRecordingContext):
            def __init__(self, context):
                super().__init__(context)
                self.vertex_dots = []

            def arc(self, x, y, radius, start, end):
                if radius == 3.2:
                    self.vertex_dots.append((x, y, self.context.get_source().get_rgba()))
                self.context.arc(x, y, radius, start, end)

        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        molecule.clear_selection()

        def dots():
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
            context = VertexRecordingContext(cairo.Context(surface))
            draw_molecule(context, 200, 200, molecule, grid=False, show_selection=False)
            return context.vertex_dots

        self.assertEqual(dots(), [])
        molecule.set_atom_color(set(range(6)), "red")
        self.assertEqual(dots(), [])
        molecule.set_vertex_dots(set(range(6)), True)
        red_dots = dots()
        self.assertEqual(len(red_dots), 6)
        self.assertTrue(all(red > green and red > blue for _, _, (red, green, blue, _) in red_dots))
        molecule.set_atom_color(set(range(6)), "black")
        self.assertEqual(len(dots()), 6)
        molecule.set_atom_label(0, "N", "element")
        self.assertEqual(len(dots()), 5)

    def test_vertex_style_controls_apply_to_selection_or_new_atoms(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.VertexStyleTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            plain, dotted = window.vertex_style_buttons[False], window.vertex_style_buttons[True]
            self.assertTrue(plain.get_active())
            self.assertIsInstance(plain.get_child(), Gtk.DrawingArea)
            self.assertIsInstance(dotted.get_child(), Gtk.DrawingArea)
            molecule = window.molecule
            molecule.add_ring(100, 100, template="benzene")
            molecule.set_atom_color(set(range(6)), "blue")
            molecule.select_atoms(set(range(6)))
            window._update_ui()
            dotted.set_active(True)
            self.assertTrue(all(atom.show_vertex for atom in molecule.atoms))
            self.assertFalse(molecule.default_vertex_dots)
            molecule.undo()
            window._update_ui()
            self.assertTrue(plain.get_active())
            self.assertFalse(any(atom.show_vertex for atom in molecule.atoms))
            molecule.redo()
            window._update_ui()
            self.assertTrue(dotted.get_active())

            window._select_bond(0)
            window._update_ui()
            plain.set_active(True)
            self.assertFalse(molecule.atoms[0].show_vertex)
            self.assertFalse(molecule.atoms[1].show_vertex)
            self.assertTrue(molecule.atoms[2].show_vertex)
            window.selected_bonds.clear()
            window.selected_bond = None
            molecule.select_atoms({0, 2})
            window._update_ui()
            self.assertFalse(plain.get_active())
            self.assertFalse(dotted.get_active())

            molecule.clear_selection()
            window._update_ui()
            self.assertTrue(plain.get_active())
            dotted.set_active(True)
            self.assertTrue(molecule.default_vertex_dots)
            molecule.add_ring(300, 100, template="benzene")
            self.assertTrue(all(atom.show_vertex for atom in molecule.atoms[6:]))
            self.assertFalse(molecule.atoms[0].show_vertex)
            molecule.clear_selection()
            molecule.add_text("note", 350, 200)
            window.selected_objects = {("text", 0)}
            window._update_ui()
            self.assertFalse(plain.get_sensitive())
            self.assertFalse(dotted.get_sensitive())
            window._new_molecule()
            self.assertTrue(window.molecule.default_vertex_dots)
            self.assertTrue(dotted.get_active())
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_atom_labels_and_charges_have_transparent_backgrounds(self):
        for charge in (0, 1, -2):
            with self.subTest(charge=charge):
                molecule = Molecule()
                atom = molecule.add_atom("N", 100, 100)
                molecule.set_atom_properties(atom, charge, 0, 0, None)
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                context = TextRecordingContext(cairo.Context(surface))
                draw_molecule(context, 200, 200, molecule, grid=False,
                              show_selection=False, paint_background=False)
                surface.flush()
                pixels = bytes(surface.get_data())
                painted = [
                    pixels[offset:offset + 4]
                    for offset in range(0, len(pixels), 4)
                    if pixels[offset + 3]
                ]
                self.assertTrue(painted)
                self.assertTrue(any("N" in text for text, _, _ in context.text_runs))
                if charge:
                    self.assertTrue(any("+" in text or "-" in text
                                        for text, _, _ in context.text_runs))
                self.assertTrue(all(max(pixel[:3]) <= 17 for pixel in painted))

                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                context = cairo.Context(surface)
                context.set_source_rgb(1, 0, 0)
                context.paint()
                draw_molecule(context, 200, 200, molecule, grid=False,
                              show_selection=False, paint_background=False)
                surface.flush()
                pixels = bytes(surface.get_data())
                self.assertTrue(all(
                    pixels[offset] <= 17 and pixels[offset + 1] <= 17
                    for offset in range(0, len(pixels), 4)
                ))

    def test_connected_bonds_are_clipped_without_covering_objects_behind_labels(self):
        styles = (
            (1, "plain", False), (2, "plain", False), (3, "plain", False),
            (1, "plain", True), (2, "plain", True),
            (1, "wedge", False), (1, "hashed", False), (1, "wavy", False),
        )
        for order, stereo, partial in styles:
            for formatted in (False, True):
                with self.subTest(order=order, stereo=stereo, partial=partial,
                                  formatted=formatted):
                    molecule = Molecule()
                    neighbor = molecule.add_atom("C", 20, 100)
                    atom = molecule.add_atom("N", 100, 100)
                    molecule.add_bond(neighbor, atom, order, stereo=stereo, partial=partial)
                    if formatted:
                        molecule.set_atom_format(
                            {atom}, font_family="Serif", font_size=24,
                            italic=True, underline=True,
                        )
                    molecule.add_stroke([(20, 100), (160, 100)], "red", 5)
                    molecule.strokes[0].layer = -1
                    molecule.clear_selection()

                    def render(bond_indices=None):
                        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                        draw_molecule(cairo.Context(surface), 200, 200, molecule,
                                      grid=False, show_selection=False,
                                      paint_background=False, bond_indices=bond_indices)
                        surface.flush()
                        return surface

                    actual, reference = render(), render(set())
                    context = cairo.Context(actual)
                    layout = atom_label_layout(
                        context, molecule.atoms[atom], True, False,
                        implicit_hydrogen_counts(molecule)[atom],
                    )
                    left, top, right, bottom = layout.clip_bounds
                    data, expected, stride = (
                        actual.get_data(), reference.get_data(), actual.get_stride()
                    )
                    red_pixels = 0
                    for y in range(int(top) + 2, int(bottom) - 1):
                        for x in range(int(left) + 2, int(right) - 1):
                            offset = y * stride + x * 4
                            pixel = bytes(data[offset:offset + 4])
                            self.assertEqual(pixel, bytes(expected[offset:offset + 4]))
                            red_pixels += pixel[2] > 100 and pixel[2] > pixel[1] * 2
                    self.assertGreater(red_pixels, 0)
                    self.assertNotEqual(bytes(data), bytes(expected))

    def test_label_clipping_respects_bond_and_atom_stacking(self):
        molecule = Molecule()
        neighbor = molecule.add_atom("C", 20, 100)
        atom = molecule.add_atom("O", 100, 100)
        molecule.add_bond(neighbor, atom)
        molecule.bonds[0].layer = 1
        molecule.clear_selection()
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False,
                      show_selection=False, paint_background=False)
        surface.flush()
        offset = 100 * surface.get_stride() + 100 * 4
        pixel = bytes(surface.get_data()[offset:offset + 4])
        self.assertGreater(pixel[3], 200)
        self.assertLessEqual(max(pixel[:3]), 17)

    def test_atom_label_bond_clipping_is_preserved_in_svg(self):
        molecule = Molecule()
        neighbor = molecule.add_atom("C", 20, 100)
        atom = molecule.add_atom("O", 100, 100)
        molecule.add_bond(neighbor, atom)
        output = io.BytesIO()
        surface = cairo.SVGSurface(output, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False,
                      show_selection=False, paint_background=False)
        surface.finish()
        self.assertIn(b"<clipPath", output.getvalue())

    def test_only_bonds_from_the_same_molecule_are_clipped_under_a_label(self):
        for connected in (False, True):
            with self.subTest(connected=connected):
                molecule = Molecule()
                top = molecule.add_atom("C", 100, 30)
                bottom = molecule.add_atom("C", 100, 170)
                molecule.add_bond(top, bottom, color="blue")
                atom = molecule.add_atom("N", 100, 100)
                neighbor = molecule.add_atom("C", 30, 100)
                molecule.add_bond(neighbor, atom)
                if connected:
                    molecule.add_bond(neighbor, top)
                molecule.clear_selection()

                def render(bonds):
                    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                    draw_molecule(cairo.Context(surface), 200, 200, molecule,
                                  grid=False, show_selection=False,
                                  paint_background=False, bond_indices=bonds)
                    surface.flush()
                    return surface

                actual = render(None)
                reference = render(set(range(1, len(molecule.bonds))))
                layout = atom_label_layout(
                    cairo.Context(actual), molecule.atoms[atom], True, False,
                    implicit_hydrogen_counts(molecule)[atom],
                )
                left, top_y, right, bottom_y = layout.clip_bounds
                stride = actual.get_stride()
                actual_data, reference_data = actual.get_data(), reference.get_data()
                different = 0
                for y in range(int(top_y) + 2, int(bottom_y) - 1):
                    for x in range(int(left) + 2, int(right) - 1):
                        offset = y * stride + x * 4
                        different += (bytes(actual_data[offset:offset + 4])
                                      != bytes(reference_data[offset:offset + 4]))
                if connected:
                    self.assertEqual(different, 0)
                else:
                    self.assertGreater(different, 0)

    def test_aromatic_inner_bond_is_clipped_under_formatted_label(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        molecule.set_atom_label(0, "N", "element")
        molecule.set_atom_format({0}, font_size=36)
        molecule.set_bond_properties(0, 2, "plain")
        molecule.clear_selection()

        def render(bonds):
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 220, 220)
            draw_molecule(cairo.Context(surface), 220, 220, molecule,
                          grid=False, show_selection=False,
                          paint_background=False, bond_indices=bonds)
            surface.flush()
            return surface

        actual, reference = render({0}), render(set())
        layout = atom_label_layout(
            cairo.Context(actual), molecule.atoms[0], True, True,
            implicit_hydrogen_counts(molecule)[0],
        )
        left, top, right, bottom = layout.clip_bounds
        stride = actual.get_stride()
        for y in range(int(top) + 2, int(bottom) - 1):
            for x in range(int(left) + 2, int(right) - 1):
                offset = y * stride + x * 4
                self.assertEqual(bytes(actual.get_data()[offset:offset + 4]),
                                 bytes(reference.get_data()[offset:offset + 4]))
        self.assertNotEqual(bytes(actual.get_data()), bytes(reference.get_data()))

    def test_partial_bond_dashes_are_spaced_and_trimmed(self):
        class BondRecordingContext(TextRecordingContext):
            def __init__(self, context):
                super().__init__(context)
                self.dashed_paths = []

            def stroke(self):
                dashes, _ = self.context.get_dash()
                if dashes:
                    self.dashed_paths.append((tuple(dashes), list(self.context.copy_path())))
                self.context.stroke()

        for template in (None, "cyclohexane", "benzene"):
            for order in (1, 2):
                with self.subTest(template=template, order=order):
                    molecule = Molecule()
                    if template:
                        molecule.add_ring(100, 100, template=template)
                        molecule.set_bond_properties(0, order, "plain", partial=True)
                    else:
                        first = molecule.add_atom("C", 40, 100)
                        molecule.add_atom_and_bond(first, "C", 160, 100, order, partial=True)
                    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                    context = BondRecordingContext(cairo.Context(surface))
                    draw_molecule(context, 200, 200, molecule, grid=False,
                                  show_selection=False)
                    self.assertEqual(len(context.dashed_paths), 1)
                    dashes, path = context.dashed_paths[0]
                    self.assertGreaterEqual(dashes[1], dashes[0])
                    self.assertEqual([entry[0] for entry in path],
                                     [cairo.PATH_MOVE_TO, cairo.PATH_LINE_TO])
                    bond = molecule.bonds[0]
                    first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
                    dx, dy = second.x - first.x, second.y - first.y
                    length = hypot(dx, dy)
                    start, end = path[0][1], path[1][1]
                    start_along = ((start[0] - first.x) * dx + (start[1] - first.y) * dy) / length
                    end_along = ((end[0] - first.x) * dx + (end[1] - first.y) * dy) / length
                    self.assertGreater(start_along, 5)
                    self.assertLess(end_along, length - 5)

    def test_gray_swatches_render_at_requested_luminosities(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 20, 50)
        molecule.add_atom_and_bond(a, "C", 180, 50)
        molecule.clear_selection()
        for value, channel in ((60, 64), (120, 128), (180, 191)):
            with self.subTest(luminosity=value):
                molecule.set_bond_color(0, f"gray-{value}")
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100)
                draw_molecule(cairo.Context(surface), 200, 100, molecule,
                              grid=False, show_selection=False)
                surface.flush()
                offset = 50 * surface.get_stride() + 100 * 4
                self.assertEqual(bytes(surface.get_data()[offset:offset + 4]),
                                 bytes((channel, channel, channel, 255)))

    def test_help_button_opens_help_window_instead_of_panel_text(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.HelpWindowTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            def labels(widget):
                if isinstance(widget, Gtk.Label):
                    yield widget.get_text()
                elif isinstance(widget, Gtk.Button) and widget.get_label():
                    yield widget.get_label()
                child = widget.get_first_child()
                while child is not None:
                    yield from labels(child)
                    child = child.get_next_sibling()

            texts = list(labels(window))
            self.assertNotIn("QUICK HELP", texts)
            self.assertEqual(window.help_menu_button.get_label(), "Help")
            previous = window.help_menu_button.get_prev_sibling()
            self.assertIsInstance(previous, Gtk.MenuButton)
            self.assertEqual(previous.get_label(), "File")
            window.help_menu_item.emit("clicked")
            help_window = window.help_window
            self.assertTrue(help_window.get_visible())
            help_window.destroy()
            window.help_window = None
            self.assertTrue(MoleculeWindow._key_pressed(window, None, Gdk.KEY_F1, 0, 0))
            help_window = window.help_window
            self.assertTrue(help_window.get_visible())
            help_texts = list(labels(help_window))
            self.assertIn("Keyboard shortcuts", help_texts)
            self.assertIn("Over a bond", help_texts)
            help_window.close()
            window._show_help()
            self.assertIs(window.help_window, help_window)
            help_window.destroy()
        finally:
            window.input_executor.shutdown(wait=True)

    def test_iupac_button_reports_missing_name_in_dialog(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        import main as main_module
        from chemistry import IupacNameError, IupacName
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.IupacTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            self.assertEqual(window.iupac_button.get_label(), "IUPAC")
            self.assertEqual(window.iupac_button.get_next_sibling().get_label(), "Export")

            def run(result):
                def fake(*_args):
                    if isinstance(result, Exception):
                        raise result
                    return result
                with patch.object(main_module, "iupac_name", fake):
                    window.iupac_button.emit("clicked")
                    window.input_executor.submit(lambda: None).result()
                    context = GLib.MainContext.default()
                    while context.pending():
                        context.iteration(False)
                dialog = window.iupac_dialog
                views, labels = [], []
                stack = [dialog]
                while stack:
                    widget = stack.pop()
                    if isinstance(widget, Gtk.TextView):
                        buffer = widget.get_buffer()
                        views.append(buffer.get_text(*buffer.get_bounds(), False))
                    elif isinstance(widget, Gtk.Label):
                        labels.append(widget.get_text())
                    child = widget.get_first_child()
                    while child is not None:
                        stack.append(child)
                        child = child.get_next_sibling()
                dialog.destroy()
                return views, labels

            views, labels = run(IupacNameError("PubChem has no compound matching this structure"))
            self.assertIn("No IUPAC name could be generated for this structure.", labels)
            self.assertIn("PubChem has no compound matching this structure", views)
            views, labels = run(IupacName("ethyl acetate", 8857, True))
            self.assertIn("ethyl acetate", views)
            self.assertTrue(any("CID 8857" in label for label in labels))
        finally:
            window.input_executor.shutdown(wait=True)

    def test_custom_cmyk_dialog_and_gray_swatches(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.CmykTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.molecule.add_atom("O", 50, 50)
            window.color_buttons["gray-60"].set_active(True)
            self.assertEqual(window.molecule.atoms[0].color, "gray-60")
            grid = window.custom_color_button.get_parent()
            button = grid.get_child_at(1, 3)
            self.assertEqual(button.get_label(), "Custom CMYK…")

            def open_dialog():
                button.emit("clicked")
                windows = Gtk.Window.get_toplevels()
                dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                              if windows.get_item(i).get_transient_for() is window)
                content = dialog.get_content()
                color_controls = content.get_first_child().get_next_sibling()
                picker = color_controls.get_first_child()
                fields = color_controls.get_last_child()
                error = color_controls.get_next_sibling()
                footer = error.get_next_sibling()
                return (dialog, picker, [fields.get_child_at(1, row) for row in range(4)],
                        footer.get_first_child(), error, footer.get_last_child())

            dialog, picker, fields, preview, error, controls = open_dialog()
            fields[0].set_text("101")
            controls.get_last_child().emit("clicked")
            self.assertIn("0 to 100", error.get_text())
            self.assertIn("valid CMYK", preview.get_last_child().get_text())
            self.assertFalse(preview.get_first_child().get_visible())
            self.assertEqual(window.molecule.atoms[0].color, "gray-60")
            fields[0].set_text("not a number")
            controls.get_last_child().emit("clicked")
            self.assertIn("0 to 100", error.get_text())
            controls.get_first_child().emit("clicked")
            self.assertEqual(window.active_color, "gray-60")

            dialog, picker, fields, preview, _, controls = open_dialog()
            for entry, value in zip(fields, ("20", "40", "60", "25")):
                entry.set_text(value)
            self.assertIn(cmyk_to_rgb_hex(20, 40, 60, 25), preview.get_last_child().get_text())
            rgba = picker.get_property("rgba")
            picker_color = "#{:02x}{:02x}{:02x}".format(
                *(round(channel * 255) for channel in (rgba.red, rgba.green, rgba.blue))
            )
            self.assertEqual(picker_color, cmyk_to_rgb_hex(20, 40, 60, 25))
            controls.get_last_child().emit("clicked")
            color = cmyk_to_rgb_hex(20, 40, 60, 25)
            self.assertTrue(window.custom_color_button.get_active())
            self.assertEqual((window.active_color, window.molecule.atoms[0].color), (color, color))
            window.molecule.undo()
            self.assertEqual(window.molecule.atoms[0].color, "gray-60")
            window.molecule.redo()
            self.assertEqual(window.molecule.atoms[0].color, color)

            dialog, picker, fields, _, _, controls = open_dialog()
            self.assertEqual([entry.get_text() for entry in fields], ["20", "40", "60", "25"])
            fields[0].set_text("0")
            controls.get_last_child().emit("clicked")
            updated = cmyk_to_rgb_hex(0, 40, 60, 25)
            self.assertEqual(window.molecule.atoms[0].color, updated)
            window.color_buttons["gray-180"].set_active(True)
            window.custom_color_button.set_active(True)
            self.assertEqual(window.molecule.atoms[0].color, updated)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_custom_color_picker_updates_cmyk_preview_and_apply(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.ColorPickerTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window._show_custom_color_dialog()
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            color_controls = content.get_first_child().get_next_sibling()
            picker = color_controls.get_first_child()
            grid = color_controls.get_last_child()
            fields = [grid.get_child_at(1, row) for row in range(4)]
            footer = content.get_last_child()
            preview = footer.get_first_child()
            controls = footer.get_last_child()
            self.assertTrue(picker.get_property("show-editor"))
            self.assertFalse(picker.get_property("use-alpha"))

            for color in ("#ff0000", "#808080", "#ffffff", "#000000", "#123456"):
                with self.subTest(color=color):
                    rgba = Gdk.RGBA()
                    rgba.parse(color)
                    picker.set_property("rgba", rgba)
                    values = [float(entry.get_text()) for entry in fields]
                    self.assertEqual(cmyk_to_rgb_hex(*values), color)
                    self.assertIn(color, preview.get_last_child().get_text())

            fields[0].set_text("invalid")
            rgba = Gdk.RGBA()
            rgba.parse("#3498db")
            picker.set_property("rgba", rgba)
            self.assertEqual(cmyk_to_rgb_hex(*(float(entry.get_text()) for entry in fields)),
                             "#3498db")
            self.assertTrue(preview.get_first_child().get_visible())
            controls.get_first_child().emit("clicked")
            self.assertEqual(window.custom_color, "#000000")
            self.assertEqual(window.custom_cmyk, (0.0, 0.0, 0.0, 100.0))

            window._show_custom_color_dialog()
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            picker = content.get_first_child().get_next_sibling().get_first_child()
            picker.set_property("rgba", rgba)
            footer = content.get_last_child()
            self.assertIn("#3498db", footer.get_first_child().get_last_child().get_text())
            footer.get_last_child().get_last_child().emit("clicked")
            self.assertEqual(window.custom_color, "#3498db")
            self.assertEqual(window.active_color, "#3498db")
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_custom_bond_color_covers_benzene_inner_stroke_and_svg(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        molecule.set_bond_color(0, "#ff0000")
        output = io.BytesIO()
        surface = cairo.SVGSurface(output, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule,
                      grid=False, show_selection=False)
        surface.finish()
        paths = [line for line in output.getvalue().splitlines() if b"<path " in line]
        red_paths = [line for line in paths if b"stroke=\"rgb(100%, 0%, 0%)\"" in line]
        self.assertEqual(len(red_paths), 2)
        self.assertTrue(any(b'stroke-width="2"' in line for line in red_paths))

    def test_aromatic_circle_color_follows_ring_bond_not_atom(self):
        class CircleRecordingContext(TextRecordingContext):
            def __init__(self, context):
                super().__init__(context)
                self.circle_colors = []

            def arc(self, x, y, radius, start, end):
                if abs(x - center_x) < 1e-6 and abs(y - center_y) < 1e-6:
                    self.circle_colors.append(self.context.get_source().get_rgba())
                self.context.arc(x, y, radius, start, end)

        molecule = Molecule()
        molecule.add_cp_metal_fragment(100, 100, color="blue")
        ring_atoms = molecule.atoms[:5]
        center_x = sum(atom.x for atom in ring_atoms) / 5
        center_y = sum(atom.y for atom in ring_atoms) / 5

        def circle_color():
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
            context = CircleRecordingContext(cairo.Context(surface))
            draw_molecule(context, 200, 200, molecule, grid=False, show_selection=False)
            self.assertEqual(len(context.circle_colors), 1)
            return context.circle_colors[0]

        before = circle_color()
        molecule.set_atom_color({0}, "red")
        self.assertEqual(circle_color(), before)
        molecule.set_bond_color(0, "red")
        self.assertNotEqual(circle_color(), before)

    def test_molecular_overlap_has_halo_and_respects_stacking(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 100, 20, "red")
        b = molecule.add_atom_and_bond(a, "C", 100, 180, color="red")
        c = molecule.add_atom("C", 20, 100, "blue")
        molecule.add_atom_and_bond(c, "C", 180, 100, color="blue")
        molecule.clear_selection()

        def image(background=True):
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
            draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False,
                          show_selection=False, paint_background=background)
            surface.flush()
            return surface

        def pixel(surface, x, y):
            offset = y * surface.get_stride() + x * 4
            return bytes(surface.get_data()[offset:offset + 4])

        surface = image()
        background = pixel(surface, 10, 10)
        red = pixel(surface, 100, 90)
        blue = pixel(surface, 90, 100)
        self.assertNotEqual(red, blue)
        self.assertEqual(pixel(surface, 100, 100), blue)
        self.assertEqual(pixel(surface, 100, 96), background)
        transparent = image(background=False)
        self.assertEqual(pixel(transparent, 100, 96)[3], 0)
        self.assertEqual(pixel(transparent, 100, 100), blue)
        self.assertEqual(stacked_hit(molecule, (100, 100)), ("bond", 1))

        molecule.reorder_selection({a, b}, set(), set(), front=True)
        surface = image()
        self.assertEqual(pixel(surface, 100, 100), red)
        self.assertEqual(pixel(surface, 96, 100), background)
        self.assertEqual(pixel(surface, 90, 100), blue)
        self.assertEqual(stacked_hit(molecule, (100, 100)), ("bond", 0))
        svg = io.BytesIO()
        vector = cairo.SVGSurface(svg, 200, 200)
        draw_molecule(cairo.Context(vector), 200, 200, molecule,
                      grid=False, show_selection=False)
        vector.finish()
        self.assertIn(b"<clipPath", svg.getvalue())
        molecule.undo()
        self.assertEqual(pixel(image(), 100, 100), blue)

    def test_overlapping_benzene_rings_show_foreground_and_inner_bonds(self):
        molecule = Molecule()
        molecule.add_ring(100, 130, template="benzene", color="red")
        molecule.add_ring(100, 75, template="benzene", color="blue")
        molecule.clear_selection()

        def pixel(x, y):
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 210)
            draw_molecule(cairo.Context(surface), 200, 210, molecule,
                          grid=False, show_selection=False)
            surface.flush()
            offset = y * surface.get_stride() + x * 4
            return bytes(surface.get_data()[offset:offset + 4])

        background = pixel(10, 10)
        blue = pixel(125, 102)
        self.assertEqual(pixel(130, 105), background)
        molecule.reorder_selection(set(range(6)), set(), set(), front=True)
        red = pixel(125, 102)
        self.assertNotEqual(red, blue)
        self.assertEqual(pixel(130, 105), red)
        self.assertEqual(pixel(128, 99), background)

    def test_crossing_bonds_within_molecule_follow_stacking_order(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 100, 20, "red")
        b = molecule.add_atom_and_bond(a, "C", 100, 180, color="red")
        c = molecule.add_atom("C", 20, 100, "blue")
        molecule.add_atom_and_bond(c, "C", 180, 100, color="blue")
        molecule.add_bond(a, c)
        molecule.clear_selection()

        def image():
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
            draw_molecule(cairo.Context(surface), 200, 200, molecule,
                          grid=False, show_selection=False)
            surface.flush()
            return surface

        def pixel(surface, x, y):
            offset = y * surface.get_stride() + x * 4
            return bytes(surface.get_data()[offset:offset + 4])

        surface = image()
        background = pixel(surface, 10, 10)
        red = pixel(surface, 100, 90)
        blue = pixel(surface, 90, 100)
        self.assertEqual(pixel(surface, 100, 100), blue)
        self.assertEqual(pixel(surface, 100, 96), background)
        self.assertEqual(stacked_hit(molecule, (100, 100)), ("bond", 1))
        molecule.reorder_selection(set(), {0}, set(), front=True)
        surface = image()
        self.assertEqual(pixel(surface, 100, 100), red)
        self.assertEqual(pixel(surface, 96, 100), background)
        self.assertEqual(stacked_hit(molecule, (100, 100)), ("bond", 0))
        svg = io.BytesIO()
        vector = cairo.SVGSurface(svg, 200, 200)
        draw_molecule(cairo.Context(vector), 200, 200, molecule, grid=False, show_selection=False)
        vector.finish()
        self.assertIn(b"<clipPath", svg.getvalue())
        molecule.undo()
        self.assertEqual(pixel(image(), 100, 100), blue)

    def test_adamantyl_vertical_bridge_is_drawn_over_rear_diagonal(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 160)
        molecule.add_ring_attached_to_atom(anchor, "adamantyl")
        molecule.clear_selection()
        bridgehead = molecule.atoms[1]
        vertical = next(index for index, bond in enumerate(molecule.bonds)
                        if bond.first == 1 and molecule.atoms[bond.second].x == bridgehead.x
                        and bond.second != anchor)
        top_y = molecule.atoms[molecule.bonds[vertical].second].y
        diagonal = next(
            index for index, bond in enumerate(molecule.bonds)
            if 1 not in (bond.first, bond.second)
            and min(molecule.atoms[bond.first].x, molecule.atoms[bond.second].x)
            < bridgehead.x < max(molecule.atoms[bond.first].x, molecule.atoms[bond.second].x)
            and top_y < max(molecule.atoms[bond.first].y, molecule.atoms[bond.second].y)
            < bridgehead.y
        )
        first, second = (molecule.atoms[molecule.bonds[diagonal].first],
                         molecule.atoms[molecule.bonds[diagonal].second])
        fraction = (bridgehead.x - first.x) / (second.x - first.x)
        crossing = (bridgehead.x, first.y + fraction * (second.y - first.y))
        self.assertGreater(vertical, diagonal)
        self.assertEqual(stacked_hit(molecule, crossing), ("bond", vertical))

    def test_bond_junctions_and_nearby_nonoverlapping_bonds_remain_intact(self):
        molecule = Molecule()
        shared = molecule.add_atom("C", 100, 100, "red")
        left = molecule.add_atom_and_bond(shared, "C", 30, 100, color="red")
        molecule.add_atom_and_bond(shared, "C", 100, 30, color="blue")
        a = molecule.add_atom("C", 30, 104, "red")
        molecule.add_atom_and_bond(a, "C", 80, 104, color="red")
        molecule.add_bond(left, a)
        molecule.clear_selection()
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False, show_selection=False)
        surface.flush()
        data, stride = surface.get_data(), surface.get_stride()

        def pixel(x, y):
            offset = y * stride + x * 4
            return bytes(data[offset:offset + 4])

        self.assertEqual(pixel(96, 100), pixel(90, 100))
        self.assertEqual(pixel(100, 94), pixel(100, 90))
        self.assertEqual(pixel(50, 100), pixel(90, 100))
        self.assertEqual(pixel(50, 104), pixel(50, 100))

    def test_connected_overlapping_benzene_rings_keep_halos(self):
        molecule = Molecule()
        molecule.add_ring(100, 130, template="benzene", color="red")
        molecule.add_ring(100, 75, template="benzene", color="blue")
        molecule.add_bond(3, 6)
        molecule.clear_selection()

        def pixel(x, y):
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 210)
            draw_molecule(cairo.Context(surface), 200, 210, molecule,
                          grid=False, show_selection=False)
            surface.flush()
            offset = y * surface.get_stride() + x * 4
            return bytes(surface.get_data()[offset:offset + 4])

        self.assertEqual(pixel(130, 105), pixel(10, 10))
        blue = pixel(125, 102)
        molecule.reorder_selection(set(range(6)), set(), set(), front=True)
        red = pixel(125, 102)
        self.assertNotEqual(red, blue)
        self.assertEqual(pixel(130, 105), red)
        self.assertEqual(pixel(128, 99), pixel(10, 10))

    def test_foreground_bond_is_not_obscured_by_background_atom_label(self):
        molecule = Molecule()
        molecule.add_atom("O", 100, 100, "red")
        start = molecule.add_atom("C", 20, 100, "blue")
        molecule.add_atom_and_bond(start, "C", 180, 100, color="blue")
        molecule.clear_selection()
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False, show_selection=False)
        surface.flush()
        data, stride = surface.get_data(), surface.get_stride()
        self.assertEqual(bytes(data[100 * stride + 400:100 * stride + 404]),
                         bytes(data[100 * stride + 360:100 * stride + 364]))
        self.assertEqual(stacked_hit(molecule, (100, 100)), ("bond", 0))

    def test_stereobond_halos_follow_the_bond_shape(self):
        for stereo, gap_y in (("wedge", 96), ("hashed", 96), ("wavy", 94)):
            with self.subTest(stereo=stereo):
                molecule = Molecule()
                a = molecule.add_atom("C", 30, 20, "red")
                molecule.add_atom_and_bond(a, "C", 30, 180, color="red")
                b = molecule.add_atom("C", 20, 100, "blue")
                c = molecule.add_atom("C", 180, 100, "blue")
                molecule.add_bond(b, c, color="blue", stereo=stereo)
                molecule.clear_selection()
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
                draw_molecule(cairo.Context(surface), 200, 200, molecule,
                              grid=False, show_selection=False)
                surface.flush()
                data, stride = surface.get_data(), surface.get_stride()

                def pixel(x, y):
                    offset = y * stride + x * 4
                    return bytes(data[offset:offset + 4])
                self.assertEqual(pixel(30, gap_y), pixel(10, 10))
                self.assertEqual(pixel(30, 106), pixel(30, 90))

    def test_stacking_controls_render_hit_testing_and_svg(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.StackingTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            molecule = window.molecule
            a = molecule.add_atom("C", 20, 50)
            molecule.add_atom_and_bond(a, "C", 180, 50)
            molecule.bonds[0].color = "blue"
            molecule.add_stroke([(100, 10), (100, 90)], "red", 8)
            molecule.clear_selection()
            window.selected_objects = {("stroke", 0)}
            window._update_ui()
            back = next(b for b in window.object_buttons if b.get_label() == "Send to Back")
            front = next(b for b in window.object_buttons if b.get_label() == "Bring to Front")

            def render():
                image = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100)
                draw_molecule(cairo.Context(image), 200, 100, molecule,
                              grid=False, show_selection=False)
                image.flush()
                offset = 50 * image.get_stride() + 100 * 4
                pixel = bytes(image.get_data()[offset:offset + 4])
                svg = io.BytesIO()
                surface = cairo.SVGSurface(svg, 200, 100)
                draw_molecule(cairo.Context(surface), 200, 100, molecule,
                              grid=False, show_selection=False)
                surface.finish()
                return pixel, svg.getvalue()

            self.assertEqual(stacked_hit(molecule, (100, 50)), ("stroke", 0))
            red_pixel, red_svg = render()
            back.emit("clicked")
            self.assertEqual(stacked_hit(molecule, (100, 50)), ("bond", 0))
            blue_pixel, blue_svg = render()
            self.assertNotEqual(red_pixel, blue_pixel)
            red = b"rgb(83.137255%, 23.921569%, 27.058824%)"
            blue = b"rgb(14.901961%, 45.098039%, 78.823529%)"
            self.assertLess(red_svg.index(blue), red_svg.index(red))
            self.assertLess(blue_svg.index(red), blue_svg.index(blue))
            window.selected_bonds = {0}
            subset = window._svg_source()
            self.assertLess(subset.strokes[0].layer, subset.bonds[0].layer)
            window.selected_bonds.clear()
            molecule.undo()
            self.assertEqual(render()[0], red_pixel)
            molecule.redo()
            self.assertEqual(render()[0], blue_pixel)
            front.emit("clicked")
            self.assertEqual(render()[0], red_pixel)
            self.assertEqual(stacked_hit(molecule, (100, 50)), ("stroke", 0))
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_stack_order_for_overlapping_objects_atoms_and_aromatic_bonds(self):
        molecule = Molecule()
        molecule.add_stroke([(0, 50), (100, 50)], "red", 5)
        molecule.add_stroke([(50, 0), (50, 100)], "blue", 5)
        window = self.make_window(tool="select", molecule=molecule)
        self.click(window, 50, 50)
        self.assertEqual(window.selected_objects, {("stroke", 1)})
        molecule.reorder_selection(set(), set(), {("stroke", 0)}, front=True)
        self.click(window, 50, 50)
        self.assertEqual(window.selected_objects, {("stroke", 0)})
        window.canvas = SimpleNamespace(queue_draw=lambda: None)
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        MoleculeWindow._drag_begin(window, gesture, 50, 50)
        MoleculeWindow._drag_end(window, gesture, 10, 0)
        self.assertEqual(molecule.strokes[0].points[0], (10, 50))
        molecule.undo()
        window.tool = "erase"
        self.click(window, 50, 50)
        self.assertEqual(len(molecule.strokes), 1)
        self.assertEqual(molecule.strokes[0].color, "blue")
        molecule.undo()
        window.tool = "select"
        atom = molecule.add_atom("O", 50, 50)
        molecule.reorder_selection({atom}, set(), set(), front=True)
        self.click(window, 50, 50)
        self.assertEqual(molecule.selected_atoms, {atom})

        ring = Molecule()
        ring.add_ring(100, 100, template="benzene")
        ring.bonds[0].color = "blue"
        ring.add_stroke([(0, 50), (190, 50)], "red", 4)
        ring.reorder_selection(set(), {0}, set(), front=True)
        svg = io.BytesIO()
        surface = cairo.SVGSurface(svg, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, ring, grid=False, show_selection=False)
        surface.finish()
        paths = [line for line in svg.getvalue().splitlines() if b"<path " in line]
        red_path = next(i for i, line in enumerate(paths) if b"83.137255%" in line)
        blue_path = next(i for i, line in enumerate(paths) if b"14.901961%" in line)
        self.assertLess(red_path, blue_path)
        self.assertIn(b'stroke-width="2"', paths[blue_path + 1])

    def test_atom_annotation_stacks_independently(self):
        molecule = Molecule()
        atom = molecule.add_atom("O", 20, 20)
        molecule.set_atom_properties(atom, 1, 0, 0, None)
        molecule.set_atom_annotation_position(atom, "charge", 100, 50)
        molecule.add_stroke([(50, 50), (150, 50)], "red", 5)
        self.assertEqual(stacked_hit(molecule, (100, 50)), ("charge", atom))
        molecule.reorder_selection(set(), set(), {("charge", atom)}, front=False)
        self.assertEqual(stacked_hit(molecule, (100, 50)), ("stroke", 0))
        molecule.undo()
        self.assertEqual(stacked_hit(molecule, (100, 50)), ("charge", atom))

    def test_invert_button_updates_selected_bond_and_controls(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.InvertTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            first = window.molecule.add_atom("C", 100, 100)
            second = window.molecule.add_atom("O", 140, 100)
            window.molecule.add_bond(first, second, stereo="wedge")
            window._select_bond(0)
            window._update_ui()
            button = next(b for b in window.object_buttons if b.get_label() == "Invert")
            self.assertTrue(button.get_sensitive())
            button.emit("clicked")
            self.assertEqual(window.molecule.bonds[0].stereo, "hashed")
            self.assertEqual(window.bond_stereo_dropdown.get_selected(), 2)
            self.assertEqual(window.selected_bonds, {0})
            self.assertAlmostEqual(window.molecule.atoms[first].x, 140)
            self.assertAlmostEqual(window.molecule.atoms[second].x, 100)
            window.molecule.undo()
            self.assertEqual(window.molecule.bonds[0].stereo, "wedge")
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_window_width_growth_goes_to_sketchpad(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.LayoutTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.realize()
            center = window.canvas.get_parent()
            body = center.get_parent()
            left = body.get_first_child()
            right = center.get_next_sibling()
            body.allocate(1200, 800, -1, None)
            initial = (left.get_width(), window.canvas.get_width(), right.get_width())
            body.allocate(1800, 800, -1, None)
            expanded = (left.get_width(), window.canvas.get_width(), right.get_width())
            self.assertEqual(expanded[0], initial[0])
            self.assertEqual(expanded[2], initial[2])
            self.assertEqual(expanded[1] - initial[1], 600)
            self.assertLess(initial[2], 350)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_scaled_molecular_glyphs_and_mirrored_text_render(self):
        class RenderRecordingContext(TextRecordingContext):
            def __init__(self, context):
                super().__init__(context)
                self.matrices = []

            def show_text(self, text):
                self.matrices.append((text, self.context.get_matrix()))
                super().show_text(text)

        molecule = Molecule()
        atom = molecule.add_atom("O", 50, 50)
        molecule.set_atom_properties(atom, 1, 0, 0, None)
        molecule.add_text("mirror", 120, 80, font_size=20)
        molecule.resize_or_flip_selection({atom}, {("text", 0)}, (100, 50),
                                          scale=2, scale_formatting=True)
        molecule.resize_or_flip_selection(set(), {("text", 0)}, (120, 80),
                                          flip="horizontal")
        context = RenderRecordingContext(
            cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 400, 300))
        )
        draw_molecule(context, 400, 300, molecule, grid=False, show_selection=False)
        self.assertTrue(any("O" in text and size == 30 for text, size, _ in context.text_runs))
        self.assertTrue(any(text == "+" and matrix.xx == 2 for text, matrix in context.matrices))
        self.assertTrue(any(text == "mirror" and matrix.xx == -1 for text, matrix in context.matrices))

    def test_object_controls_and_dialogs_transform_selected_items(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.ObjectTransformTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            molecule = window.molecule
            a = molecule.add_atom("C", 100, 100)
            b = molecule.add_atom_and_bond(a, "O", 140, 100)
            molecule.add_atom("N", 220, 100)
            molecule.clear_selection()
            window._update_ui()
            self.assertTrue(all(not button.get_sensitive() for button in window.object_buttons))
            window.selected_bonds = {0}
            window._update_ui()
            self.assertTrue(all(button.get_sensitive() for button in window.object_buttons))
            window.object_buttons[0].emit("clicked")
            self.assertEqual((molecule.atoms[a].x, molecule.atoms[b].x), (140, 100))
            self.assertEqual(molecule.atoms[2].x, 220)
            window.object_buttons[2].emit("clicked")
            self.assertAlmostEqual(molecule.atoms[a].x, 100)
            self.assertAlmostEqual(molecule.atoms[b].x, 140)
            window.object_buttons[3].emit("clicked")
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            spin = content.get_first_child().get_next_sibling()
            checkbox = spin.get_next_sibling()
            self.assertFalse(checkbox.get_active())
            spin.set_value(200)
            checkbox.set_active(True)
            content.get_last_child().get_last_child().emit("clicked")
            self.assertAlmostEqual(molecule.atoms[a].x, 80)
            self.assertAlmostEqual(molecule.atoms[b].x, 160)
            self.assertEqual(molecule.atoms[a].label_scale, 2)
            self.assertAlmostEqual(molecule.bonds[0].width, 4.8)
            window.object_buttons[4].emit("clicked")
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            spin = content.get_first_child().get_next_sibling()
            spin.set_value(90)
            spin.get_next_sibling().set_selected(1)
            content.get_last_child().get_last_child().emit("clicked")
            self.assertAlmostEqual(molecule.atoms[a].y, 140)
            self.assertAlmostEqual(molecule.atoms[b].y, 60)
            self.assertEqual(molecule.atoms[2].x, 220)
            molecule.undo()
            self.assertAlmostEqual(molecule.atoms[a].x, 80)
            self.assertAlmostEqual(molecule.atoms[b].x, 160)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_text_scripts_render_at_distinct_baselines(self):
        molecule = Molecule()
        molecule.add_text("H2O α+", 10, 50, 20, script_spans=(
            (1, 2, "subscript"), (5, 6, "superscript"),
        ))
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100)
        context = TextRecordingContext(cairo.Context(surface))
        draw_molecule(context, 200, 100, molecule, grid=False)
        runs = [(text, size, position[1]) for text, size, position in context.text_runs]
        self.assertIn(("H", 20, 0), runs)
        self.assertIn(("2", 14, 5), runs)
        self.assertIn(("+", 14, -8.4), runs)
        self.assertTrue(any("α" in text for text, _, _ in runs))
        svg = io.BytesIO()
        surface = cairo.SVGSurface(svg, 200, 100)
        draw_molecule(cairo.Context(surface), 200, 100, molecule, grid=False)
        surface.finish()
        self.assertIn(b"<svg", svg.getvalue())

    def test_text_dialog_scripts_and_greek_round_trip(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.TextTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window._show_text_dialog((10, 20))
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            entry = content.get_first_child().get_child()
            buffer = entry.get_buffer()
            buffer.set_text("H2O ")
            buffer.select_range(buffer.get_iter_at_offset(1), buffer.get_iter_at_offset(2))
            script_row = content.get_first_child().get_next_sibling().get_next_sibling()
            subscript = script_row.get_first_child().get_next_sibling().get_next_sibling()
            subscript.emit("clicked")
            buffer.place_cursor(buffer.get_end_iter())
            greek_button = script_row.get_last_child()
            gamma = greek_button.get_popover().get_child().get_child_at(2, 0)
            gamma.emit("clicked")
            buffer.select_range(buffer.get_iter_at_offset(4), buffer.get_iter_at_offset(5))
            script_row.get_first_child().get_next_sibling().emit("clicked")
            buttons = content.get_last_child()
            buttons.get_last_child().emit("clicked")
            self.assertEqual(window.molecule.texts[0].text, "H2O γ")
            self.assertEqual(window.molecule.texts[0].script_spans,
                             ((1, 2, "subscript"), (4, 5, "superscript")))

            window._show_text_dialog((10, 20), 0)
            windows = Gtk.Window.get_toplevels()
            dialog = next(windows.get_item(i) for i in range(windows.get_n_items())
                          if windows.get_item(i).get_transient_for() is window)
            content = dialog.get_content()
            buffer = content.get_first_child().get_child().get_buffer()
            self.assertTrue(buffer.get_iter_at_offset(1).has_tag(
                buffer.get_tag_table().lookup("subscript")))
            self.assertTrue(buffer.get_iter_at_offset(4).has_tag(
                buffer.get_tag_table().lookup("superscript")))
            buffer.select_range(buffer.get_iter_at_offset(1), buffer.get_iter_at_offset(2))
            script_row = content.get_first_child().get_next_sibling().get_next_sibling()
            normal = script_row.get_first_child().get_next_sibling().get_next_sibling().get_next_sibling()
            normal.emit("clicked")
            content.get_last_child().get_last_child().emit("clicked")
            self.assertEqual(window.molecule.texts[0].script_spans,
                             ((4, 5, "superscript"),))
            window.molecule.undo()
            self.assertEqual(window.molecule.texts[0].script_spans,
                             ((1, 2, "subscript"), (4, 5, "superscript")))
        finally:
            window.destroy()
            app.quit()

    def test_ctrl_v_pastes_smiles_and_inchi_text_and_reports_bad_text(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        if type(Gdk.Display.get_default()).__name__ == "GdkWaylandDisplay":
            self.skipTest("Wayland clipboard access requires a focused window")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.TextPasteTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        window.set_default_size(900, 700)
        window.present()
        context = GLib.MainContext.default()

        def paste(text):
            value = GObject.Value(str, text)
            window.get_clipboard().set_content(Gdk.ContentProvider.new_for_value(value))
            window.status_text.set_text("")
            self.assertTrue(window._key_pressed(
                None, Gdk.KEY_v, 0, Gdk.ModifierType.CONTROL_MASK))
            deadline = time.monotonic() + 20
            while (not window.status_text.get_text().startswith(("Pasted", "Cannot paste"))
                   and time.monotonic() < deadline):
                context.iteration(False)
                time.sleep(0.001)
            return window.status_text.get_text()

        try:
            while window.canvas.get_width() == 0:
                context.iteration(True)
            self.assertEqual(paste("OC(C)C  isopropanol"), "Pasted SMILES structure")
            self.assertEqual(analyze_molecule(window.molecule).formula, "C3H8O")
            window.tool_buttons["bond"].set_active(True)
            self.assertEqual(paste("CC"), "Pasted SMILES structure")
            self.assertEqual(window.tool, "select")
            self.assertEqual(window.molecule.selected_atoms, {4, 5})
            self.assertEqual(window.selected_bonds, {3})
            if shutil.which("obabel") or getattr(inchi, "INCHI_AVAILABLE", False):
                self.assertEqual(paste("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"),
                                 "Pasted InChI structure")
                self.assertEqual(analyze_molecule(window.molecule).formula, "C7H20O2")
            self.assertEqual(paste("C/C=C\\C"), "Pasted SMILES structure")
            self.assertIn("C/C=C\\C", canonical_smiles(window.molecule).split("."))
            atoms = len(window.molecule.atoms)
            status = paste("not a molecule")
            self.assertTrue(status.startswith("Cannot paste:"), status)
            self.assertIn("SMILES or InChI", status)
            self.assertEqual(len(window.molecule.atoms), atoms)
            window._history_action("undo")
            self.assertLess(len(window.molecule.atoms), atoms)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()
            app.quit()

    def test_ctrl_a_selects_every_item_and_switches_to_select(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.SelectAllTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            molecule = window.molecule
            self.assertTrue(window._key_pressed(
                None, Gdk.KEY_a, 0, Gdk.ModifierType.CONTROL_MASK))
            self.assertEqual(window.status_text.get_text(), "The sketchpad is empty")
            molecule.add_ring(100, 100, template="benzene")
            molecule.add_text("note", 300, 40)
            molecule.add_arrow(300, 100, 400, 100, "reaction")
            molecule.add_orbital("p", 300, 200)
            molecule.add_bracket(20, 20, 180, 180)
            molecule.add_stroke([(10, 300), (60, 320), (90, 300)])
            window.tool_buttons["bond"].set_active(True)
            self.assertTrue(window._key_pressed(
                None, Gdk.KEY_a, 0, Gdk.ModifierType.CONTROL_MASK))
            self.assertEqual(window.tool, "select")
            self.assertEqual(molecule.selected_atoms, set(range(6)))
            self.assertEqual(window.selected_bonds, set(range(6)))
            self.assertEqual(window.selected_objects, {
                ("text", 0), ("arrow", 0), ("orbital", 0), ("bracket", 0), ("stroke", 0)})
            self.assertEqual(window.status_text.get_text(), "Selected all (17 items)")
            self.assertTrue(window._key_pressed(None, Gdk.KEY_Delete, 0, 0))
            self.assertEqual((len(molecule.atoms), len(molecule.texts), len(molecule.arrows),
                              len(molecule.orbitals), len(molecule.brackets),
                              len(molecule.strokes)), (0, 0, 0, 0, 0, 0))
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()
            app.quit()

    def test_system_clipboard_pastes_across_windows_and_offsets_repeats(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        if type(Gdk.Display.get_default()).__name__ == "GdkWaylandDisplay":
            self.skipTest("Wayland clipboard access requires a focused window")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.ClipboardTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        source = MoleculeWindow(app)
        target = MoleculeWindow(app)
        try:
            source.molecule.add_ring(100, 100, template="benzene")
            source.molecule.select_atoms({0})
            source._update_ui()
            source.set_focus(source.charge_spin)
            self.assertFalse(source._key_pressed(
                None, Gdk.KEY_c, 0, Gdk.ModifierType.CONTROL_MASK))
            source.set_focus(None)
            source.molecule.select_atoms(set(range(6)))
            self.assertTrue(source._key_pressed(
                None, Gdk.KEY_c, 0, Gdk.ModifierType.CONTROL_MASK))
            self.assertEqual(source.status_text.get_text(), "Selection copied")
            context = GLib.MainContext.default()
            for expected in (6, 12):
                self.assertTrue(target._key_pressed(
                    None, Gdk.KEY_v, 0, Gdk.ModifierType.CONTROL_MASK))
                deadline = time.monotonic() + 5
                while len(target.molecule.atoms) < expected and time.monotonic() < deadline:
                    context.iteration(False)
                    time.sleep(0.001)
                self.assertEqual(len(target.molecule.atoms), expected, target.status_text.get_text())
                self.assertEqual(target.tool, "select")
                self.assertEqual(target.molecule.selected_atoms, set(range(expected - 6, expected)))
                self.assertEqual(len(target.selected_bonds), 6)
            self.assertEqual(len(target.molecule.aromatic_cycles), 2)
            self.assertAlmostEqual(target.molecule.atoms[6].x - target.molecule.atoms[0].x, 24)
            target._history_action("undo")
            self.assertEqual(len(target.molecule.atoms), 6)
            target._history_action("redo")
            self.assertEqual(len(target.molecule.atoms), 12)

            source.molecule.atoms[0].formal_charge = -1
            source.molecule.select_atoms(set())
            source.selected_objects = {("charge", 0)}
            source._copy_selection()
            target.molecule.select_atoms(set())
            target._paste_selection()
            deadline = time.monotonic() + 5
            while not target.status_text.get_text().startswith("Cannot paste:") and time.monotonic() < deadline:
                context.iteration(False)
                time.sleep(0.001)
            self.assertIn("target atom", target.status_text.get_text())
            self.assertEqual(len(target.molecule.atoms), 12)
            target.molecule.select_atoms({0})
            target._paste_selection()
            deadline = time.monotonic() + 5
            while target.molecule.atoms[0].formal_charge == 0 and time.monotonic() < deadline:
                context.iteration(False)
                time.sleep(0.001)
            self.assertEqual(target.molecule.atoms[0].formal_charge, -1,
                             target.status_text.get_text())
        finally:
            source.destroy()
            target.destroy()
            app.quit()

    def make_window(self, **overrides):
        values = {
            "atom_label_buffer": "",
            "tool": "bond",
            "selection_mode": "rectangle",
            "molecule": Molecule(),
            "bond_start": None,
            "bond_order": 1,
            "bond_stereo": "plain",
            "standard_bond_placement": True,
            "atom_modifier": "positive",
            "active_color": "black",
            "selected_orbital": None,
            "selected_arrow": None,
            "selected_objects": set(),
            "selected_bond": None,
            "selected_bonds": set(),
            "rotation_drag": None,
            "rotation_drag_angle": 0.0,
            "rotation_3d_drag": None,
            "drag_objects": set(),
            "drag_state": None,
            "drag_origin": None,
            "drag_atom_positions": {},
            "drag_annotation": None,
            "drag_annotation_position": None,
            "drag_orbital": None,
            "drag_orbital_mode": None,
            "drag_orbital_geometry": None,
            "drag_orbital_pointer": None,
            "selection_origin": None,
            "selection_current": None,
            "selection_points": [],
            "arrow_origin": None,
            "arrow_preview": None,
            "bond_drag_origin": None,
            "bond_drag_preview": None,
            "shape_origin": None,
            "text_box_origin": None,
            "text_box_preview": None,
            "bond_partial": False,
            "zoom": 1.0,
            "shape_preview": None,
            "pen_points": [],
            "pen_preview": None,
            "ring_preview": None,
            "ring_template": "benzene",
            "cp_metal": "Fe",
            "zoom": 1.0,
            "_point": lambda x, y: (x, y),
            "_update_ui": lambda: None,
            "status_text": SimpleNamespace(set_text=lambda _text: None),
        }
        values.update(overrides)
        window = SimpleNamespace(**values)
        window._draw_bond_between = MethodType(
            MoleculeWindow._draw_bond_between, window
        )
        window._bond_endpoint = MethodType(
            MoleculeWindow._bond_endpoint, window
        )
        window._select_bond = MethodType(MoleculeWindow._select_bond, window)
        window._sync_selected_bond_controls = MethodType(
            MoleculeWindow._sync_selected_bond_controls, window
        )
        window._drag_update = MethodType(MoleculeWindow._drag_update, window)
        window._bond_length_locked_offset = MethodType(
            MoleculeWindow._bond_length_locked_offset, window
        )
        return window

    def click(self, window, x, y, modifiers=0):
        gesture = SimpleNamespace(get_current_event_state=lambda: modifiers)
        MoleculeWindow._canvas_clicked(window, gesture, 1, x, y)

    def test_draw_panel_3d_rotate_selects_then_rotates_interactively(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            button = window.rotate_button
            self.assertIsInstance(button.get_parent(), Gtk.Grid)
            self.assertTrue(button.get_sensitive())
            molecule = window.molecule
            first = molecule.add_atom("C", 100, 100)
            second = molecule.add_atom("C", 160, 100)
            third = molecule.add_atom("O", 130, 150)
            outside = molecule.add_atom("N", 240, 150)
            molecule.add_bond(first, second)
            molecule.add_bond(second, third)
            molecule.add_bond(third, outside)
            molecule.select_atoms({outside})
            window._update_ui()
            window.realize()
            button.emit("clicked")
            self.assertTrue(button.get_active())
            self.assertEqual(window.tool, "rotate-3d")
            self.assertEqual(molecule.selected_atoms, set())
            gesture = SimpleNamespace(get_current_event_state=lambda: 0)
            window._canvas_clicked(gesture, 1, 180, 170)
            window._drag_begin(gesture, 180, 170)
            window._drag_update(gesture, -100, -90)
            window._drag_end(gesture, -100, -90)
            self.assertEqual(molecule.selected_atoms, {first, second, third})
            self.assertEqual(window.selected_bonds, {0, 1})

            before = molecule.snapshot()
            center = tuple(sum(getattr(molecule.atoms[i], axis) for i in (first, second, third)) / 3
                           for axis in ("x", "y", "z"))
            distances = [
                sum((getattr(molecule.atoms[a], axis) - getattr(molecule.atoms[b], axis)) ** 2
                    for axis in ("x", "y", "z")) ** 0.5
                for a, b in ((first, second), (second, third), (first, third))
            ]
            window._canvas_clicked(gesture, 1, 100, 100)
            window._drag_begin(gesture, 100, 100)
            window._drag_update(gesture, 15, 20)
            self.assertTrue(any(abs(molecule.atoms[i].z) > 1 for i in (first, second, third)))
            window._drag_end(gesture, 30, 40)
            after = molecule.snapshot()
            self.assertNotEqual(after, before)
            self.assertEqual(molecule.atoms[outside], before[0][outside])
            self.assertEqual(molecule.selected_atoms, {first, second, third})
            for axis, expected in zip(("x", "y", "z"), center):
                self.assertAlmostEqual(sum(getattr(molecule.atoms[i], axis)
                                           for i in (first, second, third)) / 3, expected)
            for (a, b), expected in zip(((first, second), (second, third), (first, third)), distances):
                actual = sum((getattr(molecule.atoms[a], axis) - getattr(molecule.atoms[b], axis)) ** 2
                             for axis in ("x", "y", "z")) ** 0.5
                self.assertAlmostEqual(actual, expected)
            self.assertTrue(molecule.undo())
            self.assertEqual(molecule.snapshot(), before)
            self.assertTrue(molecule.redo())
            self.assertEqual(molecule.snapshot(), after)

            atom = molecule.atoms[first]
            window._drag_begin(gesture, atom.x, atom.y)
            window._drag_update(gesture, 45, 0)
            self.assertNotEqual(molecule.snapshot(), after)
            self.assertTrue(window._key_pressed(None, Gdk.KEY_Escape, 0, 0))
            self.assertEqual(molecule.snapshot(), after)
            self.assertEqual(window.tool, "rotate-3d")
            atom = molecule.atoms[first]
            window._drag_begin(gesture, atom.x, atom.y)
            window._drag_update(gesture, 20, 20)
            window.tool_buttons["bond"].set_active(True)
            self.assertEqual(molecule.snapshot(), after)
            self.assertEqual(window.tool, "bond")
            button.set_active(True)
            self.assertEqual(molecule.selected_atoms, set())
            self.assertTrue(window._key_pressed(None, Gdk.KEY_Escape, 0, 0))
            self.assertEqual(window.tool, "select")
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_3d_rotation_uses_screen_motion_at_zoom_and_supports_reselection(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 20, 20)
        second = molecule.add_atom("C", 120, 20)
        outside = molecule.add_atom("N", 200, 20)
        molecule.add_bond(first, second)
        molecule.add_bond(second, outside)
        molecule.select_atoms(set())
        window = self.make_window(
            tool="rotate-3d", selection_mode="freeform", molecule=molecule, zoom=2,
            _point=lambda x, y: (x / 2, y / 2),
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        MoleculeWindow._drag_begin(window, gesture, 0, 0)
        MoleculeWindow._drag_update(window, gesture, 300, 100)
        MoleculeWindow._drag_end(window, gesture, 300, 100)
        self.assertEqual(molecule.selected_atoms, {first, second})
        self.assertEqual(window.selected_bonds, {0})

        before = molecule.snapshot()
        MoleculeWindow._drag_begin(window, gesture, 140, 40)
        MoleculeWindow._drag_end(window, gesture, 150, 0)
        self.assertAlmostEqual(molecule.atoms[first].x, 70)
        self.assertAlmostEqual(molecule.atoms[second].x, 70)
        self.assertAlmostEqual(molecule.atoms[first].z, 50)
        self.assertAlmostEqual(molecule.atoms[second].z, -50)
        self.assertEqual(molecule.atoms[outside], before[0][outside])
        after = molecule.snapshot()
        history_index = molecule._history_index
        MoleculeWindow._drag_begin(window, gesture, 140, 40)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        self.assertEqual(molecule.snapshot(), after)
        self.assertEqual(molecule._history_index, history_index)

        MoleculeWindow._drag_begin(window, gesture, 350, 0)
        MoleculeWindow._drag_end(window, gesture, 100, 100)
        self.assertEqual(molecule.selected_atoms, {outside})
        self.assertEqual(window.selected_bonds, set())

    def test_3d_drag_composes_rotations_about_screen_axes_when_direction_changes(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "O", 150, 100)
        selected = {first, second}
        molecule.select_atoms(selected)
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={0},
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        MoleculeWindow._drag_begin(window, gesture, 100, 100)
        MoleculeWindow._drag_update(window, gesture, 150, 0)
        MoleculeWindow._drag_end(window, gesture, 150, 150)
        self.assertAlmostEqual(molecule.atoms[first].x, 125)
        self.assertAlmostEqual(molecule.atoms[first].y, 75)
        self.assertAlmostEqual(molecule.atoms[first].z, 0)
        self.assertAlmostEqual(molecule.atoms[second].y, 125)

    def test_3d_lasso_selection_rotates_only_enclosed_atoms(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 50, 50)
        second = molecule.add_atom_and_bond(first, "O", 90, 50)
        outside = molecule.add_atom_and_bond(second, "N", 120, 80)
        molecule.select_atoms(set())
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, rotation_selection_mode="freeform",
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        MoleculeWindow._drag_begin(window, gesture, 25, 25)
        for offset in ((80, 0), (80, 45), (0, 45), (0, 0)):
            MoleculeWindow._drag_update(window, gesture, *offset)
        self.assertGreaterEqual(len(window.selection_points), 4)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        self.assertEqual(molecule.selected_atoms, {first, second})
        self.assertEqual(window.selected_bonds, {0})
        self.assertEqual(window.selection_points, [])
        before = molecule.snapshot()
        MoleculeWindow._drag_begin(window, gesture, 50, 50)
        MoleculeWindow._drag_end(window, gesture, 45, 0)
        self.assertNotEqual(molecule.atoms[first], before[0][first])
        self.assertEqual(molecule.atoms[outside], before[0][outside])
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

    def test_3d_rotate_double_click_menu_and_session_restore(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.RotateLassoTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.present()
            gesture = SimpleNamespace(set_state=lambda _state: None)
            window._tool_button_double_clicked(gesture, 2, 0, 0, "rotate-3d")
            self.assertEqual(window.tool, "rotate-3d")
            self.assertTrue(window.rotation_selection_mode_popover.get_visible())
            window.rotation_selection_buttons["freeform"].emit("clicked")
            self.assertEqual(window.rotation_selection_mode, "freeform")
            self.assertEqual(window.selection_mode, "rectangle")
            self.assertIn("lasso", window.status_text.get_text().lower())
            from session_file import decode_session, encode_session
            data = encode_session(window._capture_session())
            import json
            legacy = json.loads(data)
            del legacy["session"]["settings"]["rotation_selection_mode"]
            self.assertEqual(decode_session(json.dumps(legacy).encode())
                             .settings.rotation_selection_mode, "rectangle")
            window.rotation_selection_buttons["rectangle"].emit("clicked")
            self.assertEqual(window.rotation_selection_mode, "rectangle")
            window._restore_session(decode_session(data))
            self.assertEqual(window.rotation_selection_mode, "freeform")
            self.assertTrue(window.rotation_selection_buttons["freeform"].get_active())
            self.assertEqual(window.selection_mode, "rectangle")
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_shift_constrains_3d_rotation_to_dominant_drag_direction(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom("C", 180, 100)
        third = molecule.add_atom("O", 100, 160)
        molecule.add_bond(first, second)
        molecule.add_bond(first, third)
        selected = {first, second, third}
        molecule.rotate_atoms(selected, "x", 30)
        molecule.select_atoms(selected)
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={0, 1},
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        state = SimpleNamespace(modifiers=Gdk.ModifierType.SHIFT_MASK)
        gesture = SimpleNamespace(get_current_event_state=lambda: state.modifiers)
        before = molecule.snapshot()
        original = before[0]
        center = tuple(sum(getattr(original[i], axis) for i in selected) / len(selected)
                       for axis in ("x", "y", "z"))
        MoleculeWindow._drag_begin(window, gesture, original[first].x, original[first].y)

        MoleculeWindow._drag_update(window, gesture, 60, 35)
        for i in selected:
            x, z = original[i].x - center[0], original[i].z - center[2]
            angle = pi / 5
            self.assertAlmostEqual(molecule.atoms[i].x, center[0] + x * cos(angle) + z * sin(angle))
            self.assertAlmostEqual(molecule.atoms[i].y, original[i].y)
            self.assertAlmostEqual(molecule.atoms[i].z, center[2] - x * sin(angle) + z * cos(angle))
        constrained = molecule.snapshot()
        MoleculeWindow._drag_update(window, gesture, 60, 100)
        self.assertEqual(molecule.snapshot(), constrained)

        state.modifiers = 0
        MoleculeWindow._drag_update(window, gesture, 60, 100)
        self.assertEqual(molecule.snapshot(), constrained)
        state.modifiers = Gdk.ModifierType.SHIFT_MASK
        MoleculeWindow._drag_update(window, gesture, 60, 100)
        self.assertEqual(molecule.snapshot(), constrained)
        MoleculeWindow._drag_update(window, gesture, 70, 60)
        for i in selected:
            atom = constrained[0][i]
            y, z = atom.y - center[1], atom.z - center[2]
            angle = -24 * pi / 180
            self.assertAlmostEqual(molecule.atoms[i].x, atom.x)
            self.assertAlmostEqual(molecule.atoms[i].y, center[1] + y * cos(angle) - z * sin(angle))
            self.assertAlmostEqual(molecule.atoms[i].z, center[2] + y * sin(angle) + z * cos(angle))
        MoleculeWindow._drag_end(window, gesture, 70, 60)
        after = molecule.snapshot()
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(molecule.redo())
        self.assertEqual(molecule.snapshot(), after)

    def test_shift_3d_rotation_uses_single_attachment_bond_as_axis(self):
        molecule = Molecule()
        fixed = molecule.add_atom("C", 60, 100)
        anchor = molecule.add_atom_and_bond(fixed, "C", 100, 100)
        branch = molecule.add_atom_and_bond(anchor, "O", 100, 150)
        other = molecule.add_atom_and_bond(fixed, "N", 20, 100)
        molecule.select_atoms({anchor, branch})
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={1}, zoom=2,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        state = SimpleNamespace(modifiers=Gdk.ModifierType.SHIFT_MASK)
        gesture = SimpleNamespace(get_current_event_state=lambda: state.modifiers)
        before = molecule.snapshot()
        MoleculeWindow._drag_begin(window, gesture, 100, 150)
        MoleculeWindow._drag_update(window, gesture, 150, 12)
        self.assertAlmostEqual(molecule.atoms[branch].x, 100)
        self.assertAlmostEqual(molecule.atoms[branch].y, 100)
        self.assertAlmostEqual(molecule.atoms[branch].z, 50)
        self.assertEqual(molecule.atoms[anchor], before[0][anchor])
        self.assertEqual(molecule.atoms[fixed], before[0][fixed])
        self.assertEqual(molecule.atoms[other], before[0][other])
        state.modifiers = 0
        MoleculeWindow._drag_end(window, gesture, 150, 12)
        after = molecule.snapshot()
        self.assertAlmostEqual(molecule.atoms[branch].z, 50)
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(molecule.redo())
        self.assertEqual(molecule.snapshot(), after)

        MoleculeWindow._drag_begin(window, gesture, molecule.atoms[branch].x, molecule.atoms[branch].y)
        MoleculeWindow._drag_update(window, gesture, 45, 0)
        self.assertNotEqual(molecule.snapshot(), after)
        MoleculeWindow._cancel_3d_rotation(window)
        self.assertEqual(molecule.snapshot(), after)

    def test_shift_torsion_preserves_nonplanar_bond_and_fragment_geometry(self):
        molecule = Molecule()
        fixed = molecule.add_atom("C", 70, 60)
        anchor = molecule.add_atom_and_bond(fixed, "C", 100, 100)
        branch = molecule.add_atom_and_bond(anchor, "C", 130, 120)
        tip = molecule.add_atom_and_bond(branch, "O", 160, 90)
        molecule.atoms[fixed].z = 10
        molecule.atoms[anchor].z = 60
        molecule.atoms[branch].z = -25
        molecule.atoms[tip].z = 30
        molecule.select_atoms({anchor, branch, tip})
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={1, 2},
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK)
        before = molecule.snapshot()
        xyz = lambda atom: (atom.x, atom.y, atom.z)
        pairs = ((fixed, anchor), (anchor, branch), (branch, tip), (anchor, tip))
        lengths = [sum((a - b) ** 2 for a, b in zip(xyz(before[0][i]), xyz(before[0][j]))) ** 0.5
                   for i, j in pairs]
        MoleculeWindow._drag_begin(window, gesture, 130, 120)
        MoleculeWindow._drag_end(window, gesture, 10, -70)
        self.assertEqual(molecule.atoms[fixed], before[0][fixed])
        for actual, expected in zip(xyz(molecule.atoms[anchor]), xyz(before[0][anchor])):
            self.assertAlmostEqual(actual, expected)
        self.assertNotEqual(xyz(molecule.atoms[branch]), xyz(before[0][branch]))
        for (i, j), length in zip(pairs, lengths):
            self.assertAlmostEqual(sum((a - b) ** 2 for a, b in
                                       zip(xyz(molecule.atoms[i]), xyz(molecule.atoms[j]))) ** 0.5,
                                   length)

    def test_shift_multiple_attachments_retains_existing_constraint(self):
        molecule = Molecule()
        left = molecule.add_atom("C", 20, 100)
        first = molecule.add_atom_and_bond(left, "C", 100, 100)
        second = molecule.add_atom_and_bond(first, "C", 150, 100)
        molecule.add_atom_and_bond(second, "C", 200, 100)
        molecule.select_atoms({first, second})
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={1},
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK)
        before = molecule.snapshot()
        expected = Molecule()
        expected._restore(before)
        expected.transform_atoms_3d(before[0], {first, second}, 0, pi / 5)
        MoleculeWindow._drag_begin(window, gesture, 100, 100)
        MoleculeWindow._drag_end(window, gesture, 60, 20)
        self.assertEqual(molecule.atoms, expected.atoms)

    def test_shift_zero_length_attachment_reports_error_without_editing(self):
        molecule = Molecule()
        fixed = molecule.add_atom("C", 100, 100)
        anchor = molecule.add_atom_and_bond(fixed, "C", 100, 100)
        branch = molecule.add_atom_and_bond(anchor, "O", 140, 150)
        molecule.select_atoms({anchor, branch})
        messages = []
        window = self.make_window(
            tool="rotate-3d", molecule=molecule, selected_bonds={1},
            canvas=SimpleNamespace(queue_draw=lambda: None),
            status_text=SimpleNamespace(set_text=messages.append),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK)
        before = molecule.snapshot()
        MoleculeWindow._drag_begin(window, gesture, 140, 150)
        MoleculeWindow._drag_update(window, gesture, 30, 20)
        MoleculeWindow._drag_end(window, gesture, 30, 20)
        self.assertEqual(molecule.snapshot(), before)
        self.assertIn("zero-length", messages[-1])

    def test_text_tool_edits_atom_labels_and_resolves_ambiguous_names(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.LabelTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.realize()
            molecule = window.molecule
            first = molecule.add_atom("C", 100, 100)
            second = molecule.add_atom("C", 142, 100)
            molecule.add_bond(first, second)
            molecule.select_atoms({second}, second)
            window._update_ui()
            window.tool_buttons["text"].set_active(True)
            popover = window.atom_label_popover
            self.assertTrue(popover.get_visible())
            entry = popover.get_child().get_first_child()
            choices = entry.get_next_sibling()
            apply = choices.get_next_sibling()
            entry.set_text("iPr")
            entry.emit("activate")
            self.assertEqual(canonical_smiles(molecule), "CC(C)C")
            self.assertEqual(window.analysis_formula.get_text(), "C3H7")
            self.assertTrue(molecule.undo())
            self.assertEqual(molecule.atoms[second].symbol, "C")
            self.assertTrue(molecule.redo())
            self.assertEqual(molecule.atoms[second].symbol, "iPr")

            for kind in ("element", "group"):
                window._show_atom_label_editor(second)
                popover = window.atom_label_popover
                entry = popover.get_child().get_first_child()
                choices = entry.get_next_sibling()
                entry.set_text("Ac")
                choices.get_next_sibling().emit("clicked")
                self.assertTrue(choices.get_visible())
                (choices.get_first_child() if kind == "element"
                 else choices.get_last_child()).emit("clicked")
                self.assertEqual(molecule.atoms[second].label_kind, kind)

            window._show_atom_label_editor(second)
            popover = window.atom_label_popover
            entry = popover.get_child().get_first_child()
            entry.set_text("Xyz")
            entry.emit("activate")
            self.assertEqual(molecule.atoms[second].label_kind, "undefined")
            self.assertIn("Unknown atom label", window.analysis_elements.get_text())

            window.tool_buttons["select"].set_active(True)
            molecule.select_atoms({second}, second)
            window._queue_typed_atom_label("A")
            window._queue_typed_atom_label("c")
            popover = window.atom_label_popover
            choices = popover.get_child().get_first_child().get_next_sibling()
            self.assertTrue(choices.get_visible())
            choices.get_first_child().emit("clicked")
            self.assertEqual(molecule.atoms[second].symbol, "Ac")
            self.assertEqual(molecule.atoms[second].label_kind, "element")
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_text_tool_routes_atom_clicks_and_free_text_separately(self):
        calls = []
        molecule = Molecule()
        molecule.add_atom("C", 100, 100)
        window = self.make_window(
            tool="text", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
            _show_atom_label_editor=lambda index: calls.append(("atom", index)),
            _show_text_dialog=lambda point, note=None, box=None: calls.append(("text", point, box)),
        )
        self.click(window, 100, 100)
        self.click(window, 200, 200)
        self.assertEqual(calls, [("atom", 0)])

        gesture = SimpleNamespace()
        MoleculeWindow._drag_begin(window, gesture, 200, 200)
        MoleculeWindow._drag_end(window, gesture, 120, 60)
        self.assertEqual(calls[-1], ("text", (200, 200), (200, 200, 120)))

    def test_undefined_label_draws_red_dashes_and_group_digits_are_subscripted(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 50, 50)
        second = molecule.add_atom("C", 110, 50)
        molecule.add_bond(first, second)
        molecule.set_atom_label(first, "Xyz", "undefined")
        molecule.set_atom_label(second, "CO2Me", "group")
        context = TextRecordingContext(
            cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100))
        )
        draw_molecule(context, 200, 100, molecule, grid=False)
        red_dashes = [
            color for dashes, color in context.dashes if dashes == (3, 2)
        ]
        self.assertEqual(len(red_dashes), 1)
        self.assertGreater(red_dashes[0][0], red_dashes[0][1] * 3)
        self.assertIn(("2", 10), [(text, size) for text, size, _ in context.text_runs])

    def test_condensed_formula_label_is_not_flagged_and_digits_are_subscripted(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 50, 50)
        second = molecule.add_atom("C", 110, 50)
        molecule.add_bond(first, second)
        # Older sessions stored condensed formulas as undefined labels.
        molecule.set_atom_label(second, "P(i-Pr)2", "undefined")
        context = TextRecordingContext(
            cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100))
        )
        draw_molecule(context, 200, 100, molecule, grid=False)
        self.assertNotIn((3, 2), [dashes for dashes, _ in context.dashes])
        runs = [(text, size) for text, size, _ in context.text_runs]
        self.assertIn(("P(i-Pr)", 15), runs)
        self.assertIn(("2", 10), runs)

    def test_completed_bond_clears_selection_and_next_click_sets_new_start(self):
        window = self.make_window()

        self.click(window, 0, 0)
        self.assertEqual(window.bond_start, 0)
        self.assertEqual(window.molecule.selected_atoms, set())

        self.click(window, 50, 0)
        self.assertIsNone(window.bond_start)
        self.assertEqual(window.molecule.selected_atoms, set())
        self.assertEqual(len(window.molecule.bonds), 1)

        self.click(window, 50, 0)
        self.assertEqual(window.bond_start, 1)
        self.assertEqual(window.molecule.selected_atoms, set())
        self.assertEqual(len(window.molecule.bonds), 1)

        self.click(window, 50, 50)
        self.assertIsNone(window.bond_start)
        self.assertEqual(window.molecule.bonds[-1].first, 1)
        self.assertEqual(window.molecule.bonds[-1].second, 2)
        self.assertEqual(window.molecule.selected_atoms, set())
        window.molecule.undo()
        self.assertEqual(window.molecule.selected_atoms, set())
        window.molecule.redo()
        self.assertEqual(window.molecule.selected_atoms, set())

    def test_molecule_input_appends_as_one_undoable_action(self):
        molecule = Molecule()
        molecule.add_atom("O", 20, 50)
        structure = molecule_from_input("c1ccccc1", "smiles")
        window = self.make_window(
            molecule=molecule,
            canvas=SimpleNamespace(get_width=lambda: 400, get_height=lambda: 300),
            bond_start=0,
        )

        MoleculeWindow._insert_input_structure(window, structure)

        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 6))
        self.assertGreater(min(atom.x for atom in molecule.atoms[1:]), 20)
        self.assertEqual(set(molecule.aromatic_cycles[0].atom_indices), set(range(1, 7)))
        self.assertIsNone(window.bond_start)
        molecule.undo()
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (1, 0))
        molecule.redo()
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 6))

    def test_molecule_input_finds_visible_space_or_places_offscreen(self):
        molecule = Molecule()
        molecule.add_atom("O", 370, 75)
        structure = molecule_from_input("CCO", "smiles")
        window = self.make_window(
            molecule=molecule,
            canvas=SimpleNamespace(get_width=lambda: 400, get_height=lambda: 150),
        )

        self.assertTrue(MoleculeWindow._insert_input_structure(window, structure))
        self.assertLess(max(atom.x for atom in molecule.atoms[1:]), 370)
        self.assertGreater(min(atom.x for atom in molecule.atoms[1:]), 0)

        small_window = self.make_window(
            molecule=molecule,
            canvas=SimpleNamespace(get_width=lambda: 40, get_height=lambda: 40),
        )
        molecule.add_text("note", 900, 20)
        count = len(molecule.atoms)
        self.assertFalse(MoleculeWindow._insert_input_structure(small_window, structure))
        added = molecule.atoms[count:]
        self.assertEqual(len(added), 3)
        self.assertGreater(min(atom.x for atom in added), 900)
        self.assertEqual(molecule.selected_atoms, set(range(count, count + 3)))
        molecule.undo()
        self.assertEqual(len(molecule.atoms), count)

    def test_ring_placement_clears_atom_selection(self):
        window = self.make_window(tool="ring")

        self.click(window, 100, 100)

        self.assertEqual(len(window.molecule.atoms), 6)
        self.assertEqual(window.molecule.selected_atoms, set())
        self.assertIsNone(window.molecule.selected)

    def test_benzene_tool_places_on_canvas_atom_and_bond(self):
        window = self.make_window(tool="benzene")
        self.click(window, 100, 100)
        self.assertEqual(canonical_smiles(window.molecule), "c1ccccc1")
        self.assertEqual(window.molecule.selected_atoms, set())

        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        neighbor = molecule.add_atom("O", 170, 100)
        molecule.add_bond(anchor, neighbor)
        window = self.make_window(tool="benzene", molecule=molecule)
        before = molecule.snapshot()
        self.click(window, 100, 100)
        self.assertEqual(canonical_smiles(molecule), "Oc1ccccc1")
        self.assertEqual(len(molecule.atoms), 7)
        self.assertAlmostEqual(
            hypot(molecule.atoms[2].x - 100, molecule.atoms[2].y - 100), 70
        )
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        bond = molecule.bonds[1]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        window = self.make_window(tool="benzene", molecule=molecule)
        self.click(window, (first.x + second.x) / 2, (first.y + second.y) / 2)
        self.assertEqual(canonical_smiles(molecule), "c1ccc2ccccc2c1")

    def test_ring_tools_share_compatible_atom_and_attach_to_oxygen(self):
        for tool, template in (("benzene", "benzene"), ("ring", "cyclohexane")):
            with self.subTest(tool=tool):
                molecule = Molecule()
                neighbor = molecule.add_atom("C", 30, 100, "red")
                anchor = molecule.add_atom("C", 100, 100, "red")
                molecule.add_bond(neighbor, anchor, color="red")
                window = self.make_window(tool=tool, ring_template=template, molecule=molecule)
                self.click(window, 100, 100)
                self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 7))
                self.assertEqual(molecule.atoms[anchor].color, "red")
                self.assertEqual(sum(anchor in (b.first, b.second)
                                     for b in molecule.bonds), 3)

                molecule = Molecule()
                molecule.add_atom("O", 100, 100)
                window = self.make_window(tool=tool, ring_template=template, molecule=molecule)
                self.click(window, 100, 100)
                self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (7, 7))
                self.assertIn(0, (molecule.bonds[-1].first, molecule.bonds[-1].second))

    def test_ring_tools_report_invalid_atom(self):
        for tool in ("benzene", "ring"):
            with self.subTest(tool=tool):
                self._assert_ring_tool_reports_full_valence(tool)

    def _assert_ring_tool_reports_full_valence(self, tool):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        for x, y in ((142, 100), (58, 100), (100, 142), (100, 58)):
            neighbor = molecule.add_atom("C", x, y)
            molecule.add_bond(anchor, neighbor)
        messages = []
        window = self.make_window(
            tool=tool, ring_template="cyclohexane", molecule=molecule,
            status_text=SimpleNamespace(set_text=messages.append),
        )
        before = molecule.snapshot()
        self.click(window, 100, 100)
        self.assertEqual(molecule.snapshot(), before)
        self.assertIn("cannot accept", messages[-1])

    def test_dragged_bond_clears_selection_and_pending_start(self):
        window = self.make_window(
            bond_drag_origin=(0, 0),
            bond_drag_preview=(50, 0),
            shape_origin=None,
            pen_points=[],
            arrow_origin=None,
            arrow_preview=None,
        )

        MoleculeWindow._drag_end(window, None, 50, 0)

        self.assertEqual(len(window.molecule.bonds), 1)
        self.assertIsNone(window.bond_start)
        self.assertEqual(window.molecule.selected_atoms, set())
        window.molecule.undo()
        self.assertEqual(window.molecule.selected_atoms, set())

    def test_click_bond_mode_commits_on_release_and_preserves_drag(self):
        messages = []
        window = self.make_window(
            click_bond_placement=True, standard_bond_placement=False,
            canvas=SimpleNamespace(queue_draw=lambda: None),
            status_text=SimpleNamespace(set_text=messages.append),
        )
        self.click(window, 100, 100)
        self.assertEqual(len(window.molecule.atoms), 0)
        MoleculeWindow._drag_begin(window, None, 100, 100)
        MoleculeWindow._drag_end(window, None, 0, 0)
        self.assertEqual(len(window.molecule.bonds), 1)
        self.assertAlmostEqual(window.molecule.atoms[1].y, 58)
        for _ in range(2):
            self.click(window, 100, 100)
            MoleculeWindow._drag_begin(window, None, 100, 100)
            MoleculeWindow._drag_end(window, None, 0, 0)
        before = window.molecule.snapshot()
        MoleculeWindow._drag_begin(window, None, 100, 100)
        MoleculeWindow._drag_end(window, None, 0, 0)
        self.assertEqual(window.molecule.snapshot(), before)
        self.assertIn("No available", messages[-1])

        self.click(window, 300, 300)
        MoleculeWindow._drag_begin(window, None, 300, 300)
        MoleculeWindow._drag_end(window, None, 80, 0)
        self.assertAlmostEqual(window.molecule.atoms[-1].x, 380)
        self.assertEqual(len(window.molecule.bonds), 4)

    def test_unattached_bond_click_and_drag_use_snapped_direction(self):
        angle = pi * 13 / 180
        dx, dy = 70 * cos(angle), 70 * sin(angle)
        for standard in (False, True):
            with self.subTest(standard=standard):
                length = 42 if standard else 70
                expected_x = 100 + length * cos(pi / 12)
                expected_y = 100 + length * sin(pi / 12)

                window = self.make_window(standard_bond_placement=standard)
                self.click(window, 100, 100)
                self.click(window, 100 + dx, 100 + dy)
                endpoint = window.molecule.atoms[1]
                self.assertAlmostEqual(endpoint.x, expected_x)
                self.assertAlmostEqual(endpoint.y, expected_y)

                window = self.make_window(
                    standard_bond_placement=standard,
                    canvas=SimpleNamespace(queue_draw=lambda: None),
                )
                MoleculeWindow._drag_begin(window, None, 100, 100)
                MoleculeWindow._drag_update(window, None, dx, dy)
                self.assertAlmostEqual(window.bond_drag_preview[0], expected_x)
                self.assertAlmostEqual(window.bond_drag_preview[1], expected_y)
                MoleculeWindow._drag_end(window, None, dx, dy)
                endpoint = window.molecule.atoms[1]
                self.assertAlmostEqual(endpoint.x, expected_x)
                self.assertAlmostEqual(endpoint.y, expected_y)

    def test_attached_bond_click_and_drag_use_snapped_direction(self):
        angle = pi * 13 / 180
        dx, dy = 70 * cos(angle), 70 * sin(angle)
        for standard in (False, True):
            for drag in (False, True):
                with self.subTest(standard=standard, drag=drag):
                    molecule = Molecule()
                    first = molecule.add_atom("C", 100, 100)
                    neighbor = molecule.add_atom("C", 60, 100)
                    molecule.add_bond(first, neighbor)
                    window = self.make_window(
                        molecule=molecule,
                        standard_bond_placement=standard,
                        canvas=SimpleNamespace(queue_draw=lambda: None),
                    )
                    length = 40 if standard else 70
                    expected = (
                        100 + length * cos(pi / 12),
                        100 + length * sin(pi / 12),
                    )
                    if drag:
                        MoleculeWindow._drag_begin(window, None, 100, 100)
                        MoleculeWindow._drag_update(window, None, dx, dy)
                        self.assertAlmostEqual(window.bond_drag_preview[0], expected[0])
                        self.assertAlmostEqual(window.bond_drag_preview[1], expected[1])
                        MoleculeWindow._drag_end(window, None, dx, dy)
                    else:
                        self.click(window, 100, 100)
                        self.click(window, 100 + dx, 100 + dy)
                    endpoint = molecule.atoms[-1]
                    self.assertAlmostEqual(endpoint.x, expected[0])
                    self.assertAlmostEqual(endpoint.y, expected[1])

    def test_joining_existing_atoms_uses_their_positions(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom("C", 170, 127)
        window = self.make_window(molecule=molecule)
        self.click(window, 100, 100)
        self.click(window, 170, 127)
        self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].second),
                         (first, second))
        self.assertEqual((molecule.atoms[second].x, molecule.atoms[second].y),
                         (170, 127))
        window = self.make_window(
            molecule=molecule, canvas=SimpleNamespace(queue_draw=lambda: None)
        )
        MoleculeWindow._drag_begin(window, None, 100, 100)
        MoleculeWindow._drag_update(window, None, 70, 27)
        self.assertEqual(window.bond_drag_preview, (170, 127))

    def test_shift_arrow_drag_snaps_all_directions_and_preserves_length(self):
        gesture = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK
        )
        for offset, direction in (
            ((70, 20), (1, 0)), ((70, 60), (1, 1)),
            ((10, 70), (0, 1)), ((-60, 55), (-1, 1)),
            ((-70, 10), (-1, 0)), ((-60, -55), (-1, -1)),
            ((-10, -70), (0, -1)), ((60, -55), (1, -1)),
        ):
            for kind in ("reaction", "curved"):
                with self.subTest(offset=offset, kind=kind):
                    window = self.make_window(
                        tool="arrow", arrow_type=kind, arrow_curvature=0.7,
                        zoom=2, canvas=SimpleNamespace(queue_draw=lambda: None),
                    )
                    MoleculeWindow._drag_begin(window, gesture, 100, 50)
                    MoleculeWindow._drag_update(window, gesture, *offset)
                    preview = window.arrow_preview
                    dx, dy = preview[0] - 100, preview[1] - 50
                    length = hypot(*offset) / 2
                    scale = length / hypot(*direction)
                    self.assertAlmostEqual(dx, direction[0] * scale)
                    self.assertAlmostEqual(dy, direction[1] * scale)
                    MoleculeWindow._drag_end(window, gesture, *offset)
                    arrow = window.molecule.arrows[0]
                    self.assertEqual((arrow.x2, arrow.y2), preview)
                    self.assertEqual(arrow.kind, kind)
                    if kind == "curved":
                        self.assertEqual(arrow.curvature, 0.7)
                    self.assertTrue(window.molecule.undo())
                    self.assertEqual(window.molecule.arrows, [])

    def test_hover_element_keys_change_hovered_atom_only(self):
        from main import HOVER_ELEMENT_KEYS
        molecule = Molecule()
        a = molecule.add_atom("C", 0, 0)
        b = molecule.add_atom("C", 50, 0)
        molecule.add_bond(a, b)
        molecule.select_atoms({b})
        self.assertEqual(len(HOVER_ELEMENT_KEYS), 25)
        for key, symbol in HOVER_ELEMENT_KEYS.items():
            for keyval in (ord(key), ord(key.upper())):
                window = SimpleNamespace(
                    molecule=molecule, last_canvas_point=(2, 1), atom_label_buffer="",
                    status_text=SimpleNamespace(set_text=lambda _t: None),
                    _cancel_typed_atom_label=lambda: None, _update_ui=lambda: None,
                )
                self.assertTrue(MoleculeWindow._key_pressed(window, None, keyval, 0, 0))
                self.assertEqual(molecule.atoms[a].symbol, symbol)
                self.assertTrue(molecule.atoms[a].show_label)
                self.assertEqual(molecule.atoms[b].symbol, "C")
        molecule.undo()
        self.assertEqual(molecule.atoms[a].symbol, "Y")

    def test_hover_bond_keys_change_hovered_bond_style(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 0, 0)
        b = molecule.add_atom("C", 50, 0)
        c = molecule.add_atom("C", 100, 0)
        molecule.add_bond(a, b)
        molecule.add_bond(b, c)
        messages = []
        window = SimpleNamespace(
            molecule=molecule, last_canvas_point=(25, 3), atom_label_buffer="",
            status_text=SimpleNamespace(set_text=messages.append),
            _cancel_typed_atom_label=lambda: None, _update_ui=lambda: None,
        )
        press = lambda key: MoleculeWindow._key_pressed(window, None, ord(key), 0, 0)
        for key, expected in (
            ("2", (2, "plain")), ("3", (3, "plain")), ("1", (1, "plain")),
            ("w", (1, "wedge")), ("h", (1, "hashed")), ("y", (1, "wavy")),
        ):
            self.assertTrue(press(key))
            bond = molecule.bonds[0]
            self.assertEqual((bond.order, bond.stereo), expected)
            self.assertEqual((molecule.bonds[1].order, molecule.bonds[1].stereo), (1, "plain"))
        self.assertTrue(all(atom.symbol == "C" for atom in molecule.atoms))
        self.assertTrue(press("w"))
        self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].second), (a, b))
        self.assertTrue(press("w"))
        self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].second), (b, a))
        self.assertIn("reversed", messages[-1])
        molecule.undo()
        self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].stereo), (a, "wedge"))
        # Over an atom, letters still change the element.
        window.last_canvas_point = (2, 1)
        self.assertTrue(press("h"))
        self.assertEqual(molecule.atoms[a].symbol, "H")
        self.assertEqual(molecule.bonds[0].stereo, "wedge")

    def test_repeating_hover_key_removes_hydrogen_from_heavy_atoms(self):
        examples = (
            ("p", "P", ("C",) * 4, "C4H13P", "C4H12P"),
            ("s", "S", ("C",) * 3, "C3H10S", "C3H9S"),
            ("i", "Si", ("C",) * 5, "C5H16Si", "C5H15Si"),
        )
        for key, symbol, neighbors, initial_formula, reduced_formula in examples:
            with self.subTest(symbol=symbol):
                molecule = Molecule()
                center = molecule.add_atom("C", 100, 100)
                for index, neighbor in enumerate(neighbors):
                    atom = molecule.add_atom(neighbor, 20 + index * 35, 40)
                    molecule.add_bond(center, atom)
                messages = []
                window = SimpleNamespace(
                    molecule=molecule, last_canvas_point=(100, 100), atom_label_buffer="",
                    status_text=SimpleNamespace(set_text=messages.append),
                    _cancel_typed_atom_label=lambda: None, _update_ui=lambda: None,
                )

                def press():
                    self.assertTrue(MoleculeWindow._key_pressed(window, None, ord(key), 0, 0))

                def rendered_text():
                    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 240, 200)
                    context = TextRecordingContext(cairo.Context(surface))
                    draw_molecule(context, 240, 200, molecule, grid=False)
                    return [run[0] for run in context.text_runs]

                press()
                self.assertEqual(analyze_molecule(molecule).formula, initial_formula)
                self.assertIn(symbol + "H", rendered_text())
                original_bonds = molecule.snapshot()[1]
                press()
                self.assertEqual(analyze_molecule(molecule).formula, reduced_formula)
                self.assertEqual(implicit_hydrogen_counts(molecule)[center], 0)
                self.assertIn(symbol, rendered_text())
                self.assertNotIn(symbol + "H", rendered_text())
                self.assertEqual(molecule.bonds, original_bonds)
                after = molecule.snapshot()
                press()
                self.assertEqual(molecule.snapshot(), after)
                self.assertIn("no hydrogens", messages[-1])
                self.assertTrue(molecule.undo())
                self.assertEqual(analyze_molecule(molecule).formula, initial_formula)
                self.assertTrue(molecule.redo())
                self.assertEqual(molecule.snapshot(), after)

    def test_repeated_hover_key_decrements_hydrogens_on_heteroatoms_and_labeled_carbon(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 50, 50)
        carbon = molecule.add_atom("C", 100, 50)
        molecule.add_bond(nitrogen, carbon)
        window = SimpleNamespace(
            molecule=molecule, last_canvas_point=(50, 50), atom_label_buffer="",
            status_text=SimpleNamespace(set_text=lambda _text: None),
            _cancel_typed_atom_label=lambda: None, _update_ui=lambda: None,
        )
        for remaining in (1, 0):
            self.assertTrue(MoleculeWindow._key_pressed(window, None, ord("n"), 0, 0))
            self.assertEqual(implicit_hydrogen_counts(molecule)[nitrogen], remaining)
        window.last_canvas_point = (100, 50)
        self.assertTrue(MoleculeWindow._key_pressed(window, None, ord("c"), 0, 0))
        self.assertTrue(molecule.atoms[carbon].show_label)
        self.assertEqual(implicit_hydrogen_counts(molecule)[carbon], 3)
        for remaining in (2, 1, 0, 0):
            self.assertTrue(MoleculeWindow._key_pressed(window, None, ord("c"), 0, 0))
            self.assertEqual(implicit_hydrogen_counts(molecule)[carbon], remaining)
        self.assertEqual(molecule.atoms[carbon].symbol, "C")
        self.assertEqual(canonical_smiles(molecule), "[C][N]")
        molecule.undo()
        self.assertEqual(implicit_hydrogen_counts(molecule)[carbon], 1)
        unlabeled = molecule.add_atom_and_bond(carbon, "C", 150, 50)
        window.last_canvas_point = (150, 50)
        self.assertTrue(MoleculeWindow._key_pressed(window, None, ord("c"), 0, 0))
        self.assertEqual(implicit_hydrogen_counts(molecule)[unlabeled], 3)

    def test_hover_carbon_label_is_explicit_with_hydrogens(self):
        molecule = Molecule()
        a = molecule.add_atom("C", 50, 50)
        b = molecule.add_atom("C", 100, 50)
        molecule.add_bond(a, b)
        molecule.set_atom_element(a, "C")
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 100)
        context = TextRecordingContext(cairo.Context(surface))
        draw_molecule(context, 200, 100, molecule, grid=False)
        texts = [run[0] for run in context.text_runs]
        self.assertIn("CH", texts)
        self.assertEqual(texts.count("3"), 1)
        molecule.undo()
        molecule.undo()
        self.assertFalse(molecule.atoms[a].show_label)

    def test_arrow_drag_updates_modifier_and_endpoint_on_release(self):
        state = SimpleNamespace(modifiers=0)
        gesture = SimpleNamespace(get_current_event_state=lambda: state.modifiers)
        window = self.make_window(
            tool="arrow", arrow_type="reaction", arrow_curvature=0.4,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        MoleculeWindow._drag_begin(window, gesture, 10, 20)
        MoleculeWindow._drag_update(window, gesture, 40, 17)
        self.assertEqual(window.arrow_preview, (50, 37))
        state.modifiers = Gdk.ModifierType.SHIFT_MASK
        MoleculeWindow._drag_end(window, gesture, 50, 17)
        arrow = window.molecule.arrows[0]
        self.assertAlmostEqual(arrow.y2, 20)
        self.assertAlmostEqual(arrow.x2 - 10, hypot(50, 17))

        MoleculeWindow._drag_begin(window, gesture, 10, 20)
        MoleculeWindow._drag_update(window, gesture, 50, 15)
        self.assertEqual(window.arrow_preview[1], 20)
        state.modifiers = 0
        MoleculeWindow._drag_end(window, gesture, 50, 17)
        self.assertEqual((window.molecule.arrows[1].x2, window.molecule.arrows[1].y2),
                         (60, 37))

        state.modifiers = Gdk.ModifierType.SHIFT_MASK
        MoleculeWindow._drag_begin(window, gesture, 10, 20)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        self.assertEqual(len(window.molecule.arrows), 2)

    def test_drawing_over_a_plain_single_bond_makes_it_double(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom("C", 50, 0)
        molecule.add_bond(first, second)
        window = self.make_window(molecule=molecule)

        self.click(window, 0, 0)
        self.click(window, 50, 0)

        self.assertEqual(len(molecule.bonds), 1)
        self.assertEqual(molecule.bonds[0].order, 2)

    def test_charge_tool_applies_atom_modifiers_without_creating_atoms(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 50, 50)
        messages = []
        window = self.make_window(
            tool="charge",
            molecule=molecule,
            status_text=SimpleNamespace(set_text=messages.append),
        )

        self.click(window, 50, 50)
        self.click(window, 50, 50)
        self.assertEqual(molecule.atoms[nitrogen].formal_charge, 2)

        window.atom_modifier = "negative"
        self.click(window, 50, 50)
        self.assertEqual(molecule.atoms[nitrogen].formal_charge, 1)

        window.atom_modifier = "radical"
        self.click(window, 50, 50)
        self.assertEqual(molecule.atoms[nitrogen].radical_electrons, 1)

        window.atom_modifier = "lone-pair"
        self.click(window, 50, 50)
        self.assertEqual(molecule.atoms[nitrogen].lone_pairs, 1)
        self.assertEqual(len(molecule.atoms), 1)
        self.assertEqual(molecule.selected_atoms, set())
        self.assertIn("lone pair", messages[-1])

    def test_lone_pair_click_fills_open_space_and_hold_rotates_it(self):
        molecule = Molecule()
        oxygen = molecule.add_atom("O", 100, 100)
        molecule.add_atom_and_bond(oxygen, "C", 74, 115)
        molecule.add_atom_and_bond(oxygen, "C", 126, 115)
        window = self.make_window(
            tool="charge", molecule=molecule, atom_modifier="lone-pair",
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)

        self.click(window, 100, 100)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        self.click(window, 100, 100)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        (x1, y1, first), (x2, y2, second) = molecule.lone_pair_positions(oxygen)
        # Two independent pairs: above the O, away from both bonds, then below it.
        self.assertAlmostEqual(x1, 100, delta=1)
        self.assertLess(y1, 94)
        self.assertGreater(y2, 106)
        self.assertGreater(dist((x1, y1), (x2, y2)), 12)
        # Dots sit side by side, tangential to the atom.
        self.assertAlmostEqual(first, -90)
        self.assertAlmostEqual(second % 360, 90, delta=40)

        before = molecule.snapshot()
        self.click(window, 100, 100)
        MoleculeWindow._drag_update(window, gesture, 30, 0)
        MoleculeWindow._drag_end(window, gesture, 30, 0)
        x, y, orientation = molecule.lone_pair_positions(oxygen)[2]
        self.assertGreater(x, 105)
        self.assertAlmostEqual(y, 100, delta=1)
        self.assertAlmostEqual(orientation, 0, delta=1)
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

        window.tool = "erase"
        self.click(window, x2, y2)
        remaining = molecule.lone_pair_positions(oxygen)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0][:2], (x1, y1))

    def test_radical_click_uses_lone_pair_placement_rules(self):
        molecule = Molecule()
        oxygen = molecule.add_atom("O", 100, 100)
        molecule.add_atom_and_bond(oxygen, "C", 74, 115)
        molecule.add_atom_and_bond(oxygen, "C", 126, 115)
        window = self.make_window(
            tool="charge", molecule=molecule, atom_modifier="lone-pair",
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        self.click(window, 100, 100)
        MoleculeWindow._drag_end(window, gesture, 0, 0)
        window.atom_modifier = "radical"
        self.click(window, 100, 100)
        # The lone pair takes the top; the radical goes to the next open space, below O
        # (not the old fixed offset), clear of the label and the pair.
        x, y, _ = molecule.radical_placement(oxygen)
        self.assertAlmostEqual(x, 100, delta=1)
        self.assertGreater(y, 106)
        self.assertLess(y, 112)
        self.assertIsNotNone(molecule.atoms[oxygen].radical_offset)
        pinned = molecule.radical_placement(oxygen)
        molecule.add_atom_and_bond(oxygen, "N", 100, 140)
        self.assertEqual(molecule.radical_placement(oxygen), pinned)

        # A second electron keeps the direction and lies side by side, tangential.
        self.click(window, 100, 100)
        x2, y2, orientation = molecule.radical_placement(oxygen)
        self.assertEqual(molecule.atoms[oxygen].radical_electrons, 2)
        self.assertAlmostEqual(x2, 100, delta=1)
        self.assertGreaterEqual(y2, y)
        self.assertAlmostEqual(orientation % 180, 0, delta=1)
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.radical_placement(oxygen), pinned)

        # Unpinned radicals (e.g. older sessions) also avoid bonds and lone pairs.
        carbon = molecule.add_atom("C", 300, 100)
        molecule.add_atom_and_bond(carbon, "C", 300, 140)
        molecule.set_atom_properties(carbon, 0, 0, 1, None)
        x3, y3, _ = molecule.radical_placement(carbon)
        self.assertLess(y3, 96)
        self.assertAlmostEqual(x3, 300, delta=1)

    def test_new_window_grows_to_show_the_whole_tool_panel(self):
        self.assertEqual(fitted_window_height(1086, 920, 1440), 1086)
        self.assertEqual(fitted_window_height(1086, 920, 1080), 1000)
        self.assertEqual(fitted_window_height(800, 920, None), 920)

    def test_cumulated_partial_bonds_keep_dashes_on_one_side(self):
        molecule = Molecule()
        atoms = [molecule.add_atom("N", 100, 40 + 40 * step) for step in range(5)]
        # Mixed drawing directions along one straight 1.5 chain, plus a 2.5 chain.
        molecule.add_bond(atoms[0], atoms[1], partial=True)
        molecule.add_bond(atoms[2], atoms[1], partial=True)
        molecule.add_bond(atoms[2], atoms[3], partial=True)
        molecule.add_bond(atoms[4], atoms[3], partial=True)
        triple = [molecule.add_atom("C", 200 + 40 * step, 100) for step in range(3)]
        molecule.add_bond(triple[1], triple[0], 2, partial=True)
        molecule.add_bond(triple[1], triple[2], 2, partial=True)
        sides = partial_bond_chain_sides(molecule, set())

        def dashed_side(index):
            bond = molecule.bonds[index]
            first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
            length = math.dist((first.x, first.y), (second.x, second.y))
            normal = (-(second.y - first.y) / length, (second.x - first.x) / length)
            return tuple(round(sides[index] * value) for value in normal)

        self.assertEqual(len({dashed_side(index) for index in range(4)}), 1)
        self.assertEqual(dashed_side(4), dashed_side(5))

    def test_charge_click_lands_in_white_space_near_the_atom(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 100, 100)
        # Bonds block the old fixed upper-right spot and the opposite side.
        molecule.add_atom_and_bond(nitrogen, "C", 126, 85)
        molecule.add_atom_and_bond(nitrogen, "C", 74, 85)
        molecule.add_atom_and_bond(nitrogen, "C", 100, 130)
        window = self.make_window(
            tool="charge", molecule=molecule, atom_modifier="positive",
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        self.click(window, 100, 100)
        self.assertEqual(molecule.atoms[nitrogen].formal_charge, 1)
        x, y = molecule.atom_annotation_position(nitrogen, "charge")
        self.assertLess(math.dist((x, y), (100, 100)), 26)
        self.assertGreaterEqual(
            molecule._charge_clearance(nitrogen, x, y, molecule._charge_obstacles(nitrogen)), 2)
        self.assertIsNotNone(molecule.atoms[nitrogen].charge_offset)
        pinned = (x, y)
        molecule.add_atom_and_bond(nitrogen, "O", 140, 120)
        self.assertEqual(molecule.atom_annotation_position(nitrogen, "charge"), pinned)

    def test_charge_tool_requires_an_existing_atom(self):
        messages = []
        window = self.make_window(
            tool="charge",
            status_text=SimpleNamespace(set_text=messages.append),
        )

        self.click(window, 50, 50)

        self.assertEqual(window.molecule.atoms, [])
        self.assertTrue(any("existing atom" in message for message in messages))

    def test_eraser_removes_atom_annotations_without_deleting_the_atom(self):
        for kind, properties, expected in (
            ("charge", (2, 1, 1), (0, 1, 1)),
            ("charge", (-2, 1, 1), (0, 1, 1)),
            ("lone_pairs", (1, 2, 1), (1, 1, 1)),
            ("radical_electrons", (1, 1, 2), (1, 1, 1)),
        ):
            with self.subTest(kind=kind, properties=properties):
                molecule = Molecule()
                index = molecule.add_atom("N", 50, 50)
                other = molecule.add_atom_and_bond(index, "C", 100, 50)
                molecule.set_atom_properties(index, *properties, None)
                x, y = molecule.atom_annotation_position(index, kind)
                window = self.make_window(tool="erase", molecule=molecule)

                self.click(window, x, y)

                atom = molecule.atoms[index]
                self.assertEqual(
                    (atom.formal_charge, atom.lone_pairs, atom.radical_electrons),
                    expected,
                )
                self.assertEqual(len(molecule.atoms), 2)
                self.assertEqual((molecule.bonds[0].first, molecule.bonds[0].second), (index, other))
                molecule.undo()
                atom = molecule.atoms[index]
                self.assertEqual(
                    (atom.formal_charge, atom.lone_pairs, atom.radical_electrons),
                    properties,
                )
                molecule.redo()
                atom = molecule.atoms[index]
                self.assertEqual(
                    (atom.formal_charge, atom.lone_pairs, atom.radical_electrons),
                    expected,
                )

    def test_eraser_removes_bond_and_undo_restores_aromatic_cycle(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        bond = molecule.bonds[0]
        a, b = molecule.atoms[bond.first], molecule.atoms[bond.second]
        window = self.make_window(tool="erase", molecule=molecule)
        self.click(window, (a.x + b.x) / 2, (a.y + b.y) / 2)
        self.assertEqual((len(molecule.atoms), len(molecule.bonds)), (6, 5))
        self.assertFalse(molecule.aromatic_cycles)
        molecule.undo()
        self.assertEqual((len(molecule.bonds), len(molecule.aromatic_cycles)), (6, 1))

    def test_eraser_removes_sketch_objects_without_removing_nearby_atoms(self):
        molecule = Molecule()
        molecule.add_atom("C", 100, 100)
        molecule.add_text("note", 115, 100)
        window = self.make_window(tool="erase", molecule=molecule)
        self.click(window, 118, 100)
        self.assertEqual(len(molecule.atoms), 1)
        self.assertEqual(len(molecule.texts), 0)
        molecule.undo()
        self.assertEqual(len(molecule.texts), 1)

    def test_eraser_removes_each_sketch_object_type(self):
        for kind in ("arrow", "bracket", "stroke", "orbital"):
            with self.subTest(kind=kind):
                molecule = Molecule()
                if kind == "arrow":
                    molecule.add_arrow(30, 50, 90, 50, "reaction")
                    point = (60, 50)
                elif kind == "bracket":
                    molecule.add_bracket(30, 20, 90, 80, kind="curly-left")
                    point = (30, 50)
                elif kind == "stroke":
                    molecule.add_stroke([(30, 50), (90, 50)])
                    point = (60, 50)
                else:
                    molecule.add_orbital("s", 60, 50)
                    point = (60, 50)
                collection = getattr(molecule, kind + "s")
                window = self.make_window(tool="erase", molecule=molecule)
                self.click(window, *point)
                self.assertEqual(len(collection), 0)
                molecule.undo()
                self.assertEqual(len(getattr(molecule, kind + "s")), 1)

    def test_benzene_inner_stroke_uses_individual_bond_width(self):
        class WidthRecordingContext(TextRecordingContext):
            def __init__(self, context):
                super().__init__(context)
                self.widths = []

            def set_line_width(self, width):
                self.widths.append(width)
                self.context.set_line_width(width)

        molecule = Molecule()
        molecule.add_ring(100, 100, template="benzene")
        double = next(i for i, bond in enumerate(molecule.bonds) if bond.order == 2)
        molecule.set_bond_width({double}, 0.5)
        context = WidthRecordingContext(
            cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200))
        )
        draw_molecule(context, 200, 200, molecule, grid=False, show_selection=False)
        self.assertTrue(any(abs(width - 2.0 * 0.5 / 2.4) < 1e-8
                            for width in context.widths))

    def test_bracket_choices_and_active_icon(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.BracketTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            claimed = []
            gesture = SimpleNamespace(set_state=claimed.append)
            MoleculeWindow._tool_button_double_clicked(window, gesture, 2, 0, 0, "bracket")
            self.assertTrue(claimed)
            grid = window.bracket_type_popover.get_child()
            self.assertEqual(len(BRACKET_CHOICES), 9)
            for index, (kind, _label) in enumerate(BRACKET_CHOICES):
                button = grid.get_child_at(index % 3, index // 3)
                self.assertIsInstance(button.get_child(), Gtk.DrawingArea)
                button.emit("clicked")
                self.assertEqual(window.bracket_kind, kind)
                gesture = SimpleNamespace(get_current_event_state=lambda: 0)
                MoleculeWindow._drag_begin(window, gesture, 100, 100)
                MoleculeWindow._drag_end(window, gesture, 60, 60)
                self.assertEqual(window.molecule.brackets[-1].kind, kind)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_metallocene_tool_places_template_with_shaded_front_faces(self):
        window = self.make_window(tool="metallocene", metallocene_kind="eclipsed", cp_metal="Fe")
        self.click(window, 100, 100)
        molecule = window.molecule
        self.assertEqual(molecule.atoms[0].symbol, "Fe")
        self.assertEqual(len(molecule.atoms), 11)
        self.assertEqual(len(molecule.haptic_groups()), 2)
        self.click(window, 100, 100)  # occupied: nothing more is placed
        self.assertEqual(len(molecule.atoms), 11)

        molecule.clear_selection()
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 200)
        draw_molecule(cairo.Context(surface), 200, 200, molecule, grid=False,
                      show_selection=False, paint_background=False)
        surface.flush()
        data, stride = surface.get_data(), surface.get_stride()

        def alpha(x, y):
            return data[int(y) * stride + int(x) * 4 + 3]

        lower_ring = [atom for atom in molecule.atoms[6:11]]
        front_y = max(atom.y for atom in lower_ring)
        # The flat front edge is extruded into a solid face below the ring outline.
        self.assertGreater(alpha(100, front_y + 3.5), 200)
        # The η5 line is a dashed segment between the upper ring centroid and Fe.
        upper_center = sum(atom.y for atom in molecule.atoms[1:6]) / 5
        column = [alpha(100, y) for y in range(int(upper_center) + 8, 92)]
        self.assertTrue(any(value > 200 for value in column))
        self.assertTrue(any(value < 30 for value in column))

    def test_shape_tool_draws_styled_shapes_with_ctrl_constraints(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.ShapeTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            from model import arc_aspect
            from session_file import decode_session, encode_session
            from sketch_clipboard import copy_selection, decode, encode, paste_selection

            MoleculeWindow._tool_button_double_clicked(
                window, SimpleNamespace(set_state=lambda _state: None), 2, 0, 0, "shape")
            grid = window.shape_type_popover.get_child().get_first_child()
            window.shape_style_buttons["dashed"].set_active(True)
            window.shape_style_buttons["shadow"].set_active(True)
            ctrl = SimpleNamespace(
                get_current_event_state=lambda: Gdk.ModifierType.CONTROL_MASK)
            for index, (kind, _label) in enumerate(SHAPE_CHOICES):
                grid.get_child_at(index % 5, index // 5).emit("clicked")
                self.assertEqual(window.tool, "shape")
                MoleculeWindow._drag_begin(window, ctrl, 100, 100)
                MoleculeWindow._drag_end(window, ctrl, 80, -30)
                shape = window.molecule.brackets[-1]
                self.assertEqual((shape.kind, shape.dashed, shape.shadow),
                                 (kind, True, True))
                dx, dy = shape.x2 - shape.x1, shape.y2 - shape.y1
                if kind.startswith("line"):
                    self.assertAlmostEqual(
                        dy / dx, -math.tan(math.radians(15)), places=6)
                elif kind.startswith("arc"):
                    self.assertAlmostEqual(-dy / dx, arc_aspect(kind), places=6)
                else:
                    self.assertAlmostEqual(dx, -dy)
            self.assertEqual(len(window.molecule.brackets), len(SHAPE_CHOICES))

            plain = SimpleNamespace(get_current_event_state=lambda: 0)
            window._choose_shape_type(None, "ellipse")
            MoleculeWindow._drag_begin(window, plain, 100, 100)
            MoleculeWindow._drag_end(window, plain, 80, -30)
            ellipse = window.molecule.brackets[-1]
            self.assertEqual((ellipse.x2 - ellipse.x1, ellipse.y2 - ellipse.y1), (80, -30))
            lone = Molecule()
            lone.add_shape(0, 0, 80, 30, kind="ellipse")
            self.assertEqual(lone.nearest_bracket(40, 1, radius=3), 0)
            self.assertIsNone(lone.nearest_bracket(40, 15, radius=3))

            restored = decode_session(encode_session(window._capture_session()))
            self.assertEqual(restored.state.brackets, window.molecule.brackets)
            self.assertEqual((restored.settings.shape_kind, restored.settings.shape_dashed),
                             ("ellipse", True))
            window.molecule.selected_atoms = set()
            copied = copy_selection(window.molecule, set(),
                                    {("bracket", len(window.molecule.brackets) - 1)})
            pasted = Molecule()
            paste_selection(pasted, decode(encode(copied)), 0)
            self.assertTrue(pasted.brackets[0].shadow and pasted.brackets[0].dashed)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_eraser_chooses_nearest_atom_or_moved_annotation(self):
        molecule = Molecule()
        index = molecule.add_atom("O", 50, 50)
        molecule.set_atom_properties(index, -1, 0, 0, None)
        molecule.set_atom_annotation_position(index, "charge", 60, 50)
        window = self.make_window(tool="erase", molecule=molecule)

        self.click(window, 60, 50)
        self.assertEqual(len(molecule.atoms), 1)
        self.assertEqual(molecule.atoms[index].formal_charge, 0)
        molecule.undo()
        self.click(window, 50, 50)
        self.assertEqual(molecule.atoms, [])

    def test_erase_indole_charge_restores_hydrogen_and_analysis(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="indole")
        nitrogen = 6
        molecule.set_atom_properties(nitrogen, -1, 0, 0, None)
        point = molecule.atom_annotation_position(nitrogen, "charge")
        window = self.make_window(tool="erase", molecule=molecule)

        self.click(window, *point)

        self.assertEqual(molecule.atoms[nitrogen].formal_charge, 0)
        self.assertEqual(analyze_molecule(molecule).formula, "C8H7N")
        molecule.undo()
        self.assertEqual(analyze_molecule(molecule).formula, "C8H6N-")

    def test_charge_tool_repairs_valence_for_molecular_analysis(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 50, 50)
        for index, (x, y) in enumerate(
            ((0, 0), (100, 0), (100, 100), (0, 100))
        ):
            carbon = molecule.add_atom("C", x, y)
            molecule.add_bond(nitrogen, carbon)
        window = self.make_window(tool="charge", molecule=molecule)

        self.click(window, 50, 50)

        self.assertEqual(molecule.atoms[nitrogen].formal_charge, 1)
        self.assertEqual(analyze_molecule(molecule).formula, "C4H12N+")

    def test_charge_tool_preview_renders_each_modifier(self):
        for modifier, _label, _symbol in (
            ("positive", "Positive", "+"),
            ("negative", "Negative", "-"),
            ("radical", "Radical", "•"),
            ("lone-pair", "Lone pair", ":"),
        ):
            with self.subTest(modifier=modifier):
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 28, 24)
                window = SimpleNamespace(
                    atom_modifier=modifier,
                    _draw_atom_modifier_preview=(
                        MoleculeWindow._draw_atom_modifier_preview
                    ),
                )
                MoleculeWindow._draw_atom_modifier_tool_preview(
                    window, None, cairo.Context(surface), 28, 24
                )
                surface.flush()
                self.assertTrue(any(surface.get_data()))

    def test_heteroatom_hydrogen_count_is_rendered_as_a_subscript(self):
        molecule = Molecule()
        nitrogen = molecule.add_atom("N", 50, 50)
        carbon = molecule.add_atom("C", 80, 50)
        molecule.add_bond(nitrogen, carbon)

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 100, 100)
        context = TextRecordingContext(cairo.Context(surface))

        draw_molecule(context, 100, 100, molecule, grid=False)

        main_label = next(run for run in context.text_runs if run[0] == "NH")
        count = next(run for run in context.text_runs if run[0] == "2")
        self.assertEqual(main_label[1], 15)
        self.assertEqual(count[1], 10)
        self.assertGreater(count[2][1], main_label[2][1])

    def test_negative_charge_uses_supported_minus_glyph(self):
        molecule = Molecule()
        molecule.add_ring(50, 50, template="indole")
        nitrogen = 6
        nitrogen_atom = molecule.atoms[nitrogen]
        window = self.make_window(
            tool="charge", atom_modifier="negative", molecule=molecule
        )
        self.click(window, nitrogen_atom.x, nitrogen_atom.y)
        charge_position = molecule.atom_annotation_position(nitrogen, "charge")
        molecule.add_atom("O", *charge_position)
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 100, 100)
        context = TextRecordingContext(cairo.Context(surface))

        draw_molecule(context, 100, 100, molecule, grid=False)

        charges = [run for run in context.text_runs if run[0] == "-"]
        self.assertEqual(len(charges), 1)
        self.assertEqual(charges[0][1], 22)
        text = [run[0] for run in context.text_runs]
        self.assertIn("N", text)
        self.assertNotIn("NH", text)
        self.assertNotIn("−", text)
        self.assertLess(text.index("OH"), text.index("-"))

    def test_charged_carbon_displays_carbon_and_hydrogens(self):
        for charge in (-1, 1):
            with self.subTest(charge=charge):
                molecule = Molecule()
                first = molecule.add_atom("C", 25, 50)
                carbon = molecule.add_atom_and_bond(first, "C", 75, 50)
                molecule.set_atom_properties(carbon, charge, 0, 0, None)
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 120, 100)
                context = TextRecordingContext(cairo.Context(surface))

                draw_molecule(context, 120, 100, molecule, grid=False)

                text = [(run[0], run[1]) for run in context.text_runs]
                self.assertIn(("CH", 15), text)
                self.assertIn(("2", 10), text)
                self.assertIn(("-" if charge < 0 else "+", 22), text)

    def test_aromatic_charged_carbon_is_explicit(self):
        molecule = Molecule()
        molecule.add_ring(50, 50, template="cyclopentadienyl-anion")
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 100, 100)
        context = TextRecordingContext(cairo.Context(surface))

        draw_molecule(context, 100, 100, molecule, grid=False)

        text = [run[0] for run in context.text_runs]
        self.assertIn("CH", text)
        self.assertIn("-", text)

    def test_atom_modifier_menu_choice_updates_the_active_tool(self):
        calls = []
        window = SimpleNamespace(
            atom_modifier="positive",
            atom_modifier_popover=SimpleNamespace(
                popdown=lambda: calls.append(("popdown",))
            ),
            tool_buttons={
                "charge": SimpleNamespace(
                    set_active=lambda active: calls.append(("active", active))
                )
            },
            _update_ui=lambda: calls.append(("update",)),
        )

        MoleculeWindow._choose_atom_modifier(window, None, "lone-pair")

        self.assertEqual(window.atom_modifier, "lone-pair")
        self.assertIn(("active", True), calls)
        self.assertIn(("popdown",), calls)
        self.assertIn(("update",), calls)

    def test_selecting_arrow_and_choosing_palette_color_recolors_it(self):
        molecule = Molecule()
        molecule.add_arrow(0, 0, 100, 0, "reaction")
        window = self.make_window(tool="select", molecule=molecule)

        self.click(window, 50, 0)

        self.assertEqual(window.selected_arrow, 0)
        self.assertEqual(molecule.selected_atoms, set())
        MoleculeWindow._choose_color(
            window, SimpleNamespace(get_active=lambda: True), "blue"
        )
        self.assertEqual(molecule.arrows[0].color, "blue")
        self.assertEqual(window.active_color, "blue")

    def test_palette_recolors_only_selected_atoms_and_bonds(self):
        molecule = Molecule()
        first = molecule.add_atom("N", 0, 0)
        second = molecule.add_atom_and_bond(first, "O", 60, 0, color="blue")
        molecule.add_atom_and_bond(second, "C", 120, 0, color="red")
        molecule.select_atoms(set())
        window = self.make_window(tool="select", selection_mode="atom", molecule=molecule)
        swatch = SimpleNamespace(get_active=lambda: True)

        self.click(window, 0, 0)
        self.click(window, 60, 0)
        MoleculeWindow._choose_color(window, swatch, "magenta")
        self.assertEqual([atom.color for atom in molecule.atoms],
                         ["magenta", "magenta", "red"])
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "red"])
        molecule.undo()
        self.assertEqual([atom.color for atom in molecule.atoms], ["black", "blue", "red"])
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "red"])
        molecule.redo()
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "red"])

        window.selection_mode = "bond"
        window.bond_buttons = {1: SimpleNamespace(set_active=lambda _value: None)}
        window.bond_stereo_dropdown = SimpleNamespace(set_selected=lambda _value: None)
        window._update_bond_tool_preview = lambda: None
        window._updating_bond_controls = False
        self.click(window, 30, 0)
        self.assertEqual(window.selected_bonds, {0})
        MoleculeWindow._choose_color(window, swatch, "green")
        self.assertEqual([bond.color for bond in molecule.bonds], ["green", "red"])
        self.assertEqual([atom.color for atom in molecule.atoms],
                         ["magenta", "magenta", "red"])
        molecule.undo()
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "red"])
        molecule.redo()
        self.assertEqual([bond.color for bond in molecule.bonds], ["green", "red"])

        molecule.select_atoms({second})
        before = molecule.snapshot()
        MoleculeWindow._choose_color(window, swatch, "orange")
        self.assertEqual(molecule.atoms[second].color, "orange")
        self.assertEqual([bond.color for bond in molecule.bonds], ["orange", "red"])
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)
        molecule.redo()
        self.assertEqual(molecule.atoms[second].color, "orange")
        self.assertEqual([bond.color for bond in molecule.bonds], ["orange", "red"])

    def test_atom_by_atom_selection_adds_and_removes_without_selecting_bonds(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "C", 60, 0)
        molecule.select_atoms(set())
        window = self.make_window(tool="select", selection_mode="atom", molecule=molecule)

        self.click(window, 0, 0)
        self.click(window, 60, 0)
        self.assertEqual(molecule.selected_atoms, {first, second})
        self.click(window, 0, 0, Gdk.ModifierType.SHIFT_MASK)
        self.assertEqual(molecule.selected_atoms, {second})
        self.click(window, 30, 0)
        self.assertEqual(molecule.selected_atoms, set())
        self.assertEqual(window.selected_bonds, set())

    def test_bond_by_bond_selection_adds_and_removes_bonds(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "C", 60, 0)
        molecule.add_atom_and_bond(second, "C", 120, 0)
        window = self.make_window(
            tool="select",
            selection_mode="bond",
            molecule=molecule,
            bond_buttons={1: SimpleNamespace(set_active=lambda _value: None)},
            bond_stereo_dropdown=SimpleNamespace(set_selected=lambda _value: None),
            _update_bond_tool_preview=lambda: None,
            _updating_bond_controls=False,
        )

        self.click(window, 30, 0)
        self.click(window, 90, 0)
        self.assertEqual(window.selected_bonds, {0, 1})
        self.assertEqual(molecule.selected_atoms, set())
        before = molecule.snapshot()
        MoleculeWindow._choose_color(
            window, SimpleNamespace(get_active=lambda: True), "blue"
        )
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "blue"])
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)
        self.assertTrue(molecule.redo())
        self.assertEqual([bond.color for bond in molecule.bonds], ["blue", "blue"])
        self.click(window, 30, 0, Gdk.ModifierType.SHIFT_MASK)
        self.assertEqual(window.selected_bonds, {1})
        self.click(window, 200, 200)
        self.assertEqual(window.selected_bonds, set())

    def test_individual_modes_preserve_dragging_and_do_not_start_area_selection(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 0, 0)
        second = molecule.add_atom_and_bond(first, "C", 60, 0)
        molecule.select_atoms({first, second})
        canvas = SimpleNamespace(queue_draw=lambda: None)
        window = self.make_window(
            tool="select", selection_mode="atom", molecule=molecule, canvas=canvas,
            drag_origin=None, drag_state=None, selection_origin=None,
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)

        self.click(window, 0, 0)
        MoleculeWindow._drag_begin(window, gesture, 0, 0)
        self.assertEqual(set(window.drag_atom_positions), {first, second})
        self.assertIsNotNone(window.drag_state)

        window.selection_mode = "bond"
        window.selected_bond = 0
        window.selected_bonds = {0}
        window.selection_origin = None
        MoleculeWindow._drag_begin(window, gesture, 30, 0)
        self.assertEqual(window.selected_bond, 0)
        self.assertEqual(window.selected_bonds, {0})
        self.assertIsNone(window.selection_origin)

    def test_rectangle_and_lasso_select_an_enclosed_atom(self):
        for mode in ("rectangle", "freeform"):
            with self.subTest(mode=mode):
                molecule = Molecule()
                selected = molecule.add_atom("C", 25, 25)
                molecule.add_atom("C", 120, 25)
                molecule.select_atoms(set())
                window = self.make_window(
                    tool="select", selection_mode=mode, molecule=molecule,
                    canvas=SimpleNamespace(queue_draw=lambda: None),
                    drag_origin=None, drag_state=None, selection_origin=None,
                    selection_current=None, selection_points=[],
                    arrow_origin=None, arrow_preview=None,
                    bond_drag_origin=None, shape_origin=None, pen_points=[],
                )
                gesture = SimpleNamespace(get_current_event_state=lambda: 0)
                MoleculeWindow._drag_begin(window, gesture, 0, 0)
                if mode == "freeform":
                    for x, y in ((50, 0), (50, 50), (0, 50)):
                        MoleculeWindow._drag_update(window, gesture, x, y)
                    end = (0, 0)
                else:
                    MoleculeWindow._drag_update(window, gesture, 50, 50)
                    end = (50, 50)
                MoleculeWindow._drag_end(window, gesture, *end)

                self.assertEqual(molecule.selected_atoms, {selected})

    def test_ctrl_box_extends_selection_and_ctrl_click_deselects(self):
        control = Gdk.ModifierType.CONTROL_MASK
        molecule = Molecule()
        for x in (25, 67, 225, 267):
            molecule.add_atom("C", x, 25)
        molecule.add_bond(0, 1)
        molecule.add_bond(2, 3)
        molecule.add_text("note", 400, 25)
        molecule.select_atoms(set())
        window = self.make_window(
            tool="select", selection_mode="rectangle", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
            drag_origin=None, drag_state=None, selection_origin=None,
            selection_current=None, selection_points=[],
            arrow_origin=None, arrow_preview=None,
            bond_drag_origin=None, shape_origin=None, pen_points=[],
        )

        def box(x, y, width, modifiers=0):
            gesture = SimpleNamespace(get_current_event_state=lambda: modifiers)
            MoleculeWindow._drag_begin(window, gesture, x, y)
            MoleculeWindow._drag_update(window, gesture, width, 50)
            MoleculeWindow._drag_end(window, gesture, width, 50)

        box(0, 0, 100)
        self.assertEqual((molecule.selected_atoms, window.selected_bonds), ({0, 1}, {0}))
        box(200, 0, 260, control)
        self.assertEqual(molecule.selected_atoms, {0, 1, 2, 3})
        self.assertEqual(window.selected_bonds, {0, 1})
        self.assertEqual(window.selected_objects, {("text", 0)})
        # Ctrl-clicking already selected items removes only them.
        self.click(window, 25, 25, control)
        self.assertEqual(molecule.selected_atoms, {1, 2, 3})
        self.assertEqual(window.selected_bonds, {1})
        self.click(window, 410, 20, control)
        self.assertEqual(window.selected_objects, set())
        self.click(window, 25, 25, control)
        self.assertEqual(molecule.selected_atoms, {0, 1, 2, 3})
        self.assertEqual(window.selected_bonds, {0, 1})
        # A plain box still replaces the selection.
        box(200, 0, 100)
        self.assertEqual(molecule.selected_atoms, {2, 3})

    def test_select_move_and_rotate_each_sketch_object(self):
        for kind in ("text", "arrow", "bracket", "stroke", "charge",
                     "lone_pairs", "radical_electrons"):
            with self.subTest(kind=kind):
                molecule = Molecule()
                if kind == "text":
                    molecule.add_text("label", 100, 100)
                    point = (110, 95)
                elif kind == "arrow":
                    molecule.add_arrow(100, 100, 160, 100, "curved")
                    point = (130, 108)
                elif kind == "bracket":
                    molecule.add_bracket(100, 100, 160, 160)
                    point = (100, 130)
                elif kind == "stroke":
                    molecule.add_stroke([(100, 100), (160, 120), (180, 110)])
                    point = (130, 110)
                else:
                    molecule.add_atom("N", 100, 100)
                    molecule.set_atom_properties(
                        0, int(kind == "charge"), int(kind == "lone_pairs"),
                        int(kind == "radical_electrons"), None,
                    )
                    point = molecule.atom_annotation_position(0, kind)
                    molecule.select_atoms(set())
                original = molecule.snapshot()
                window = self.make_window(
                    tool="select", molecule=molecule,
                    canvas=SimpleNamespace(queue_draw=lambda: None),
                )
                gesture = SimpleNamespace(get_current_event_state=lambda: 0)
                self.click(window, *point)
                self.assertEqual(window.selected_objects, {(kind, 0)})
                MoleculeWindow._drag_begin(window, gesture, *point)
                MoleculeWindow._drag_end(window, gesture, 20, 15)
                moved = molecule.snapshot()
                self.assertNotEqual(moved, original)
                moved_orientation = (
                    molecule.lone_pair_positions(0)[0][2] if kind == "lone_pairs" else 0
                )
                geometry = selection_rotation_geometry(
                    molecule, set(), 1, selected_objects=window.selected_objects
                )
                _, pivot, _, handle, _ = geometry
                dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
                MoleculeWindow._drag_begin(window, gesture, *handle)
                MoleculeWindow._drag_end(window, gesture, -dy - dx, dx - dy)
                rotated = molecule.snapshot()
                self.assertNotEqual(rotated, moved)
                if kind in ("text", "bracket"):
                    collection = molecule.texts if kind == "text" else molecule.brackets
                    self.assertAlmostEqual(collection[0].rotation, 90)
                if kind == "lone_pairs":
                    turned = molecule.lone_pair_positions(0)[0][2] - moved_orientation
                    self.assertAlmostEqual((turned + 180) % 360 - 180, 90)
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), moved)
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), original)
                self.assertTrue(molecule.redo())
                self.assertTrue(molecule.redo())
                self.assertEqual(molecule.snapshot(), rotated)

    def test_rectangle_and_lasso_move_and_rotate_mixed_objects(self):
        for mode in ("rectangle", "freeform"):
            with self.subTest(mode=mode):
                molecule = Molecule()
                first = molecule.add_atom("C", 60, 60)
                second = molecule.add_atom_and_bond(first, "O", 100, 60)
                molecule.add_text("heat", 70, 120)
                molecule.add_arrow(130, 60, 190, 60, "reaction")
                molecule.add_bracket(130, 90, 190, 140)
                molecule.add_stroke([(40, 130), (90, 150)])
                molecule.add_orbital("p", 150, 200)
                molecule.select_atoms(set())
                original = molecule.snapshot()
                window = self.make_window(
                    tool="select", selection_mode=mode, molecule=molecule,
                    canvas=SimpleNamespace(queue_draw=lambda: None),
                )
                gesture = SimpleNamespace(get_current_event_state=lambda: 0)
                MoleculeWindow._drag_begin(window, gesture, 0, 0)
                if mode == "freeform":
                    for x, y in ((250, 0), (250, 250), (0, 250)):
                        MoleculeWindow._drag_update(window, gesture, x, y)
                    end = (0, 0)
                else:
                    end = (250, 250)
                MoleculeWindow._drag_end(window, gesture, *end)
                self.assertEqual(molecule.selected_atoms, {first, second})
                self.assertEqual(window.selected_objects, {
                    ("text", 0), ("arrow", 0), ("bracket", 0),
                    ("stroke", 0), ("orbital", 0),
                })
                original = molecule.snapshot()
                self.click(window, 80, 115)
                MoleculeWindow._drag_begin(window, gesture, 80, 115)
                MoleculeWindow._drag_end(window, gesture, 20, 30)
                self.assertAlmostEqual(molecule.atoms[first].x, 80)
                self.assertAlmostEqual(molecule.texts[0].x, 90)
                self.assertAlmostEqual(molecule.arrows[0].x1, 150)
                self.assertAlmostEqual(molecule.brackets[0].x1, 150)
                self.assertAlmostEqual(molecule.strokes[0].points[0][0], 60)
                self.assertAlmostEqual(molecule.orbitals[0].x, 170)
                moved = molecule.snapshot()
                _, pivot, _, handle, _ = selection_rotation_geometry(
                    molecule, window.selected_bonds, 1,
                    selected_objects=window.selected_objects,
                )
                dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
                MoleculeWindow._drag_begin(window, gesture, *handle)
                MoleculeWindow._drag_end(window, gesture, -dy - dx, dx - dy)
                self.assertAlmostEqual(molecule.texts[0].rotation, 90)
                self.assertAlmostEqual(molecule.brackets[0].rotation, 90)
                self.assertAlmostEqual(molecule.orbitals[0].rotation, 90)
                self.assertAlmostEqual(molecule.arrows[0].x1, molecule.arrows[0].x2)
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), moved)
                self.assertTrue(molecule.undo())
                self.assertEqual(molecule.snapshot(), original)

    def test_selected_bond_can_be_dragged_without_selecting_endpoints(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "O", 160, 100)
        molecule.select_atoms(set())
        window = self.make_window(
            tool="select", selection_mode="bond", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
            bond_buttons={1: SimpleNamespace(set_active=lambda _value: None)},
            bond_stereo_dropdown=SimpleNamespace(set_selected=lambda _value: None),
            _update_bond_tool_preview=lambda: None,
            _updating_bond_controls=False,
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        self.click(window, 130, 100)
        self.assertEqual(window.selected_bonds, {0})
        MoleculeWindow._drag_begin(window, gesture, 130, 100)
        MoleculeWindow._drag_end(window, gesture, 10, 20)
        self.assertEqual((molecule.atoms[first].x, molecule.atoms[first].y), (110, 120))
        self.assertEqual((molecule.atoms[second].x, molecule.atoms[second].y), (170, 120))
        molecule.undo()
        self.assertEqual((molecule.atoms[first].x, molecule.atoms[first].y), (100, 100))

    def test_formatting_controls_apply_only_to_selected_objects(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        molecule.add_atom_and_bond(first, "C", 140, 100)
        molecule.add_text("note", 200, 200)
        window = SimpleNamespace(
            molecule=molecule, selected_bonds=set(), selected_objects=set(),
            _syncing_format=False, text_format={}, _update_ui=lambda: None,
        )
        window._selected_text_indices = MethodType(
            MoleculeWindow._selected_text_indices, window
        )
        MoleculeWindow._apply_text_format(window, bold=True)
        self.assertFalse(molecule.texts[0].bold)
        self.assertTrue(window.text_format["bold"])
        window.selected_objects = {("text", 0)}
        MoleculeWindow._apply_text_format(window, align="right")
        self.assertEqual(molecule.texts[0].align, "right")

    def test_svg_and_chemical_exports_use_only_the_selection(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "O", 160, 100)
        molecule.add_atom_and_bond(second, "C", 200, 140)
        molecule.add_text("note", 300, 300)
        window = SimpleNamespace(
            molecule=molecule, selected_bonds=set(), selected_objects=set(),
            selected_orbital=None, selected_arrow=None,
        )
        window._svg_source = MethodType(MoleculeWindow._svg_source, window)
        molecule.clear_selection()
        self.assertIs(window._svg_source(), molecule)
        self.assertEqual(MoleculeWindow._export_selection(window), (None, None))
        molecule.select_atoms({first, second})
        subset = window._svg_source()
        self.assertIsNot(subset, molecule)
        self.assertEqual((len(subset.atoms), len(subset.bonds), len(subset.texts)), (2, 1, 0))
        self.assertEqual(MoleculeWindow._export_selection(window), ({first, second}, set()))
        self.assertEqual(len(molecule.atoms), 3)

    def test_shift_drag_of_terminal_atom_keeps_original_bond_length(self):
        shift = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK
        )
        plain = SimpleNamespace(get_current_event_state=lambda: 0)
        for gesture, locked in ((shift, True), (plain, False)):
            molecule = Molecule()
            first = molecule.add_atom("C", 100, 100)
            second = molecule.add_atom_and_bond(first, "O", 160, 100)
            molecule.select_atoms({second})
            window = self.make_window(
                tool="select", molecule=molecule,
                canvas=SimpleNamespace(queue_draw=lambda: None),
            )
            MoleculeWindow._drag_begin(window, gesture, 160, 100)
            MoleculeWindow._drag_end(window, gesture, 80, 60)
            atom = molecule.atoms[second]
            self.assertAlmostEqual(hypot(atom.x - 100, atom.y - 100), 60 if locked else hypot(140, 60))
            self.assertAlmostEqual(atom.y - 100, (atom.x - 100) * 60 / 140 if locked else 60)
            molecule.undo()
            self.assertEqual((molecule.atoms[second].x, molecule.atoms[second].y), (160, 100))

    def test_shift_drag_does_not_lock_atom_with_several_bonds(self):
        shift = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.SHIFT_MASK
        )
        molecule = Molecule()
        centre = molecule.add_atom("C", 100, 100)
        molecule.add_atom_and_bond(centre, "O", 160, 100)
        molecule.add_atom_and_bond(centre, "N", 100, 160)
        molecule.select_atoms({centre})
        window = self.make_window(
            tool="select", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        MoleculeWindow._drag_begin(window, shift, 100, 100)
        MoleculeWindow._drag_end(window, shift, 30, 10)
        self.assertEqual((molecule.atoms[centre].x, molecule.atoms[centre].y), (130, 110))

    def test_atom_rotation_rotates_default_electron_annotation(self):
        molecule = Molecule()
        atom = molecule.add_atom("N", 100, 100)
        molecule.set_atom_properties(atom, 0, 1, 0, None)
        molecule.select_atoms({atom})
        before = molecule.snapshot()
        original_position = molecule.atom_annotation_position(atom, "lone_pairs")
        window = self.make_window(
            tool="select", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        _, pivot, _, handle, _ = selection_rotation_geometry(molecule, set(), 1)
        dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
        MoleculeWindow._drag_begin(window, gesture, *handle)
        MoleculeWindow._drag_end(window, gesture, -dy - dx, dx - dy)
        x, y = molecule.atom_annotation_position(atom, "lone_pairs")
        self.assertAlmostEqual(x, 100 - (original_position[1] - 100))
        self.assertAlmostEqual(y, 100 + (original_position[0] - 100))
        # The pair turns with the atom and so stays tangential to it.
        self.assertAlmostEqual(molecule.atoms[atom].lone_pair_rotation, 0)
        self.assertAlmostEqual(molecule.lone_pair_positions(atom)[0][2], 0)
        molecule.undo()
        self.assertEqual(molecule.snapshot(), before)

    def test_orbital_single_selection_moves_and_rotates_with_existing_handle(self):
        molecule = Molecule()
        molecule.add_orbital("p", 100, 100)
        window = self.make_window(
            tool="select", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        self.click(window, 100, 100)
        MoleculeWindow._drag_begin(window, gesture, 100, 100)
        MoleculeWindow._drag_end(window, gesture, 20, 10)
        self.assertEqual((molecule.orbitals[0].x, molecule.orbitals[0].y), (120, 110))
        handle = (120, 110 - molecule.orbitals[0].height / 2 - 18)
        MoleculeWindow._drag_begin(window, gesture, *handle)
        MoleculeWindow._drag_end(window, gesture, 45, 45)
        self.assertAlmostEqual(molecule.orbitals[0].rotation, 90)
        molecule.undo()
        self.assertAlmostEqual(molecule.orbitals[0].rotation, 0)
        molecule.undo()
        self.assertEqual((molecule.orbitals[0].x, molecule.orbitals[0].y), (100, 100))

    def test_orbital_selection_box_hugs_outline_and_resize_handle_tracks_pointer(self):
        from model import orbital_half_extents, orbital_selection_half_extents

        for kind in ("hybrid", "lobe", "p", "d"):
            molecule = Molecule()
            molecule.add_orbital(kind, 100, 100)
            orbital = molecule.orbitals[0]
            window = self.make_window(
                tool="select", molecule=molecule,
                canvas=SimpleNamespace(queue_draw=lambda: None),
            )
            gesture = SimpleNamespace(get_current_event_state=lambda: 0)
            self.click(window, orbital.x, orbital.y)
            half_width, half_height = orbital_half_extents(orbital)
            top_left = (orbital.x - half_width, orbital.y - half_height)
            box_width, box_height = orbital_selection_half_extents(orbital)
            handle = (orbital.x + box_width, orbital.y + box_height)
            self.assertTrue(molecule.orbital_resize_handle(0, *handle, radius=1), kind)
            MoleculeWindow._drag_begin(window, gesture, *handle)
            MoleculeWindow._drag_end(window, gesture, 12, 12)
            half_width, half_height = orbital_half_extents(orbital)
            # The opposite outline corner stays put while the handle follows the pointer.
            self.assertAlmostEqual(orbital.x - half_width, top_left[0], msg=kind)
            self.assertAlmostEqual(orbital.y - half_height, top_left[1], msg=kind)
            box_width, box_height = orbital_selection_half_extents(orbital)
            self.assertAlmostEqual(orbital.x + box_width, handle[0] + 12, msg=kind)
            self.assertAlmostEqual(orbital.y + box_height, handle[1] + 12, msg=kind)

    def test_rotated_text_and_bracket_remain_hittable_and_erasable(self):
        molecule = Molecule()
        molecule.add_text("label", 100, 100)
        molecule.add_bracket(150, 100, 210, 160)
        molecule.texts[0].rotation = 90
        molecule.brackets[0].rotation = 90
        self.assertEqual(molecule.nearest_text(105, 110, radius=5), 0)
        self.assertEqual(molecule.nearest_bracket(180, 100, radius=5), 0)
        self.assertTrue(molecule.remove_annotation_near(180, 100, radius=5))
        self.assertEqual(len(molecule.brackets), 0)

    def test_mixed_delete_is_one_undoable_action(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 60, 60)
        second = molecule.add_atom_and_bond(first, "C", 100, 60)
        molecule.add_text("heat", 70, 120)
        molecule.add_arrow(130, 60, 190, 60, "reaction")
        molecule.select_atoms({first, second})
        before = molecule.snapshot()
        window = self.make_window(
            tool="select", molecule=molecule, selected_bonds={0},
            selected_objects={("text", 0), ("arrow", 0)},
        )
        MoleculeWindow._key_pressed(window, None, Gdk.KEY_Delete, 0, 0)
        self.assertEqual((len(molecule.atoms), len(molecule.bonds),
                          len(molecule.texts), len(molecule.arrows)), (0, 0, 0, 0))
        self.assertTrue(molecule.undo())
        self.assertEqual(molecule.snapshot(), before)

    def test_shift_click_can_add_and_remove_objects_from_selection(self):
        molecule = Molecule()
        molecule.add_arrow(40, 40, 100, 40, "reaction")
        molecule.add_text("heat", 120, 45)
        molecule.add_orbital("p", 220, 100)
        window = self.make_window(
            tool="select", molecule=molecule,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        shift = Gdk.ModifierType.SHIFT_MASK
        gesture = SimpleNamespace(get_current_event_state=lambda: shift)
        self.click(window, 70, 40)
        self.click(window, 130, 40, shift)
        self.click(window, 220, 100, shift)
        self.assertEqual(window.selected_objects, {
            ("arrow", 0), ("text", 0), ("orbital", 0),
        })
        self.click(window, 220, 100, shift)
        MoleculeWindow._drag_begin(window, gesture, 220, 100)
        self.assertEqual(window.selected_objects, {("arrow", 0), ("text", 0)})
        self.assertIsNone(window.drag_state)

    def test_selection_handle_rotates_freely_and_undoes_as_one_action(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "N", 142, 100)
        molecule.set_atom_annotation_position(second, "charge", 152, 100)
        molecule.select_atoms({first, second})
        window = self.make_window(
            tool="select", molecule=molecule, drag_state=None,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        window._drag_update = MethodType(MoleculeWindow._drag_update, window)
        selected, pivot, _, handle, _ = selection_rotation_geometry(molecule, set(), 1)
        gesture = SimpleNamespace(get_current_event_state=lambda: 0)
        angle = pi * 40 / 180
        dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
        offset_x = dx * cos(angle) - dy * sin(angle) - dx
        offset_y = dx * sin(angle) + dy * cos(angle) - dy

        self.click(window, *handle)
        self.assertEqual(molecule.selected_atoms, selected)
        MoleculeWindow._drag_begin(window, gesture, *handle)
        MoleculeWindow._drag_update(window, gesture, offset_x, offset_y)
        MoleculeWindow._drag_end(window, gesture, offset_x, offset_y)

        self.assertAlmostEqual(molecule.atoms[second].x, pivot[0] + 21 * cos(angle))
        self.assertAlmostEqual(molecule.atoms[second].y, pivot[1] + 21 * sin(angle))
        self.assertAlmostEqual(molecule.atoms[second].charge_offset[0], 10 * cos(angle))
        molecule.undo()
        self.assertAlmostEqual(molecule.atoms[second].x, 142)
        self.assertAlmostEqual(molecule.atoms[second].y, 100)
        self.assertEqual(molecule.atoms[second].charge_offset, (10, 0))
        molecule.redo()
        self.assertAlmostEqual(molecule.atoms[second].y, pivot[1] + 21 * sin(angle))

    def test_ctrl_rotation_snaps_and_preserves_a_fragment_attachment(self):
        molecule = Molecule()
        anchor = molecule.add_atom("C", 100, 100)
        neighbor = molecule.add_atom_and_bond(anchor, "C", 100, 142)
        moving = molecule.add_atom_and_bond(anchor, "C", 142, 100)
        end = molecule.add_atom_and_bond(moving, "C", 184, 100)
        molecule.select_atoms({moving, end})
        window = self.make_window(
            tool="select", molecule=molecule, drag_state=None,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        window._drag_update = MethodType(MoleculeWindow._drag_update, window)
        _, pivot, _, handle, _ = selection_rotation_geometry(molecule, set(), 1)
        gesture = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.CONTROL_MASK
        )
        angle = -20 * pi / 180
        dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
        offset_x = dx * cos(angle) - dy * sin(angle) - dx
        offset_y = dx * sin(angle) + dy * cos(angle) - dy

        MoleculeWindow._drag_begin(window, gesture, *handle)
        MoleculeWindow._drag_update(window, gesture, offset_x, offset_y)
        MoleculeWindow._drag_end(window, gesture, offset_x, offset_y)

        self.assertEqual((molecule.atoms[anchor].x, molecule.atoms[anchor].y), (100, 100))
        self.assertEqual((molecule.atoms[neighbor].x, molecule.atoms[neighbor].y), (100, 142))
        self.assertAlmostEqual(molecule.atoms[moving].x, 100 + 42 * cos(-pi / 6))
        self.assertAlmostEqual(molecule.atoms[moving].y, 100 + 42 * sin(-pi / 6))
        self.assertAlmostEqual(hypot(
            molecule.atoms[end].x - molecule.atoms[moving].x,
            molecule.atoms[end].y - molecule.atoms[moving].y,
        ), 42)

    def test_ctrl_rotates_bond_selection_at_zoom_in_30_degree_steps(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "C", 142, 100)
        molecule.select_atoms(set())
        window = self.make_window(
            tool="select", selection_mode="bond", molecule=molecule, zoom=2,
            selected_bonds={0}, selected_bond=0, drag_state=None,
            _point=lambda x, y: (x / 2, y / 2),
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        window._drag_update = MethodType(MoleculeWindow._drag_update, window)
        _, pivot, _, handle, _ = selection_rotation_geometry(molecule, {0}, 2)
        gesture = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.CONTROL_MASK
        )
        angle = 40 * pi / 180
        dx, dy = handle[0] - pivot[0], handle[1] - pivot[1]
        offset_x = 2 * (dx * cos(angle) - dy * sin(angle) - dx)
        offset_y = 2 * (dx * sin(angle) + dy * cos(angle) - dy)

        MoleculeWindow._drag_begin(window, gesture, handle[0] * 2, handle[1] * 2)
        MoleculeWindow._drag_end(window, gesture, offset_x, offset_y)

        self.assertAlmostEqual(molecule.atoms[second].x, pivot[0] + 21 * cos(pi / 6))
        self.assertAlmostEqual(molecule.atoms[second].y, pivot[1] + 21 * sin(pi / 6))
        self.assertEqual(window.selected_bonds, {0})

    def test_ctrl_click_without_drag_does_not_change_selection_geometry(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 100)
        second = molecule.add_atom_and_bond(first, "C", 140, 112)
        molecule.select_atoms({first, second})
        window = self.make_window(
            tool="select", molecule=molecule, drag_state=None,
            canvas=SimpleNamespace(queue_draw=lambda: None),
        )
        window._drag_update = MethodType(MoleculeWindow._drag_update, window)
        _, _, _, handle, _ = selection_rotation_geometry(molecule, set(), 1)
        gesture = SimpleNamespace(
            get_current_event_state=lambda: Gdk.ModifierType.CONTROL_MASK
        )
        before = molecule.snapshot()

        self.click(window, *handle, Gdk.ModifierType.CONTROL_MASK)
        MoleculeWindow._drag_begin(window, gesture, *handle)
        MoleculeWindow._drag_end(window, gesture, 0, 0)

        self.assertEqual(molecule.snapshot(), before)

    def test_rotation_handle_stays_visible_at_top_of_canvas(self):
        molecule = Molecule()
        first = molecule.add_atom("C", 100, 15)
        second = molecule.add_atom_and_bond(first, "C", 142, 15)
        molecule.select_atoms({first, second})

        _, _, bounds, handle, _ = selection_rotation_geometry(molecule, set(), 1)

        self.assertGreater(handle[1], bounds[3])

    def test_selection_mode_choice_activates_tool(self):
        calls = []
        window = SimpleNamespace(
            selection_mode="rectangle",
            tool_buttons={"select": SimpleNamespace(
                set_active=lambda active: calls.append(("active", active))
            )},
            selection_mode_popover=SimpleNamespace(
                popdown=lambda: calls.append(("popdown",))
            ),
            _update_ui=lambda: calls.append(("update",)),
        )

        MoleculeWindow._choose_selection_mode(
            window, SimpleNamespace(get_active=lambda: True), "freeform"
        )

        self.assertEqual(window.selection_mode, "freeform")
        self.assertEqual(calls, [("active", True), ("popdown",), ("update",)])

    def test_select_and_ring_toolbar_previews_render(self):
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 28, 24)
        MoleculeWindow._draw_select_tool_preview(
            None, None, cairo.Context(surface), 28, 24
        )
        surface.flush()
        self.assertTrue(any(surface.get_data()))

    def test_every_ring_template_choice_has_a_renderable_picture(self):
        window = SimpleNamespace(cp_metal="Fe")
        for template in (*RING_TEMPLATES, "cp-metal-fragment"):
            with self.subTest(template=template):
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 52, 48)
                MoleculeWindow._draw_ring_template_preview(
                    window, None, cairo.Context(surface), 52, 48, template
                )
                surface.flush()
                self.assertTrue(any(surface.get_data()))

    def test_double_bonds_follow_acs_centering_offset_and_shortening(self):
        bond_length, spacing = 42, DOUBLE_BOND_SPACING
        c, s = bond_length * cos(pi / 6), bond_length / 2

        def layout(atoms, bonds, labelled=()):
            molecule = Molecule()
            for symbol, x, y in atoms:
                molecule.add_atom(symbol, 100 + x, 100 + y)
            for first, second, order in bonds:
                molecule.add_bond(first, second, order)
            neighbors = [[] for _ in molecule.atoms]
            for bond in molecule.bonds:
                neighbors[bond.first].append(bond.second)
                neighbors[bond.second].append(bond.first)
            edge = tuple(sorted((molecule.bonds[0].first, molecule.bonds[0].second)))
            inward = ring_bond_inward_directions(molecule, set()).get(edge)
            return double_bond_lines(molecule, 0, neighbors, inward, set(labelled), spacing)

        ethylene = layout([("C", 0, 0), ("C", bond_length, 0)], [(0, 1, 2)])
        self.assertEqual([round(line[0], 6) for line in ethylene], [-spacing / 2, spacing / 2])
        isobutylene = layout([("C", 0, 0), ("C", -c, s), ("C", 0, -bond_length), ("C", c, s)],
                             [(0, 1, 2), (0, 2, 1), (0, 3, 1)])
        self.assertEqual(sorted(round(line[0], 6) for line in isobutylene),
                         [-spacing / 2, spacing / 2])
        # Centered lines meet the substituent bonds instead of overshooting them.
        self.assertTrue(all(line[1] < 0 for line in isobutylene))

        # Propene: main line plus a second line on the methyl side, shortened only there.
        propene = layout([("C", 0, 0), ("C", -c, s), ("C", c, s)], [(1, 0, 2), (0, 2, 1)])
        (main, inner) = propene
        self.assertEqual(main, (0.0, 0.0, 0.0))
        self.assertGreater(inner[0], 0)  # this bond's normal points toward the methyl
        self.assertEqual(inner[1], 0.0)
        self.assertAlmostEqual(inner[2], spacing / 3 ** 0.5, places=6)  # 120° bisector

        # cis-2-Butene: the second line sits on the substituent side; ring bonds go inside.
        cis = layout([("C", 0, 0), ("C", 0, bond_length), ("C", c, -s), ("C", c, bond_length + s)],
                     [(0, 1, 2), (0, 2, 1), (1, 3, 1)])
        self.assertLess(cis[1][0], 0)  # normal of a downward bond points to -x
        self.assertGreater(min(cis[1][1:]), 0)
        imine = layout([("N", 0, 0), ("C", 0, bond_length), ("C", c, -s),
                        ("C", c, bond_length + s)], [(0, 1, 2), (0, 2, 1), (1, 3, 1)],
                       labelled={0})
        self.assertEqual(imine[1][1], 0.0)
        self.assertGreater(imine[1][2], 0)

        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexene")
        neighbors = [[] for _ in molecule.atoms]
        for bond in molecule.bonds:
            neighbors[bond.first].append(bond.second)
            neighbors[bond.second].append(bond.first)
        index = next(i for i, bond in enumerate(molecule.bonds) if bond.order == 2)
        bond = molecule.bonds[index]
        edge = tuple(sorted((bond.first, bond.second)))
        direction = ring_bond_inward_directions(molecule, set())[edge]
        _, inner = double_bond_lines(molecule, index, neighbors, direction, set(), spacing)
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        normal = (first.y - second.y, second.x - first.x)
        self.assertGreater(inner[0] * (normal[0] * direction[0] + normal[1] * direction[1]), 0)
        self.assertGreater(inner[1], 0)
        self.assertGreater(inner[2], 0)

    def test_multiple_bond_inside_ring_offsets_toward_ring_interior(self):
        molecule = Molecule()
        molecule.add_ring(100, 100, template="cyclohexene")

        directions = ring_bond_inward_directions(molecule, set())

        bond = molecule.bonds[0]
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        direction = directions[tuple(sorted((bond.first, bond.second)))]
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        center = (
            sum(atom.x for atom in molecule.atoms) / len(molecule.atoms),
            sum(atom.y for atom in molecule.atoms) / len(molecule.atoms),
        )
        self.assertGreater(
            direction[0] * (center[0] - midpoint[0])
            + direction[1] * (center[1] - midpoint[1]),
            0,
        )

    def test_tool_choice_menus_open_only_on_double_click(self):
        popup_calls = []
        activation_calls = []
        state_calls = []
        gesture = SimpleNamespace(
            set_state=lambda state: state_calls.append(state)
        )
        window = SimpleNamespace(
            selection_mode_popover=SimpleNamespace(
                popup=lambda: popup_calls.append("select")
            ),
            bond_style_popover=SimpleNamespace(popup=lambda: popup_calls.append("bond")),
            arrow_type_popover=SimpleNamespace(popup=lambda: popup_calls.append("arrow")),
            orbital_choice_popover=SimpleNamespace(
                popup=lambda: popup_calls.append("orbital")
            ),
            atom_modifier_popover=SimpleNamespace(
                popup=lambda: popup_calls.append("charge")
            ),
            tool_buttons={
                "select": SimpleNamespace(set_active=lambda active: activation_calls.append(("select", active))),
                "bond": SimpleNamespace(set_active=lambda active: activation_calls.append(("bond", active))),
                "charge": SimpleNamespace(set_active=lambda active: activation_calls.append(("charge", active))),
                "arrow": SimpleNamespace(set_active=lambda active: activation_calls.append(("arrow", active))),
                "orbital": SimpleNamespace(set_active=lambda active: activation_calls.append(("orbital", active))),
            },
        )

        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 1, 0, 0, "bond"
        )
        self.assertEqual(popup_calls, [])
        self.assertEqual(activation_calls, [])

        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 2, 0, 0, "select"
        )
        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 2, 0, 0, "bond"
        )
        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 2, 0, 0, "charge"
        )
        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 2, 0, 0, "arrow"
        )
        MoleculeWindow._tool_button_double_clicked(
            window, gesture, 2, 0, 0, "orbital"
        )

        self.assertEqual(
            popup_calls, ["select", "bond", "charge", "arrow", "orbital"]
        )
        self.assertEqual(
            activation_calls,
            [
                ("select", True),
                ("bond", True),
                ("charge", True),
                ("arrow", True),
                ("orbital", True),
            ],
        )
        self.assertEqual(
            state_calls,
            [
                Gtk.EventSequenceState.CLAIMED,
                Gtk.EventSequenceState.CLAIMED,
                Gtk.EventSequenceState.CLAIMED,
                Gtk.EventSequenceState.CLAIMED,
                Gtk.EventSequenceState.CLAIMED,
            ],
        )

    def test_individual_ring_buttons_are_ordered_by_size_and_select_templates(self):
        from main import RING_BUTTONS, TOOL_BUTTONS
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        self.assertEqual(
            [tool for tool, _ in RING_BUTTONS],
            ["ring:cyclopropane", "ring:cyclobutane", "ring:cyclopentane",
             "ring:cyclopentadiene", "benzene", "ring:cyclohexane",
             "ring:cyclohexane-chair-a", "ring:cyclohexane-chair-b",
             "ring:cycloheptane", "ring:cyclooctane", "ring:adamantyl"],
        )
        self.assertNotIn("ring", [tool for tool, _, _ in TOOL_BUTTONS])
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.RingButtons")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            self.assertNotIn("ring", window.tool_buttons)
            for tool, _label in RING_BUTTONS:
                self.assertIn(tool, window.tool_buttons)
            expected = {
                "ring:cyclopropane": (3, 3), "ring:cyclobutane": (4, 4),
                "ring:cyclopentane": (5, 5), "ring:cyclopentadiene": (5, 5),
                "ring:cyclohexane": (6, 6), "ring:cyclohexane-chair-a": (6, 6),
                "ring:cyclohexane-chair-b": (6, 6), "ring:cycloheptane": (7, 7),
                "ring:cyclooctane": (8, 8), "ring:adamantyl": (10, 12),
            }
            for tool, (atoms, bonds) in expected.items():
                window.tool_buttons[tool].set_active(True)
                self.assertEqual((window.tool, window.ring_template), ("ring", tool[5:]))
                window.molecule = Molecule()
                click = SimpleNamespace(get_current_event_state=lambda: 0)
                window._canvas_clicked(click, 1, 300, 300)
                self.assertEqual(
                    (len(window.molecule.atoms), len(window.molecule.bonds)), (atoms, bonds),
                    tool,
                )
            window.tool_buttons["benzene"].set_active(True)
            self.assertEqual(window.tool, "benzene")
            window.molecule = Molecule()
            window._canvas_clicked(click, 1, 300, 300)
            self.assertEqual(len(window.molecule.atoms), 6)
        finally:
            window.destroy()
            app.quit()

    def test_orbital_lobes_hybrids_and_dz2_render_from_the_nucleus(self):
        from main import ORBITAL_KINDS, draw_orbital
        from model import ORBITAL_KIND_IDS

        self.assertEqual({kind for kind, _ in ORBITAL_KINDS}, set(ORBITAL_KIND_IDS))

        def ink(kind, appearance="white-black", phase_style="solid"):
            molecule = Molecule()
            molecule.add_orbital(kind, 60, 100, appearance, phase_style)
            surface = cairo.ImageSurface(cairo.FORMAT_RGB24, 120, 200)
            context = cairo.Context(surface)
            context.set_source_rgb(1, 1, 1)
            context.paint()
            draw_orbital(context, molecule.orbitals[0])
            data, stride = surface.get_data(), surface.get_stride()
            return {(x, y) for y in range(200) for x in range(120)
                    if data[y * stride + 4 * x + 1] < 128}

        for kind in ORBITAL_KIND_IDS:
            for appearance in ("black-white", "white-black"):
                for phase_style in ("solid", "shaded"):
                    self.assertTrue(ink(kind, appearance, phase_style), kind)
        lobe = ink("lobe")
        self.assertLessEqual(max(y for _x, y in lobe), 102)
        self.assertTrue(any(abs(x - 60) <= 2 and 97 <= y <= 101 for x, y in lobe))
        hybrid = ink("hybrid")
        self.assertGreater(max(y for _x, y in hybrid), 115)
        self.assertLess(min(y for _x, y in hybrid), 55)
        # Light-phase d_z² lobes get a filled, dark torus band at the waist.
        band = {(x, y) for x in range(82, 88) for y in range(101, 105)}
        for phase_style in ("solid", "shaded"):
            dark = ink("dz2", "white-black", phase_style)
            self.assertGreater(len(band & dark), 0.8 * len(band), phase_style)

    def test_orbital_menu_choice_updates_preview_configuration(self):
        calls = []
        choice = ("dz2", "white-black", "solid")
        window = SimpleNamespace(
            orbital_choice_popover=SimpleNamespace(
                popdown=lambda: calls.append(("popdown",))
            ),
            tool_buttons={
                "orbital": SimpleNamespace(
                    set_active=lambda active: calls.append(("active", active))
                )
            },
            _update_ui=lambda: calls.append(("update",)),
        )

        MoleculeWindow._choose_orbital_choice(
            window, SimpleNamespace(get_active=lambda: True), choice
        )

        self.assertEqual(
            (
                window.orbital_kind,
                window.orbital_appearance,
                window.orbital_phase_style,
            ),
            choice,
        )
        self.assertIn(("active", True), calls)
        self.assertIn(("popdown",), calls)
        self.assertIn(("update",), calls)

    def test_arrow_menu_choice_updates_preview_and_curve_control(self):
        calls = []
        window = SimpleNamespace(
            arrow_type="reaction",
            arrow_curvature_scale=SimpleNamespace(
                set_sensitive=lambda enabled: calls.append(("curve", enabled))
            ),
            arrow_tool_preview=SimpleNamespace(
                queue_draw=lambda: calls.append(("preview",))
            ),
            arrow_type_popover=SimpleNamespace(
                popdown=lambda: calls.append(("popdown",))
            ),
            tool_buttons={
                "arrow": SimpleNamespace(
                    set_active=lambda active: calls.append(("active", active)),
                    set_tooltip_text=lambda text: calls.append(("tooltip", text)),
                )
            },
            _update_ui=lambda: calls.append(("update",)),
        )
        window._update_ui = lambda: (
            calls.append(("update",)),
            MoleculeWindow._update_arrow_tool_preview(window),
        )

        MoleculeWindow._choose_arrow_type(window, None, 6)

        self.assertEqual(window.arrow_type, "curved")
        self.assertIn(("curve", True), calls)
        self.assertIn(("active", True), calls)
        self.assertIn(("preview",), calls)
        self.assertIn(("popdown",), calls)
        self.assertIn(("update",), calls)

    def test_plain_bond_menu_restores_single_after_other_styles(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.SingleBondTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            plain_button = window.bond_style_popover.get_child().get_first_child()
            self.assertEqual(plain_button.get_label(), "Single bond (plain)")
            for kind in (1.5, 2.5, 2, 3):
                with self.subTest(kind=kind):
                    window._choose_bond_kind(None, kind)
                    plain_button.emit("clicked")
                    self.assertEqual(
                        (window.bond_order, window.bond_partial, window.bond_stereo),
                        (1, False, "plain"),
                    )
                    self.assertTrue(window.bond_buttons[1].get_active())
                    first = window.molecule.add_atom("C", 100, 100)
                    second = window.molecule.add_atom("C", 140, 100)
                    window._draw_bond_between(first, second)
                    bond = window.molecule.bonds[-1]
                    self.assertEqual((bond.order, bond.partial, bond.stereo),
                                     (1, False, "plain"))
            window._choose_bond_stereo(None, 1)
            plain_button.emit("clicked")
            self.assertEqual(window.bond_stereo, "plain")

            first = window.molecule.add_atom("C", 200, 100)
            second = window.molecule.add_atom("C", 240, 100)
            window.molecule.add_bond(first, second, partial=True)
            window._draw_bond_between(first, second)
            bond = window.molecule.bonds[-1]
            self.assertEqual((bond.order, bond.partial), (1, False))
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()

    def test_color_tool_removed_and_partial_bond_choices_select_bond_order(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.PartialBondTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            self.assertNotIn("color", window.tool_buttons)
            for kind, order, partial in ((1.5, 1, True), (2.5, 2, True), (3, 3, False)):
                window._choose_bond_kind(None, kind)
                self.assertEqual((window.bond_order, window.bond_partial), (order, partial))
            first = window.molecule.add_atom("C", 100, 100)
            window.molecule.add_atom_and_bond(first, "C", 140, 100, partial=True)
            window.molecule.select_atoms({first})
            window._apply_text_format(font_family="Serif", font_size=24)
            self.assertEqual(window.molecule.atoms[first].font_size, 24)
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 300, 200)
            window._draw(None, cairo.Context(surface), 300, 200)
        finally:
            window.input_executor.shutdown(wait=True)
            window.destroy()


if __name__ == "__main__":
    unittest.main()
