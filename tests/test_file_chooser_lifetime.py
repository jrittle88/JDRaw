import gc
import tempfile
import time
import unittest
from pathlib import Path

from main import JDRawApp, MoleculeWindow
from gi.repository import Gio, GLib, Gtk
from session_file import decode_session


def process_events(duration):
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        while GLib.MainContext.default().pending():
            GLib.MainContext.default().iteration(False)
        time.sleep(0.005)


class FileChooserLifetimeTests(unittest.TestCase):
    def test_save_as_keeps_chooser_alive_until_response(self):
        if not Gtk.init_check():
            self.skipTest("GTK display unavailable")
        app = JDRawApp()
        app.set_application_id("org.jdraw.JDRaw.FileChooserLifetimeTests")
        app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
        self.assertTrue(app.register(None))
        window = MoleculeWindow(app)
        try:
            window.molecule.add_atom("N", 50, 50)
            window._save_session_as()
            gc.collect()
            self.assertEqual(len(window._native_file_choosers), 1)
            chooser = next(iter(window._native_file_choosers))
            self.assertTrue(chooser.get_visible())
            process_events(0.25)
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "drawing.jdr"
                chooser.set_current_folder(Gio.File.new_for_path(directory))
                chooser.set_current_name(target.name)
                process_events(0.25)
                self.assertEqual(chooser.get_file().get_path(), str(target))
                chooser.emit("response", Gtk.ResponseType.ACCEPT)
                self.assertFalse(window._native_file_choosers)
                self.assertEqual(window.session_path, str(target))
                self.assertEqual(decode_session(target.read_bytes()).state.atoms[0].symbol, "N")
        finally:
            for chooser in list(window._native_file_choosers):
                chooser.destroy()
            window._native_file_choosers.clear()
            window.input_executor.shutdown(wait=True)
            window.destroy()

