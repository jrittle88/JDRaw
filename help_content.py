"""Text shown in JDRaw's Help window, grouped as (section, [(topic, description)])."""

HELP_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Getting started", (
        ("Choose a tool", "Click a tool in the Draw panel on the left. Double-click Bond, "
         "Charge, Arrow, Bracket, Shapes, Orbital, Metallocene, Select or 3D rotate to "
         "choose a variant."),
        ("Undo / redo", "Ctrl+Z undoes and Ctrl+Shift+Z (or Ctrl+Y) redoes any change."),
        ("Pan and zoom", "Drag with the middle mouse button to pan. Roll the mouse wheel over "
         "the sketchpad to zoom between 50% and 200%."),
        ("Status bar", "Messages and errors appear in the bar below the sketchpad."),
    )),
    ("Drawing molecules", (
        ("Bond", "Click a start point and then an end point, or drag between them. Empty "
         "end points create carbon atoms. Directions snap to 15° steps. Drawing over a "
         "single bond makes it double. Draw wedges outward from the stereocentre."),
        ("Rings and benzene", "Pick a ring button, then click empty canvas to place it, an "
         "atom to include it, or a bond to fuse the ring to that bond."),
        ("Charge", "Double-click to choose +, −, radical or lone pair, then click an atom. "
         "Repeated clicks add more."),
        ("Atom labels", "Click an atom with Text, or select one atom and type a symbol. "
         "Abbreviations such as Me, Et, Ph, Bn, Bz and labels like PPh2 are understood."),
        ("Molecule input", "Use the header button to add a structure from SMILES or an "
         "IUPAC name."),
        ("Metallocene", "Double-click to choose staggered, eclipsed or half-sandwich, then "
         "click. Ring carbons and the metal can be changed or erased like any atom."),
    )),
    ("Hover keys", (
        ("Over an atom", "Press a letter to change the element: A Al, B B, C C, D Pd, E Ir, "
         "F F, G Ru, H H, I Si, J I, K K, L Cl, M Mn, N N, O O, P P, Q Mo, R Br, S S, "
         "T Te, U Cu, V V, W W, Y Y, Z Zn. Repeating the key removes one hydrogen."),
        ("Over a bond", "1 single, 2 double, 3 triple, W wedge (toward viewer), H hashed "
         "(away from viewer), Y wavy (unspecified). Pressing W or H again flips the wedge. "
         "Near either end of the bond, letters change the atom instead."),
    )),
    ("Annotations and shapes", (
        ("Text", "Click to add a label, drag a box for wrapping text, or click existing "
         "text to edit it. Use x², x₂ and the Greek menu in the editor."),
        ("Arrow", "Double-click to choose reaction, resonance, equilibrium, retrosynthetic, "
         "dashed or curved arrows, then drag. Shift constrains the direction; the bend "
         "control sets the curvature of curved arrows."),
        ("Bracket", "Double-click to choose brackets, parentheses or daggers, then drag."),
        ("Shapes", "Double-click to choose rectangles, ellipses, arcs and lines, and to "
         "toggle Dashed, Shadow and Filled. Hold Ctrl for squares, circles or 15° lines."),
        ("Orbital", "Double-click to choose s, p, d, lobe or hybrid orbitals, then click. "
         "In Select, drag to move and use the handles to rotate or resize."),
        ("Pen", "Drag to draw a freeform line."),
        ("Erase", "Click an atom, bond, mark or object to remove it."),
    )),
    ("Selecting and editing", (
        ("Select", "Drag a rectangle (or lasso; double-click Select to change mode). Ctrl "
         "or Shift adds to the selection; Ctrl-click a selected item to deselect it. "
         "Ctrl+A selects everything."),
        ("Move and rotate", "Drag a selection to move it, drag the circle outside it to "
         "rotate (Ctrl snaps), and use the arrow keys to nudge. Delete removes it."),
        ("Color and formatting", "Use the colour swatches and the Formatting panel for "
         "fonts, line widths and alignment of the selection."),
        ("Object menu", "Flip, rotate, scale, invert, or change the stacking order of the "
         "selection."),
        ("3D rotate", "Drag a rectangle around atoms, then drag to tumble them in 3D."),
        ("Clean up", "Choose 2D standard, 2D cyclohexane chairs, or an optimized 3D "
         "conformer from the header menu."),
    )),
    ("Clipboard and files", (
        ("Copy / paste", "Ctrl+C and Ctrl+V copy and paste selections, also between JDRaw "
         "windows. Pasting SMILES or InChI text adds that structure."),
        ("Sessions", "File → Open / Save session (Ctrl+O, Ctrl+S, Ctrl+Shift+S) stores "
         "the drawing and its undo history in a .jdr file."),
        ("Export", "Export SVG, PDF, PNG, SMILES, InChI or 3D XYZ. Exports use the "
         "selection, or everything if nothing is selected. XYZ export runs a 3D cleanup "
         "first if the molecule has not had one, and saves that conformation."),
        ("IUPAC name", "The IUPAC button (left of Export) looks up the selected molecule, "
         "or the whole sketch, on PubChem by InChIKey and shows a copyable name. OPSIN "
         "checks that the name gives back the drawn structure. Needs an internet "
         "connection; the window explains when no name is available."),
    )),
    ("Keyboard shortcuts", (
        ("Tools", "V Select, B Bond, R Ring, T Text, G Arrow, J Bracket, U Shapes, "
         "M Metallocene, Q Pen, E Erase (when not hovering an atom or bond)."),
        ("Bond defaults", "1 / 2 / 3 set the bond order and W / H set wedge / hashed for "
         "new bonds when nothing is hovered."),
        ("Other", "Esc cancels the current action, + / − zoom, F1 opens this help."),
    )),
)
