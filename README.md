# JDRaw

A lightweight (but fairly damn functional) native chemistry sketcher for Linux, 
built with Python, GTK 4, and libadwaita. Future versions will optimize
visualization, image rendering for publication, and incorporate additional 
chemoinformatic modules for data science efforts.

## Run

On Ubuntu, install the GTK Python bindings if they are not already present:

```bash
sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1 python3-cairo
sudo apt install python3-rdkit openbabel
sudo apt install python3-gi-cairo
```

Open Babel supplies InChI generation on Ubuntu builds of RDKit that omit InChI
support. For offline IUPAC-name input, also install OPSIN and Java:

```bash
sudo apt install libopsin-java default-jre-headless
```


Then launch the app:

```bash
cd ~/SPECIFIED-DIRECTORY
python3 main.py
```

## Drawing

- **Molecule input:** use the header button to add a molecule from a SMILES
  string (canonical or noncanonical) or an IUPAC name. Name conversion uses
  OPSIN locally and requires the optional packages above. The structure is
  added alongside the existing sketch and can be undone in one step.
  Isotopes, atom maps, wildcard atoms, double-bond stereochemistry, and other
  details the sketcher cannot preserve are reported rather than silently lost.
- **Bond:** click a start point and then an endpoint, or click-drag between
  endpoints. Empty endpoints create carbon atoms. Each completed bond clears
  the start, so click the desired attachment atom to begin the next bond.
  New bond directions snap to 15° increments, whether or not they start at an
  existing atom. Standard bond placement uses the average existing bond length;
  check **Freeform bond placement** to draw bonds at any length. Joining two
  existing atoms leaves their positions unchanged.
  Press Esc to cancel a pending start. The Bond tool button previews the
  selected bond order and stereochemistry; double-click it to choose plain,
  solid-wedge, hashed, or wavy bonds. Drawing over a plain single bond upgrades
  it to a double bond.
- **Atom labels:** select an atom and choose **Text**, or click an atom with
  Text active. Enter a case-sensitive element symbol (for example `Fe`) or
  functional-group abbreviation and press Enter. Ambiguous symbols such as
  `Ac` and `Ts` prompt for element or group. Select an atom and type an element
  symbol directly as an alternative; the inspector also offers a periodic table.
- **Hover element keys:** with the pointer over an atom, press a letter (case
  does not matter) to change its element: A Al, B B, C C, D Pd, E Ir, F F,
  G Ru, H H, I Si, J I, K K, L Cl, M Mn, N N, O O, P P, Q Mo, R Br, S S,
  T Te, U Cu, V V, W W, Y Y, Z Zn. Carbon is then labeled explicitly with its
  hydrogens. Repeating the same key over a heteroatom reduces its displayed and
  exported hydrogen count by one, down to zero. The reduction remains relative
  to the automatically inferred count as bonding changes; undo restores it.
  This does not change bond types: RDKit may interpret a hydrogen-deficient
  atom connected by ordinary single bonds as a radical rather than a dative
  complex. These keys take precedence over tool shortcuts while hovering an
  atom, and each change is one undoable step.
- **Elements:** choose an element with the inspector's periodic table, the Text tool, or hover keys.
- **Functional groups:** supported abbreviations are `Me`, `Et`, `nPr`, `iPr`,
  `nBu`, `iBu`, `sBu`, `tBu`, `Ph`, `Bn`, `OH`, `OMe`, `OEt`, `OPh`, `OtBu`,
  `OBn`, `NH2`, `NHMe`, `NMe2`, `NHBoc`, `NHTs`, `SH`, `SMe`, `Ac`, `COMe`,
  `CHO`, `CH2OH`, `CONH2`, `COOH`, `CO2H`, `CO2Me`, `CO2Et`, `CO2tBu`,
  `CO2Bn`, `OAc`, `Boc`, `Cbz`, `Ts`, `Ms`, `OTs`, `OMs`, `TMS`, `CF3`,
  `CN`, and `NO2`. Each represents a terminal group attached by one single
  bond; analysis and chemistry exports expand it to its full structure.
  An unrecognized label or incompatible attachment is outlined with a red
  dashed box and reported as undefined in analysis and chemistry exports.
- **Charge:** the Draw tool defaults to a plus sign. Double-click to choose
  positive charge, negative charge, a radical electron, or a lone pair; click
  an existing atom to apply the selected annotation. Repeated clicks add charge
  units, radical electrons, or lone pairs. In **Select**, drag a charge or
  electron annotation to reposition it.
- **Atom properties:** select one atom to set formal charge, displayed lone
  pairs, radical electrons, and absolute R/S chirality. RDKit uses charge,
  radical, and stereochemistry when generating SMILES. Lone pairs are drawing
  annotations; SMILES and InChI infer them from bonding and charge.
- **Analysis:** the right inspector reports the Hill-ordered molecular formula,
  exact mass (amu), molecular weight (g/mol), and elemental mass percentages.
  It analyzes the full sketch by default and switches to the selected atoms or
  bonds when a structure is selected.
- **Ring buttons:** individual buttons with ring pictures, ordered by size:
  cyclopropane, cyclobutane, cyclopentane, cyclopentadiene, benzene,
  cyclohexane (flat), cyclohexane chair, mirror-image chair, cycloheptane,
  cyclooctane and adamantyl. A grey preview follows the pointer; click empty
  canvas to place
  a ring, an atom to include it, or a bond to fuse the ring to it. If the
  atom cannot be a compatible ring vertex, the ring attaches by a single
  bond instead; common atoms with no remaining valence are rejected. Adamantyl
  is a substituent: on an atom it bonds through the tertiary (1-) carbon, on
  empty canvas it places adamantane, and it cannot fuse to a bond. Other
  rings (pyridine, indole, etc.) can be created via Molecule input.
- **Benzene:** click empty canvas to place benzene, a compatible carbon atom
  to include it in the ring, another suitable atom to attach by a single bond,
  or a carbon–carbon bond to fuse the ring to that bond.
  The tool validates fused aromatic bonding and reports incompatible sites;
  each placement can be undone in one step.
- **Implicit hydrogens:** heteroatom labels display inferred hydrogen counts
  (for example, NH with a subscripted 2), updating with bonding and formal
  charge. Charged carbons are labeled explicitly with inferred hydrogens.
  Molecular bonds are clipped behind their own atom labels without an opaque
  background, so other objects behind the labels remain visible.
  Chemistry exports infer valence-completing hydrogens on carbon; carbon
  radicals and neutral carbons with lone-pair annotations do not receive
  inferred hydrogens. Explicit template hydrogens are retained except when a
  heteroatom is charged, in which case its hydrogens are inferred instead.
- **Bond editing:** in Select, click a bond to select it, then use the bond
  order or stereochemistry controls to change the existing bond. Choose plain,
  solid-wedge (above), hashed (behind), or wavy (undefined stereochemistry);
  draw wedges outward from the stereocenter. RDKit uses wedge direction and
  sketch geometry to encode stereochemistry in SMILES/InChI.
- In **Select**, drag atoms or their charge, lone-pair, and radical annotations
  to reposition them. Annotation positions move with their atom and are
  undoable.
  Hold **Shift** while dragging a single atom that has one bond to keep that
  bond at its original length.
- **3D perspective:** click **3D rotate** in the Draw section, then drag a
  rectangle around the atoms to rotate. Drag any selected atom or bond to tilt
  the selection interactively; drag elsewhere to select a different region.
  Hold Shift while dragging to constrain rotation to the dominant horizontal
  or vertical direction.
  Each drag is undoable. Press Esc or choose another tool to exit; Esc during
  a drag cancels that drag. The rotation uses the sketch's existing 3D
  coordinates rather than generating a molecular conformation.
- **Orbitals:** the toolbar previews a shaded p orbital by default. Double-click
  the tool to choose among picture previews of s, p, \(d_{xy}\) (viewed along
  z), and \(d_{z^2}\) orbitals, with both phase color arrangements and solid or
  shaded rendering. Click the canvas to place the chosen orbital. In **Select**,
  drag an orbital to move it, use the handle above it to rotate, or its
  lower-right handle to resize it. These edits are undoable.
- **Clean up:** re-lays out the sketch with standard 2D geometry (RDKit depiction,
  including fused, bridged and spiro rings) at the default bond length of 42
  canvas units, so structures are never enlarged. If two or more atoms (or a
  bond) are selected but not the whole sketch, only the selection is cleaned.
- **Text:** click empty canvas to add a free-standing label; click an existing
  label to edit its content, font size, bold, italic, and underline styling.
  Select characters in the label editor and use **x²**, **x₂**, or **Normal**
  to change their baseline. The **Greek** menu inserts uppercase or lowercase
  Greek letters. Labels are single-line; press Enter or **Add label** to save.
- **Arrow:** the toolbar button previews the selected arrow. Double-click it to
  choose reaction, resonance (full arrowheads at both ends), equilibrium or
  biased-equilibrium (half arrowheads), hypothetical-reaction (dashed line with
  a solid head), outlined block-style retrosynthetic, or curved arrow. Arrows
  are black by default; select an arrow and choose a swatch to recolor it. Drag
  to draw; hold Shift to constrain the arrow's endpoints to horizontal, vertical,
  or 45° directions. Curved arrows use the adjustable bend control. For biased
  equilibrium, drag toward the thermodynamically favored side.
- **Bracket:** double-click the button to choose paired or single square or
  curly brackets, parentheses, a dagger, or a double dagger. Drag to size and
  place the selected shape; the button shows the current choice.
- **Pen:** drag to draw a freeform line; the color swatches set its color.
- **Select:** double-click the mouse-pointer button to choose rectangle
  (default), freeform lasso, atom-by-atom, or bond-by-bond selection. In the
  individual modes, click to add items and Shift-click to remove them; click
  empty canvas to clear. Click text, arrows, brackets, pen strokes, orbitals,
  charges, radicals, or lone pairs to select and drag them. Rectangle and
  lasso selections include objects whose centers are enclosed, so molecules
  and annotations can move and rotate together. Use the arrow keys to nudge
  selected items by one canvas unit per keypress; connected bonds stretch when
  only an atom or bond is moved. Each nudge is undoable. Drag the circle outside a
  selection to rotate it in the sketch plane; hold Ctrl to snap to 30°
  increments, or to 120°/180° relative to adjacent bonds for a singly attached
  fragment. A singly attached fragment rotates around its fixed attachment
  atom; other selections rotate around their center. Rotating a fragment with
  multiple attachments can change those bond lengths. Delete removes the
  selected objects as one undoable action.
- **Copy/paste:** select any combination of atoms, bonds, text, arrows,
  brackets, pen strokes, and orbitals, then use the header buttons or Ctrl+C
  and Ctrl+V. Pasted items are selected, offset from the originals, and
  undoable in one step; repeated pastes move further away. Atom annotations
  travel with copied atoms. To paste a charge, radical, or lone pair copied
  independently, select exactly one target atom first. Existing annotations of
  the same kind are not overwritten. JDRaw selections use the system
  clipboard and can be pasted into another JDRaw window or instance.
- **Color:** use the swatches to color selected atoms, selected bonds, or a
  selected arrow. Unselected bonds retain their colors when atoms are recolored.
  Gray swatches use luminosities 60, 120, and 180 on a 0–240 scale.
  **Custom CMYK** lets you click or drag on a color map and hue slider, or
  refine cyan, magenta, yellow, and black percentages from 0 to 100. The
  controls stay in sync; the bottom-left preview shows the RGB color to be
  applied. The custom swatch reuses the last applied choice. CMYK is converted
  approximately to RGB for display and SVG export, without a color profile.
- **Erase:** click an atom, bond, or sketch object to remove it. Removing an
  atom also removes its bonds. Click a charge,
  radical, or lone pair with Erase to remove it without deleting its atom.
  A charge is cleared; repeated clicks remove one radical electron or lone
  pair at a time. These edits can be undone.
- Set single, double, or triple bond order before drawing bonds. The Bond
  Styles menu and the bond-order row also offer **1.5** (one solid, one dashed
  line) and **2.5** (two solid, one dashed line) bonds. Hydrogen counts and
  molecular analysis use fractional bond orders, with charged, fully
  delocalized 1.5-bond rings interpreted using RDKit's aromatic representation.
  Chemistry export treats them as single and double bonds, respectively.
- **Text (the "Q" button):** click an atom to edit its label, click existing
  text to edit it, or drag a box on empty canvas to define a wrapping text
  box and then enter the text. A plain click on empty canvas makes unwrapped text.
- **Atom fonts:** with atoms selected, the Formatting panel's font, size, bold,
  italic, and underline apply to their labels.
- Tool shortcuts: V select, B bond, A atom, R ring, T text, J bracket, Q pen;
  1/2/3 choose bond order, and W/H choose wedge/hashed bonds.
- Undo/redo with Ctrl+Z and Ctrl+Shift+Z.
- **Formatting** (right of the Draw buttons): font type, font size (6–48), Bold /
  Italic / Underline toggles, bond line width, plain or dotted unlabeled atom
  vertices, and left / center / right / justify paragraph alignment. The vertex
  buttons apply to selected atoms and selected bonds' endpoints; with no selection,
  they set the default for newly drawn atoms. Plain vertices are the default.
  Text controls apply to selected text labels (and become the
  defaults for new labels); the line-width box applies to selected bonds, or to all
  bonds without their own width when none are selected. Text labels can be multi-line
  (Shift+Enter in the label dialog); alignment applies within the block.
- **Object:** select atoms, bonds, or sketch objects, then flip horizontally or
  vertically, rotate 180°, scale by a percentage, or rotate by a specified angle
  clockwise or counterclockwise. Transformations use the selection's bounding-box
  center and can be undone. **Invert** turns the selection 180° in the sketch
  plane and reverses its depth: solid and hashed wedges exchange, while plain
  and wavy bonds remain unchanged. Only bonds with both endpoints selected are
  inverted; bonds to unselected atoms keep their styles. Fully selected
  stereocenters have their specified R/S configuration inverted. Flipping mirrors
  the drawing, including text, and also inverts fully selected stereocenters. Transforming
  only part of a molecule can alter bonds to unselected atoms. Scaling normally
  keeps molecular labels, atom marks and bond widths unchanged; check the option
  in the Scale dialog to scale those as well. **Bring to Front** and **Send to
  Back** change the drawing order of the selection relative to other objects,
  retaining the selection's internal order. Selected atoms include their marks
  and bonds between selected atoms; individual bonds and marks can also be
  reordered. Overlapping bonds have a small clear halo around the foreground
  bond, including crossings within one molecule; bonds meeting at a shared atom
  remain joined. Within a molecule at the same stacking level, the later-drawn
  bond is in front. These changes can be undone and are reflected in SVG exports.
- Hold the middle mouse button and drag on the sketchpad to pan the view without
  changing the drawing. Resizing the window gives additional horizontal space;
  the side panels scroll vertically when their controls do not fit.
- **Sessions:** use **File → Save session** or **Save session as** to save a
  `.jdr` file, and **File → Open session** to reopen it. The drawing, selection,
  drawing settings, zoom, pan, and undo/redo history are restored. Ctrl+S saves,
  Ctrl+Shift+S saves as, and Ctrl+O opens. New, open, and close prompt before
  discarding unsaved changes. Session files are limited to 100 MB.
- **Export:** SVG and PDF vector drawings, PNG images, RDKit canonical SMILES,
  InChI, or optimized 3D XYZ coordinates. Visual exports fit the selected atoms,
  bonds, and objects, or the whole sketch if nothing is selected, with padding
  and without the grid or selection highlights. SVG and PDF pages fit the
  drawing; PNG exports use the requested pixel width and height and store the
  requested DPI as image metadata. PNG has a white background; SVG is transparent.
  PNG dimensions are limited to 16–16384 pixels per side and 100 million pixels
  total, with DPI from 1 to 2400. Chemistry exports use the selected atoms or
  bonds, or the whole molecule if neither is selected. Stereocentres with cut
  bonds lose chirality. XYZ includes hydrogens and uses RDKit ETKDG with
  MMFF/UFF optimization.
- Select atom(s) and choose **Change element…** in the inspector to edit them.

Run the model tests with:

```bash
python3 -m unittest discover -s tests
```
