# JDRaw

A lightweight (but fairly damn functional) native chemistry sketcher for Linux, 
built with Python, GTK 4, and libadwaita. Future versions will optimize
visualization, image rendering for publication, and incorporate additional 
chemoinformatic modules for data science efforts.

## Install as a package (Ubuntu 24.04)

```bash
packaging/build_deb.sh            # optional version argument, default 1.0.0
sudo apt install ./dist/jdraw_1.0.0_all.deb
```

This adds JDRaw to the application menu and a `jdraw` command, and apt installs
the libraries it needs (internet required unless they are already installed).
The package holds only JDRaw itself, so it can be copied to another Ubuntu 24.04
computer. The IUPAC button still needs internet for its PubChem lookup.
Remove it with `sudo apt remove jdraw`.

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
  If the visible sketchpad has no free space, the structure is still added,
  just to the right of the drawing (outside the view), and the status bar
  asks you to zoom out or scroll to see it. This also applies to pasted
  SMILES/InChI text.
  E/Z double bonds (`C/C=C/C`) are drawn with the matching geometry. Isotopes,
  atom maps, wildcard atoms, and other details the sketcher cannot preserve
  are reported rather than silently lost.
- **Bond:** click a start point and then an endpoint, or click-drag between
  endpoints. Empty endpoints create carbon atoms. Each completed bond clears
  the start, so click the desired attachment atom to begin the next bond.
  New bond directions snap to 15° increments, whether or not they start at an
  existing atom. Standard bond placement uses the average existing bond length;
  check **Freeform bond placement** to draw bonds at any length. Joining two
  existing atoms leaves their positions unchanged.
  Enable **Click to add bonds** to place a vertical bond with one click on empty
  canvas. Clicking its starting atom again adds bonds clockwise and then
  counterclockwise at 120° from the first. Clicking an existing atom uses an
  available 120° direction relative to one of its bonds, and connects to an
  existing atom at the endpoint if present. Clicked bonds use the
  average bond length (42 canvas units if there are no bonds); dragging remains
  available and follows the standard/freeform setting. If no 120° direction is
  available, the status bar reports the problem.
  Press Esc to cancel a pending start. The Bond tool button previews the
  selected bond order and stereochemistry; double-click it to choose plain,
  solid-wedge, hashed, or wavy bonds. Drawing over a plain single bond upgrades
  it to a double bond.
  Double bonds follow ACS/ChemDraw conventions: they are centered when
  neither end has exactly one other bond (ethylene, isobutylene, ketone C=O);
  otherwise the main line joins the atoms and a shorter second line sits inside
  the ring or on the side with more substituents (on the right for ties).
- **Atom labels:** select an atom and choose **Text**, or click an atom with
  Text active. Enter a case-sensitive element symbol (for example `Fe`) or
  functional-group abbreviation and press Enter. Ambiguous symbols such as
  `Ac` and `Ts` prompt for element or group. Select an atom and type an element
  symbol directly as an alternative; the inspector also offers a periodic table.
- **Hover element keys:** with the pointer over an atom, press a letter (case
  does not matter) to change its element: A Al, B B, C C, D Pd, E Ir, F F,
  G Ru, H H, I Si, J I, K K, L Cl, M Mn, N N, O O, P P, Q Mo, R Br, S S,
  T Te, U Cu, V V, W W, Y Y, Z Zn. Carbon is then labeled explicitly with its
  hydrogens. Repeating the same key over a heteroatom, or pressing C over a
  carbon already labeled with an explicit C, reduces its displayed and
  exported hydrogen count by one, down to zero (for example, CH2 → CH → C for
  an N-heterocyclic carbene carbon). The reduction remains relative
  to the automatically inferred count as bonding changes; undo restores it.
  This does not change bond types: RDKit may interpret a hydrogen-deficient
  atom connected by ordinary single bonds as a radical rather than a dative
  complex. These keys take precedence over tool shortcuts while hovering an
  atom, and each change is one undoable step.
- **Hover bond keys:** with the pointer over the middle of a bond, press 1, 2 or
  3 for a single, double or triple bond, W for a wedge (toward the viewer), H
  for a hashed bond (away from the viewer) or Y for a wavy bond (unspecified
  stereochemistry). Pressing W or H again on the same wedge or hashed bond
  swaps its narrow end. Near either end of the bond, letters still change the
  atom's element. Each change is one undoable step.
- **Elements:** choose an element with the inspector's periodic table, the Text tool, or hover keys.
- **Functional groups:** supported abbreviations are `Me`, `Et`, `nPr`, `iPr`,
  `nBu`, `iBu`, `sBu`, `tBu`, `Ph`, `Bn`, `OH`, `OMe`, `OEt`, `OPh`, `OtBu`,
  `OBn`, `NH2`, `NHMe`, `NMe2`, `NHBoc`, `NHTs`, `SH`, `SMe`, `Ac`, `COMe`,
  `CHO`, `CH2OH`, `CONH2`, `COOH`, `CO2H`, `CO2Me`, `CO2Et`, `CO2tBu`,
  `CO2Bn`, `OAc`, `Boc`, `Cbz`, `Ts`, `Ms`, `OTs`, `OMs`, `TMS`, `CF3`,
  `CN`, and `NO2`. Each represents a terminal group attached by one single
  bond; analysis and chemistry exports expand it to its full structure.
  Groups rooted at N, O, S, or P (such as `NH2`, `NMe2`, `OH`, `OMe`, `SMe`)
  may also have extra single bonds, for example to a metal; they keep their
  hydrogens (an ethylenediamine `NH2` stays NH2 when bonded to Co).
- **Condensed formula labels:** labels that combine elements with standard
  abbreviations are read automatically, for example `PEt2`, `P(iPr)2`,
  `P(i-Pr)2`, `PtBu2`, `PCy2`, `NiPr2`, `SiMe3`, `CH2OMe`, `COPh`, `SO2Me`,
  `(CH2)3OH`, `C2H5`, and labels written toward the left such as `Et2P`,
  `H2N`, `MeO`, or `MeO2C`. Besides the groups above, `Pr`, `Bu` (with `n-`,
  `i-`, `s-`, `t-`, `sec-`, `tert-` prefixes), `Cy`, `Bz` (benzoyl), `Piv`,
  `Mes`, `Tol`, `Dipp`, `Ad`, `Tf`, `OTf`, `TES`, `TBS`/`TBDMS`, `TIPS`,
  `TBDPS`, `PMB`, `Tr`/`Trt`, and `Bpin` are recognized. Written hydrogens are
  taken literally, `CO`/`SO2` after a carbon or sulfur are read as oxo groups,
  and a label whose first atom has free valence (`CH2`, `PMe`) may bridge
  several bonds. Numerals in these labels are drawn as subscripts, and the
  formula, mass, and exports include every atom.
- **Dative bonds and adducts:** a neutral N, O, S, P, or halogen drawn with
  one bond more than its normal valence is treated as a donor. Its single
  bonds to metals become dative bonds (exported as `->` in SMILES), and a bond
  to a four-coordinate B, Al, Ga, In, or Tl becomes a charge-separated adduct
  (Me3P–BH3 is exported as `C[P+](C)(C)[BH3-]`). Donors keep their normal
  hydrogen count, so a phosphine bonded to a metal is shown as P, not PH.
  SMILES input accepts dative bonds and draws them as single bonds.
  An unrecognized label or incompatible attachment is outlined with a red
  dashed box and reported as undefined in analysis and chemistry exports.
- **Charge:** the Draw tool defaults to a plus sign. Double-click to choose
  positive charge, negative charge, a radical electron, or a lone pair; click
  an existing atom to apply the selected annotation. Repeated clicks add charge
  units, radical electrons, or lone pairs. Each lone pair is placed in the most
  open space next to the element symbol (away from bonds, attached H, charges,
  and other pairs), with its two dots side by side, tangential to the atom.
  Click and hold on the atom to swing the new pair around it; release to place
  it (one undo step). Radical electrons follow the same rules, whether added with
  this tool or the **Radical electrons** field: a new radical goes into the most
  open space around the element symbol (away from bonds, attached H, the charge,
  and lone pairs), just clear of the label, and two or more electrons sit side by
  side across that direction. Extra electrons keep the radical's direction, and
  later edits do not move it. Charges (+, −, 2+, …) are likewise placed in
  white space next to the element symbol, clear of bonds, neighbouring atoms,
  lone pairs and radicals, preferring the upper right when it is free. In **Select**, drag a charge or
  electron annotation to reposition it; each lone pair drags and erases on its
  own, while mark size and layer apply to all of an atom's pairs. Select one or more marks and use
  **Formatting → Mark size (%)** to resize them without changing the atom or
  other marks; 100% is the original size. The change is undoable.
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
  rectangle around the atoms to rotate. Double-click the 3D rotate button to
  choose a freeform lasso instead, or switch back to rectangle selection. This
  choice is independent of the Select tool's selection mode.
  A successful **3D optimized conformer** cleanup switches to 3D rotate with
  the cleaned atoms selected, ready to drag.
- **Select default:** switching to the Select tool from another tool selects
  the object (atoms and bonds, text, arrow, bracket, orbital, or stroke) that
  was drawn last.
  Drag any selected atom or bond to tumble the selection along the mouse path;
  drag elsewhere to select a different region. Changing direction continues
  from the current orientation.
  Hold Shift while dragging a fragment attached by exactly one bond to rotate
  it around that bond; the dominant horizontal or vertical mouse movement
  controls the angle. The attachment bond stays fixed in 3D. For selections
  with no attachment or multiple attachments, Shift instead constrains rotation
  to the initial dominant horizontal or vertical direction. Pressing or
  releasing Shift during a drag doesn't reset the orientation.
  Each drag is undoable. Press Esc or choose another tool to exit; Esc during
  a drag cancels that drag. The rotation uses the sketch's existing 3D
  coordinates rather than generating a molecular conformation.
- **Orbitals:** the toolbar previews a shaded p orbital by default. Double-click
  the tool to choose among picture previews of s, p, \(d_{xy}\) (viewed along
  z), \(d_{z^2}\) (teardrop lobes with a ring at the waist), \(d_{z^2}\) with
  the torus seen edge-on, a single wavefunction lobe, and a hybrid (sp³-type)
  orbital with a large lobe and a small opposite-phase lobe. Each comes in both
  phase color arrangements, solid or shaded. Click the canvas to place the chosen
  orbital; single lobes and hybrids are placed with their tip (the nucleus) at
  the click point, pointing up, so they can be rotated into position. In **Select**,
  drag an orbital to move it, use the handle above it to rotate, or its
  lower-right handle to resize it (s and \(d_{xy}\) resize uniformly). The
  selection box follows each orbital's drawn outline. These edits are undoable.
- **Clean up:** choose one of three modes from the header menu:
  - **2D standard (flat rings)** uses RDKit's conventional 2D layout, including
    flat cyclohexane hexagons and fused, bridged and spiro rings. Bond lengths
    are normalized to 42 canvas units and ordinary chain angles to 120° where
    appropriate. This is ACS-style geometry, not an ACS print-size or font preset.
  - **2D cyclohexane chairs** uses chair drawings for isolated and simply fused,
    saturated all-carbon six-membered rings, including rings fused to aromatics.
    Bridged or spiro chair systems and incompatible multi-ring junctions are
    reported as unsupported rather than drawn incorrectly.
  - **3D optimized conformer** generates reproducible RDKit ETKDG conformers
    and optimizes them with MMFF94s, or UFF where MMFF parameters are unavailable.
    Three-coordinate nitrogens are held trigonal planar when they are bonded to
    an aromatic ring (for example anilines and N-aryl piperidines), belong to
    an aromatic or conjugated five- or six-membered heterocycle (pyrrole,
    imidazole, pyrazole, triazoles, indole, pyridones, unsaturated NHCs), or
    are bonded to a carbene carbon (including saturated NHCs); other amines
    remain pyramidal.
    It searches more conformers for fused cyclohexanes, favors chair geometry
    for fully saturated six-membered carbon rings, and chooses the lowest
    energy among candidates with the most chairs. If no all-chair conformer is
    found, it keeps the best available geometry and warns. A ring sharing a
    bond with benzene is not fully saturated and is not forced into a full
    chair. The initial view favors readable chair silhouettes where atoms can
    still be kept apart. The result has genuine 3D coordinates for **3D rotate**,
    scaled to an average 42-unit bond length.
    Clear drawn alkene geometry and specified atom stereochemistry are retained.
    It is a plausible conformer, not a guarantee of the experimental structure
    or a global energy minimum. Unspecified stereochemistry is reported but is
    not assigned to the molecular graph. Partial bond orders and structures
    without suitable parameters are reported as unsupported.
    Metals and other elements outside MMFF94s/UFF (for example Fe, Ni, Pd, Au,
    Hg, Xe) are given ideal VSEPR geometries based on their number of bonded
    sites: 2 linear, 3 trigonal planar, 4 tetrahedral, 5 trigonal bipyramidal,
    6 octahedral, 7 pentagonal bipyramidal, 8 square antiprismatic, and evenly
    spread polyhedra above that. The polyhedron is oriented to match the drawn
    bond directions, and the ligands are optimized around the fixed center
    with each donor's lone pair or free valence pointing at the metal. A
    contiguous η-bonded ligand such as cyclopentadienyl counts as one site
    through its centroid, so ferrocene becomes a linear sandwich. Lone pairs
    drawn on p-block centers handled this way occupy sites (XeF4 with two lone
    pairs is square planar). d-electron counts are not considered, so
    4-coordinate Pd(II) or Pt(II) is drawn tetrahedral rather than square planar.
    For geometry only, an uncharged atom drawn with exactly one bond more than
    any valence it allows is given the implied charge, and a warning names it:
    four-bonded N (ammonium) and three-bonded O become cations, and
    four-bonded B becomes an anion. Charged atoms drawn with explicit charges,
    such as carbocations and carbanions, are used as drawn.
    Conformers are generated and optimized in parallel batches. If no better
    geometry is found for 1 minute, the search stops, the best geometry so far
    (or the best unconverged one) is drawn, and the status bar notes that it
    is a non-idealized geometry.
  If atoms or bonds are selected, only those atoms move; otherwise the entire
  sketch is cleaned. 3D conformers are calculated using each complete connected
  molecule, but a partial selection can distort attachment geometry or
  stereochemistry. In either 2D mode moved atoms are flattened to z=0. Cleanup
  is undoable. Wedges and hashes may be reversed to preserve their interpreted
  stereochemistry in the new view; cleanup is rejected if stereochemistry
  cannot be preserved.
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
  or 45° directions. Curved arrows use the adjustable bend control, which ranges from gentle arcs to deep arcs sweeping up to 270° in either direction. For biased
  equilibrium, drag toward the thermodynamically favored side.
- **Bracket:** double-click the button to choose paired or single square or
  curly brackets, parentheses, a dagger, or a double dagger. Drag to size and
  place the selected shape; the button shows the current choice.
- **Shapes:** double-click the button to choose a rectangle, rounded rectangle,
  ellipse, 90°/120°/180°/270° arc, plain line, bold line, or wavy line, and to
  toggle **Dashed**, **Shadow** (grey drop shadow), and **Filled** (light tint of
  the current color; rectangles and ellipses only). Drag to draw. Hold Ctrl to
  make squares, circles, circular arcs, or lines snapped to 15° steps. Shapes can
  be selected, moved, rotated, scaled, copied, erased, layered, and saved like
  brackets.
- **Metallocene:** double-click the button to choose a staggered sandwich
  (ferrocene), an eclipsed sandwich, or a half-sandwich (CpM), then click empty
  canvas to place it. Each Cp ring is drawn in perspective with shaded front
  faces and an aromatic ellipse; one dashed line joins each ring centroid to the
  metal. Chemically every ring carbon is an sp² CH bonded η⁵ to the metal, so
  ferrocene analyzes as C10H10Fe. Fe and the ring carbons can be changed like any
  other atom. Ring atoms, bonds, or a whole η⁵ link can be erased, and new bonds can be drawn from
  any atom. Cleanup leaves metallocene units in their perspective drawing.
- **Pen:** drag to draw a freeform line; the color swatches set its color.
- **Select:** double-click the mouse-pointer button to choose rectangle
  (default), freeform lasso, atom-by-atom, or bond-by-bond selection. In the
  individual modes, click to add items and Ctrl- or Shift-click to remove them; click
  empty canvas to clear. Click text, arrows, brackets, pen strokes, orbitals,
  charges, radicals, or lone pairs to select and drag them. Rectangle and
  lasso selections include objects whose centers are enclosed, so molecules
  and annotations can move and rotate together. Hold Ctrl (or Shift) while
  drawing further rectangles or lassos to add their atoms, bonds, and objects
  to the current selection; Ctrl-click (or Shift-click) a selected atom, bond, or
  object to deselect just that item (a deselected atom also drops its bonds),
  or an unselected one to add it. Use the arrow keys to nudge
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
  If the clipboard holds text instead, Ctrl+V (or the paste button) reads it
  as a SMILES string (any valid form, not only canonical; a trailing name
  such as `CCO ethanol` is ignored) or a full `InChI=` string, and places the
  structure in free space on the sketchpad as one undoable step. InChI uses
  RDKit's InChI support or, when that is absent, Open Babel (`obabel`).
  E/Z and atom stereochemistry are kept. SMILES and InChI exports read
  E/Z from the drawn alkene geometry, so a pasted (E)- or (Z)-alkene copies
  back out unchanged. Unrecognized text, InChIKeys, and multi-line text are reported in the status
  bar below the sketchpad. Text fields keep their normal paste behavior.
  Every pasted or added structure (JDRaw clipboard, SMILES/InChI text, or
  the Molecule input dialog) switches to the Select tool and is selected
  (atoms, bonds, and objects), so it can be dragged, rotated, or edited at once.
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
  line) and **2.5** (two solid, one dashed line) bonds. Connected (cumulated)
  1.5 and 2.5 bonds keep their dashed lines on the same side of the chain,
  whichever way each bond was drawn. Hydrogen counts and
  molecular analysis use fractional bond orders, with charged, fully
  delocalized 1.5-bond rings interpreted using RDKit's aromatic representation.
  Chemistry export treats them as single and double bonds, respectively.
- **Text (the "Q" button):** click an atom to edit its label, click existing
  text to edit it, or drag a box on empty canvas to define a wrapping text
  box and then enter the text. A plain click on empty canvas makes unwrapped text.
- **Atom fonts:** with atoms selected, the Formatting panel's font, size, bold,
  italic, and underline apply to their labels.
- Tool shortcuts: V select, B bond, A atom, R ring, T text, J bracket, U shapes, M metallocene, Q pen;
  1/2/3 choose bond order, and W/H choose wedge/hashed bonds (when not hovering a bond or atom).
- Select everything on the sketchpad (atoms, bonds, text, arrows, brackets,
  orbitals, and pen strokes) with Ctrl+A. This switches to the Select tool so
  the selection can be moved, copied, recolored, or deleted at once.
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
- Roll the mouse wheel (middle button) over the sketchpad to zoom in or out
  between 50% and 200%. Zoom is centered on the pointer and does not change the
  drawing.
- **Help:** open the **Help** menu next to **File** in the header and choose **JDRaw Help…** (or press F1) to open a
  separate, scrollable window describing the tools, hover keys, and shortcuts.
- **Sessions:** use **File → Save session** or **Save session as** to save a
  `.jdr` file, and **File → Open session** to reopen it. The drawing, selection,
  drawing settings, zoom, pan, and undo/redo history are restored. Ctrl+S saves,
  Ctrl+Shift+S saves as, and Ctrl+O opens. New, open, and close prompt before
  discarding unsaved changes. Session files are limited to 100 MB.
- **IUPAC name:** the **IUPAC** button left of **Export** names the selected
  molecule (or the whole sketch if nothing is selected). JDRaw computes the
  structure's standard InChIKey, looks up PubChem's IUPAC name for it, and then
  parses that name back with the local OPSIN and accepts it only if it gives the
  same InChI as the drawing; the window says when the name could not be checked.
  The name appears in a window with a **Copy** button. If no name can be
  generated (no internet connection, a compound PubChem does not know, a name
  that describes a different structure, or a structure without an InChI), the
  window explains why. PubChem's names follow IUPAC rules but are computed, so
  they are not always the strict 2013 preferred IUPAC name. Select a single
  molecule for best results; a mixture is named as its components joined by `;`.
- **Export:** SVG and PDF vector drawings, PNG images, RDKit canonical SMILES,
  InChI, or optimized 3D XYZ coordinates. Visual exports fit the selected atoms,
  bonds, and objects, or the whole sketch if nothing is selected, with padding
  and without the grid or selection highlights. SVG and PDF pages fit the
  drawing; PNG exports use the requested pixel width and height and store the
  requested DPI as image metadata. PNG has a white background; SVG is transparent.
  PNG dimensions are limited to 16–16384 pixels per side and 100 million pixels
  total, with DPI from 1 to 2400. Chemistry exports use the selected atoms or
  bonds, or the whole molecule if neither is selected. Stereocentres with cut
  bonds lose chirality. XYZ export first runs a **3D cleanup** on the
  exported atoms unless they already have one (an atom added in 2D afterwards
  triggers a fresh cleanup); the file then follows that drawn conformation,
  scaled to angstrom, with hydrogens added and bond lengths relaxed by
  MMFF/UFF (metal-complex heavy atoms keep their cleanup geometry). If the 3D
  cleanup is not possible (e.g. 1.5 bonds), XYZ falls back to an RDKit ETKDG
  conformer with MMFF/UFF optimization.
- Select atom(s) and choose **Change element…** in the inspector to edit them.

Run the model tests with:

```bash
python3 -m unittest discover -s tests
```
