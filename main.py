from __future__ import annotations

import io
import math
import os
import re
import struct
import sys
import tempfile
import zlib
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cairo
import gi

gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk, Pango

from chemistry import (
    ChemistryExportError,
    ChemistryInputError,
    IupacNameError,
    iupac_name,
    add_benzene_fused_to_bond,
    analyze_molecule,
    canonical_smiles,
    cleanup_3d_coordinates,
    explicit_hydrogen_count,
    implicit_hydrogen_counts,
    inchi_string,
    molecule_from_clipboard_text,
    molecule_from_input,
    preserve_cleanup_stereochemistry,
    has_3d_cleanup,
    xyz_coordinates,
)
from model import (
    MAX_ARROW_CURVATURE, CLOSED_SHAPE_KINDS, curved_arrow_points, LINE_SHAPE_KINDS, SHAPE_KINDS, arc_aspect,
    ATOM_ANNOTATION_SCALE_FIELDS, BRACKET_KINDS, DEFAULT_BOND_WIDTH, ELEMENT_SYMBOLS, FUNCTIONAL_GROUPS,
    group_definition, group_description, is_group_atom,
    LONE_PAIR_DOT_RADIUS, LONE_PAIR_DOT_SPACING, RADICAL_DOT_RADIUS, RADICAL_DOT_SPACING,
    ArrowAnnotation, Atom, BracketAnnotation, COLORS, METALLOCENE_KINDS, Molecule,
    ORBITAL_DEFAULT_SIZES,
    ORBITAL_EXTENT_FRACTIONS, ORBITAL_ROTATION_HANDLE_GAP, SQUARE_ORBITAL_KINDS,
    OrbitalAnnotation, orbital_selection_half_extents,
    RING_TEMPLATES, TEXT_LINE_SPACING, bracket_paths, cmyk_to_rgb_hex, color_hex,
    snap_bond_angle,
)
from sketch_clipboard import (
    MAX_BYTES, MIME_TYPE, copy_selection, decode, encode, paste_selection,
)
from help_content import HELP_SECTIONS
from session_file import MAX_SESSION_BYTES, Session, SessionSettings, decode_session, encode_session


APP_ID = "org.jdraw.JDRaw"
ROTATION_DEGREES_PER_PIXEL = 0.6


@dataclass
class Rotation3DDrag:
    atoms: set[int]
    attachment: tuple[int, int] | None
    offset: tuple[float, float] = (0, 0)
    horizontal: bool | None = None


TOOLS = (
    ("select", "Select", "mouse-pointer"),
    ("bond", "Bond", "chain-link"),
    ("charge", "Charge", "list-add"),
    ("ring", "Ring", "view-grid"),
    ("benzene", "Benzene", "view-grid"),
    ("text", "Text", "insert-text"),
    ("arrow", "Arrow", "go-next"),
    ("bracket", "Bracket", "insert-object"),
    ("shape", "Shapes", "draw-rectangle"),
    ("pen", "Pen", "draw-freehand"),
    ("erase", "Erase", "edit-delete"),
    ("orbital", "Orbital", "media-record"),
    ("metallocene", "Metallocene", "view-grid"),
    ("rotate-3d", "3D rotate", "object-rotate-right"),
)
HOVER_ELEMENT_KEYS = {
    "a": "Al", "b": "B", "c": "C", "d": "Pd", "e": "Ir", "f": "F", "g": "Ru",
    "h": "H", "i": "Si", "j": "I", "k": "K", "l": "Cl", "m": "Mn", "n": "N",
    "o": "O", "p": "P", "q": "Mo", "r": "Br", "s": "S", "t": "Te", "u": "Cu",
    "v": "V", "w": "W", "y": "Y", "z": "Zn",
}
HOVER_BOND_KEYS = {
    "1": (1, "plain"), "2": (2, "plain"), "3": (3, "plain"),
    "w": (1, "wedge"), "h": (1, "hashed"), "y": (1, "wavy"),
}
HOVER_BOND_RADIUS = 10.0
HOVER_BOND_ATOM_RADIUS = 10.0
RING_BUTTONS = (
    ("ring:cyclopropane", "Cyclopropane"),
    ("ring:cyclobutane", "Cyclobutane"),
    ("ring:cyclopentane", "Cyclopentane"),
    ("ring:cyclopentadiene", "Cyclopentadiene"),
    ("benzene", "Benzene"),
    ("ring:cyclohexane", "Cyclohexane (flat)"),
    ("ring:cyclohexane-chair-a", "Cyclohexane chair"),
    ("ring:cyclohexane-chair-b", "Cyclohexane chair (mirror image)"),
    ("ring:cycloheptane", "Cycloheptane"),
    ("ring:cyclooctane", "Cyclooctane"),
    ("ring:adamantyl", "Adamantyl (attaches at the 1-position)"),
)
METALLOCENE_CHOICES = (
    ("staggered", "Staggered sandwich (ferrocene)"),
    ("eclipsed", "Eclipsed sandwich"),
    ("half-sandwich", "Half-sandwich (CpM)"),
)
BRACKET_CHOICES = (
    ("square-pair", "Square brackets"),
    ("square-left", "Left square bracket"),
    ("square-right", "Right square bracket"),
    ("curly-pair", "Curly brackets"),
    ("curly-left", "Left curly bracket"),
    ("curly-right", "Right curly bracket"),
    ("parentheses", "Parentheses"),
    ("dagger", "Dagger"),
    ("double-dagger", "Double dagger"),
)
SHAPE_CHOICES = (
    ("rectangle", "Rectangle"),
    ("rounded-rectangle", "Rounded rectangle"),
    ("ellipse", "Ellipse"),
    ("line", "Line"),
    ("line-bold", "Bold line"),
    ("arc-90", "90° arc"),
    ("arc-120", "120° arc"),
    ("arc-180", "180° arc"),
    ("arc-270", "270° arc"),
    ("line-wavy", "Wavy line"),
)
TOOL_BUTTONS = tuple(
    entry
    for tool, label, icon in TOOLS
    for entry in (
        [(rid, rlabel, "view-grid") for rid, rlabel in RING_BUTTONS]
        if tool == "ring" else [] if tool == "benzene" else [(tool, label, icon)]
    )
)
ATOM_MODIFIER_CHOICES = (
    ("positive", "Positive charge (+)", "+"),
    ("negative", "Negative charge (-)", "-"),
    ("radical", "Radical electron", "•"),
    ("lone-pair", "Lone pair", ":"),
)
ATOM_MODIFIER_LABELS = {
    modifier: label for modifier, label, _symbol in ATOM_MODIFIER_CHOICES
}
ATOM_MODIFIER_SYMBOLS = {
    modifier: symbol for modifier, _label, symbol in ATOM_MODIFIER_CHOICES
}
SELECTION_MODES = (
    ("rectangle", "Rectangle"),
    ("freeform", "Freeform lasso"),
    ("atom", "Atom by atom"),
    ("bond", "Bond by bond"),
)
BOND_STEREO_CHOICES = (
    ("plain", "Plain"),
    ("wedge", "Solid wedge (above)"),
    ("hashed", "Hashed wedge (behind)"),
    ("wavy", "Wavy (undefined)"),
)
ARROW_TYPES = (
    ("reaction", "Reaction"),
    ("equilibrium", "Equilibrium"),
    ("biased-equilibrium", "Biased equilibrium"),
    ("resonance", "Resonance"),
    ("hypothetical", "Hypothetical rxn"),
    ("retrosynthetic", "Retrosynthetic (block)"),
    ("curved", "Curved arrow"),
)
ORBITAL_KINDS = (
    ("s", "s orbital"),
    ("p", "p orbital"),
    ("d", "d_xy orbital"),
    ("dz2", "d_z² orbital"),
    ("dz2-edge", "d_z² orbital (torus edge-on)"),
    ("lobe", "single wavefunction lobe"),
    ("hybrid", "hybrid (sp³-type) orbital"),
)
ORBITAL_APPEARANCES = (
    ("black-white", "Black phase · white opposite phase"),
    ("white-black", "White phase · black opposite phase"),
)
ORBITAL_PHASE_STYLES = (
    ("solid", "Solid phases (s style)"),
    ("shaded", "Shaded phases (p style)"),
)
PERIODIC_ROWS = (
    ((0, "H"), (17, "He")),
    ((0, "Li"), (1, "Be"), (12, "B"), (13, "C"), (14, "N"), (15, "O"),
     (16, "F"), (17, "Ne")),
    ((0, "Na"), (1, "Mg"), (12, "Al"), (13, "Si"), (14, "P"), (15, "S"),
     (16, "Cl"), (17, "Ar")),
    tuple(enumerate(("K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co",
                     "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr"))),
    tuple(enumerate(("Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
                     "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe"))),
    tuple(enumerate(("Cs", "Ba", "La", "Hf", "Ta", "W", "Re", "Os", "Ir",
                     "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"))),
    tuple(enumerate(("Fr", "Ra", "Ac", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
                     "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"))),
)
PERIODIC_SERIES = (
    ("Lanthanides", ("Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
                     "Ho", "Er", "Tm", "Yb", "Lu")),
    ("Actinides", ("Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
                   "Es", "Fm", "Md", "No", "Lr")),
)


def load_styles() -> None:
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    provider = Gtk.CssProvider()
    provider.load_from_string(css)
    Gtk.StyleContext.add_provider_for_display(
        Gdk.Display.get_default(),
        provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )


def set_source_color(context: cairo.Context, color: str) -> None:
    value = color_hex(color).lstrip("#")
    context.set_source_rgb(
        int(value[0:2], 16) / 255,
        int(value[2:4], 16) / 255,
        int(value[4:6], 16) / 255,
    )


def point_in_polygon(x: float, y: float, points: list[tuple[float, float]]) -> bool:
    inside = False
    previous_x, previous_y = points[-1]
    for current_x, current_y in points:
        if (current_y > y) != (previous_y > y):
            crossing_x = (previous_x - current_x) * (y - current_y) / (
                previous_y - current_y
            ) + current_x
            if x < crossing_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


DOUBLE_BOND_SPACING = 7.6  # ACS style: about 18% of the standard 42 px bond


def double_bond_lines(
    molecule: Molecule, index: int, neighbors: list[list[int]],
    inward: tuple[float, float] | None, labelled: set[int], spacing: float,
    forced_side: int | None = None,
) -> list[tuple[float, float, float]]:
    """ACS-style double bond: (perpendicular offset, start trim, end trim) per line.

    The bond is centered when neither end has exactly one other neighbor
    (ethylene, isobutylene, ketone C=O); otherwise the main line joins the
    atoms and a shortened second line sits inside the ring or on the side with
    more substituents.  Trims are negative where a line must extend to meet a
    neighboring bond.
    """
    bond = molecule.bonds[index]
    first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
    dx, dy = second.x - first.x, second.y - first.y
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    ends = []
    for atom_index, other, sign in ((bond.first, bond.second, 1), (bond.second, bond.first, -1)):
        atom = molecule.atoms[atom_index]
        directions = []
        for neighbor in neighbors[atom_index]:
            if neighbor == other:
                continue
            vx, vy = molecule.atoms[neighbor].x - atom.x, molecule.atoms[neighbor].y - atom.y
            norm = math.hypot(vx, vy)
            if norm > 1e-6:
                directions.append((vx / norm, vy / norm))
        # Bond direction pointing away from this end, into the bond.
        ends.append((atom_index, (ux * sign, uy * sign), directions))

    def side_angle(end, side: int) -> float | None:
        """Smallest angle between the bond and a neighbor on the given side."""
        _, (bx, by), directions = end
        angles = [
            math.atan2(abs(bx * vy - by * vx), bx * vx + by * vy)
            for vx, vy in directions
            if (vx * nx + vy * ny) * side > 1e-6
        ]
        return min(angles) if angles else None

    def trim(end, offset: float, centered: bool) -> float:
        if end[0] in labelled or abs(offset) < 1e-9:
            return 0.0
        side = 1 if offset > 0 else -1
        angle = side_angle(end, side)
        if angle is None or angle < 0.2 or angle > math.pi - 0.2:
            return 0.0
        distance = abs(offset)
        # Centered lines meet the neighboring bond; inner lines stop on the bisector.
        value = distance / math.tan(angle if centered else angle / 2)
        return max(-distance * 1.5, min(value, length * 0.3))

    counts = [len(end[2]) for end in ends]
    if forced_side:
        side = forced_side
    elif inward is not None:
        side = 1 if inward[0] * nx + inward[1] * ny > 0 else -1
    elif 1 not in counts:
        side = 0
    else:
        weights = [0.0, 0.0]
        for end in ends:
            for vx, vy in end[2]:
                projection = vx * nx + vy * ny
                if abs(projection) > 1e-6:
                    weights[projection > 0] += 1
        if weights[1] != weights[0]:
            side = 1 if weights[1] > weights[0] else -1
        else:
            # Tie (e.g. E-alkenes): put the second line to the right, or below.
            side = 1 if nx > 1e-6 or abs(nx) <= 1e-6 and ny > 0 else -1
    if side == 0:
        half = spacing / 2
        return [
            (offset, trim(ends[0], offset, True), trim(ends[1], offset, True))
            for offset in (-half, half)
        ]
    inner = side * spacing
    return [
        (0.0, 0.0, 0.0),
        (inner, trim(ends[0], inner, False), trim(ends[1], inner, False)),
    ]


def partial_bond_chain_sides(
    molecule: Molecule, skip: set[tuple[int, int]]
) -> dict[int, int]:
    """Dashed-line side (relative to each bond's own normal) for cumulated 1.5/2.5 bonds.

    Partial bonds sharing an atom form a chain; every bond in it puts its dashed
    line on the same side of the path, chosen by the side with more substituents
    (ties: right of, or below, the first bond).
    """
    partial = [
        index for index, bond in enumerate(molecule.bonds)
        if bond.partial and bond.stereo == "plain" and bond.order in (1, 2)
        and tuple(sorted((bond.first, bond.second))) not in skip
        and 0 <= bond.first < len(molecule.atoms) and 0 <= bond.second < len(molecule.atoms)
    ]
    by_atom: dict[int, list[int]] = {}
    for index in partial:
        bond = molecule.bonds[index]
        by_atom.setdefault(bond.first, []).append(index)
        by_atom.setdefault(bond.second, []).append(index)
    sides: dict[int, int] = {}
    seen: set[int] = set()
    for start in partial:
        if start in seen:
            continue
        visited, pending = {start}, [start]
        while pending:
            bond = molecule.bonds[pending.pop()]
            for atom in (bond.first, bond.second):
                for nxt in by_atom[atom]:
                    if nxt not in visited:
                        visited.add(nxt)
                        pending.append(nxt)
        seen |= visited
        if len(visited) < 2:
            continue
        # Walk from a chain end so each bond's travel direction is well defined.
        ends = [i for i in visited if any(
            len(by_atom[a]) == 1 for a in (molecule.bonds[i].first, molecule.bonds[i].second))]
        first_index = min(ends or visited)
        bond = molecule.bonds[first_index]
        origin = (bond.second if len(by_atom[bond.first]) != 1
                  and len(by_atom[bond.second]) == 1 else bond.first)
        stack, component, walked = [(first_index, origin)], [], {first_index}
        while stack:
            index, origin = stack.pop()
            component.append((index, origin))
            bond = molecule.bonds[index]
            tip = bond.second if origin == bond.first else bond.first
            for nxt in by_atom[tip]:
                if nxt not in walked:
                    walked.add(nxt)
                    stack.append((nxt, tip))
        chain_atoms = {a for i, _ in component
                       for a in (molecule.bonds[i].first, molecule.bonds[i].second)}
        weight = 0.0
        frames = []
        for index, origin in component:
            bond = molecule.bonds[index]
            tip = bond.second if origin == bond.first else bond.first
            a, b = molecule.atoms[origin], molecule.atoms[tip]
            length = math.hypot(b.x - a.x, b.y - a.y)
            if length < 1e-6:
                continue
            nx, ny = -(b.y - a.y) / length, (b.x - a.x) / length
            frames.append((index, origin == bond.first, nx, ny))
            for end in (origin, tip):
                for other in molecule.bonds:
                    if other.stereo == "haptic" or end not in (other.first, other.second):
                        continue
                    neighbor = other.second if other.first == end else other.first
                    if neighbor in chain_atoms or not 0 <= neighbor < len(molecule.atoms):
                        continue
                    atom, target = molecule.atoms[end], molecule.atoms[neighbor]
                    projection = (target.x - atom.x) * nx + (target.y - atom.y) * ny
                    if abs(projection) > 1e-6:
                        weight += 1 if projection > 0 else -1
        if not frames:
            continue
        if weight:
            travel_side = 1 if weight > 0 else -1
        else:
            _, _, nx, ny = frames[0]
            travel_side = 1 if nx > 1e-6 or abs(nx) <= 1e-6 and ny > 0 else -1
        for index, forward, _, _ in frames:
            sides[index] = travel_side if forward else -travel_side
    return sides


def ring_bond_inward_directions(
    molecule: Molecule, aromatic_bonds: set[tuple[int, int]]
) -> dict[tuple[int, int], tuple[float, float]]:
    adjacency: list[list[tuple[int, int]]] = [[] for _ in molecule.atoms]
    for bond_index, bond in enumerate(molecule.bonds):
        if (
            0 <= bond.first < len(molecule.atoms)
            and 0 <= bond.second < len(molecule.atoms)
        ):
            adjacency[bond.first].append((bond.second, bond_index))
            adjacency[bond.second].append((bond.first, bond_index))

    directions = {}
    for bond_index, bond in enumerate(molecule.bonds):
        edge = tuple(sorted((bond.first, bond.second)))
        if (bond.order == 1 and not bond.partial) or edge in aromatic_bonds or bond.stereo != "plain":
            continue
        parents: dict[int, int | None] = {bond.first: None}
        pending = deque((bond.first,))
        while pending and bond.second not in parents:
            current = pending.popleft()
            for neighbor, adjacent_bond in adjacency[current]:
                if adjacent_bond == bond_index or neighbor in parents:
                    continue
                parents[neighbor] = current
                pending.append(neighbor)
        if bond.second not in parents:
            continue

        cycle = [bond.second]
        while cycle[-1] != bond.first:
            parent = parents[cycle[-1]]
            if parent is None:
                break
            cycle.append(parent)
        if cycle[-1] != bond.first:
            continue
        cycle.reverse()
        points = [molecule.atoms[index] for index in cycle]
        twice_area = sum(
            first.x * second.y - second.x * first.y
            for first, second in zip(points, points[1:] + points[:1])
        )
        dx = molecule.atoms[bond.second].x - molecule.atoms[bond.first].x
        dy = molecule.atoms[bond.second].y - molecule.atoms[bond.first].y
        if abs(twice_area) > 1e-6:
            orientation = 1 if twice_area > 0 else -1
            inward = (orientation * dy, -orientation * dx)
        else:
            midpoint_x = (
                molecule.atoms[bond.first].x + molecule.atoms[bond.second].x
            ) / 2
            midpoint_y = (
                molecule.atoms[bond.first].y + molecule.atoms[bond.second].y
            ) / 2
            center_x = sum(atom.x for atom in points) / len(points)
            center_y = sum(atom.y for atom in points) / len(points)
            inward = (center_x - midpoint_x, center_y - midpoint_y)
        inward_length = math.hypot(*inward)
        if inward_length > 1e-6:
            directions[edge] = (
                inward[0] / inward_length,
                inward[1] / inward_length,
            )
    return directions


def draw_arrow(
    context: cairo.Context,
    arrow: ArrowAnnotation,
    color: str | None = None,
) -> None:
    x1, y1, x2, y2 = arrow.x1, arrow.y1, arrow.x2, arrow.y2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return
    context.save()
    context.translate(x1, y1)
    context.scale(arrow.size_scale, arrow.size_scale)
    x1, y1 = 0.0, 0.0
    dx, dy = dx / arrow.size_scale, dy / arrow.size_scale
    x2, y2 = dx, dy
    length = math.hypot(dx, dy)
    handedness = -1 if arrow.mirrored else 1
    set_source_color(context, color or arrow.color)
    context.set_line_width(2)
    context.set_line_cap(cairo.LINE_CAP_ROUND)
    context.set_line_join(cairo.LINE_JOIN_ROUND)

    def head(
        x: float,
        y: float,
        direction_x: float,
        direction_y: float,
        style: str,
        side: float = 0,
    ) -> None:
        size = 11
        nx, ny = -direction_y, direction_x
        bx = x - direction_x * size
        by = y - direction_y * size
        half_width = 4.5
        context.move_to(x, y)
        if style == "open":
            context.line_to(bx + nx * half_width, by + ny * half_width)
            context.line_to(bx - nx * half_width, by - ny * half_width)
            context.stroke()
        elif style == "half":
            context.line_to(bx, by)
            context.line_to(bx + nx * half_width * side, by + ny * half_width * side)
            context.close_path()
            context.fill()
        else:
            context.line_to(bx + nx * half_width, by + ny * half_width)
            context.line_to(bx - nx * half_width, by - ny * half_width)
            context.close_path()
            context.fill()

    def line(
        start: tuple[float, float],
        end: tuple[float, float],
        start_head: str = "none",
        end_head: str = "filled",
        dashed: bool = False,
        half_side: float = 0,
    ) -> None:
        context.set_dash([6, 4] if dashed else [])
        context.move_to(*start)
        context.line_to(*end)
        context.stroke()
        line_dx, line_dy = end[0] - start[0], end[1] - start[1]
        line_length = math.hypot(line_dx, line_dy)
        if line_length < 1:
            return
        line_ux, line_uy = line_dx / line_length, line_dy / line_length
        if start_head != "none":
            head(*start, -line_ux, -line_uy, start_head, half_side)
        if end_head != "none":
            head(*end, line_ux, line_uy, end_head, half_side)

    def block_arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        vx, vy = end[0] - start[0], end[1] - start[1]
        arrow_length = math.hypot(vx, vy)
        if arrow_length < 1:
            return
        ux, uy = vx / arrow_length, vy / arrow_length
        nx, ny = -uy, ux
        shaft_half = min(5.5, arrow_length * 0.16)
        head_length = min(20.0, arrow_length * 0.42)
        base_x, base_y = end[0] - ux * head_length, end[1] - uy * head_length
        head_half = min(11.0, shaft_half * 2.0)
        context.move_to(start[0] + nx * shaft_half, start[1] + ny * shaft_half)
        context.line_to(base_x + nx * shaft_half, base_y + ny * shaft_half)
        context.line_to(base_x + nx * head_half, base_y + ny * head_half)
        context.line_to(*end)
        context.line_to(base_x - nx * head_half, base_y - ny * head_half)
        context.line_to(base_x - nx * shaft_half, base_y - ny * shaft_half)
        context.line_to(start[0] - nx * shaft_half, start[1] - ny * shaft_half)
        context.close_path()
        context.stroke()

    if arrow.kind == "curved":
        points = curved_arrow_points(x1, y1, x2, y2, arrow.curvature, steps=96)
        context.move_to(*points[0])
        for point in points[1:]:
            context.line_to(*point)
        context.stroke()
        before_x, before_y = points[-2]
        tangent = math.hypot(x2 - before_x, y2 - before_y)
        if tangent > 1e-9:
            head(x2, y2, (x2 - before_x) / tangent, (y2 - before_y) / tangent, "filled")
    elif arrow.kind == "equilibrium":
        separation = 5 * handedness
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        line(
            (x1 + nx * separation, y1 + ny * separation),
            (x2 + nx * separation, y2 + ny * separation),
            end_head="half",
            half_side=handedness,
        )
        line(
            (x2 - nx * separation, y2 - ny * separation),
            (x1 - nx * separation, y1 - ny * separation),
            end_head="half",
            half_side=handedness,
        )
    elif arrow.kind == "biased-equilibrium":
        separation = 5 * handedness
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        line(
            (x1 + nx * separation, y1 + ny * separation),
            (x2 + nx * separation, y2 + ny * separation),
            end_head="half",
            half_side=handedness,
        )
        short_length = length * 0.52
        midpoint = ((x1 + x2) / 2, (y1 + y2) / 2)
        short_start = (
            midpoint[0] + ux * short_length / 2 - nx * separation,
            midpoint[1] + uy * short_length / 2 - ny * separation,
        )
        short_end = (
            midpoint[0] - ux * short_length / 2 - nx * separation,
            midpoint[1] - uy * short_length / 2 - ny * separation,
        )
        line(short_start, short_end, end_head="half", half_side=handedness)
    elif arrow.kind == "resonance":
        line((x1, y1), (x2, y2), start_head="filled", end_head="filled")
    elif arrow.kind == "hypothetical":
        line((x1, y1), (x2, y2), dashed=True, end_head="filled")
    elif arrow.kind == "retrosynthetic":
        block_arrow((x1, y1), (x2, y2))
    else:
        line((x1, y1), (x2, y2), end_head="filled")
    context.set_dash([])
    context.restore()


def draw_bracket(
    context: cairo.Context,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "black",
    kind: str = "square-pair",
    size_scale: float = 1.0,
    dashed: bool = False,
    shadow: bool = False,
    filled: bool = False,
    line_width: float = 2.0,
) -> None:
    paths = bracket_paths(BracketAnnotation(
        x1, y1, x2, y2, color, kind=kind, size_scale=size_scale
    ))
    closed = kind in CLOSED_SHAPE_KINDS
    width = line_width * (2.5 if kind == "line-bold" else 1)

    def trace(dx: float = 0.0, dy: float = 0.0) -> None:
        for path in paths:
            context.move_to(path[0][0] + dx, path[0][1] + dy)
            for point in path[1:]:
                context.line_to(point[0] + dx, point[1] + dy)
            if closed:
                context.close_path()

    context.save()
    context.set_line_cap(
        cairo.LINE_CAP_BUTT if dashed or kind in LINE_SHAPE_KINDS else cairo.LINE_CAP_ROUND)
    context.set_line_join(cairo.LINE_JOIN_ROUND)
    context.set_line_width(width)
    if shadow:
        offset = 4 * size_scale
        context.set_source_rgb(0.74, 0.74, 0.74)
        trace(offset, offset)
        if closed:
            context.fill()
        else:
            context.stroke()
    if closed and (filled or shadow):
        if filled:
            value = color_hex(color).lstrip("#")
            red, green, blue = (int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
            context.set_source_rgb(*(0.78 + 0.22 * value for value in (red, green, blue)))
        else:
            context.set_source_rgb(1, 1, 1)
        trace()
        context.fill()
    set_source_color(context, color)
    if dashed:
        context.set_dash([4.5 * line_width / 2, 3.5 * line_width / 2])
    trace()
    context.stroke()
    context.restore()


def draw_stroke(
    context: cairo.Context,
    points: list[tuple[float, float]],
    color: str = "black",
    width: float = 2.4,
) -> None:
    if len(points) < 2:
        return
    set_source_color(context, color)
    context.set_line_width(width)
    context.set_line_cap(cairo.LINE_CAP_ROUND)
    context.set_line_join(cairo.LINE_JOIN_ROUND)
    context.move_to(*points[0])
    for point in points[1:]:
        context.line_to(*point)
    context.stroke()


def draw_orbital(
    context: cairo.Context, orbital: OrbitalAnnotation, selected: bool = False
) -> None:
    context.new_path()
    context.save()
    context.translate(orbital.x, orbital.y)
    context.rotate(math.radians(orbital.rotation))
    black_phase = orbital.appearance == "black-white"
    shade_phases = orbital.phase_style == "shaded"

    def draw_lobe(
        x: float,
        y: float,
        width: float,
        height: float,
        angle: float,
        dark: bool,
    ) -> None:
        context.save()
        context.translate(x, y)
        context.rotate(angle)
        context.scale(width / 2, height / 2)
        context.arc(0, 0, 1, 0, math.tau)
        if shade_phases:
            gradient = cairo.RadialGradient(-0.3, -0.34, 0.02, 0, 0, 1.15)
            if dark:
                gradient.add_color_stop_rgb(0, 0.62, 0.62, 0.62)
                gradient.add_color_stop_rgb(1, 0.03, 0.03, 0.03)
            else:
                gradient.add_color_stop_rgb(0, 1, 1, 1)
                gradient.add_color_stop_rgb(1, 0.72, 0.72, 0.72)
            context.set_source(gradient)
        else:
            if dark:
                context.set_source_rgb(0.02, 0.02, 0.02)
            else:
                context.set_source_rgb(1, 1, 1)
        context.fill_preserve()
        context.set_source_rgb(0.06, 0.06, 0.06)
        context.set_line_width(0.045)
        context.stroke()
        context.restore()

    if orbital.kind == "s":
        diameter = min(orbital.width, orbital.height)
        context.arc(0, 0, diameter / 2, 0, math.tau)
        if shade_phases:
            gradient = cairo.RadialGradient(
                -diameter * 0.14,
                -diameter * 0.17,
                0.02,
                0,
                0,
                diameter * 0.58,
            )
            if black_phase:
                gradient.add_color_stop_rgb(0, 0.62, 0.62, 0.62)
                gradient.add_color_stop_rgb(1, 0.03, 0.03, 0.03)
            else:
                gradient.add_color_stop_rgb(0, 1, 1, 1)
                gradient.add_color_stop_rgb(1, 0.72, 0.72, 0.72)
            context.set_source(gradient)
            context.fill_preserve()
            context.set_source_rgb(0.06, 0.06, 0.06)
            context.set_line_width(1.6)
            context.stroke()
        else:
            if black_phase:
                context.set_source_rgb(0.02, 0.02, 0.02)
                context.fill()
            else:
                context.set_source_rgb(1, 1, 1)
                context.fill_preserve()
                context.set_source_rgb(0.02, 0.02, 0.02)
                context.set_line_width(1.6)
                context.stroke()
    elif orbital.kind == "p":
        draw_lobe(
            -orbital.width * 0.24,
            0,
            orbital.width * 0.56,
            orbital.height * 0.92,
            0,
            black_phase,
        )
        draw_lobe(
            orbital.width * 0.24,
            0,
            orbital.width * 0.56,
            orbital.height * 0.92,
            0,
            not black_phase,
        )
    elif orbital.kind in ("lobe", "hybrid", "dz2", "dz2-edge"):
        def teardrop(length: float, width: float) -> None:
            # Tip at the origin (the nucleus); the rounded end points along -y.
            half = width / 2
            context.move_to(0, 0)
            context.curve_to(half * 0.42, 0, half, -length * 0.36,
                             half, -length * 0.68)
            context.curve_to(half, -length * 0.90, half * 0.56, -length, 0, -length)
            context.curve_to(-half * 0.56, -length, -half, -length * 0.90,
                             -half, -length * 0.68)
            context.curve_to(-half, -length * 0.36, -half * 0.42, 0, 0, 0)
            context.close_path()

        def paint(dark: bool, width: float, cx: float, cy: float, radius: float) -> None:
            outline_only = not shade_phases and not dark
            if shade_phases:
                gradient = cairo.RadialGradient(
                    cx - radius * 0.4, cy - radius * 0.4, radius * 0.05, cx, cy, radius * 1.2)
                if dark:
                    gradient.add_color_stop_rgb(0, 0.66, 0.66, 0.66)
                    gradient.add_color_stop_rgb(0.55, 0.18, 0.18, 0.18)
                    gradient.add_color_stop_rgb(1, 0.02, 0.02, 0.02)
                else:
                    gradient.add_color_stop_rgb(0, 1, 1, 1)
                    gradient.add_color_stop_rgb(0.55, 0.80, 0.80, 0.80)
                    gradient.add_color_stop_rgb(1, 0.42, 0.42, 0.42)
                context.set_source(gradient)
            else:
                value = 0.02 if dark else 1.0
                context.set_source_rgb(value, value, value)
            context.fill_preserve()
            context.set_source_rgb(0.02, 0.02, 0.02)
            context.set_line_width(
                max(1.2, width * 0.10) if outline_only else max(0.7, width * 0.025))
            context.stroke()

        def lobe(length: float, width: float, angle: float, dark: bool) -> None:
            context.save()
            context.rotate(angle)
            teardrop(length, width)
            context.restore()
            # The gradient is defined in the unrotated frame so highlights stay upper-left.
            direction_x, direction_y = math.sin(angle), -math.cos(angle)
            paint(dark, width, direction_x * length * 0.66, direction_y * length * 0.66,
                  max(width, length * 0.62) * 0.62)

        width, height = orbital.width, orbital.height
        context.save()
        if orbital.kind == "lobe":
            context.translate(0, height / 2)
            lobe(height, width, 0, black_phase)
        elif orbital.kind == "hybrid":
            context.translate(0, height * 0.2)
            lobe(height * 0.7, width, 0, black_phase)
            lobe(height * 0.3, width * 0.5, math.pi, not black_phase)
        elif orbital.kind == "dz2-edge":
            lobe(width / 2, height * 0.68, math.pi / 2, black_phase)
            lobe(width / 2, height * 0.68, -math.pi / 2, black_phase)
            context.save()
            context.scale(width * 0.065, height / 2)
            context.arc(0, 0, 1, 0, math.tau)
            context.restore()
            paint(not black_phase, width * 0.13, 0, 0, height * 0.5)
        else:
            ring_width = max(1.2, width * 0.06)

            def ring(back: bool) -> None:
                # The back half of the ring sits behind the lobes.
                context.save()
                context.rectangle(-width, -height if back else 0, 2 * width, height)
                context.clip()
                context.new_path()
                if black_phase:
                    # Dark lobes: the ring is a plain outline.
                    context.save()
                    context.scale(width / 2 - ring_width / 2, height * 0.065)
                    context.arc(0, 0, 1, 0, math.tau)
                    context.restore()
                    context.set_source_rgb(0.02, 0.02, 0.02)
                    context.set_line_width(ring_width)
                    context.stroke()
                    context.restore()
                    return
                # Light lobes: a torus band shaded in the opposite (dark) phase.
                context.save()
                context.scale(width / 2, height * 0.085)
                context.arc(0, 0, 1, 0, math.tau)
                context.restore()
                context.save()
                context.scale(width * 0.33, height * 0.038)
                context.arc_negative(0, 0, 1, math.tau, 0)
                context.restore()
                context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
                paint(not black_phase, width * 0.3, 0, 0, width * 0.5)
                context.restore()

            ring(back=True)
            lobe(height / 2, width * 0.62, 0, black_phase)
            lobe(height / 2, width * 0.62, math.pi, black_phase)
            ring(back=False)
        context.restore()
    else:
        for x_sign, y_sign in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            context.save()
            context.rotate(math.atan2(y_sign, x_sign))
            lobe_length = min(orbital.width, orbital.height) * 0.47
            lobe_width = min(orbital.width, orbital.height) * 0.34
            context.scale(lobe_length, lobe_width)
            context.move_to(0, 0)
            context.curve_to(0.10, 0.30, 0.35, 0.55, 0.68, 0.55)
            context.curve_to(0.90, 0.55, 1.0, 0.30, 1.0, 0)
            context.curve_to(1.0, -0.30, 0.90, -0.55, 0.68, -0.55)
            context.curve_to(0.35, -0.55, 0.10, -0.30, 0, 0)
            context.close_path()
            dark = black_phase == (x_sign == y_sign)
            if shade_phases:
                gradient = cairo.RadialGradient(
                    0.68, -0.12, 0.02, 0.68, 0, 0.85
                )
                if dark:
                    gradient.add_color_stop_rgb(0, 0.62, 0.62, 0.62)
                    gradient.add_color_stop_rgb(1, 0.03, 0.03, 0.03)
                else:
                    gradient.add_color_stop_rgb(0, 1, 1, 1)
                    gradient.add_color_stop_rgb(1, 0.72, 0.72, 0.72)
                context.set_source(gradient)
            else:
                if dark:
                    context.set_source_rgb(0.02, 0.02, 0.02)
                else:
                    context.set_source_rgb(1, 1, 1)
            context.fill_preserve()
            context.set_source_rgb(0.06, 0.06, 0.06)
            context.set_line_width(0.025)
            context.stroke()
            context.restore()
    if selected:
        context.set_source_rgba(0.10, 0.38, 0.68, 0.9)
        context.set_line_width(1.5)
        context.set_dash((4, 3))
        half_width, half_height = orbital_selection_half_extents(orbital)
        handle_y = -half_height - ORBITAL_ROTATION_HANDLE_GAP
        context.rectangle(-half_width, -half_height, 2 * half_width, 2 * half_height)
        context.stroke()
        context.set_dash([])
        context.rectangle(half_width - 5, half_height - 5, 10, 10)
        context.fill()
        context.set_source_rgb(0.10, 0.38, 0.68)
        context.set_line_width(1.4)
        context.move_to(0, -half_height)
        context.line_to(0, handle_y)
        context.stroke()
        context.arc(0, handle_y, 5, 0, math.tau)
        context.set_source_rgb(1, 1, 1)
        context.fill_preserve()
        context.set_source_rgb(0.10, 0.38, 0.68)
        context.stroke()
    context.new_path()
    context.restore()


@dataclass(frozen=True)
class MolecularBondHalo:
    component: int
    layer: int
    bond_index: int
    atoms: tuple[int, int]
    first: tuple[float, float]
    second: tuple[float, float]
    start_radius: float
    end_radius: float

    def bounds(self) -> tuple[float, float, float, float]:
        radius = max(self.start_radius, self.end_radius)
        return (
            min(self.first[0], self.second[0]) - radius,
            min(self.first[1], self.second[1]) - radius,
            max(self.first[0], self.second[0]) + radius,
            max(self.first[1], self.second[1]) + radius,
        )


def flattened_ring_ellipse(
    atoms: list, center_x: float, center_y: float,
) -> tuple[float, float, float] | None:
    """Inner ellipse (major, minor, angle) for a ring drawn foreshortened, else None."""
    count = len(atoms)
    sxx = sum((atom.x - center_x) ** 2 for atom in atoms) / count
    syy = sum((atom.y - center_y) ** 2 for atom in atoms) / count
    sxy = sum((atom.x - center_x) * (atom.y - center_y) for atom in atoms) / count
    spread = math.hypot((sxx - syy) / 2, sxy)
    large, small = (sxx + syy) / 2 + spread, max(0.0, (sxx + syy) / 2 - spread)
    if large <= 0 or math.sqrt(small / large) > 0.75:
        return None
    angle = 0.5 * math.atan2(2 * sxy, sxx - syy)
    # Points evenly spaced on an ellipse have variance a^2/2 along each axis.
    return (0.62 * math.sqrt(2 * large), 0.62 * math.sqrt(2 * small), angle)


def haptic_bond_segments(molecule: Molecule) -> dict[int, tuple[tuple[float, float], int, tuple[int, ...]]]:
    """Map the first bond of each η-coordination group to (ligand centroid, metal, bonds)."""
    segments = {}
    for metal, ligand_atoms, bond_indices in molecule.haptic_groups():
        center = (
            sum(molecule.atoms[index].x for index in ligand_atoms) / len(ligand_atoms),
            sum(molecule.atoms[index].y for index in ligand_atoms) / len(ligand_atoms),
        )
        segments[bond_indices[0]] = (center, metal, bond_indices)
    return segments


def front_face_direction(
    molecule: Molecule, bond_index: int, nx: float, ny: float,
) -> tuple[float, float]:
    """Unit normal pointing away from the ring that owns a perspective front edge."""
    bond = molecule.bonds[bond_index]
    first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
    ring = next(
        (cycle.atom_indices for cycle in molecule.aromatic_cycles
         if bond.first in cycle.atom_indices and bond.second in cycle.atom_indices),
        None,
    )
    if ring is None:
        ring = [
            other for item in molecule.bonds if item.stereo != "haptic"
            for atom_index, other in ((item.first, item.second), (item.second, item.first))
            if atom_index in (bond.first, bond.second) and other not in (bond.first, bond.second)
        ]
    if not ring:
        return (nx, ny) if ny >= 0 else (-nx, -ny)
    center_x = sum(molecule.atoms[index].x for index in ring) / len(ring)
    center_y = sum(molecule.atoms[index].y for index in ring) / len(ring)
    midpoint_x, midpoint_y = (first.x + second.x) / 2, (first.y + second.y) / 2
    direction_x, direction_y = nx, ny
    ellipse = (
        flattened_ring_ellipse([molecule.atoms[index] for index in ring], center_x, center_y)
        if len(ring) >= 3 else None
    )
    if ellipse is not None:
        # Extrude along the foreshortened axis so adjacent faces meet like a prism side.
        direction_x, direction_y = -math.sin(ellipse[2]), math.cos(ellipse[2])
    if (midpoint_x - center_x) * direction_x + (midpoint_y - center_y) * direction_y < 0:
        return -direction_x, -direction_y
    return direction_x, direction_y


def draw_haptic_bond(
    context: cairo.Context, molecule: Molecule,
    segment: tuple[tuple[float, float], int, tuple[int, ...]], layer: int,
    components: list[int], halos: list, component_labels: dict,
    selected_bond: int | None, selected_bonds: set[int] | None,
) -> None:
    """Draw an η-coordination group as one dashed line from the ligand centroid to the metal."""
    (center_x, center_y), metal_index, bond_indices = segment
    metal = molecule.atoms[metal_index]
    if math.hypot(metal.x - center_x, metal.y - center_y) < 1:
        return
    bond_width = molecule.bond_line_width(bond_indices[0])
    padding = bond_width + 10
    bounds = (
        min(center_x, metal.x) - padding, min(center_y, metal.y) - padding,
        max(center_x, metal.x) + padding, max(center_y, metal.y) + padding,
    )
    context.save()
    clip_molecular_atom_labels(
        context, molecule, layer, bounds, component_labels.get(components[metal_index], []),
    )
    if selected_bond in bond_indices or (
        selected_bonds is not None and selected_bonds & set(bond_indices)
    ):
        context.set_source_rgba(0.16, 0.53, 0.78, 0.28)
        context.set_line_width(max(9, bond_width + 6))
        context.move_to(center_x, center_y)
        context.line_to(metal.x, metal.y)
        context.stroke()
    set_source_color(context, molecule.bonds[bond_indices[0]].color)
    context.set_line_width(bond_width)
    context.set_line_cap(cairo.LINE_CAP_BUTT)
    context.set_dash([6.0 * bond_width / DEFAULT_BOND_WIDTH, 4.5 * bond_width / DEFAULT_BOND_WIDTH])
    context.move_to(center_x, center_y)
    context.line_to(metal.x, metal.y)
    context.stroke()
    context.restore()


def molecular_bond_halos(
    molecule: Molecule, components: list[int], aromatic_bonds: set[tuple[int, int]],
    bond_indices: set[int] | None,
) -> list[MolecularBondHalo]:
    halos = []
    for index, bond in enumerate(molecule.bonds):
        if bond_indices is not None and index not in bond_indices or bond.stereo == "haptic":
            continue
        first, second = molecule.atoms[bond.first], molecule.atoms[bond.second]
        if first.x == second.x and first.y == second.y:
            continue
        width = molecule.bond_line_width(index)
        spread = max(1.0, width / DEFAULT_BOND_WIDTH)
        edge = tuple(sorted((bond.first, bond.second)))
        base_radius = width / 2 + 3
        if bond.stereo == "wavy":
            dx, dy = second.x - first.x, second.y - first.y
            length = math.hypot(dx, dy)
            nx, ny = -dy / length, dx / length
            cycles = max(3, round(length / 12))
            steps = cycles * 12
            previous = (first.x, first.y)
            for step in range(1, steps + 1):
                fraction = step / steps
                offset = 3.2 * spread * math.sin(math.tau * cycles * fraction)
                point = (first.x + dx * fraction + nx * offset,
                         first.y + dy * fraction + ny * offset)
                halos.append(MolecularBondHalo(
                    components[bond.first], bond.layer, index, (bond.first, bond.second),
                    previous, point, base_radius, base_radius
                ))
                previous = point
            continue
        if bond.stereo == "wedge":
            extent = 8 * spread
        elif bond.stereo == "hashed":
            extent = 4.5 * spread
        elif edge in aromatic_bonds and bond.order > 1:
            extent = 4.2
        else:
            extent = {1: 0, 2: DOUBLE_BOND_SPACING, 3: 6.8}[bond.order + int(bond.partial)] * spread
        halos.append(MolecularBondHalo(
            components[bond.first], bond.layer, index, (bond.first, bond.second),
            (first.x, first.y), (second.x, second.y),
            base_radius if bond.stereo in ("wedge", "hashed") else extent + base_radius,
            extent + base_radius,
        ))
    return halos


def molecular_bonds_overlap(first: MolecularBondHalo, second: MolecularBondHalo) -> bool:
    ax, ay = first.first
    bx, by = first.second
    cx, cy = second.first
    dx, dy = second.second
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    cross = rx * sy - ry * sx
    if abs(cross) > 1e-9:
        t = ((cx - ax) * sy - (cy - ay) * sx) / cross
        u = ((cx - ax) * ry - (cy - ay) * rx) / cross
        if 0 <= t <= 1 and 0 <= u <= 1:
            return True
    distance = min(
        Molecule._segment_distance(*first.first, second.first, second.second),
        Molecule._segment_distance(*first.second, second.first, second.second),
        Molecule._segment_distance(*second.first, first.first, first.second),
        Molecule._segment_distance(*second.second, first.first, first.second),
    )
    first_extent = max(first.start_radius, first.end_radius) - 3
    second_extent = max(second.start_radius, second.end_radius) - 3
    return distance <= first_extent + second_extent


def clip_behind_molecular_bonds(
    context: cairo.Context, component: int, layer: int,
    bounds: tuple[float, float, float, float], halos: list[MolecularBondHalo],
    *, bond_index: int | None = None, shared_atoms: tuple[int, ...] = (),
    background_shapes: list[MolecularBondHalo] | None = None,
) -> None:
    for halo in halos:
        if halo.component == component:
            if any(atom in halo.atoms for atom in shared_atoms):
                continue
            if bond_index is None:
                if halo.layer <= layer:
                    continue
            elif (halo.layer, halo.bond_index) <= (layer, bond_index):
                continue
        elif (halo.layer, halo.component) <= (layer, component):
            continue
        left, top, right, bottom = halo.bounds()
        if right < bounds[0] or left > bounds[2] or bottom < bounds[1] or top > bounds[3]:
            continue
        if (halo.component == component and background_shapes is not None
            and not any(molecular_bonds_overlap(halo, shape) for shape in background_shapes)):
            continue
        x1, y1 = halo.first
        x2, y2 = halo.second
        angle = math.atan2(y2 - y1, x2 - x1)
        nx, ny = -math.sin(angle), math.cos(angle)
        start_radius, end_radius = halo.start_radius, halo.end_radius
        clip_left, clip_top, clip_right, clip_bottom = context.clip_extents()
        if not all(map(math.isfinite, (clip_left, clip_top, clip_right, clip_bottom))):
            clip_left, clip_top, clip_right, clip_bottom = bounds
        context.new_path()
        context.rectangle(clip_left, clip_top, clip_right - clip_left, clip_bottom - clip_top)
        context.move_to(x1 + nx * start_radius, y1 + ny * start_radius)
        context.line_to(x2 + nx * end_radius, y2 + ny * end_radius)
        context.arc_negative(x2, y2, end_radius, angle + math.pi / 2, angle - math.pi / 2)
        context.line_to(x1 - nx * start_radius, y1 - ny * start_radius)
        context.arc_negative(x1, y1, start_radius, angle - math.pi / 2, angle - 3 * math.pi / 2)
        context.close_path()
        context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        context.clip()


@dataclass(frozen=True)
class AtomLabelLayout:
    x: float
    baseline: float
    scale: float
    width: float
    runs: tuple[tuple[str, int, float], ...]
    bounds: tuple[float, float, float, float]
    clip_bounds: tuple[float, float, float, float]


def atom_label_layout(
    context: cairo.Context, atom: Atom, bonded: bool, aromatic: bool, implicit_hydrogens: int
) -> AtomLabelLayout | None:
    symbol = atom.symbol
    if (
        symbol == "C" and atom.label_kind == "element" and not atom.show_label
        and bonded and atom.formal_charge == 0
        and (atom.lone_pairs == 0 or aromatic) and atom.radical_electrons == 0
        and atom.explicit_hydrogens == 0 and atom.chirality is None
    ):
        symbol = ""
    hydrogen_count = explicit_hydrogen_count(atom) if atom.label_kind == "element" else 0
    if atom.label_kind == "element" and (
        atom.symbol != "C" or atom.formal_charge or atom.show_label
    ):
        hydrogen_count += implicit_hydrogens
    subscript = ""
    if hydrogen_count:
        symbol += "H"
        if hydrogen_count > 1:
            subscript = str(hydrogen_count)
    if not symbol:
        return None

    context.save()
    context.select_font_face(
        atom.font_family or "Sans",
        cairo.FONT_SLANT_ITALIC if atom.font_italic else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if atom.font_bold else cairo.FONT_WEIGHT_NORMAL,
    )
    scale = atom.label_scale * (atom.font_size or 15) / 15
    context.set_font_size(15 * scale)
    label_extents = context.text_extents(symbol)
    parts = re.findall(r"\d+|\D+", symbol) if is_group_atom(atom) else [symbol]
    runs = [(part, 10 if part.isdigit() else 15) for part in parts]
    if subscript:
        runs.append((subscript, 10))
    measured = []
    for text, size in runs:
        context.set_font_size(size * scale)
        measured.append((text, size, context.text_extents(text)))
    width = sum(extents.x_advance for _, _, extents in measured)
    x = atom.x - width / 2
    baseline = atom.y - (label_extents.y_bearing + label_extents.height / 2)
    text_bounds = []
    text_x = x
    for _text, size, extents in measured:
        run_baseline = baseline + (3 * scale if size == 10 else 0)
        text_bounds.append((
            text_x + extents.x_bearing, run_baseline + extents.y_bearing,
            text_x + extents.x_bearing + extents.width,
            run_baseline + extents.y_bearing + extents.height,
        ))
        text_x += extents.x_advance
    context.restore()
    left = min(bounds[0] for bounds in text_bounds)
    top = min(bounds[1] for bounds in text_bounds)
    right = max(bounds[2] for bounds in text_bounds)
    bottom = max(bounds[3] for bounds in text_bounds)
    bounds = (left, top, right, bottom)
    if atom.font_underline:
        left = min(left, x)
        right = max(right, x + width)
        bottom = max(bottom, baseline + 2 * scale + 1 + max(1.0, 15 * scale / 16) / 2)
    pad = 2 * scale
    return AtomLabelLayout(
        x, baseline, scale, width,
        tuple((text, size, extents.x_advance) for text, size, extents in measured),
        bounds, (left - pad, top - pad, right + pad, bottom + pad),
    )


def annotation_point(molecule: Molecule, index: int, kind: str, point: tuple[float, float]):
    """Position of an atom's annotation; for lone pairs, the pair nearest ``point``."""
    if kind == "lone_pairs" and molecule.atoms[index].lone_pairs:
        pair = molecule.nearest_lone_pair(index, *point)
        return molecule.lone_pair_positions(index)[pair][:2]
    return molecule.atom_annotation_position(index, kind)


def lone_pair_hydrogen_counts(molecule: Molecule, index: int) -> list[int]:
    """Implicit hydrogen counts as they will be once ``index`` carries a lone pair."""
    preview = Molecule()
    preview._restore(molecule.snapshot())
    preview.atoms[index].lone_pairs += 1
    return implicit_hydrogen_counts(preview)


def lone_pair_label_bounds(
    molecule: Molecule, index: int, hydrogens: list[int] | None = None, extra_pairs: int = 1,
) -> tuple[float, ...]:
    """Label box and element-letter center, relative to the atom, once it has a lone pair."""
    atom = molecule.atoms[index]
    if hydrogens is None and not extra_pairs:
        hydrogens = implicit_hydrogen_counts(molecule)
    if hydrogens is None:
        hydrogens = lone_pair_hydrogen_counts(molecule, index)
    bonded = any(index in (bond.first, bond.second) for bond in molecule.bonds)
    aromatic = any(index in cycle.atom_indices for cycle in molecule.aromatic_cycles)
    context = cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1))
    layout = atom_label_layout(
        context, replace(atom, lone_pairs=atom.lone_pairs + extra_pairs), bonded, aromatic,
        hydrogens[index] if index < len(hydrogens) else 0,
    )
    if layout is None:
        return (0.0, 0.0, 0.0, 0.0)
    left, top, right, bottom = layout.bounds
    anchor_x, anchor_y = (left + right) / 2, (top + bottom) / 2
    if atom.label_kind == "element" and layout.runs[0][0].startswith(atom.symbol):
        # Labels such as "NH2" are centered as a whole; pairs belong to the element letter.
        context.select_font_face(
            atom.font_family or "Sans",
            cairo.FONT_SLANT_ITALIC if atom.font_italic else cairo.FONT_SLANT_NORMAL,
            cairo.FONT_WEIGHT_BOLD if atom.font_bold else cairo.FONT_WEIGHT_NORMAL,
        )
        context.set_font_size(15 * layout.scale)
        extents = context.text_extents(atom.symbol)
        anchor_x = layout.x + extents.x_bearing + extents.width / 2
        anchor_y = layout.baseline + extents.y_bearing + extents.height / 2
    return (left - atom.x, top - atom.y, right - atom.x, bottom - atom.y,
            anchor_x - atom.x, anchor_y - atom.y)


def clip_molecular_atom_labels(
    context: cairo.Context, molecule: Molecule, layer: int,
    bounds: tuple[float, float, float, float],
    labels: list[tuple[int, AtomLabelLayout]],
) -> None:
    for index, layout in labels:
        if molecule.atoms[index].layer < layer:
            continue
        left, top, right, bottom = layout.clip_bounds
        if right < bounds[0] or left > bounds[2] or bottom < bounds[1] or top > bounds[3]:
            continue
        clip_left, clip_top, clip_right, clip_bottom = context.clip_extents()
        if not all(map(math.isfinite, (clip_left, clip_top, clip_right, clip_bottom))):
            clip_left, clip_top, clip_right, clip_bottom = bounds
        context.new_path()
        context.rectangle(clip_left, clip_top, clip_right - clip_left, clip_bottom - clip_top)
        context.rectangle(left, top, right - left, bottom - top)
        fill_rule = context.get_fill_rule()
        context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        context.clip()
        context.set_fill_rule(fill_rule)


def draw_molecule(
    context: cairo.Context,
    width: int,
    height: int,
    molecule: Molecule,
    zoom: float = 1.0,
    grid: bool = True,
    show_selection: bool = True,
    selected_bond: int | None = None,
    selected_bonds: set[int] | None = None,
    selected_orbital: int | None = None,
    selected_arrow: int | None = None,
    paint_background: bool = True,
    draw_annotations: bool = True,
    atom_indices: set[int] | None = None,
    bond_indices: set[int] | None = None,
    cycle_indices: set[int] | None = None,
    _layer: int | None = None,
    _geometry: tuple[set[int], list[int], set[tuple[int, int]],
                     dict[tuple[int, int], tuple[float, float]], list[int],
                     list[MolecularBondHalo], dict[int, list[MolecularBondHalo]]] | None = None,
    hidden_atom_labels: set[int] | None = None,
) -> None:
    if _layer is None:
        aromatic_atoms = {
            atom_index for cycle in molecule.aromatic_cycles for atom_index in cycle.atom_indices
        }
        hydrogens = (
            implicit_hydrogen_counts(molecule)
            if any(atom.symbol != "C" or atom.formal_charge or atom.show_label
                   for atom in molecule.atoms)
            else [0] * len(molecule.atoms)
        )
        aromatic_bonds = {
            tuple(sorted((first, cycle.atom_indices[(index + 1) % len(cycle.atom_indices)])))
            for cycle in molecule.aromatic_cycles
            for index, first in enumerate(cycle.atom_indices)
        }
        aromatic_bonds.difference_update(
            tuple(sorted((bond.first, bond.second)))
            for bond in molecule.bonds if bond.partial
        )
        components = molecule.atom_components()
        halos = molecular_bond_halos(molecule, components, aromatic_bonds, bond_indices)
        halos_by_bond: dict[int, list[MolecularBondHalo]] = {}
        for halo in halos:
            halos_by_bond.setdefault(halo.bond_index, []).append(halo)
        geometry = (aromatic_atoms, hydrogens, aromatic_bonds,
                    ring_bond_inward_directions(molecule, aromatic_bonds), components,
                    halos, halos_by_bond)
        for position, layer in enumerate(molecule.stacking_layers()):
            draw_molecule(
                context, width, height, molecule, zoom, grid, show_selection,
                selected_bond, selected_bonds, selected_orbital, selected_arrow,
                paint_background and position == 0, draw_annotations,
                atom_indices, bond_indices, cycle_indices, layer, geometry, hidden_atom_labels,
            )
        return
    assert _geometry is not None
    (aromatic_atoms, implicit_hydrogens, aromatic_bonds, ring_inward,
     components, halos, halos_by_bond) = _geometry
    context.save()
    if paint_background:
        context.set_source_rgb(0.976, 0.984, 0.992)
        context.paint()
    context.translate(width / 2, height / 2)
    context.scale(zoom, zoom)
    context.translate(-width / 2, -height / 2)

    if grid and paint_background:
        context.set_source_rgba(0.35, 0.43, 0.53, 0.13)
        left, top, right, bottom = context.clip_extents()
        if not all(map(math.isfinite, (left, top, right, bottom))):
            left, top, right, bottom = 0, 0, width, height
        x_start = 16 + 24 * math.floor((left - 16) / 24)
        y_start = 16 + 24 * math.floor((top - 16) / 24)
        for x in range(x_start, math.ceil(right) + 1, 24):
            for y in range(y_start, math.ceil(bottom) + 1, 24):
                context.arc(x, y, 0.9, 0, math.tau)
                context.fill()

    bonded_atoms = {index for bond in molecule.bonds for index in (bond.first, bond.second)}
    label_layouts = {}
    component_labels: dict[int, list[tuple[int, AtomLabelLayout]]] = {}
    for index, atom in enumerate(molecule.atoms):
        if (atom_indices is not None and index not in atom_indices
            or hidden_atom_labels is not None and index in hidden_atom_labels):
            continue
        layout = atom_label_layout(
            context, atom, index in bonded_atoms, index in aromatic_atoms,
            implicit_hydrogens[index],
        )
        if layout is not None:
            label_layouts[index] = layout
            component_labels.setdefault(components[index], []).append((index, layout))

    if draw_annotations:
        for index, orbital in enumerate(molecule.orbitals):
            if orbital.layer == _layer:
                draw_orbital(context, orbital, index == selected_orbital)

    context.set_line_cap(cairo.LINE_CAP_ROUND)
    context.set_line_join(cairo.LINE_JOIN_ROUND)
    context.set_line_width(2.4)
    bond_neighbors: list[list[int]] = [[] for _ in molecule.atoms]
    haptic_segments = (
        haptic_bond_segments(molecule)
        if any(bond.stereo == "haptic" for bond in molecule.bonds) else {}
    )
    for bond in molecule.bonds:
        if bond.stereo == "haptic":
            continue
        if 0 <= bond.first < len(molecule.atoms) and 0 <= bond.second < len(molecule.atoms):
            bond_neighbors[bond.first].append(bond.second)
            bond_neighbors[bond.second].append(bond.first)
    partial_sides = (
        partial_bond_chain_sides(molecule, set(ring_inward) | aromatic_bonds)
        if any(bond.partial for bond in molecule.bonds) else {}
    )
    labelled_atoms = {
        index for index, atom in enumerate(molecule.atoms)
        if not (
            atom.symbol == "C" and atom.label_kind == "element" and not atom.show_label
            and index in bonded_atoms and atom.formal_charge == 0
            and (atom.lone_pairs == 0 or index in aromatic_atoms)
            and atom.radical_electrons == 0 and atom.explicit_hydrogens == 0
            and atom.chirality is None
        )
    }
    for index, bond in enumerate(molecule.bonds):
        if bond.layer != _layer or bond_indices is not None and index not in bond_indices:
            continue
        if bond.stereo == "haptic":
            if index in haptic_segments:
                draw_haptic_bond(
                    context, molecule, haptic_segments[index], _layer, components, halos,
                    component_labels, selected_bond, selected_bonds,
                )
            continue
        first = molecule.atoms[bond.first]
        second = molecule.atoms[bond.second]
        dx, dy = second.x - first.x, second.y - first.y
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        nx, ny = -dy / length, dx / length
        bond_width = molecule.bond_line_width(index)
        spread = max(1.0, bond_width / DEFAULT_BOND_WIDTH)
        padding = max(10 * spread, bond_width + 6)
        context.save()
        bond_bounds = (
            min(first.x, second.x) - padding, min(first.y, second.y) - padding,
            max(first.x, second.x) + padding, max(first.y, second.y) + padding,
        )
        clip_behind_molecular_bonds(
            context, components[bond.first], _layer, bond_bounds,
            halos, bond_index=index, shared_atoms=(bond.first, bond.second),
            background_shapes=halos_by_bond[index],
        )
        clip_molecular_atom_labels(
            context, molecule, _layer, bond_bounds, component_labels.get(components[bond.first], [])
        )
        context.set_line_width(bond_width)
        if index == selected_bond or (
            selected_bonds is not None and index in selected_bonds
        ):
            context.set_source_rgba(0.16, 0.53, 0.78, 0.28)
            context.set_line_width(max(9, bond_width + 6))
            context.move_to(first.x, first.y)
            context.line_to(second.x, second.y)
            context.stroke()
            context.set_line_width(bond_width)
        if bond.stereo == "front":
            set_source_color(context, bond.color)
            context.move_to(first.x, first.y)
            context.line_to(second.x, second.y)
            context.stroke()
            out_x, out_y = front_face_direction(molecule, index, nx, ny)
            depth = 6.5 * spread
            first_depth = depth * molecule.atom_has_other_front_bond(bond.first, index)
            second_depth = depth * molecule.atom_has_other_front_bond(bond.second, index)
            context.move_to(first.x, first.y)
            context.line_to(second.x, second.y)
            context.line_to(second.x + out_x * second_depth, second.y + out_y * second_depth)
            context.line_to(first.x + out_x * first_depth, first.y + out_y * first_depth)
            context.close_path()
            context.fill_preserve()
            context.set_line_width(1.0)
            context.stroke()
            context.restore()
            continue
        if bond.stereo == "wedge":
            set_source_color(context, bond.color)
            context.move_to(first.x, first.y)
            context.line_to(second.x + nx * 8 * spread, second.y + ny * 8 * spread)
            context.line_to(second.x - nx * 8 * spread, second.y - ny * 8 * spread)
            context.close_path()
            context.fill()
            context.restore()
            continue
        if bond.stereo == "hashed":
            set_source_color(context, bond.color)
            for step in range(1, 10):
                fraction = step / 10
                center_x = first.x + dx * fraction
                center_y = first.y + dy * fraction
                half_width = 4.5 * fraction * spread
                context.move_to(
                    center_x - nx * half_width, center_y - ny * half_width
                )
                context.line_to(
                    center_x + nx * half_width, center_y + ny * half_width
                )
                context.stroke()
            context.restore()
            continue
        if bond.stereo == "wavy":
            set_source_color(context, bond.color)
            cycles = max(3, round(length / 12))
            steps = cycles * 12
            context.move_to(first.x, first.y)
            for step in range(1, steps + 1):
                fraction = step / steps
                offset = 3.2 * spread * math.sin(math.tau * cycles * fraction)
                context.line_to(
                    first.x + dx * fraction + nx * offset,
                    first.y + dy * fraction + ny * offset,
                )
            context.stroke()
            context.restore()
            continue
        edge = tuple(sorted((bond.first, bond.second)))
        line_count = bond.order + int(bond.partial)
        if edge in aromatic_bonds:
            lines = [(0.0, 0.0, 0.0)]
        elif line_count == 2:
            lines = double_bond_lines(
                molecule, index, bond_neighbors, ring_inward.get(edge), labelled_atoms,
                # Short bonds (e.g. toolbar ring icons) keep the ACS 18% spacing ratio.
                min(DOUBLE_BOND_SPACING * spread, max(0.18 * length, bond_width + 1.8)),
                partial_sides.get(index),
            )
        elif line_count == 3 and edge in ring_inward:
            direction = ring_inward[edge]
            inward_offset = direction[0] * nx + direction[1] * ny
            lines = [(inward_offset * 3.4 * spread * step, 0.0, 0.0) for step in range(3)]
        else:
            # The dashed (last) line of a 2.5 bond follows its chain's side.
            outer = 5.2 * spread * partial_sides.get(index, 1)
            lines = [(offset, 0.0, 0.0) for offset in {
                1: (0,), 3: (-outer, 0, outer),
            }[line_count]]
        set_source_color(context, bond.color)
        for line_index, (offset, start_trim, end_trim) in enumerate(lines):
            dashed = bond.partial and line_index == len(lines) - 1
            if dashed:
                context.set_dash((5.0 * spread, 5.0 * spread))
                dash_trim = min(max(7.0 * spread, bond_width / 2 + 3.0), length * 0.25)
                start_trim, end_trim = max(start_trim, dash_trim), max(end_trim, dash_trim)
            ux, uy = dx / length, dy / length
            context.move_to(first.x + nx * offset + ux * start_trim,
                            first.y + ny * offset + uy * start_trim)
            context.line_to(second.x + nx * offset - ux * end_trim,
                            second.y + ny * offset - uy * end_trim)
            context.stroke()
            if dashed:
                context.set_dash(())
        context.restore()

    drawn_kekule_bonds: set[tuple[int, int]] = set()
    for cycle_index, cycle in enumerate(molecule.aromatic_cycles):
        if cycle_indices is not None and cycle_index not in cycle_indices:
            continue
        atoms = [
            molecule.atoms[index]
            for index in cycle.atom_indices
            if 0 <= index < len(molecule.atoms)
        ]
        if len(atoms) < 3:
            continue
        center_x = sum(atom.x for atom in atoms) / len(atoms)
        center_y = sum(atom.y for atom in atoms) / len(atoms)
        if cycle.style == "kekule":
            for index, first_index in enumerate(cycle.atom_indices):
                second_index = cycle.atom_indices[(index + 1) % len(cycle.atom_indices)]
                edge = tuple(sorted((first_index, second_index)))
                if edge in drawn_kekule_bonds:
                    continue
                bond_entry = next(
                    (
                        (bond_index, item)
                        for bond_index, item in enumerate(molecule.bonds)
                        if tuple(sorted((item.first, item.second))) == edge
                    ),
                    None,
                )
                if bond_entry is None:
                    continue
                bond_index, bond = bond_entry
                if (bond.order != 2 or bond.partial or bond.layer != _layer
                    or bond_indices is not None and bond_index not in bond_indices):
                    continue
                first, second = molecule.atoms[first_index], molecule.atoms[second_index]
                dx, dy = second.x - first.x, second.y - first.y
                length = math.hypot(dx, dy)
                if length <= 12:
                    continue
                midpoint_x = (first.x + second.x) / 2
                midpoint_y = (first.y + second.y) / 2
                inward_x, inward_y = center_x - midpoint_x, center_y - midpoint_y
                inward_length = math.hypot(inward_x, inward_y)
                if inward_length == 0:
                    continue
                offset = 4.2
                trim = min(7.0, length * 0.2)
                ux, uy = dx / length, dy / length
                padding = 10 + molecule.bond_line_width(bond_index)
                context.save()
                bond_bounds = (
                    min(first.x, second.x) - padding, min(first.y, second.y) - padding,
                    max(first.x, second.x) + padding, max(first.y, second.y) + padding,
                )
                clip_behind_molecular_bonds(
                    context, components[bond.first], _layer, bond_bounds,
                    halos, bond_index=bond_index, shared_atoms=(bond.first, bond.second),
                    background_shapes=halos_by_bond[bond_index],
                )
                clip_molecular_atom_labels(
                    context, molecule, _layer, bond_bounds,
                    component_labels.get(components[bond.first], []),
                )
                set_source_color(context, bond.color)
                context.set_line_width(2.0 * (bond.width or molecule.bond_width) / DEFAULT_BOND_WIDTH)
                context.move_to(
                    first.x + ux * trim + inward_x / inward_length * offset,
                    first.y + uy * trim + inward_y / inward_length * offset,
                )
                context.line_to(
                    second.x - ux * trim + inward_x / inward_length * offset,
                    second.y - uy * trim + inward_y / inward_length * offset,
                )
                context.stroke()
                context.restore()
                drawn_kekule_bonds.add(edge)
            continue
        cycle_edges = {
            tuple(sorted((first, cycle.atom_indices[(index + 1) % len(cycle.atom_indices)])))
            for index, first in enumerate(cycle.atom_indices)
        }
        ring_bonds = [
            (index, bond.layer) for index, bond in enumerate(molecule.bonds)
            if tuple(sorted((bond.first, bond.second))) in cycle_edges
            and (bond_indices is None or index in bond_indices)
        ]
        if not ring_bonds or min(layer for _, layer in ring_bonds) != _layer:
            continue
        set_source_color(context, molecule.bonds[ring_bonds[0][0]].color)
        radius = min(
            math.hypot(atom.x - center_x, atom.y - center_y) for atom in atoms
        ) * 0.52
        ellipse = flattened_ring_ellipse(atoms, center_x, center_y)
        if ellipse is not None:
            radius = ellipse[0]
        context.save()
        clip_behind_molecular_bonds(
            context, components[cycle.atom_indices[0]], _layer,
            (center_x - radius - molecule.bond_width, center_y - radius - molecule.bond_width,
             center_x + radius + molecule.bond_width, center_y + radius + molecule.bond_width),
            halos, bond_index=max(index for index, layer in ring_bonds if layer == _layer),
            shared_atoms=cycle.atom_indices,
        )
        context.set_line_width(1.6 * molecule.bond_width / DEFAULT_BOND_WIDTH)
        if ellipse is None:
            context.arc(center_x, center_y, radius, 0, math.tau)
        else:
            # Rings drawn in perspective (e.g. metallocene Cp rings) get a matching ellipse.
            major, minor, angle = ellipse
            context.save()
            context.translate(center_x, center_y)
            context.rotate(angle)
            context.scale(1.0, minor / major)
            context.arc(0, 0, major, 0, math.tau)
            context.restore()
        context.stroke()
        context.restore()

    if draw_annotations:
        for index, arrow in enumerate(molecule.arrows):
            if arrow.layer != _layer:
                continue
            draw_arrow(context, arrow)
            if show_selection and index == selected_arrow:
                context.set_source_rgb(1, 1, 1)
                context.arc(arrow.x1, arrow.y1, 5, 0, math.tau)
                context.arc(arrow.x2, arrow.y2, 5, 0, math.tau)
                context.fill_preserve()
                context.set_source_rgb(0.16, 0.48, 0.72)
                context.set_line_width(1.5)
                context.stroke()
        for bracket in molecule.brackets:
            if bracket.layer != _layer:
                continue
            context.save()
            center_x = (bracket.x1 + bracket.x2) / 2
            center_y = (bracket.y1 + bracket.y2) / 2
            context.translate(center_x, center_y)
            context.rotate(math.radians(bracket.rotation))
            context.translate(-center_x, -center_y)
            draw_bracket(
                context,
                bracket.x1,
                bracket.y1,
                bracket.x2,
                bracket.y2,
                bracket.color,
                bracket.kind,
                bracket.size_scale,
                bracket.dashed,
                bracket.shadow,
                bracket.filled,
            )
            context.restore()
        for stroke in molecule.strokes:
            if stroke.layer == _layer:
                draw_stroke(context, stroke.points, stroke.color, stroke.width)

    atom_order = sorted(range(len(molecule.atoms)), key=lambda index: (components[index], index))
    for index in atom_order:
        atom = molecule.atoms[index]
        if atom_indices is not None and index not in atom_indices:
            continue
        if (atom.layer != _layer
            and not (atom.lone_pairs and atom.lone_pair_layer == _layer)
            and not (atom.radical_electrons and atom.radical_layer == _layer)):
            continue
        atom_points = [(atom.x, atom.y)]
        lone_pair_positions = molecule.lone_pair_positions(index) if atom.lone_pairs else []
        atom_points.extend((x, y) for x, y, _ in lone_pair_positions)
        if atom.radical_electrons:
            atom_points.append(molecule.atom_annotation_position(index, "radical_electrons"))
        padding = max(20 * atom.label_scale * (len(atom.symbol) + 2),
                      10 * atom.lone_pair_scale,
                      10 * atom.radical_scale * (atom.radical_electrons + 1), 18)
        context.save()
        clip_behind_molecular_bonds(
            context, components[index], _layer,
            (min(point[0] for point in atom_points) - padding,
             min(point[1] for point in atom_points) - padding,
             max(point[0] for point in atom_points) + padding,
             max(point[1] for point in atom_points) + padding),
            halos, shared_atoms=(index,),
        )
        if atom.layer == _layer and (hidden_atom_labels is None or index not in hidden_atom_labels):
            label_issue = molecule.atom_label_issue(index)
            layout = label_layouts.get(index)
            if layout is not None:
                context.select_font_face(
                    atom.font_family or "Sans",
                    cairo.FONT_SLANT_ITALIC if atom.font_italic else cairo.FONT_SLANT_NORMAL,
                    cairo.FONT_WEIGHT_BOLD if atom.font_bold else cairo.FONT_WEIGHT_NORMAL,
                )
                label_scale = layout.scale
                label_x = layout.x
                label_baseline = layout.baseline
                left, top, right, bottom = layout.bounds
                pad = 2 * label_scale
                if label_issue:
                    context.save()
                    context.set_source_rgb(0.82, 0.12, 0.16)
                    context.set_line_width(1.5)
                    context.set_dash((3, 2))
                    context.rectangle(
                        left - pad - 2, top - pad - 2,
                        right - left + pad * 2 + 4, bottom - top + pad * 2 + 4,
                    )
                    context.stroke()
                    context.restore()
                set_source_color(context, atom.color)
                text_x = label_x
                for text, size, advance in layout.runs:
                    context.set_font_size(size * label_scale)
                    context.move_to(text_x, label_baseline + (3 * label_scale if size == 10 else 0))
                    context.show_text(text)
                    text_x += advance
                if atom.font_underline:
                    context.set_line_width(max(1.0, 15 * label_scale / 16))
                    context.move_to(label_x, label_baseline + 2 * label_scale + 1)
                    context.line_to(label_x + layout.width, label_baseline + 2 * label_scale + 1)
                    context.stroke()

            if layout is None and atom.show_vertex:
                set_source_color(context, atom.color)
                context.arc(atom.x, atom.y, 3.2, 0, math.tau)
                context.fill()

        if atom.lone_pairs and atom.lone_pair_layer == _layer:
            set_source_color(context, atom.color)
            for pair_x, pair_y, orientation in lone_pair_positions:
                # The dots sit side by side, tangential to the atom at zero rotation.
                context.save()
                context.translate(pair_x, pair_y)
                context.rotate(math.radians(orientation))
                context.scale(atom.lone_pair_scale, atom.lone_pair_scale)
                for dot_y in (-LONE_PAIR_DOT_SPACING, LONE_PAIR_DOT_SPACING):
                    context.arc(0, dot_y, LONE_PAIR_DOT_RADIUS, 0, math.tau)
                    context.fill()
                context.restore()
        if atom.radical_electrons and atom.radical_layer == _layer:
            radical_x, radical_y, radical_orientation = molecule.radical_placement(index)
            context.save()
            context.translate(radical_x, radical_y)
            context.rotate(math.radians(radical_orientation))
            context.scale(atom.radical_scale, atom.radical_scale)
            set_source_color(context, atom.color)
            for electron in range(atom.radical_electrons):
                dot_x = (electron - (atom.radical_electrons - 1) / 2) * RADICAL_DOT_SPACING
                context.arc(dot_x, 0, RADICAL_DOT_RADIUS, 0, math.tau)
                context.fill()
            context.restore()
        if (atom.chirality and atom.layer == _layer
            and (hidden_atom_labels is None or index not in hidden_atom_labels)):
            context.select_font_face("Sans", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_BOLD)
            context.set_font_size(10 * atom.label_scale)
            set_source_color(context, "blue")
            context.move_to(atom.x + 12 * atom.label_scale, atom.y - 12 * atom.label_scale)
            context.show_text(atom.chirality)

        if show_selection and atom.layer == _layer and index in molecule.selected_atoms:
            context.set_source_rgba(0.20, 0.57, 0.80, 0.16)
            context.arc(atom.x, atom.y, 13, 0, math.tau)
            context.fill()
            context.set_source_rgba(0.16, 0.48, 0.72, 0.85)
            context.set_line_width(1.3)
            context.arc(atom.x, atom.y, 13, 0, math.tau)
            context.stroke()
        context.restore()

    for index in atom_order:
        atom = molecule.atoms[index]
        if (atom.formal_charge and atom.charge_layer == _layer
            and (atom_indices is None or index in atom_indices)):
            magnitude = str(abs(atom.formal_charge)) if abs(atom.formal_charge) > 1 else ""
            charge = magnitude + ("+" if atom.formal_charge > 0 else "-")
            charge_x, charge_y = molecule.atom_annotation_position(index, "charge")
            context.save()
            padding = 20 * atom.charge_scale * (len(charge) + 1)
            clip_behind_molecular_bonds(
                context, components[index], _layer,
                (charge_x - padding, charge_y - padding,
                 charge_x + padding, charge_y + padding),
                halos, shared_atoms=(index,),
            )
            context.translate(charge_x, charge_y)
            context.rotate(math.radians(atom.charge_rotation))
            context.scale(atom.charge_scale, atom.charge_scale)
            _draw_atom_text(context, charge, 0, 0, atom.color)
            context.restore()

    if draw_annotations:
        for note in molecule.texts:
            if note.layer != _layer:
                continue
            context.save()
            context.translate(note.x, note.y)
            context.rotate(math.radians(note.rotation))
            if note.mirrored:
                context.scale(-1, 1)
            slant = cairo.FONT_SLANT_ITALIC if note.italic else cairo.FONT_SLANT_NORMAL
            weight = cairo.FONT_WEIGHT_BOLD if note.bold else cairo.FONT_WEIGHT_NORMAL
            context.select_font_face(note.font_family or "Sans", slant, weight)
            set_source_color(context, "black")
            _draw_text_note(context, note)
            context.restore()

    context.restore()


def _draw_text_note(context: cairo.Context, note) -> None:
    """Draw a possibly multi-line note with its alignment; the font is already set."""
    styles = ["normal"] * len(note.text)
    for start, end, style in note.script_spans:
        for position in range(start, min(end, len(note.text))):
            styles[position] = style

    def pieces(start: int, end: int) -> list[tuple[str, str]]:
        # Split into words and single spaces so justification can stretch spaces.
        result: list[tuple[str, str]] = []
        for position in range(start, end):
            char, style = note.text[position], styles[position]
            kind = "space" if char == " " else style
            if result and result[-1][1] == kind and kind != "space":
                result[-1] = (result[-1][0] + char, kind)
            else:
                result.append((char, kind))
        return result

    def measure(text: str, style: str) -> float:
        context.set_font_size(note.font_size if style in ("normal", "space") else note.font_size * 0.7)
        return context.text_extents(text).x_advance

    def wrap(parts: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
        """Greedily break one paragraph into lines no wider than the text box."""
        wrapped: list[list[tuple[str, str]]] = []
        line: list[tuple[str, str]] = []
        line_width = 0.0
        spaces: list[tuple[str, str]] = []
        space_width = 0.0
        word: list[tuple[str, str]] = []
        word_width = 0.0

        def add_word() -> None:
            nonlocal line, line_width, spaces, space_width, word, word_width
            if not word:
                return
            if line and line_width + space_width + word_width > note.box_width:
                wrapped.append(line)
                line, line_width = [], 0.0
                spaces, space_width = [], 0.0
            line.extend(spaces)
            line_width += space_width
            spaces, space_width = [], 0.0
            line.extend(word)
            line_width += word_width
            word, word_width = [], 0.0

        for part in parts:
            if part[1] == "space":
                add_word()
                spaces.append(part)
                space_width += measure(*part)
            else:
                word.append(part)
                word_width += measure(*part)
        add_word()
        wrapped.append(line)
        return wrapped

    lines = []
    offset = 0
    paragraphs = note.text.split("\n")
    for paragraph, line in enumerate(paragraphs):
        parts = pieces(offset, offset + len(line))
        offset += len(line) + 1
        pieces_by_line = wrap(parts) if note.box_width > 0 else [parts]
        for position, line_parts in enumerate(pieces_by_line):
            last = (
                position == len(pieces_by_line) - 1
                if note.box_width > 0 else paragraph == len(paragraphs) - 1
            )
            lines.append((
                line_parts, sum(measure(text, kind) for text, kind in line_parts), not last
            ))
    block = note.box_width if note.box_width > 0 else max(width for _p, width, _j in lines)
    for number, (parts, width, justifiable) in enumerate(lines):
        baseline_y = number * note.font_size * TEXT_LINE_SPACING
        x = 0.0
        extra = 0.0
        spaces = sum(1 for _text, kind in parts if kind == "space")
        if note.align == "center":
            x = (block - width) / 2
        elif note.align == "right":
            x = block - width
        elif note.align == "justify" and justifiable and spaces:
            extra = (block - width) / spaces
        start_x = x
        for text, kind in parts:
            baseline = baseline_y + (
                -note.font_size * 0.42 if kind == "superscript"
                else note.font_size * 0.25 if kind == "subscript" else 0
            )
            context.set_font_size(
                note.font_size if kind in ("normal", "space") else note.font_size * 0.7
            )
            context.move_to(x, baseline)
            context.show_text(text)
            x += context.text_extents(text).x_advance + (extra if kind == "space" else 0)
        if note.underline and parts:
            context.set_line_width(max(1, note.font_size / 16))
            context.move_to(start_x, baseline_y + 2)
            context.line_to(x, baseline_y + 2)
            context.stroke()


def _draw_atom_text(
    context: cairo.Context, text: str, x: float, y: float, color: str
) -> None:
    context.save()
    context.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    context.set_font_size(22)
    extents = context.text_extents(text)
    text_x = x - extents.x_bearing - extents.width / 2
    baseline = y - extents.y_bearing - extents.height / 2
    set_source_color(context, color)
    context.move_to(text_x, baseline)
    context.show_text(text)
    context.restore()


def selection_rotation_geometry(
    molecule: Molecule, selected_bonds: set[int], zoom: float, viewport_top: float = 0,
    selected_objects: set[tuple[str, int]] | None = None,
) -> tuple[
    set[int], tuple[float, float], tuple[float, float, float, float],
    tuple[float, float], int | None,
] | None:
    selected = {
        index for index in molecule.selected_atoms if 0 <= index < len(molecule.atoms)
    }
    for index in selected_bonds:
        if 0 <= index < len(molecule.bonds):
            bond = molecule.bonds[index]
            selected.update((bond.first, bond.second))
    objects = selected_objects or set()
    if not selected and not objects:
        return None
    boundary = [
        index for index, bond in enumerate(molecule.bonds)
        if (bond.first in selected) != (bond.second in selected)
    ]
    anchor_bond = boundary[0] if len(boundary) == 1 else None
    points = [(molecule.atoms[i].x, molecule.atoms[i].y) for i in selected]
    for index in selected:
        atom = molecule.atoms[index]
        for kind, present in (
            ("charge", atom.formal_charge),
            ("radical_electrons", atom.radical_electrons),
        ):
            if present:
                points.append(molecule.atom_annotation_position(index, kind))
        if atom.lone_pairs:
            points.extend((x, y) for x, y, _ in molecule.lone_pair_positions(index))
    for kind, index in objects:
        points.extend(molecule.object_points(kind, index))
    if anchor_bond is not None:
        bond = molecule.bonds[anchor_bond]
        anchor_index = bond.second if bond.first in selected else bond.first
        anchor = molecule.atoms[anchor_index]
        pivot = (anchor.x, anchor.y)
    elif selected and not objects:
        pivot = (
            sum(molecule.atoms[i].x for i in selected) / len(selected),
            sum(molecule.atoms[i].y for i in selected) / len(selected),
        )
    else:
        pivot = (
            (min(point[0] for point in points) + max(point[0] for point in points)) / 2,
            (min(point[1] for point in points) + max(point[1] for point in points)) / 2,
        )
    if all(math.dist(point, pivot) < 1e-6 for point in points):
        return None
    padding = 14 / zoom
    bounds = (
        min(point[0] for point in points) - padding,
        min(point[1] for point in points) - padding,
        max(point[0] for point in points) + padding,
        max(point[1] for point in points) + padding,
    )
    handle = ((bounds[0] + bounds[2]) / 2, bounds[1] - 24 / zoom)
    if handle[1] - 8 / zoom < viewport_top:
        handle = (handle[0], bounds[3] + 24 / zoom)
    if math.dist(handle, pivot) < 10 / zoom:
        handle = (bounds[2] + 24 / zoom, (bounds[1] + bounds[3]) / 2)
    return selected, pivot, bounds, handle, anchor_bond


def stacked_hit(molecule: Molecule, point: tuple[float, float],
                mode: str = "rectangle") -> tuple[str, int] | None:
    components = molecule.atom_components()
    for layer in reversed(molecule.stacking_layers()):
        index = molecule.nearest_text(*point, radius=5, layer=layer)
        if index is not None:
            return "text", index
        charge = molecule.nearest_atom_annotation(
            *point, layer=layer, kinds=("charge",), components=components
        )
        annotation = molecule.nearest_atom_annotation(
            *point, layer=layer, kinds=("lone_pairs", "radical_electrons"),
            components=components,
        )
        atom = (molecule.nearest_atom(*point, layer=layer, components=components)
                if mode != "bond" else None)
        bond = (molecule.nearest_bond(*point, layer=layer, components=components)
                if mode != "atom" else None)
        molecular_hits = []
        if charge is not None and annotation is not None:
            # Marks around one atom can sit close together; pick the one clicked on.
            charge_distance = math.dist(point, annotation_point(molecule, charge[0], charge[1], point))
            other_distance = math.dist(
                point, annotation_point(molecule, annotation[0], annotation[1], point))
            if other_distance < charge_distance:
                charge = None
            else:
                annotation = None
        if charge is not None:
            molecular_hits.append(((components[charge[0]], 2, charge[0], 0), (charge[1], charge[0])))
        if annotation is not None:
            molecular_hits.append(((components[annotation[0]], 1, annotation[0], 1),
                                   (annotation[1], annotation[0])))
        if atom is not None:
            molecular_hits.append(((components[atom], 1, atom, 0), ("atom", atom)))
        if bond is not None:
            molecular_hits.append(((components[molecule.bonds[bond].first], 0, bond, 0),
                                   ("bond", bond)))
        molecular_hit = max(molecular_hits)[1] if molecular_hits else None
        if molecular_hit is not None and molecular_hit[0] != "bond":
            return molecular_hit
        for kind, index in (
            ("stroke", molecule.nearest_stroke(*point, layer=layer)),
            ("bracket", molecule.nearest_bracket(*point, layer=layer)),
            ("arrow", molecule.nearest_arrow(*point, layer=layer)),
            ("bond", molecular_hit[1] if molecular_hit is not None else None),
            ("orbital", molecule.nearest_orbital(*point, layer=layer)),
        ):
            if index is not None:
                return kind, index
    return None


def set_selected_objects(window, objects: set[tuple[str, int]]) -> None:
    window.selected_objects = objects.copy()
    single = next(iter(objects)) if len(objects) == 1 and not (
        window.molecule.selected_atoms or window.selected_bonds
    ) else None
    window.selected_orbital = single[1] if single and single[0] == "orbital" else None
    window.selected_arrow = single[1] if single and single[0] == "arrow" else None


def atomic_write(path: str, data: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".jdraw-", delete=False) as output:
            temporary = output.name
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def render_drawing(
    molecule: Molecule, kind: str, width: int = 1200, height: int = 800, dpi: int = 300,
) -> bytes:
    if kind not in {"svg", "pdf", "png"}:
        raise ValueError("Unsupported drawing format.")
    if kind == "png" and (
        not 16 <= width <= 16384 or not 16 <= height <= 16384
        or width * height > 100_000_000 or not 1 <= dpi <= 2400
    ):
        raise ValueError("PNG dimensions must be 16–16384 pixels (at most 100 million pixels); DPI must be 1–2400.")
    recording = cairo.RecordingSurface(cairo.CONTENT_COLOR_ALPHA, None)
    draw_molecule(cairo.Context(recording), 1200, 800, molecule,
                  grid=False, show_selection=False, paint_background=False,
                  hidden_atom_labels=getattr(molecule, "_export_hidden_atom_labels", None))
    x, y, ink_width, ink_height = recording.ink_extents()
    if ink_width <= 0 or ink_height <= 0:
        raise ValueError("There is no visible content to export.")

    output = io.BytesIO()
    if kind == "png":
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        context = cairo.Context(surface)
        context.set_source_rgb(1, 1, 1)
        context.paint()
        padding = max(2, min(width, height) * 0.04)
        scale = min((width - 2 * padding) / ink_width, (height - 2 * padding) / ink_height)
        context.translate((width - ink_width * scale) / 2, (height - ink_height * scale) / 2)
        context.scale(scale, scale)
    else:
        padding = 16
        page_width, page_height = ink_width + 2 * padding, ink_height + 2 * padding
        units = 0.75 if kind == "pdf" else 1.0
        surface_type = cairo.PDFSurface if kind == "pdf" else cairo.SVGSurface
        surface = surface_type(output, page_width * units, page_height * units)
        context = cairo.Context(surface)
        context.scale(units, units)
        context.translate(padding, padding)
    context.translate(-x, -y)
    draw_molecule(context, 1200, 800, molecule, grid=False, show_selection=False,
                  paint_background=False,
                  hidden_atom_labels=getattr(molecule, "_export_hidden_atom_labels", None))
    if kind != "png":
        surface.finish()
        return output.getvalue()
    surface.write_to_png(output)
    surface.finish()
    data = output.getvalue()
    pixels_per_meter = round(dpi / 0.0254)
    chunk = b"pHYs" + struct.pack(">IIB", pixels_per_meter, pixels_per_meter, 1)
    return data[:33] + struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk)) + data[33:]


WINDOW_SCREEN_MARGIN = 80
WINDOW_MIN_HEIGHT = 680


class MoleculeWindow(Adw.ApplicationWindow):
    def __init__(self, application: Adw.Application) -> None:
        super().__init__(application=application, title="JDRaw")
        self.set_default_size(1440, 920)
        self.set_size_request(980, WINDOW_MIN_HEIGHT)
        self.molecule = Molecule()
        self.input_executor = ThreadPoolExecutor(max_workers=1)
        self.tool = "bond"
        self.element = "C"
        self.atom_modifier = "positive"
        self.bond_order = 1
        self.bond_partial = False
        self.bond_stereo = "plain"
        self.standard_bond_placement = True
        self.click_bond_placement = False
        self.ring_template = "cyclohexane"
        self.cp_metal = "Fe"
        self.arrow_type = "reaction"
        self.bracket_kind = "square-pair"
        self.shape_kind = "rectangle"
        self.metallocene_kind = "staggered"
        self.shape_dashed = False
        self.shape_shadow = False
        self.shape_filled = False
        self.arrow_curvature = 0.4
        self.orbital_kind = "p"
        self.orbital_appearance = "black-white"
        self.orbital_phase_style = "shaded"
        self.active_color = "black"
        self.custom_cmyk = (0.0, 0.0, 0.0, 100.0)
        self.custom_color = cmyk_to_rgb_hex(*self.custom_cmyk)
        self.selection_mode = "rectangle"
        self.rotation_selection_mode = "rectangle"
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._pan_origin: tuple[float, float] | None = None
        self._pan_pointer: tuple[float, float] | None = None
        self.last_canvas_point: tuple[float, float] | None = None
        self.bond_start: int | None = None
        self.selected_bond: int | None = None
        self.selected_bonds: set[int] = set()
        self.selected_arrow: int | None = None
        self.selected_objects: set[tuple[str, int]] = set()
        self._clipboard_paste_data: bytes | None = None
        self._clipboard_paste_count = 0
        self.ring_preview: tuple[
            Molecule, set[int], set[int], set[int]
        ] | None = None
        self.selected_orbital: int | None = None
        self.drag_origin: tuple[float, float] | None = None
        self.drag_state = None
        self.drag_atom_positions: dict[int, tuple[float, float]] = {}
        self.drag_objects: set[tuple[str, int]] = set()
        self.rotation_drag: tuple[
            set[int], tuple[float, float], tuple[float, float], float,
            tuple[float, ...],
        ] | None = None
        self.rotation_drag_angle = 0.0
        self.rotation_3d_drag: Rotation3DDrag | None = None
        self.rotation_3d_error: str | None = None
        self.drag_annotation: tuple[int, str] | None = None
        self.drag_annotation_position: tuple[float, float] | None = None
        self.drag_annotation_pair: tuple[int, tuple[float, float]] | None = None
        self.lone_pair_drag: tuple[int, int, tuple[float, float], list[int]] | None = None
        self.drag_orbital: int | None = None
        self.drag_orbital_mode: str | None = None
        self.drag_orbital_geometry: tuple[float, float, float, float, float] | None = None
        self.drag_orbital_pointer: tuple[float, float] | None = None
        self.bond_drag_origin: tuple[float, float] | None = None
        self.bond_drag_preview: tuple[float, float] | None = None
        self.atom_label_buffer = ""
        self.atom_label_timeout = 0
        self.atom_label_popover: Gtk.Popover | None = None
        self.selection_origin: tuple[float, float] | None = None
        self.selection_current: tuple[float, float] | None = None
        self.selection_points: list[tuple[float, float]] = []
        self.arrow_origin: tuple[float, float] | None = None
        self.arrow_preview: tuple[float, float] | None = None
        self.shape_origin: tuple[float, float] | None = None
        self.shape_preview: tuple[float, float] | None = None
        self.text_box_origin: tuple[float, float] | None = None
        self.text_box_preview: tuple[float, float] | None = None
        self.pen_points: list[tuple[float, float]] = []
        self.pen_preview: tuple[float, float] | None = None
        self._updating_atom_properties = False
        self._updating_bond_controls = False
        self._restoring_session = False
        self.session_path: str | None = None
        self._native_file_choosers: set[Gtk.FileChooserNative] = set()
        self._build_ui()
        self._fit_default_height()
        self._update_ui()
        self._saved_session = encode_session(self._capture_session())
        self.connect("close-request", self._close_requested)

    def _build_ui(self) -> None:
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        root.add_css_class("app-shell")
        self.set_content(root)

        header = Gtk.HeaderBar()
        header.add_css_class("main-header")
        title_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
        title = Gtk.Label(label="JDRaw")
        title.add_css_class("app-title")
        subtitle = Gtk.Label(label="Untitled molecule")
        subtitle.add_css_class("app-subtitle")
        title_box.append(title)
        title_box.append(subtitle)
        header.set_title_widget(title_box)

        new_button = self._icon_button("document-new-symbolic", "New molecule")
        new_button.connect("clicked", self._new_molecule)
        header.pack_start(new_button)
        file_button = Gtk.MenuButton(label="File")
        file_popover = Gtk.Popover()
        file_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        for label, callback in (
            ("Open session…", self._open_session),
            ("Save session", self._save_session),
            ("Save session as…", self._save_session_as),
        ):
            option = Gtk.Button(label=label)
            option.add_css_class("flat")
            option.connect("clicked", lambda _button, action=callback: (file_popover.popdown(), action()))
            file_options.append(option)
        file_popover.set_child(file_options)
        file_button.set_popover(file_popover)
        header.pack_start(file_button)
        self.help_menu_button = Gtk.MenuButton(label="Help")
        help_popover = Gtk.Popover()
        help_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.help_menu_item = Gtk.Button(label="JDRaw Help…  F1")
        self.help_menu_item.add_css_class("flat")
        self.help_menu_item.connect(
            "clicked", lambda _button: (help_popover.popdown(), self._show_help())
        )
        help_options.append(self.help_menu_item)
        help_popover.set_child(help_options)
        self.help_menu_button.set_popover(help_popover)
        header.pack_start(self.help_menu_button)
        self.undo_button = self._icon_button("edit-undo-symbolic", "Undo  Ctrl+Z")
        self.undo_button.connect("clicked", lambda *_: self._history_action("undo"))
        header.pack_start(self.undo_button)
        self.redo_button = self._icon_button("edit-redo-symbolic", "Redo  Ctrl+Shift+Z")
        self.redo_button.connect("clicked", lambda *_: self._history_action("redo"))
        header.pack_start(self.redo_button)
        self.copy_button = self._icon_button("edit-copy-symbolic", "Copy selection  Ctrl+C")
        self.copy_button.connect("clicked", self._copy_selection)
        header.pack_start(self.copy_button)
        paste_button = self._icon_button("edit-paste-symbolic", "Paste  Ctrl+V")
        paste_button.connect("clicked", self._paste_selection)
        header.pack_start(paste_button)
        input_button = Gtk.Button(label="Molecule input")
        input_button.set_tooltip_text("Add a molecule from SMILES or an IUPAC name")
        input_button.connect("clicked", self._show_molecule_input)
        header.pack_start(input_button)
        cleanup_button = Gtk.MenuButton(label="Clean up")
        cleanup_button.set_tooltip_text(
            "Choose flat 2D, chair 2D, or optimized 3D cleanup"
        )
        cleanup_popover = Gtk.Popover()
        cleanup_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        for label, mode in (
            ("2D standard (flat rings)", "flat"),
            ("2D cyclohexane chairs", "chair"),
            ("3D optimized conformer", "3d"),
        ):
            option = Gtk.Button(label=label)
            option.add_css_class("flat")
            option.connect(
                "clicked",
                lambda _button, selected_mode=mode: (
                    cleanup_popover.popdown(), self._clean_up(selected_mode)
                ),
            )
            cleanup_options.append(option)
        cleanup_popover.set_child(cleanup_options)
        cleanup_button.set_popover(cleanup_popover)
        self.cleanup_button = cleanup_button
        header.pack_end(cleanup_button)
        export_button = Gtk.MenuButton(label="Export")
        export_button.add_css_class("suggested-action")
        export_button.add_css_class("export-button")
        export_popover = Gtk.Popover()
        export_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        for label, callback in (
            ("SVG drawing…", self._export_svg),
            ("PDF drawing…", self._export_pdf),
            ("PNG image…", self._export_png),
            ("Canonical SMILES…", self._export_smiles),
            ("InChI…", self._export_inchi),
            ("XYZ coordinates…", self._export_xyz),
        ):
            option = Gtk.Button(label=label)
            option.add_css_class("flat")
            option.set_halign(Gtk.Align.FILL)
            option.connect(
                "clicked",
                lambda _button, action=callback: (
                    export_popover.popdown(),
                    action(),
                ),
            )
            export_options.append(option)
        export_popover.set_child(export_options)
        export_button.set_popover(export_popover)
        header.pack_end(export_button)
        self.iupac_button = Gtk.Button(label="IUPAC")
        self.iupac_button.set_tooltip_text("IUPAC name of the selected molecule (or the whole sketch)")
        self.iupac_button.connect("clicked", self._show_iupac_name)
        header.pack_end(self.iupac_button)
        root.append(header)

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        body.set_vexpand(True)
        root.append(body)
        body.append(self._build_tool_panel())

        center = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        center.set_hexpand(True)
        center.add_css_class("canvas-column")
        body.append(center)
        canvas_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        canvas_header.add_css_class("canvas-toolbar")
        canvas_name = Gtk.Label(label="Untitled molecule")
        canvas_name.add_css_class("canvas-title")
        canvas_name.set_hexpand(True)
        canvas_name.set_halign(Gtk.Align.START)
        canvas_header.append(canvas_name)
        self.mode_badge = Gtk.Label(label="BOND TOOL")
        self.mode_badge.add_css_class("mode-badge")
        canvas_header.append(self.mode_badge)
        center.append(canvas_header)

        self.canvas = Gtk.DrawingArea()
        self.canvas.set_hexpand(True)
        self.canvas.set_vexpand(True)
        self.canvas.set_focusable(True)
        self.canvas.set_draw_func(self._draw)
        click = Gtk.GestureClick()
        click.set_button(Gdk.BUTTON_PRIMARY)
        click.connect("pressed", self._canvas_clicked)
        self.canvas.add_controller(click)
        drag = Gtk.GestureDrag()
        drag.set_button(Gdk.BUTTON_PRIMARY)
        drag.connect("drag-begin", self._drag_begin)
        drag.connect("drag-update", self._drag_update)
        drag.connect("drag-end", self._drag_end)
        self.canvas.add_controller(drag)
        self.canvas_primary_drag = drag
        pan = Gtk.GestureDrag()
        pan.set_button(Gdk.BUTTON_MIDDLE)
        pan.connect("drag-begin", self._pan_begin)
        pan.connect("drag-update", self._pan_update)
        pan.connect("drag-end", self._pan_end)
        pan.connect("cancel", self._pan_cancel)
        self.canvas.add_controller(pan)
        scroll = Gtk.EventControllerScroll.new(Gtk.EventControllerScrollFlags.VERTICAL)
        scroll.connect("scroll", self._canvas_scroll)
        self.canvas.add_controller(scroll)
        self.canvas_scroll = scroll
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", self._canvas_motion)
        motion.connect("leave", self._canvas_leave)
        self.canvas.add_controller(motion)
        center.append(self.canvas)

        self.status_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.status_bar.add_css_class("status-bar")
        self.status_text = Gtk.Label(label="Choose a tool and click to start drawing")
        self.status_text.set_halign(Gtk.Align.START)
        self.status_text.set_hexpand(True)
        self.status_text.set_ellipsize(Pango.EllipsizeMode.END)
        self.status_bar.append(self.status_text)
        self.zoom_label = Gtk.Label(label="100%")
        self.status_bar.append(self.zoom_label)
        self._append_icon_to_box(
            self.status_bar, "zoom-out-symbolic", "Zoom out", lambda *_: self._change_zoom(-0.1)
        )
        self._append_icon_to_box(
            self.status_bar, "zoom-in-symbolic", "Zoom in", lambda *_: self._change_zoom(0.1)
        )
        center.append(self.status_bar)
        body.append(self._build_inspector())

        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._key_pressed)
        self.add_controller(keys)

    def _build_tool_panel(self) -> Gtk.Widget:
        sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        sidebar.set_size_request(430, -1)
        sidebar.add_css_class("sidebar")
        top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        draw_column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        draw_column.append(self._section_label("DRAW"))

        self.tool_buttons: dict[str, Gtk.ToggleButton] = {}
        tool_grid = Gtk.Grid()
        tool_grid.set_column_spacing(5)
        tool_grid.set_row_spacing(5)
        tool_grid.set_margin_start(18)
        tool_grid.set_margin_end(8)
        previous = None
        for index, (tool, label, icon) in enumerate(TOOL_BUTTONS):
            button = Gtk.ToggleButton()
            button.set_group(previous)
            if tool == self.tool:
                button.set_active(True)
            if tool == "select":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_select_tool_preview)
                button.set_child(preview)
            elif tool == "bracket":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_bracket_tool_preview)
                self.bracket_tool_preview = preview
                button.set_child(preview)
            elif tool == "shape":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_shape_tool_preview)
                self.shape_tool_preview = preview
                button.set_child(preview)
            elif tool == "metallocene":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_metallocene_tool_preview)
                self.metallocene_tool_preview = preview
                button.set_child(preview)
            elif tool.startswith("ring:") or tool == "benzene":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(
                    self._draw_ring_template_preview,
                    "benzene" if tool == "benzene" else tool[5:],
                )
                button.set_child(preview)
            elif tool == "bond":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_bond_tool_preview)
                self.bond_tool_preview = preview
                button.set_child(preview)
            elif tool == "charge":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_atom_modifier_tool_preview)
                self.atom_modifier_tool_preview = preview
                button.set_child(preview)
            elif tool == "arrow":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_arrow_tool_preview)
                self.arrow_tool_preview = preview
                button.set_child(preview)
            elif tool == "orbital":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_orbital_tool_preview)
                self.orbital_tool_preview = preview
                button.set_child(preview)
            elif tool == "text":
                glyph = Gtk.Label(label="Q")
                glyph.add_css_class("text-tool-icon")
                button.set_child(glyph)
            elif tool in ("pen", "erase"):
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(
                    self._draw_pen_tool_preview if tool == "pen"
                    else self._draw_erase_tool_preview
                )
                button.set_child(preview)
            elif tool == "rotate-3d":
                preview = Gtk.DrawingArea()
                preview.set_content_width(28)
                preview.set_content_height(24)
                preview.set_draw_func(self._draw_3d_rotate_preview)
                button.set_child(preview)
                self.rotate_button = button
            else:
                image = Gtk.Image.new_from_icon_name(
                    "list-add-symbolic" if icon == "list-add" else f"{icon}-symbolic"
                )
                image.add_css_class("tool-icon")
                button.set_child(image)
            button.add_css_class("tool-button")
            button.set_size_request(38, 38)
            button.set_tooltip_text(
                "Text or atom label" if tool == "text"
                else "Square brackets · double-click for bracket types"
                if tool == "bracket"
                else "Rectangle · double-click for shapes and lines"
                if tool == "shape"
                else f"{dict(METALLOCENE_CHOICES)[self.metallocene_kind]} · "
                "double-click for metallocene types"
                if tool == "metallocene" else label
            )
            button.connect("toggled", self._tool_toggled, tool)
            if tool in ("select", "bond", "charge", "arrow", "bracket", "shape", "orbital",
                        "metallocene", "rotate-3d"):
                double_click = Gtk.GestureClick()
                double_click.set_button(Gdk.BUTTON_PRIMARY)
                double_click.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
                double_click.connect("pressed", self._tool_button_double_clicked, tool)
                button.add_controller(double_click)
            tool_grid.attach(button, index % 4, index // 4, 1, 1)
            self.tool_buttons[tool] = button
            previous = button
        draw_column.append(tool_grid)
        top_row.append(draw_column)
        top_row.append(self._build_formatting_panel())
        sidebar.append(top_row)
        self._build_selection_mode_popover()
        self._build_rotation_selection_mode_popover()
        self._build_bond_style_popover()
        self._build_atom_modifier_popover()
        self._build_arrow_type_popover()
        self._build_bracket_type_popover()
        self._build_shape_type_popover()
        self._build_metallocene_popover()
        self._build_orbital_choice_popover()

        sidebar.append(self._section_label("OBJECT"))
        object_grid = Gtk.Grid()
        object_grid.set_column_spacing(6)
        object_grid.set_row_spacing(6)
        object_grid.set_margin_start(18)
        object_grid.set_margin_end(18)
        self.object_buttons: list[Gtk.Button] = []
        for index, (label, callback) in enumerate((
            ("Flip Horizontal", lambda *_: self._apply_object_transform(flip="horizontal")),
            ("Flip Vertical", lambda *_: self._apply_object_transform(flip="vertical")),
            ("Rotate 180°", lambda *_: self._apply_object_transform(angle=180)),
            ("Scale…", lambda *_: self._show_object_transform_dialog("scale")),
            ("Rotate…", lambda *_: self._show_object_transform_dialog("rotate")),
            ("Invert", lambda *_: self._apply_object_transform(invert=True)),
            ("Bring to Front", lambda *_: self._reorder_selection(front=True)),
            ("Send to Back", lambda *_: self._reorder_selection(front=False)),
        )):
            button = Gtk.Button(label=label)
            button.set_hexpand(True)
            button.connect("clicked", callback)
            object_grid.attach(button, index % 2, index // 2, 1, 1)
            self.object_buttons.append(button)
        sidebar.append(object_grid)

        sidebar.append(self._section_label("BOND ORDER"))
        bond_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=5)
        bond_box.set_margin_start(18)
        bond_box.set_margin_end(18)
        self.bond_buttons: dict[float, Gtk.ToggleButton] = {}
        previous_bond = None
        for order, label in (
            (1, "Single"), (2, "Double"), (3, "Triple"), (1.5, "1.5"), (2.5, "2.5"),
        ):
            button = Gtk.ToggleButton(label=label)
            button.set_group(previous_bond)
            button.set_hexpand(True)
            button.add_css_class("bond-choice")
            button.connect("toggled", self._set_bond_order, order)
            self.bond_buttons[order] = button
            bond_box.append(button)
            previous_bond = button
        self.bond_buttons[1].set_active(True)
        sidebar.append(bond_box)

        self.standard_bond_button = Gtk.CheckButton(
            label="Freeform bond placement"
        )
        self.standard_bond_button.set_margin_start(18)
        self.standard_bond_button.set_tooltip_text(
            "Use the molecule's average bond length by default; check for "
            "free-form length. New bond directions snap to 15° increments."
        )
        self.standard_bond_button.connect(
            "toggled", self._set_standard_bond_placement
        )
        sidebar.append(self.standard_bond_button)

        self.click_bond_button = Gtk.CheckButton(label="Click to add bonds")
        self.click_bond_button.set_margin_start(18)
        self.click_bond_button.set_tooltip_text(
            "Click to add a bond at 120° increments; drag to draw a bond as usual."
        )
        self.click_bond_button.connect("toggled", self._set_click_bond_placement)
        sidebar.append(self.click_bond_button)

        sidebar.append(self._section_label("BOND STEREOCHEMISTRY"))
        self.bond_stereo_dropdown = Gtk.DropDown.new_from_strings(
            [label for _, label in BOND_STEREO_CHOICES]
        )
        self.bond_stereo_dropdown.set_margin_start(18)
        self.bond_stereo_dropdown.set_margin_end(18)
        self.bond_stereo_dropdown.set_tooltip_text(
            "Wedges are directional; wavy bonds indicate undefined stereochemistry."
        )
        self.bond_stereo_dropdown.connect(
            "notify::selected", self._set_bond_stereo
        )
        sidebar.append(self.bond_stereo_dropdown)

        self.ring_template_labels = {
            key: RING_TEMPLATES[key].label
            for key in RING_TEMPLATES
        }

        sidebar.append(self._section_label("CURVED ARROW BEND"))
        self.arrow_curvature_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, -MAX_ARROW_CURVATURE, MAX_ARROW_CURVATURE, 0.05
        )
        self.arrow_curvature_scale.set_margin_start(18)
        self.arrow_curvature_scale.set_margin_end(18)
        self.arrow_curvature_scale.set_draw_value(False)
        self.arrow_curvature_scale.set_value(self.arrow_curvature)
        self.arrow_curvature_scale.set_tooltip_text(
            "Set the curve direction and amount for the curved arrow."
        )
        self.arrow_curvature_scale.set_sensitive(False)
        self.arrow_curvature_scale.connect(
            "value-changed", self._set_arrow_curvature
        )
        sidebar.append(self.arrow_curvature_scale)

        sidebar.append(self._section_label("COLOR"))
        color_grid = Gtk.Grid()
        color_grid.set_column_spacing(6)
        color_grid.set_row_spacing(6)
        color_grid.set_margin_start(18)
        color_grid.set_margin_end(18)
        self.color_buttons: dict[str, Gtk.ToggleButton] = {}
        previous_color = None
        for index, color in enumerate(COLORS):
            button = Gtk.ToggleButton(label="●")
            button.set_group(previous_color)
            if color == self.active_color:
                button.set_active(True)
            button.add_css_class("color-swatch")
            button.add_css_class(f"swatch-{color}")
            button.set_tooltip_text(
                f"Gray {color[5:]} / 240" if color.startswith("gray-") else color.capitalize()
            )
            button.connect("toggled", self._choose_color, color)
            color_grid.attach(button, index % 3, index // 3, 1, 1)
            self.color_buttons[color] = button
            previous_color = button
        self.custom_color_button = Gtk.ToggleButton()
        self.custom_color_button.set_group(previous_color)
        self.custom_color_button.add_css_class("color-swatch")
        self.custom_color_preview = Gtk.DrawingArea()
        self.custom_color_preview.set_content_width(28)
        self.custom_color_preview.set_content_height(28)
        self.custom_color_preview.set_draw_func(self._draw_custom_color_swatch)
        self.custom_color_button.set_child(self.custom_color_preview)
        self.custom_color_button.set_tooltip_text(f"Custom CMYK color ({self.custom_color})")
        self.custom_color_button.connect(
            "toggled", lambda button: self._choose_color(button, self.custom_color)
        )
        custom_row = (len(COLORS) + 2) // 3
        color_grid.attach(self.custom_color_button, 0, custom_row, 1, 1)
        custom_button = Gtk.Button(label="Custom CMYK…")
        custom_button.connect("clicked", self._show_custom_color_dialog)
        color_grid.attach(custom_button, 1, custom_row, 2, 1)
        sidebar.append(color_grid)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_size_request(218, -1)
        scroller.set_hexpand(False)
        scroller.set_vexpand(True)
        # Its natural height is the full sidebar, so the window can open tall enough to show it.
        scroller.set_propagate_natural_height(True)
        scroller.set_child(sidebar)
        return scroller

    def _fit_default_height(self) -> None:
        """Open tall enough to show the whole tool panel, down to its colour grid."""
        content = self.get_content()
        if content is None:
            return
        _, needed, _, _ = content.measure(Gtk.Orientation.VERTICAL, -1)
        monitor_height = None
        display = Gdk.Display.get_default()
        monitors = display.get_monitors() if display is not None else None
        if monitors is not None and monitors.get_n_items():
            monitor_height = max(
                monitors.get_item(i).get_geometry().height
                for i in range(monitors.get_n_items()))
        width, height = self.get_default_size()
        self.set_default_size(width, fitted_window_height(needed, height, monitor_height))

    BOND_WIDTHS = (0.5, 1.0, 1.5, 2.0, 2.4, 3.0, 4.0, 6.0)
    FONT_SIZES = (6, 8, 10, 11, 12, 18, 24, 36, 48)

    def _build_formatting_panel(self) -> Gtk.Widget:
        self._syncing_format = False
        self.text_format = {
            "font_family": "Sans", "font_size": 18.0, "bold": False,
            "italic": False, "underline": False, "align": "left",
        }
        column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        column.set_hexpand(True)
        column.set_margin_end(14)
        column.append(self._section_label("FORMATTING"))
        column.get_first_child().set_margin_start(6)

        families = sorted(
            {family.get_name() for family in self.get_pango_context().list_families()},
            key=str.lower,
        )
        standard = (
            "Sans", "Serif", "Monospace", "Arial", "Times New Roman",
            "Courier New", "Calibri",
        )
        hidden = {"droid sans fallback", "d050000l", "d05000l"}
        families = list(standard) + [
            name for name in families
            if name not in standard and name.lower() not in hidden
        ]
        self.font_family_dropdown = Gtk.DropDown.new_from_strings(families)
        self.font_family_dropdown.set_tooltip_text("Font type")
        self.font_family_dropdown.set_enable_search(False)
        self.font_family_dropdown.connect("notify::selected", self._font_family_chosen)
        column.append(self.font_family_dropdown)

        style_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.font_size_dropdown = Gtk.DropDown.new_from_strings(
            [str(size) for size in self.FONT_SIZES]
        )
        self.font_size_dropdown.set_tooltip_text("Font size")
        self.font_size_dropdown.set_selected(self.FONT_SIZES.index(18))
        self.font_size_dropdown.connect("notify::selected", self._font_size_chosen)
        style_row.append(self.font_size_dropdown)
        self.style_buttons: dict[str, Gtk.ToggleButton] = {}
        for key, markup, tooltip in (
            ("bold", "<b>B</b>", "Bold"),
            ("italic", "<i>I</i>", "Italic"),
            ("underline", "<u>U</u>", "Underline"),
        ):
            button = Gtk.ToggleButton()
            label = Gtk.Label()
            label.set_markup(markup)
            button.set_child(label)
            button.set_tooltip_text(tooltip)
            button.connect("toggled", self._font_style_toggled, key)
            self.style_buttons[key] = button
            style_row.append(button)
        column.append(style_row)

        width_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        width_row.append(Gtk.Label(label="Line width"))
        self.bond_width_dropdown = Gtk.DropDown.new_from_strings(
            [f"{width:g}" for width in self.BOND_WIDTHS]
        )
        self.bond_width_dropdown.set_tooltip_text(
            "Bond line width: applies to selected bonds, otherwise to all bonds "
            "without their own width"
        )
        self.bond_width_dropdown.set_selected(self.BOND_WIDTHS.index(DEFAULT_BOND_WIDTH))
        self.bond_width_dropdown.connect("notify::selected", self._bond_width_chosen)
        width_row.append(self.bond_width_dropdown)
        column.append(width_row)

        mark_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        mark_row.append(Gtk.Label(label="Mark size (%)"))
        self.annotation_size_spin = Gtk.SpinButton.new_with_range(1, 10000, 5)
        self.annotation_size_spin.set_digits(2)
        self.annotation_size_spin.set_width_chars(6)
        self.annotation_size_spin.set_numeric(True)
        self.annotation_size_spin.set_value(100)
        self.annotation_size_spin.set_sensitive(False)
        self.annotation_size_spin.set_tooltip_text(
            "Select a charge, radical or lone pair to change its size."
        )
        self.annotation_size_spin.connect("value-changed", self._annotation_size_changed)
        self.annotation_size_spin.connect("activate", self._annotation_size_activated)
        mark_row.append(self.annotation_size_spin)
        column.append(mark_row)

        vertex_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        vertex_row.append(Gtk.Label(label="Vertices"))
        self.vertex_style_buttons: dict[bool, Gtk.ToggleButton] = {}
        previous = None
        for dotted, tooltip in (
            (False, "Plain vertices"), (True, "Show dots at unlabeled vertices"),
        ):
            button = Gtk.ToggleButton()
            button.set_group(previous)
            preview = Gtk.DrawingArea()
            preview.set_content_width(38)
            preview.set_content_height(36)
            preview.set_draw_func(self._draw_vertex_style_icon, dotted)
            button.set_child(preview)
            button.set_tooltip_text(
                f"{tooltip}: apply to selected atoms or bonds, or set the default for new atoms"
            )
            button.set_active(not dotted)
            button.connect("toggled", self._vertex_style_toggled, dotted)
            self.vertex_style_buttons[dotted] = button
            vertex_row.append(button)
            previous = button
        column.append(vertex_row)

        align_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.align_buttons: dict[str, Gtk.ToggleButton] = {}
        previous = None
        for key, icon, tooltip in (
            ("left", "format-justify-left-symbolic", "Align text left"),
            ("center", "format-justify-center-symbolic", "Center text"),
            ("right", "format-justify-right-symbolic", "Align text right"),
            ("justify", "format-justify-fill-symbolic", "Justify text"),
        ):
            button = Gtk.ToggleButton()
            button.set_icon_name(icon)
            button.set_group(previous)
            button.set_tooltip_text(tooltip)
            button.connect("toggled", self._text_align_toggled, key)
            self.align_buttons[key] = button
            align_row.append(button)
            previous = button
        self.align_buttons["left"].set_active(True)
        column.append(align_row)
        return column

    def _selected_text_indices(self) -> set[int]:
        return {index for kind, index in self.selected_objects if kind == "text"}

    def _apply_text_format(self, **changes) -> None:
        if self._syncing_format:
            return
        self.text_format.update(changes)
        changed = False
        indices = self._selected_text_indices()
        if indices:
            changed = self.molecule.set_text_format(indices, **changes)
        atom_changes = {name: value for name, value in changes.items() if name != "align"}
        if self.molecule.selected_atoms and atom_changes:
            changed = self.molecule.set_atom_format(
                self.molecule.selected_atoms.copy(), **atom_changes
            ) or changed
        if changed:
            self._update_ui()

    def _font_family_chosen(self, dropdown, _param) -> None:
        item = dropdown.get_selected_item()
        if item is not None:
            self._apply_text_format(font_family=item.get_string())

    def _font_size_chosen(self, dropdown, _param) -> None:
        if dropdown.get_selected() == Gtk.INVALID_LIST_POSITION:
            return
        self._apply_text_format(font_size=float(self.FONT_SIZES[dropdown.get_selected()]))

    def _font_style_toggled(self, button, key: str) -> None:
        self._apply_text_format(**{key: button.get_active()})

    def _text_align_toggled(self, button, key: str) -> None:
        if button.get_active():
            self._apply_text_format(align=key)

    def _bond_width_chosen(self, dropdown, _param) -> None:
        if self._syncing_format:
            return
        width = self.BOND_WIDTHS[dropdown.get_selected()]
        selected = self.selected_bonds.copy()
        if selected:
            self.molecule.set_bond_width(selected, width)
        else:
            self.molecule.bond_width = width
        self._update_ui()

    def _annotation_size_changed(self, spin: Gtk.SpinButton) -> None:
        if self._syncing_format:
            return
        objects = {
            item for item in self.selected_objects if item[0] in ATOM_ANNOTATION_SCALE_FIELDS
        }
        if not objects:
            return
        try:
            changed = self.molecule.set_atom_annotation_size(objects, spin.get_value() / 100)
        except ValueError as error:
            self.status_text.set_text(str(error))
            return
        if changed:
            self._update_ui()

    def _annotation_size_activated(self, spin: Gtk.SpinButton) -> None:
        spin.update()
        self._annotation_size_changed(spin)

    @staticmethod
    def _draw_vertex_style_icon(
        _area, context: cairo.Context, width: int, height: int, dotted: bool
    ) -> None:
        context.save()
        center = (width / 2, height / 2)
        radius = min(width, height) * 0.39
        points = [
            (center[0] + radius * math.cos(-math.pi / 2 + i * math.pi / 3),
             center[1] + radius * math.sin(-math.pi / 2 + i * math.pi / 3))
            for i in range(6)
        ]
        context.set_source_rgb(0.12, 0.16, 0.20)
        context.set_line_width(1.5)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.move_to(*points[0])
        for point in points[1:]:
            context.line_to(*point)
        context.close_path()
        context.stroke()
        for index in (0, 2, 4):
            first, second = points[index], points[(index + 1) % 6]
            midpoint = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
            inward = (center[0] - midpoint[0], center[1] - midpoint[1])
            distance = math.hypot(*inward)
            shift = (inward[0] * 2.8 / distance, inward[1] * 2.8 / distance)
            context.move_to(first[0] * 0.8 + second[0] * 0.2 + shift[0],
                            first[1] * 0.8 + second[1] * 0.2 + shift[1])
            context.line_to(first[0] * 0.2 + second[0] * 0.8 + shift[0],
                            first[1] * 0.2 + second[1] * 0.8 + shift[1])
            context.stroke()
        if dotted:
            for point in points:
                context.arc(*point, 2.2, 0, math.tau)
                context.fill()
        context.restore()

    def _selected_vertex_atoms(self) -> set[int]:
        atoms = {
            index for index in self.molecule.selected_atoms
            if 0 <= index < len(self.molecule.atoms)
        }
        for index in self.selected_bonds:
            if 0 <= index < len(self.molecule.bonds):
                bond = self.molecule.bonds[index]
                atoms.update((bond.first, bond.second))
        return atoms

    def _vertex_style_toggled(self, button: Gtk.ToggleButton, dotted: bool) -> None:
        if self._syncing_format or not button.get_active():
            return
        atoms = self._selected_vertex_atoms()
        if atoms:
            self.molecule.set_vertex_dots(atoms, dotted)
        elif not (self.selected_objects or self.selected_arrow is not None
                  or self.selected_orbital is not None):
            self.molecule.default_vertex_dots = dotted
        self._update_ui()

    def _sync_format_controls(self) -> None:
        """Show the formatting of the selected text or bonds in the controls."""
        indices = [i for i in sorted(self._selected_text_indices()) if i < len(self.molecule.texts)]
        bonds = [i for i in sorted(self.selected_bonds) if i < len(self.molecule.bonds)]
        atoms = [i for i in sorted(self.molecule.selected_atoms) if i < len(self.molecule.atoms)]
        vertex_atoms = self._selected_vertex_atoms()
        other_selection = bool(
            self.selected_objects or self.selected_arrow is not None or self.selected_orbital is not None
        )
        self._syncing_format = True
        try:
            marks = sorted(
                (kind, index) for kind, index in self.selected_objects
                if kind in ATOM_ANNOTATION_SCALE_FIELDS and 0 <= index < len(self.molecule.atoms)
                and getattr(self.molecule.atoms[index], "formal_charge" if kind == "charge" else kind)
            )
            self.annotation_size_spin.set_sensitive(bool(marks))
            if marks:
                sizes = [
                    getattr(self.molecule.atoms[index], ATOM_ANNOTATION_SCALE_FIELDS[kind])
                    for kind, index in marks
                ]
                self.annotation_size_spin.set_value(sizes[0] * 100)
                self.annotation_size_spin.set_tooltip_text(
                    "Selected marks have mixed sizes; the first is shown. "
                    "Enter a percentage and press Enter to set them all."
                    if any(size != sizes[0] for size in sizes[1:])
                    else "Set the size of selected charges, radicals and lone pairs."
                )
            else:
                self.annotation_size_spin.set_tooltip_text(
                    "Select a charge, radical or lone pair to change its size."
                )
            for button in self.vertex_style_buttons.values():
                button.set_sensitive(bool(vertex_atoms) or not other_selection)
            styles = {self.molecule.atoms[index].show_vertex for index in vertex_atoms}
            if not styles:
                styles = {self.molecule.default_vertex_dots}
            if len(styles) == 1:
                self.vertex_style_buttons[next(iter(styles))].set_active(True)
            else:
                for button in self.vertex_style_buttons.values():
                    button.set_active(False)
            if atoms and not indices:
                atom = self.molecule.atoms[atoms[0]]
                model = self.font_family_dropdown.get_model()
                names = [model.get_string(i) for i in range(model.get_n_items())]
                if atom.font_family in names:
                    self.font_family_dropdown.set_selected(names.index(atom.font_family))
                size = round(atom.font_size)
                # The default label size is not a menu choice, so show no size.
                self.font_size_dropdown.set_selected(
                    self.FONT_SIZES.index(size)
                    if atom.font_size and size in self.FONT_SIZES
                    else Gtk.INVALID_LIST_POSITION
                )
                for key, value in (
                    ("bold", atom.font_bold), ("italic", atom.font_italic),
                    ("underline", atom.font_underline),
                ):
                    self.style_buttons[key].set_active(value)
            if indices:
                note = self.molecule.texts[indices[0]]
                model = self.font_family_dropdown.get_model()
                names = [model.get_string(i) for i in range(model.get_n_items())]
                if note.font_family in names:
                    self.font_family_dropdown.set_selected(names.index(note.font_family))
                if round(note.font_size) in self.FONT_SIZES:
                    self.font_size_dropdown.set_selected(
                        self.FONT_SIZES.index(round(note.font_size))
                    )
                for key, button in self.style_buttons.items():
                    button.set_active(getattr(note, key))
                self.align_buttons[note.align].set_active(True)
                self.text_format.update(
                    font_family=note.font_family, font_size=note.font_size,
                    bold=note.bold, italic=note.italic, underline=note.underline,
                    align=note.align,
                )
            if bonds:
                width = self.molecule.bond_line_width(bonds[0])
                if width in self.BOND_WIDTHS:
                    self.bond_width_dropdown.set_selected(self.BOND_WIDTHS.index(width))
        finally:
            self._syncing_format = False

    def _build_inspector(self) -> Gtk.Widget:
        panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        panel.set_size_request(248, -1)
        panel.add_css_class("inspector")
        panel.append(self._section_label("INSPECTOR"))

        panel.append(self._section_label("ANALYSIS"))
        self.analysis_scope = Gtk.Label(label="Whole molecule", xalign=0)
        self.analysis_scope.add_css_class("inspector-hint")
        self.analysis_scope.set_margin_start(18)
        self.analysis_scope.set_margin_end(18)
        panel.append(self.analysis_scope)
        self.analysis_formula = self._stat_row(panel, "Formula", "—")
        self.analysis_exact_mass = self._stat_row(panel, "Exact mass (amu)", "—")
        self.analysis_molecular_weight = self._stat_row(
            panel, "Mol. weight (g/mol)", "—"
        )
        elemental_title = Gtk.Label(label="Elemental analysis (%)", xalign=0)
        elemental_title.add_css_class("stat-name")
        elemental_title.set_margin_start(18)
        elemental_title.set_margin_end(18)
        elemental_title.set_margin_bottom(4)
        panel.append(elemental_title)
        self.analysis_elements = Gtk.Label(label="—", xalign=0, wrap=True)
        self.analysis_elements.add_css_class("inspector-hint")
        self.analysis_elements.set_margin_start(18)
        self.analysis_elements.set_margin_end(18)
        self.analysis_elements.set_margin_bottom(12)
        panel.append(self.analysis_elements)

        selection_title = Gtk.Label(label="Selection")
        selection_title.add_css_class("inspector-heading")
        selection_title.set_halign(Gtk.Align.START)
        selection_title.set_margin_start(18)
        panel.append(selection_title)
        self.selection_text = Gtk.Label(label="No atom selected")
        self.selection_text.add_css_class("selection-card")
        self.selection_text.set_halign(Gtk.Align.FILL)
        self.selection_text.set_margin_start(18)
        self.selection_text.set_margin_end(18)
        self.selection_text.set_margin_top(8)
        panel.append(self.selection_text)

        self.inspector_periodic_button = Gtk.Button(label="Choose element…")
        self.inspector_periodic_button.set_margin_start(18)
        self.inspector_periodic_button.set_margin_end(18)
        self.inspector_periodic_button.set_margin_top(8)
        self.inspector_periodic_button.set_sensitive(False)
        self.inspector_periodic_button.connect(
            "clicked",
            lambda *_: self._open_periodic_table(self.molecule.selected),
        )
        panel.append(self.inspector_periodic_button)
        hint = Gtk.Label(label="Change the selected atom's element.", wrap=True, xalign=0)
        hint.add_css_class("inspector-hint")
        hint.set_margin_start(18)
        hint.set_margin_end(18)
        hint.set_margin_top(6)
        panel.append(hint)

        panel.append(self._section_label("ATOM PROPERTIES"))
        self.charge_spin = Gtk.SpinButton.new_with_range(-8, 8, 1)
        self.lone_pairs_spin = Gtk.SpinButton.new_with_range(0, 6, 1)
        self.lone_pairs_spin.set_tooltip_text(
            "Lone pairs are drawn explicitly; SMILES and InChI infer them from the structure."
        )
        self.radical_spin = Gtk.SpinButton.new_with_range(0, 4, 1)
        self.chirality_dropdown = Gtk.DropDown.new_from_strings(
            ("Unspecified", "R", "S")
        )
        self.charge_spin.connect("value-changed", self._atom_properties_changed)
        self.lone_pairs_spin.connect("value-changed", self._atom_properties_changed)
        self.radical_spin.connect("value-changed", self._atom_properties_changed)
        self.chirality_dropdown.connect(
            "notify::selected", self._atom_properties_changed
        )
        self._property_row(panel, "Formal charge", self.charge_spin)
        self._property_row(panel, "Lone pairs", self.lone_pairs_spin)
        self._property_row(panel, "Radical electrons", self.radical_spin)
        self._property_row(panel, "Chirality", self.chirality_dropdown)

        panel.append(self._section_label("MOLECULE"))
        self.atom_count = self._stat_row(panel, "Atoms", "0")
        self.bond_count = self._stat_row(panel, "Bonds", "0")
        self.annotation_count = self._stat_row(panel, "Annotations", "0")
        self.element_summary = self._stat_row(panel, "Elements", "—")

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_size_request(248, -1)
        scroller.set_hexpand(False)
        scroller.set_child(panel)
        return scroller

    @staticmethod
    def _section_label(text: str) -> Gtk.Label:
        label = Gtk.Label(label=text)
        label.set_halign(Gtk.Align.START)
        label.add_css_class("section-label")
        label.set_margin_start(18)
        label.set_margin_top(22)
        label.set_margin_bottom(12)
        return label

    @staticmethod
    def _stat_row(panel: Gtk.Box, name: str, value: str) -> Gtk.Label:
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        row.set_margin_start(18)
        row.set_margin_end(18)
        row.set_margin_bottom(10)
        name_label = Gtk.Label(label=name)
        name_label.set_halign(Gtk.Align.START)
        name_label.set_hexpand(True)
        name_label.add_css_class("stat-name")
        value_label = Gtk.Label(label=value)
        value_label.add_css_class("stat-value")
        row.append(name_label)
        row.append(value_label)
        panel.append(row)
        return value_label

    @staticmethod
    def _property_row(panel: Gtk.Box, label: str, control: Gtk.Widget) -> None:
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        row.set_margin_start(18)
        row.set_margin_end(18)
        row.set_margin_bottom(8)
        title = Gtk.Label(label=label)
        title.set_halign(Gtk.Align.START)
        title.set_hexpand(True)
        title.add_css_class("stat-name")
        control.set_size_request(94, -1)
        row.append(title)
        row.append(control)
        panel.append(row)

    @staticmethod
    def _icon_button(icon: str, tooltip: str) -> Gtk.Button:
        button = Gtk.Button.new_from_icon_name(icon)
        button.set_tooltip_text(tooltip)
        return button

    def _build_selection_mode_popover(self) -> None:
        self.selection_mode_popover = Gtk.Popover()
        self.selection_mode_popover.set_position(Gtk.PositionType.BOTTOM)
        choices = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        choices.set_margin_top(6)
        choices.set_margin_bottom(6)
        choices.set_margin_start(6)
        choices.set_margin_end(6)
        previous = None
        for mode, label in SELECTION_MODES:
            button = Gtk.ToggleButton(label=label)
            button.set_group(previous)
            button.set_halign(Gtk.Align.FILL)
            button.set_active(mode == self.selection_mode)
            button.connect("clicked", self._choose_selection_mode, mode)
            choices.append(button)
            previous = button
        self.selection_mode_popover.set_child(choices)
        self.selection_mode_popover.set_parent(self.tool_buttons["select"])

    def _build_rotation_selection_mode_popover(self) -> None:
        self.rotation_selection_mode_popover = Gtk.Popover()
        self.rotation_selection_mode_popover.set_position(Gtk.PositionType.BOTTOM)
        choices = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        for setter in (choices.set_margin_top, choices.set_margin_bottom,
                       choices.set_margin_start, choices.set_margin_end):
            setter(6)
        self.rotation_selection_buttons: dict[str, Gtk.ToggleButton] = {}
        previous = None
        for mode, label in SELECTION_MODES[:2]:
            button = Gtk.ToggleButton(label=label)
            button.set_group(previous)
            button.set_halign(Gtk.Align.FILL)
            button.set_active(mode == self.rotation_selection_mode)
            button.connect("clicked", self._choose_rotation_selection_mode, mode)
            choices.append(button)
            self.rotation_selection_buttons[mode] = button
            previous = button
        self.rotation_selection_mode_popover.set_child(choices)
        self.rotation_selection_mode_popover.set_parent(self.tool_buttons["rotate-3d"])

    def _build_bond_style_popover(self) -> None:
        self.bond_style_popover = Gtk.Popover()
        self.bond_style_popover.set_position(Gtk.PositionType.BOTTOM)
        choices = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        choices.set_margin_top(6)
        choices.set_margin_bottom(6)
        choices.set_margin_start(6)
        choices.set_margin_end(6)
        for index, (_style, label) in enumerate(BOND_STEREO_CHOICES):
            button = Gtk.Button(label="Single bond (plain)" if index == 0 else label)
            button.set_halign(Gtk.Align.FILL)
            button.add_css_class("flat")
            button.connect("clicked", self._choose_bond_stereo, index)
            choices.append(button)
        for kind, label in (
            (2, "Double bond"), (3, "Triple bond"),
            (1.5, "1.5 bond (solid + dashed)"), (2.5, "2.5 bond (2 solid + dashed)"),
        ):
            button = Gtk.Button(label=label)
            button.set_halign(Gtk.Align.FILL)
            button.add_css_class("flat")
            button.connect("clicked", self._choose_bond_kind, kind)
            choices.append(button)
        self.bond_style_popover.set_child(choices)
        self.bond_style_popover.set_parent(self.tool_buttons["bond"])

    def _build_atom_modifier_popover(self) -> None:
        self.atom_modifier_popover = Gtk.Popover()
        self.atom_modifier_popover.set_position(Gtk.PositionType.BOTTOM)
        choices = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        choices.set_margin_top(6)
        choices.set_margin_bottom(6)
        choices.set_margin_start(6)
        choices.set_margin_end(6)
        for modifier, label, _symbol in ATOM_MODIFIER_CHOICES:
            button = Gtk.Button()
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            preview = Gtk.DrawingArea()
            preview.set_content_width(24)
            preview.set_content_height(24)
            preview.set_draw_func(
                self._draw_atom_modifier_choice_preview, modifier
            )
            text = Gtk.Label(label=label, xalign=0)
            text.set_hexpand(True)
            row.append(preview)
            row.append(text)
            button.set_child(row)
            button.set_halign(Gtk.Align.FILL)
            button.add_css_class("flat")
            button.connect("clicked", self._choose_atom_modifier, modifier)
            choices.append(button)
        self.atom_modifier_popover.set_child(choices)
        self.atom_modifier_popover.set_parent(self.tool_buttons["charge"])

    def _build_arrow_type_popover(self) -> None:
        self.arrow_type_popover = Gtk.Popover()
        self.arrow_type_popover.set_position(Gtk.PositionType.BOTTOM)
        choices = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        choices.set_margin_top(6)
        choices.set_margin_bottom(6)
        choices.set_margin_start(6)
        choices.set_margin_end(6)
        for index, (_kind, label) in enumerate(ARROW_TYPES):
            button = Gtk.Button(label=label)
            button.set_halign(Gtk.Align.FILL)
            button.add_css_class("flat")
            button.connect("clicked", self._choose_arrow_type, index)
            choices.append(button)
        self.arrow_type_popover.set_child(choices)
        self.arrow_type_popover.set_parent(self.tool_buttons["arrow"])

    def _build_bracket_type_popover(self) -> None:
        self.bracket_type_popover = Gtk.Popover()
        self.bracket_type_popover.set_position(Gtk.PositionType.BOTTOM)
        grid = Gtk.Grid()
        grid.set_column_spacing(4)
        grid.set_row_spacing(4)
        for index, (kind, label) in enumerate(BRACKET_CHOICES):
            button = Gtk.Button()
            preview = Gtk.DrawingArea()
            preview.set_content_width(32)
            preview.set_content_height(30)
            preview.set_draw_func(self._draw_bracket_choice_preview, kind)
            button.set_child(preview)
            button.set_tooltip_text(label)
            button.connect("clicked", self._choose_bracket_type, kind)
            grid.attach(button, index % 3, index // 3, 1, 1)
        self.bracket_type_popover.set_child(grid)
        self.bracket_type_popover.set_parent(self.tool_buttons["bracket"])

    @staticmethod
    def _draw_bracket_choice_preview(_area, context, width, height, kind) -> None:
        draw_bracket(context, 4, 3, width - 4, height - 3, kind=kind)

    def _draw_bracket_tool_preview(self, area, context, width, height) -> None:
        self._draw_bracket_choice_preview(area, context, width, height, self.bracket_kind)

    def _choose_bracket_type(self, _button, kind: str) -> None:
        if kind not in BRACKET_KINDS:
            raise ValueError(f"Unknown bracket kind: {kind}")
        self.bracket_kind = kind
        self.tool_buttons["bracket"].set_active(True)
        self.tool_buttons["bracket"].set_tooltip_text(
            f"{dict(BRACKET_CHOICES)[kind]} · double-click for bracket types"
        )
        self.bracket_tool_preview.queue_draw()
        self.bracket_type_popover.popdown()
        self._update_ui()

    def _build_shape_type_popover(self) -> None:
        self.shape_type_popover = Gtk.Popover()
        self.shape_type_popover.set_position(Gtk.PositionType.BOTTOM)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        for margin in ("top", "bottom", "start", "end"):
            getattr(box, f"set_margin_{margin}")(6)
        grid = Gtk.Grid()
        grid.set_column_spacing(4)
        grid.set_row_spacing(4)
        self.shape_choice_previews = []
        for index, (kind, label) in enumerate(SHAPE_CHOICES):
            button = Gtk.Button()
            preview = Gtk.DrawingArea()
            preview.set_content_width(36)
            preview.set_content_height(30)
            preview.set_draw_func(self._draw_shape_choice_preview, kind)
            self.shape_choice_previews.append(preview)
            button.set_child(preview)
            button.set_tooltip_text(label)
            button.connect("clicked", self._choose_shape_type, kind)
            grid.attach(button, index % 5, index // 5, 1, 1)
        box.append(grid)
        styles = Gtk.Box(spacing=4)
        self.shape_style_buttons = {}
        for name, label, tooltip in (
            ("dashed", "Dashed", "Draw dashed outlines and lines"),
            ("shadow", "Shadow", "Add a grey drop shadow"),
            ("filled", "Filled", "Shade the inside of rectangles and ellipses"),
        ):
            toggle = Gtk.ToggleButton(label=label)
            toggle.set_tooltip_text(tooltip)
            toggle.set_active(getattr(self, f"shape_{name}"))
            toggle.connect("toggled", self._toggle_shape_style, name)
            self.shape_style_buttons[name] = toggle
            styles.append(toggle)
        box.append(styles)
        hint = Gtk.Label(label="Hold Ctrl for squares, circles, circular arcs and 15° lines")
        hint.add_css_class("dim-label")
        hint.add_css_class("caption")
        box.append(hint)
        self.shape_type_popover.set_child(box)
        self.shape_type_popover.set_parent(self.tool_buttons["shape"])

    def _build_metallocene_popover(self) -> None:
        self.metallocene_popover = Gtk.Popover()
        self.metallocene_popover.set_position(Gtk.PositionType.BOTTOM)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        for margin in ("top", "bottom", "start", "end"):
            getattr(box, f"set_margin_{margin}")(6)
        row = Gtk.Box(spacing=4)
        for kind, label in METALLOCENE_CHOICES:
            button = Gtk.Button()
            preview = Gtk.DrawingArea()
            preview.set_content_width(60)
            preview.set_content_height(64)
            preview.set_draw_func(self._draw_metallocene_preview, kind)
            button.set_child(preview)
            button.set_tooltip_text(label)
            button.connect("clicked", self._choose_metallocene_kind, kind)
            row.append(button)
        box.append(row)
        hint = Gtk.Label(
            label="η⁵-Cp rings · change Fe or ring atoms afterwards like any other atom"
        )
        hint.add_css_class("dim-label")
        hint.add_css_class("caption")
        box.append(hint)
        self.metallocene_popover.set_child(box)
        self.metallocene_popover.set_parent(self.tool_buttons["metallocene"])

    def _draw_metallocene_preview(self, _area, context, width, height, kind) -> None:
        preview = Molecule()
        preview.add_metallocene(width / 2, height / 2, kind)
        preview.clear_selection()
        x_values = [atom.x for atom in preview.atoms]
        y_values = [atom.y for atom in preview.atoms]
        span_x = max(x_values) - min(x_values) + 6
        span_y = max(y_values) - min(y_values) + 14
        if height > 30:
            # Popover choices share the sandwich scale so the three templates compare directly.
            reference = Molecule()
            reference.add_metallocene(0, 0, "staggered")
            span_y = max(atom.y for atom in reference.atoms) - min(
                atom.y for atom in reference.atoms) + 14
        zoom = min((width - 2) / span_x, (height - 2) / span_y, 1.0)
        center_y = (max(y_values) + min(y_values)) / 2
        context.save()
        context.translate(0, (height / 2 - center_y) * zoom)
        draw_molecule(
            context, width, height, preview, zoom, grid=False, show_selection=False,
            paint_background=False, draw_annotations=False,
        )
        context.restore()

    def _draw_metallocene_tool_preview(self, area, context, width, height) -> None:
        self._draw_metallocene_preview(area, context, width, height, self.metallocene_kind)

    def _choose_metallocene_kind(self, _button, kind: str) -> None:
        if kind not in METALLOCENE_KINDS:
            raise ValueError(f"Unknown metallocene type: {kind}")
        self.metallocene_kind = kind
        self.tool_buttons["metallocene"].set_active(True)
        self.tool_buttons["metallocene"].set_tooltip_text(
            f"{dict(METALLOCENE_CHOICES)[kind]} · double-click for metallocene types"
        )
        self.metallocene_tool_preview.queue_draw()
        self.metallocene_popover.popdown()
        self._update_ui()

    def _shape_style(self) -> dict[str, bool]:
        return {name: getattr(self, f"shape_{name}", False)
                for name in ("dashed", "shadow", "filled")}

    def _draw_shape_choice_preview(self, _area, context, width, height, kind) -> None:
        if kind in LINE_SHAPE_KINDS:
            coords = (5, height / 2, width - 5, height / 2)
        elif kind.startswith("arc"):
            arc_width = width - 10
            arc_height = min(height - 8, arc_width * arc_aspect(kind))
            arc_width = arc_height / arc_aspect(kind)
            top = (height - arc_height) / 2
            coords = ((width - arc_width) / 2, top, (width + arc_width) / 2, top + arc_height)
        elif kind == "ellipse":
            coords = (4, 6, width - 6, height - 8)
        else:
            coords = (5, 5, width - 7, height - 7)
        style = self._shape_style()
        if kind not in CLOSED_SHAPE_KINDS:
            style["filled"] = False
        draw_bracket(context, *coords, kind=kind, size_scale=0.6, line_width=1.6, **style)

    def _draw_shape_tool_preview(self, area, context, width, height) -> None:
        self._draw_shape_choice_preview(area, context, width, height, self.shape_kind)

    def _choose_shape_type(self, _button, kind: str) -> None:
        if kind not in SHAPE_KINDS:
            raise ValueError(f"Unknown shape kind: {kind}")
        self.shape_kind = kind
        self.tool_buttons["shape"].set_active(True)
        self.tool_buttons["shape"].set_tooltip_text(
            f"{dict(SHAPE_CHOICES)[kind]} · double-click for shapes and lines"
        )
        self.shape_tool_preview.queue_draw()
        self.shape_type_popover.popdown()
        self._update_ui()

    def _toggle_shape_style(self, button: Gtk.ToggleButton, name: str) -> None:
        setattr(self, f"shape_{name}", button.get_active())
        for preview in getattr(self, "shape_choice_previews", []):
            preview.queue_draw()
        if hasattr(self, "shape_tool_preview"):
            self.shape_tool_preview.queue_draw()

    def _constrained_shape_end(self, origin: tuple[float, float], end: tuple[float, float],
                               constrain: bool) -> tuple[float, float]:
        if not constrain:
            return end
        dx, dy = end[0] - origin[0], end[1] - origin[1]
        kind = getattr(self, "shape_kind", "rectangle")
        if kind in LINE_SHAPE_KINDS:
            length = math.hypot(dx, dy)
            angle = math.radians(round(math.degrees(math.atan2(dy, dx)) / 15) * 15)
            return origin[0] + length * math.cos(angle), origin[1] + length * math.sin(angle)
        aspect = arc_aspect(kind) if kind.startswith("arc") else 1.0
        width = max(abs(dx), abs(dy) / aspect)
        return (origin[0] + math.copysign(width, dx or 1),
                origin[1] + math.copysign(width * aspect, dy or 1))

    def _shape_drag_end_point(self, gesture, offset_x: float,
                              offset_y: float) -> tuple[float, float]:
        end = (self.shape_origin[0] + offset_x / self.zoom,
               self.shape_origin[1] + offset_y / self.zoom)
        if getattr(self, "tool", None) != "shape":
            return end
        state = gesture.get_current_event_state() if gesture is not None else 0
        return self._constrained_shape_end(
            self.shape_origin, end, bool(state & Gdk.ModifierType.CONTROL_MASK))

    def _build_orbital_choice_popover(self) -> None:
        self.orbital_choice_popover = Gtk.Popover()
        self.orbital_choice_popover.set_position(Gtk.PositionType.BOTTOM)
        grid = Gtk.Grid()
        grid.set_column_spacing(4)
        grid.set_row_spacing(4)
        grid.set_margin_top(8)
        grid.set_margin_bottom(8)
        grid.set_margin_start(8)
        grid.set_margin_end(8)
        self.orbital_choice_buttons: dict[
            tuple[str, str, str], Gtk.ToggleButton
        ] = {}
        previous = None
        phase_choices = tuple(
            (appearance, phase_style)
            for phase_style, _ in ORBITAL_PHASE_STYLES
            for appearance, _ in ORBITAL_APPEARANCES
        )
        for column, (kind, kind_label) in enumerate(ORBITAL_KINDS):
            for row, (appearance, phase_style) in enumerate(phase_choices):
                choice = (kind, appearance, phase_style)
                button = Gtk.ToggleButton()
                button.set_group(previous)
                preview = Gtk.DrawingArea()
                preview.set_content_width(38)
                preview.set_content_height(38)
                preview.set_draw_func(
                    self._draw_orbital_choice_preview, choice
                )
                button.set_child(preview)
                button.set_size_request(48, 48)
                button.add_css_class("tool-button")
                button.set_tooltip_text(
                    f"{kind_label} · "
                    f"{dict(ORBITAL_APPEARANCES)[appearance]} · "
                    f"{dict(ORBITAL_PHASE_STYLES)[phase_style]}"
                )
                if choice == (
                    self.orbital_kind,
                    self.orbital_appearance,
                    self.orbital_phase_style,
                ):
                    button.set_active(True)
                button.connect("clicked", self._choose_orbital_choice, choice)
                grid.attach(button, column, row, 1, 1)
                self.orbital_choice_buttons[choice] = button
                previous = button
        self.orbital_choice_popover.set_child(grid)
        self.orbital_choice_popover.set_parent(self.tool_buttons["orbital"])

    def _draw_bond_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        start_x, end_x = 3.0, width - 3.0
        center_y = height / 2
        context.save()
        context.set_source_rgb(0.18, 0.31, 0.45)
        context.set_line_width(1.8)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_line_join(cairo.LINE_JOIN_ROUND)
        if self.bond_stereo == "wedge":
            context.move_to(start_x, center_y)
            context.line_to(end_x, center_y - 4.5)
            context.line_to(end_x, center_y + 4.5)
            context.close_path()
            context.fill()
        elif self.bond_stereo == "hashed":
            for step in range(1, 8):
                fraction = step / 8
                x = start_x + (end_x - start_x) * fraction
                half_width = 4.0 * fraction
                context.move_to(x, center_y - half_width)
                context.line_to(x, center_y + half_width)
                context.stroke()
        elif self.bond_stereo == "wavy":
            steps = 24
            context.move_to(start_x, center_y)
            for step in range(1, steps + 1):
                fraction = step / steps
                x = start_x + (end_x - start_x) * fraction
                y = center_y + 2.8 * math.sin(math.tau * 2 * fraction)
                context.line_to(x, y)
            context.stroke()
        else:
            offsets = {1: (0.0,), 2: (-3.0, 3.0), 3: (-5.0, 0.0, 5.0)}
            lines = self.bond_order + int(self.bond_partial)
            for line_index, offset in enumerate(offsets[lines]):
                dashed = self.bond_partial and line_index == lines - 1
                if dashed:
                    context.set_dash((3.0, 3.0))
                trim = min(3.0, (end_x - start_x) / 4) if dashed else 0
                context.move_to(start_x + trim, center_y + offset)
                context.line_to(end_x - trim, center_y + offset)
                context.stroke()
                if dashed:
                    context.set_dash(())
        context.restore()

    def _draw_atom_modifier_choice_preview(
        self,
        _area,
        context: cairo.Context,
        width: int,
        height: int,
        modifier: str,
    ) -> None:
        self._draw_atom_modifier_preview(context, width, height, modifier)

    @staticmethod
    def _draw_atom_modifier_preview(
        context: cairo.Context,
        width: int,
        height: int,
        modifier: str,
    ) -> None:
        symbol = ATOM_MODIFIER_SYMBOLS[modifier]
        context.save()
        context.set_source_rgb(0.12, 0.18, 0.25)
        if modifier == "radical":
            context.arc(width / 2, height / 2, 2.5, 0, math.tau)
            context.fill()
        elif modifier == "lone-pair":
            for offset in (-2.5, 2.5):
                context.arc(width / 2, height / 2 + offset, 1.5, 0, math.tau)
                context.fill()
        else:
            context.select_font_face(
                "Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD
            )
            context.set_font_size(min(21, height - 2))
            extents = context.text_extents(symbol)
            context.move_to(
                (width - extents.width) / 2 - extents.x_bearing,
                (height - extents.height) / 2 - extents.y_bearing,
            )
            context.show_text(symbol)
        context.restore()

    def _draw_atom_modifier_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        self._draw_atom_modifier_preview(
            context, width, height, self.atom_modifier
        )

    def _update_atom_modifier_tool_preview(self) -> None:
        if not hasattr(self, "atom_modifier_tool_preview"):
            return
        self.atom_modifier_tool_preview.queue_draw()
        label = ATOM_MODIFIER_LABELS[self.atom_modifier]
        self.tool_buttons["charge"].set_tooltip_text(
            f"Apply {label.lower()} to an atom · double-click for choices"
        )

    def _draw_select_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        context.save()
        context.scale(width / 28, height / 24)
        context.move_to(5, 2)
        context.line_to(5, 19)
        context.line_to(10, 14)
        context.line_to(13.5, 22)
        context.line_to(17, 20.5)
        context.line_to(13.5, 12.5)
        context.line_to(22, 12.5)
        context.close_path()
        context.set_source_rgb(0.12, 0.18, 0.25)
        context.fill_preserve()
        context.set_source_rgb(0.96, 0.98, 1)
        context.set_line_width(1.3)
        context.stroke()
        context.restore()

    TOOL_ICON_LINE_WIDTH = 2.1  # matches the bond width of the ring template icons

    def _draw_pen_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        context.save()
        context.scale(width / 28, height / 24)
        context.set_source_rgb(0.10, 0.12, 0.15)
        context.set_line_width(MoleculeWindow.TOOL_ICON_LINE_WIDTH)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_line_join(cairo.LINE_JOIN_ROUND)
        context.move_to(2.5, 15)
        context.curve_to(5.5, 4, 10, 4, 11, 12)
        context.curve_to(12, 20, 16.5, 20, 17.5, 12)
        context.curve_to(18.5, 4, 23, 4, 25.5, 9.5)
        context.stroke()
        context.restore()

    def _draw_erase_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        context.save()
        context.scale(width / 28, height / 24)
        context.set_source_rgb(0.10, 0.12, 0.15)
        context.set_line_width(MoleculeWindow.TOOL_ICON_LINE_WIDTH)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_line_join(cairo.LINE_JOIN_ROUND)
        # Lid with handle.
        context.move_to(5.5, 6)
        context.line_to(22.5, 6)
        context.move_to(11, 6)
        context.line_to(11.5, 3)
        context.line_to(16.5, 3)
        context.line_to(17, 6)
        # Tapered can body with ribs.
        context.move_to(7.5, 8.5)
        context.line_to(9, 21.5)
        context.line_to(19, 21.5)
        context.line_to(20.5, 8.5)
        for x in (11.5, 14, 16.5):
            context.move_to(x - (14 - x) * 0.08, 10.5)
            context.line_to(x - (14 - x) * 0.02, 19)
        context.stroke()
        context.restore()

    def _draw_3d_rotate_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        context.save()
        context.scale(width / 28, height / 24)
        context.set_source_rgb(0.34, 0.40, 0.47)
        context.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        context.set_font_size(10)
        context.move_to(6, 14)
        context.show_text("3D")
        context.set_line_width(1.5)
        context.arc(14, 11, 9.5, 0.25, 2.85)
        context.stroke()
        context.move_to(4.9, 10.1)
        context.line_to(4.8, 15.0)
        context.line_to(9.0, 13.2)
        context.stroke()
        context.restore()

    def _draw_ring_template_preview(
        self,
        _area,
        context: cairo.Context,
        width: int,
        height: int,
        template: str,
    ) -> None:
        preview = Molecule()
        if template == "cp-metal-fragment":
            preview.add_cp_metal_fragment(
                width / 2, height / 2, self.cp_metal, radius=14
            )
        else:
            preview.add_ring(
                width / 2, height / 2, radius=14, template=template
            )
        x_values = [atom.x for atom in preview.atoms]
        y_values = [atom.y for atom in preview.atoms]
        span_x = max(x_values) - min(x_values)
        span_y = max(y_values) - min(y_values)
        zoom = min(
            (width - 4) / max(span_x, 1),
            (height - 4) / max(span_y, 1),
            1.0,
        )
        draw_molecule(
            context,
            width,
            height,
            preview,
            zoom,
            grid=False,
            show_selection=False,
            paint_background=False,
            draw_annotations=False,
        )

    def _update_bond_tool_preview(self) -> None:
        if not hasattr(self, "bond_tool_preview"):
            return
        self.bond_tool_preview.queue_draw()
        style_names = dict(BOND_STEREO_CHOICES)
        style = style_names[self.bond_stereo]
        order_name = {1: "single", 2: "double", 3: "triple"}[self.bond_order]
        if self.bond_partial:
            order_name = f"{self.bond_order + 0.5:g}"
        description = (
            f"{style.lower()} {order_name} bond"
            if self.bond_stereo == "plain"
            else f"{style.lower()} bond"
        )
        self.tool_buttons["bond"].set_tooltip_text(
            f"Draw {description} · "
            f"{'standard' if self.standard_bond_placement else 'free-form'} "
            "placement · double-click for bond styles"
        )

    def _draw_arrow_tool_preview(
        self, _area, context: cairo.Context, width: int, height: int
    ) -> None:
        context.save()
        # Strong bends are capped in the small button so the arc stays visible.
        curvature = max(-1.25, min(1.25, self.arrow_curvature))
        bulge = curvature * 18 * 0.75 if self.arrow_type == "curved" else 0
        context.translate(width / 2, height / 2)
        context.scale(0.55, 0.55)
        context.translate(0, -bulge / 2)
        draw_arrow(
            context,
            ArrowAnnotation(
                -20,
                0,
                20,
                0,
                self.arrow_type,
                curvature,
            ),
        )
        context.restore()

    def _draw_orbital_choice_preview(
        self,
        _area,
        context: cairo.Context,
        width: int,
        height: int,
        choice: tuple[str, str, str],
    ) -> None:
        kind, appearance, phase_style = choice
        natural_width, natural_height = ORBITAL_DEFAULT_SIZES[kind]
        scale = min(min(34, width - 4) / natural_width, min(34, height - 4) / natural_height)
        draw_orbital(
            context,
            OrbitalAnnotation(
                kind,
                width / 2,
                height / 2,
                natural_width * scale,
                natural_height * scale,
                appearance,
                phase_style=phase_style,
            ),
        )

    def _draw_orbital_tool_preview(
        self, area, context: cairo.Context, width: int, height: int
    ) -> None:
        self._draw_orbital_choice_preview(
            area,
            context,
            width,
            height,
            (
                self.orbital_kind,
                self.orbital_appearance,
                self.orbital_phase_style,
            ),
        )

    def _update_orbital_tool_preview(self) -> None:
        if not hasattr(self, "orbital_tool_preview"):
            return
        self.orbital_tool_preview.queue_draw()
        self.tool_buttons["orbital"].set_tooltip_text(
            f"Place {dict(ORBITAL_KINDS)[self.orbital_kind]} · "
            f"{dict(ORBITAL_PHASE_STYLES)[self.orbital_phase_style].lower()} · "
            "double-click for orbital choices"
        )

    def _update_arrow_tool_preview(self) -> None:
        if not hasattr(self, "arrow_tool_preview"):
            return
        self.arrow_tool_preview.queue_draw()
        label = dict(ARROW_TYPES)[self.arrow_type]
        self.tool_buttons["arrow"].set_tooltip_text(
            f"Draw {label.lower()} · double-click for arrow types"
        )

    def _tool_button_double_clicked(
        self,
        gesture,
        press_count: int,
        _x: float,
        _y: float,
        tool: str,
    ) -> None:
        if press_count != 2:
            return
        gesture.set_state(Gtk.EventSequenceState.CLAIMED)
        self.tool_buttons[tool].set_active(True)
        popovers = {
            "select": self.selection_mode_popover,
            "bond": self.bond_style_popover,
            "charge": self.atom_modifier_popover,
            "arrow": self.arrow_type_popover,
            "orbital": self.orbital_choice_popover,
        }
        if tool == "bracket":
            self.bracket_type_popover.popup()
        elif tool == "shape":
            self.shape_type_popover.popup()
        elif tool == "metallocene":
            self.metallocene_popover.popup()
        elif tool == "rotate-3d":
            self.rotation_selection_mode_popover.popup()
        else:
            popovers[tool].popup()

    def _choose_selection_mode(self, button: Gtk.ToggleButton, mode: str) -> None:
        if not button.get_active():
            return
        self.selection_mode = mode
        self.tool_buttons["select"].set_active(True)
        self.selection_mode_popover.popdown()
        self._update_ui()

    def _choose_rotation_selection_mode(self, button: Gtk.ToggleButton, mode: str) -> None:
        if not button.get_active():
            return
        self.rotation_selection_mode = mode
        self.tool_buttons["rotate-3d"].set_active(True)
        self.rotation_selection_mode_popover.popdown()
        self._update_ui()

    def _choose_bond_stereo(self, _button, selected: int) -> None:
        self.tool_buttons["bond"].set_active(True)
        self.bond_stereo_dropdown.set_selected(selected)
        if selected == 0:
            self.bond_buttons[1].set_active(True)
        self.bond_style_popover.popdown()

    def _choose_bond_kind(self, _button, kind: float) -> None:
        self.tool_buttons["bond"].set_active(True)
        self.bond_buttons[kind].set_active(True)
        self.bond_style_popover.popdown()

    def _choose_atom_modifier(self, _button, modifier: str) -> None:
        if modifier not in {choice[0] for choice in ATOM_MODIFIER_CHOICES}:
            raise ValueError(f"Unknown atom modifier: {modifier}")
        self.atom_modifier = modifier
        self.tool_buttons["charge"].set_active(True)
        self.atom_modifier_popover.popdown()
        self._update_ui()

    def _choose_arrow_type(self, _button, selected: int) -> None:
        if selected >= len(ARROW_TYPES):
            return
        self.arrow_type = ARROW_TYPES[selected][0]
        self.arrow_curvature_scale.set_sensitive(self.arrow_type == "curved")
        self.tool_buttons["arrow"].set_active(True)
        self.arrow_type_popover.popdown()
        self._update_ui()

    def _choose_orbital_choice(
        self, button: Gtk.ToggleButton, choice: tuple[str, str, str]
    ) -> None:
        if not button.get_active():
            return
        (
            self.orbital_kind,
            self.orbital_appearance,
            self.orbital_phase_style,
        ) = choice
        self.tool_buttons["orbital"].set_active(True)
        self.orbital_choice_popover.popdown()
        self._update_ui()

    def _append_icon_to_box(
        self, box: Gtk.Box, icon: str, tooltip: str, callback
    ) -> None:
        button = self._icon_button(icon, tooltip)
        button.connect("clicked", callback)
        box.append(button)

    def _draw(self, _area, context: cairo.Context, width: int, height: int) -> None:
        context.save()
        context.translate(self.pan_x, self.pan_y)
        draw_molecule(
            context,
            width,
            height,
            self.molecule,
            self.zoom,
            selected_bond=self.selected_bond,
            selected_bonds=self.selected_bonds,
            selected_orbital=self.selected_orbital,
            selected_arrow=self.selected_arrow,
        )
        geometry = (
            selection_rotation_geometry(
                self.molecule, self.selected_bonds, self.zoom, self._point(0, 0)[1],
                self.selected_objects,
            )
            if self.tool == "select" and self.selection_origin is None
            and self.selected_orbital is None
            else None
        )
        if geometry is not None:
            _, _, (left, top, right, bottom), (handle_x, handle_y), _ = geometry
            if self.rotation_drag is not None:
                _, (pivot_x, pivot_y), (start_x, start_y), _, _ = self.rotation_drag
                cosine = math.cos(self.rotation_drag_angle)
                sine = math.sin(self.rotation_drag_angle)
                handle_x = pivot_x + (start_x - pivot_x) * cosine - (start_y - pivot_y) * sine
                handle_y = pivot_y + (start_x - pivot_x) * sine + (start_y - pivot_y) * cosine
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            context.set_source_rgba(0.16, 0.48, 0.72, 0.85)
            context.set_line_width(1.2 / self.zoom)
            context.set_dash((4 / self.zoom, 3 / self.zoom))
            context.rectangle(left, top, right - left, bottom - top)
            context.stroke()
            context.set_dash(())
            context.move_to(
                (left + right) / 2, bottom if handle_y > bottom else top
            )
            context.line_to(handle_x, handle_y)
            context.stroke()
            context.arc(handle_x, handle_y, 6 / self.zoom, 0, math.tau)
            context.set_source_rgb(1, 1, 1)
            context.fill_preserve()
            context.set_source_rgb(0.16, 0.48, 0.72)
            context.stroke()
            context.restore()
        if self.ring_preview is not None:
            preview, atoms, bonds, cycles = self.ring_preview
            context.save()
            context.push_group()
            draw_molecule(
                context,
                width,
                height,
                preview,
                self.zoom,
                grid=False,
                show_selection=False,
                paint_background=False,
                draw_annotations=False,
                atom_indices=atoms,
                bond_indices=bonds,
                cycle_indices=cycles,
            )
            preview_layer = context.pop_group()
            context.set_source(preview_layer)
            context.paint_with_alpha(0.42)
            context.restore()
        if self.bond_drag_origin and self.bond_drag_preview:
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            set_source_color(context, self.active_color)
            context.set_line_width(1.8)
            context.set_dash((5, 4))
            start_atom = self.molecule.nearest_atom(*self.bond_drag_origin)
            if start_atom is None:
                context.move_to(*self.bond_drag_origin)
            else:
                atom = self.molecule.atoms[start_atom]
                context.move_to(atom.x, atom.y)
            context.line_to(*self.bond_drag_preview)
            context.stroke()
            context.restore()
        if self.arrow_origin and self.arrow_preview:
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            draw_arrow(
                context,
                ArrowAnnotation(
                    *self.arrow_origin,
                    *self.arrow_preview,
                    self.arrow_type,
                    self.arrow_curvature if self.arrow_type == "curved" else 0.4,
                ),
            )
            context.restore()
        if self.shape_origin is not None and self.shape_preview is not None:
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            if self.tool == "shape":
                draw_bracket(
                    context, *self.shape_origin, *self.shape_preview, self.active_color,
                    self.shape_kind, **self._shape_style(),
                )
            else:
                draw_bracket(
                    context,
                    *self.shape_origin,
                    *self.shape_preview,
                    self.active_color,
                    self.bracket_kind,
                )
            context.restore()
        if self.text_box_origin is not None and self.text_box_preview is not None:
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            left = min(self.text_box_origin[0], self.text_box_preview[0])
            top = min(self.text_box_origin[1], self.text_box_preview[1])
            context.set_source_rgba(0.16, 0.48, 0.72, 0.9)
            context.set_line_width(1.2 / self.zoom)
            context.set_dash((5 / self.zoom, 3 / self.zoom))
            context.rectangle(
                left, top,
                abs(self.text_box_preview[0] - self.text_box_origin[0]),
                abs(self.text_box_preview[1] - self.text_box_origin[1]),
            )
            context.stroke()
            context.restore()
        if self.pen_points:
            preview_points = self.pen_points.copy()
            if self.pen_preview is not None:
                preview_points.append(self.pen_preview)
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            draw_stroke(context, preview_points, self.active_color)
            context.restore()
        if self.selection_origin and self.selection_current:
            context.save()
            context.translate(width / 2, height / 2)
            context.scale(self.zoom, self.zoom)
            context.translate(-width / 2, -height / 2)
            context.set_source_rgba(0.17, 0.49, 0.72, 0.12)
            mode = (self.rotation_selection_mode if self.tool == "rotate-3d"
                    else self.selection_mode)
            if mode == "rectangle":
                x1, y1 = self.selection_origin
                x2, y2 = self.selection_current
                context.rectangle(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
                context.fill_preserve()
                context.set_source_rgba(0.17, 0.49, 0.72, 0.8)
                context.set_line_width(1.2)
                context.stroke()
            elif len(self.selection_points) > 1:
                context.move_to(*self.selection_points[0])
                for point in self.selection_points[1:]:
                    context.line_to(*point)
                if len(self.selection_points) > 2:
                    context.close_path()
                    context.fill_preserve()
                context.set_source_rgba(0.17, 0.49, 0.72, 0.8)
                context.set_line_width(1.2)
                context.stroke()
            context.restore()
        context.restore()

    def _point(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.canvas.get_width(), self.canvas.get_height()
        return (
            (x - self.pan_x - width / 2) / self.zoom + width / 2,
            (y - self.pan_y - height / 2) / self.zoom + height / 2,
        )

    def _canvas_clicked(self, _gesture, _presses, x: float, y: float) -> None:
        if getattr(self, "_pan_origin", None) is not None:
            return
        if isinstance(self, Gtk.Window):
            self.canvas.grab_focus()
        if self.atom_label_buffer:
            self._commit_typed_atom_label()
        if self.tool == "rotate-3d":
            return
        if self.tool == "select":
            point = self._point(x, y)
            geometry = selection_rotation_geometry(
                self.molecule, self.selected_bonds, self.zoom, self._point(0, 0)[1],
                self.selected_objects,
            )
            if (
                geometry is not None
                and self.selected_orbital is None
                and math.dist(point, geometry[3]) <= 10 / self.zoom
            ):
                return
            if self.selected_orbital is not None and (
                self.molecule.orbital_rotation_handle(self.selected_orbital, *point)
                or self.molecule.orbital_resize_handle(self.selected_orbital, *point)
            ):
                return
            modifiers = _gesture.get_current_event_state()
            extend = bool(
                modifiers
                & (Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK)
            )
            hit = stacked_hit(self.molecule, point, self.selection_mode)
            if hit is None:
                orbital_index = self.molecule.nearest_orbital_rotation_handle(*point)
                if orbital_index is not None:
                    hit = ("orbital", orbital_index)
            if hit is not None and hit[0] not in ("atom", "bond"):
                objects = self.selected_objects.copy()
                if extend:
                    if hit in objects:
                        objects.remove(hit)
                    else:
                        objects.add(hit)
                elif hit not in objects:
                    objects = {hit}
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    self.molecule.select_atoms(set())
                set_selected_objects(self, objects)
                self._update_ui()
                return
            if self.selection_mode == "bond":
                bond_index = hit[1] if hit is not None and hit[0] == "bond" else None
                if bond_index is not None:
                    if bond_index in self.selected_bonds and not extend:
                        self._update_ui()
                        return
                    if not extend:
                        set_selected_objects(self, set())
                    self.molecule.select_atoms(set())
                    if extend or bond_index not in self.selected_bonds:
                        self._select_bond(bond_index, True)
                elif not extend:
                    set_selected_objects(self, set())
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    self.molecule.select_atoms(set())
                set_selected_objects(self, self.selected_objects)
                self._update_ui()
                return
            index = hit[1] if hit is not None and hit[0] == "atom" else None
            if self.selection_mode == "atom":
                if index is not None:
                    if not extend and index not in self.molecule.selected_atoms:
                        set_selected_objects(self, set())
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    selection = self.molecule.selected_atoms.copy()
                    if extend and index in selection:
                        selection.remove(index)
                    else:
                        selection.add(index)
                    self.molecule.select_atoms(selection, index)
                elif not extend:
                    set_selected_objects(self, set())
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    self.molecule.select_atoms(set())
                set_selected_objects(self, self.selected_objects)
                self._update_ui()
                return
            if index is None:
                bond_index = hit[1] if hit is not None and hit[0] == "bond" else None
                if bond_index is not None:
                    if bond_index not in self.selected_bonds or extend:
                        if not extend:
                            set_selected_objects(self, set())
                        self._select_bond(bond_index, extend)
                elif not extend:
                    set_selected_objects(self, set())
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    self.molecule.select_atoms(set())
            elif extend:
                MoleculeWindow._toggle_atom_selection(self, index)
            else:
                if index not in self.molecule.selected_atoms:
                    set_selected_objects(self, set())
                    self.selected_bond = None
                    self.selected_bonds.clear()
                    self.molecule.select_atoms({index}, index)
            set_selected_objects(self, self.selected_objects)
            self._update_ui()
            return
        set_selected_objects(self, set())
        self.selected_bond = None
        self.selected_bonds.clear()
        if self.tool == "erase":
            point = self._point(x, y)
            hit = stacked_hit(self.molecule, point)
            if hit is not None and hit[0] in ("charge", "lone_pairs", "radical_electrons"):
                atom_index = self.molecule.nearest_atom(*point)
                if atom_index is not None:
                    atom = self.molecule.atoms[atom_index]
                    annotation_atom = self.molecule.atoms[hit[1]]
                    field = {"charge": "charge_layer", "lone_pairs": "lone_pair_layer",
                             "radical_electrons": "radical_layer"}[hit[0]]
                    if (atom.layer == getattr(annotation_atom, field)
                        and math.dist(point, (atom.x, atom.y)) <
                            math.dist(point, annotation_point(self.molecule, hit[1], hit[0], point))):
                        hit = ("atom", atom_index)
            if hit is not None:
                kind, index = hit
                if kind == "atom":
                    self.molecule.remove_atom(index)
                    self.molecule.clear_selection()
                elif kind == "bond":
                    self.molecule.remove_selection(set(), {index}, set())
                elif kind in ("charge", "lone_pairs", "radical_electrons"):
                    self.molecule.remove_atom_annotation(index, kind, point)
                else:
                    self.molecule.remove_selection(set(), set(), {hit})
            self._update_ui()
            return
        point = self._point(x, y)
        if self.tool == "charge":
            index = self.molecule.nearest_atom(*point)
            if index is None:
                self._update_ui()
                self.status_text.set_text(
                    "Click an existing atom to apply a charge or electron annotation"
                )
                return
            atom = self.molecule.atoms[index]
            formal_charge = atom.formal_charge
            lone_pairs = atom.lone_pairs
            radical_electrons = atom.radical_electrons
            if self.atom_modifier == "positive":
                formal_charge += 1
            elif self.atom_modifier == "negative":
                formal_charge -= 1
            elif self.atom_modifier == "radical":
                radical_electrons += 1
            else:
                hydrogens = lone_pair_hydrogen_counts(self.molecule, index)
                try:
                    pair = self.molecule.add_lone_pair(
                        index, label_bounds=lone_pair_label_bounds(self.molecule, index, hydrogens))
                except ValueError as error:
                    self._update_ui()
                    self.status_text.set_text(str(error))
                    return
                # Holding the button after the click swings this pair around the atom.
                self.lone_pair_drag = (index, pair, point, hydrogens)
                self.molecule.clear_selection()
                self._update_ui()
                self.status_text.set_text(
                    f"Applied lone pair to {atom.symbol}; hold and drag to rotate it"
                )
                return
            try:
                self.molecule.set_atom_properties(
                    index,
                    formal_charge,
                    lone_pairs,
                    radical_electrons,
                    atom.chirality,
                )
            except ValueError as error:
                self._update_ui()
                self.status_text.set_text(str(error))
                return
            if self.atom_modifier == "radical":
                MoleculeWindow._place_new_radical(self, index, radical_electrons - 1)
            elif formal_charge:
                MoleculeWindow._place_new_charge(
                    self, index, formal_charge + (-1 if self.atom_modifier == "positive" else 1))
            self.molecule.clear_selection()
            self._update_ui()
            label = ATOM_MODIFIER_LABELS[self.atom_modifier]
            self.status_text.set_text(f"Applied {label.lower()} to {atom.symbol}")
            return
        if self.tool == "benzene":
            self.ring_preview = None
            bond_index = self.molecule.nearest_bond(*point)
            atom_index = self.molecule.nearest_atom(*point, radius=12.0)
            try:
                if atom_index is not None:
                    self.molecule.add_ring_attached_to_atom(
                        atom_index, "benzene", self.active_color
                    )
                elif bond_index is not None:
                    add_benzene_fused_to_bond(
                        self.molecule, bond_index, self.active_color, point
                    )
                else:
                    self.molecule.add_ring(
                        *point, color=self.active_color, template="benzene"
                    )
            except ValueError as error:
                self._update_ui()
                self.status_text.set_text(str(error))
                return
            self.molecule.clear_selection()
            self._update_ui()
            return
        if self.tool == "metallocene":
            if (
                self.molecule.nearest_atom(*point) is not None
                or self.molecule.nearest_bond(*point) is not None
            ):
                self._update_ui()
                self.status_text.set_text("Place metallocenes on empty canvas")
                return
            self.molecule.add_metallocene(
                *point, self.metallocene_kind, metal=self.cp_metal, color=self.active_color,
            )
            self.molecule.clear_selection()
            self._update_ui()
            return
        if self.tool == "ring":
            self.ring_preview = None
            if self.ring_template == "cp-metal-fragment":
                if (
                    self.molecule.nearest_atom(*point) is not None
                    or self.molecule.nearest_bond(*point) is not None
                ):
                    self._update_ui()
                    self.status_text.set_text(
                        "Place Cp–M fragments on empty canvas; choose M with the Cp–M metal selector"
                    )
                    return
                self.molecule.add_cp_metal_fragment(
                    *point,
                    metal=self.cp_metal,
                    color=self.active_color,
                )
                self.molecule.clear_selection()
                self._update_ui()
                return
            bond_index = self.molecule.nearest_bond(*point)
            atom_index = self.molecule.nearest_atom(*point, radius=12.0)
            if bond_index is not None and atom_index is None:
                if self.molecule.bonds[bond_index].order == 3:
                    self._update_ui()
                    self.status_text.set_text(
                        "A ring cannot be fused to a triple bond; hover over a single or double bond"
                    )
                    return
                try:
                    self.molecule.add_ring_fused_to_bond(
                        bond_index,
                        self.ring_template,
                        self.active_color,
                        point,
                    )
                except ValueError as error:
                    self._update_ui()
                    self.status_text.set_text(str(error))
                    return
            elif atom_index is not None:
                try:
                    self.molecule.add_ring_attached_to_atom(
                        atom_index, self.ring_template, self.active_color
                    )
                except ValueError as error:
                    self._update_ui()
                    self.status_text.set_text(str(error))
                    return
            else:
                self.molecule.add_ring(
                    *point,
                    color=self.active_color,
                    template=self.ring_template,
                )
            self.molecule.clear_selection()
            self._update_ui()
            return
        if self.tool == "text":
            atom_index = self.molecule.nearest_atom(*point, radius=12.0)
            if atom_index is not None:
                self.molecule.select_atoms({atom_index}, atom_index)
                self._update_ui()
                self._show_atom_label_editor(atom_index)
            else:
                note_index = self.molecule.nearest_text(*point)
                if note_index is not None:
                    self._show_text_dialog(point, note_index)
            return
        if self.tool == "orbital":
            self.selected_orbital = self.molecule.add_orbital(
                self.orbital_kind,
                *point,
                self.orbital_appearance,
                self.orbital_phase_style,
            )
            self._update_ui()
            return
        if self.tool == "bond":
            if getattr(self, "click_bond_placement", False):
                return
            index = self.molecule.nearest_atom(*point)
            if self.bond_start is None:
                self.bond_start = (
                    index
                    if index is not None
                    else self.molecule.add_atom("C", *point, self.active_color)
                )
                self.molecule.clear_selection()
            elif index == self.bond_start:
                self.bond_start = None
                self.molecule.clear_selection()
            else:
                if index is None:
                    origin = (
                        self.molecule.atoms[self.bond_start].x,
                        self.molecule.atoms[self.bond_start].y,
                    )
                    endpoint = self._bond_endpoint(self.bond_start, origin, point)
                    self.molecule.add_atom_and_bond(
                        self.bond_start,
                        "C",
                        *endpoint,
                        self.bond_order,
                        self.active_color,
                        self.bond_stereo,
                        self.bond_partial,
                    )
                else:
                    self._draw_bond_between(self.bond_start, index)
                self.bond_start = None
                self.molecule.clear_selection()
            self._update_ui()

    def _bond_endpoint(
        self,
        start_atom: int | None,
        origin: tuple[float, float],
        target: tuple[float, float],
    ) -> tuple[float, float]:
        if not self.standard_bond_placement:
            if start_atom is not None:
                atom = self.molecule.atoms[start_atom]
                origin = (atom.x, atom.y)
            dx, dy = target[0] - origin[0], target[1] - origin[1]
            length = math.hypot(dx, dy)
            if length:
                angle = snap_bond_angle(math.atan2(dy, dx))
                return (
                    origin[0] + length * math.cos(angle),
                    origin[1] + length * math.sin(angle),
                )
            return target
        return self.molecule.standardized_bond_endpoint(
            origin, target, start_atom=start_atom
        )

    def _draw_bond_between(self, first: int, second: int) -> None:
        order = self.bond_order
        existing = next(
            (
                bond
                for bond in self.molecule.bonds
                if {bond.first, bond.second} == {first, second}
            ),
            None,
        )
        aromatic_edge = any(
            tuple(sorted((first, second)))
            in {
                tuple(sorted((cycle.atom_indices[index],
                              cycle.atom_indices[(index + 1) % len(cycle.atom_indices)])))
                for index in range(len(cycle.atom_indices))
            }
            for cycle in self.molecule.aromatic_cycles
        )
        if (
            order == 1
            and not self.bond_partial
            and self.bond_stereo == "plain"
            and aromatic_edge
        ):
            return
        if (
            order == 1
            and not self.bond_partial
            and self.bond_stereo == "plain"
            and existing is not None
            and existing.order == 1
            and not existing.partial
            and existing.stereo == "plain"
            and not aromatic_edge
        ):
            order = 2
        self.molecule.add_bond(
            first,
            second,
            order,
            self.active_color,
            self.bond_stereo,
            self.bond_partial,
        )

    def _drag_begin(self, _gesture, x: float, y: float) -> None:
        if getattr(self, "_pan_origin", None) is not None:
            _gesture.set_state(Gtk.EventSequenceState.DENIED)
            return
        if self.tool == "rotate-3d":
            point = self._point(x, y)
            hit = stacked_hit(self.molecule, point)
            if hit is not None and (
                hit[0] == "atom" and hit[1] in self.molecule.selected_atoms
                or hit[0] == "bond" and hit[1] in self.selected_bonds
            ):
                selected = self.molecule.selected_atoms.copy()
                attachments = [
                    (bond.second, bond.first) if bond.first in selected else (bond.first, bond.second)
                    for bond in self.molecule.bonds
                    if (bond.first in selected) != (bond.second in selected)
                ]
                self.rotation_3d_drag = Rotation3DDrag(
                    selected, attachments[0] if len(attachments) == 1 else None
                )
                self.rotation_3d_error = None
                self.drag_state = self.molecule.snapshot()
            else:
                self.selection_origin = point
                self.selection_current = point
                self.selection_points = [point]
            return
        if self.tool == "arrow":
            self.arrow_origin = self._point(x, y)
            self.arrow_preview = self.arrow_origin
            self.canvas.queue_draw()
            return
        if self.tool in ("bracket", "shape"):
            self.shape_origin = self._point(x, y)
            self.shape_preview = self.shape_origin
            self.canvas.queue_draw()
            return
        if self.tool == "text":
            point = self._point(x, y)
            if (self.molecule.nearest_atom(*point, radius=12.0) is None
                    and self.molecule.nearest_text(*point) is None):
                self.text_box_origin = point
                self.text_box_preview = point
                self.canvas.queue_draw()
            return
        if self.tool == "pen":
            self.pen_points = [self._point(x, y)]
            self.pen_preview = self.pen_points[0]
            self.canvas.queue_draw()
            return
        if self.tool == "bond":
            self.bond_drag_origin = self._point(x, y)
            self.bond_drag_preview = self.bond_drag_origin
            self.canvas.queue_draw()
            return
        if self.tool != "select":
            return
        point = self._point(x, y)
        geometry = selection_rotation_geometry(
            self.molecule, self.selected_bonds, self.zoom, self._point(0, 0)[1],
            self.selected_objects,
        )
        if (
            geometry is not None
            and self.selected_orbital is None
            and math.dist(point, geometry[3]) <= 10 / self.zoom
        ):
            selected, pivot, _, _, anchor_bond = geometry
            reference = 0.0
            candidates = []
            if anchor_bond is not None:
                bond = self.molecule.bonds[anchor_bond]
                moving = bond.first if bond.first in selected else bond.second
                anchor = bond.second if moving == bond.first else bond.first
                atom = self.molecule.atoms[moving]
                reference = math.atan2(atom.y - pivot[1], atom.x - pivot[0])
                neighbor_angles = []
                for index, neighbor_bond in enumerate(self.molecule.bonds):
                    if index == anchor_bond:
                        continue
                    if neighbor_bond.first == anchor:
                        neighbor = self.molecule.atoms[neighbor_bond.second]
                    elif neighbor_bond.second == anchor:
                        neighbor = self.molecule.atoms[neighbor_bond.first]
                    else:
                        continue
                    angle = math.atan2(neighbor.y - pivot[1], neighbor.x - pivot[0])
                    neighbor_angles.append(angle)
                    candidates.extend((angle - 2 * math.pi / 3, angle + 2 * math.pi / 3,
                                       angle + math.pi))
                candidates = [
                    candidate for candidate in candidates
                    if all(
                        abs((candidate - angle + math.pi) % math.tau - math.pi)
                        >= math.pi / 6
                        for angle in neighbor_angles
                    )
                ]
            else:
                for bond in self.molecule.bonds:
                    if bond.first in selected and bond.second in selected:
                        first = self.molecule.atoms[bond.first]
                        second = self.molecule.atoms[bond.second]
                        if math.dist((first.x, first.y), (second.x, second.y)) > 1e-6:
                            reference = math.atan2(second.y - first.y, second.x - first.x)
                            break
            self.rotation_drag = (selected, pivot, point, reference, tuple(candidates))
            self.rotation_drag_angle = 0.0
            self.drag_objects = self.selected_objects.copy()
            self.drag_state = self.molecule.snapshot()
            return
        orbital_handle = (
            self.selected_orbital is not None
            and (
                self.molecule.orbital_rotation_handle(self.selected_orbital, *point)
                or self.molecule.orbital_resize_handle(self.selected_orbital, *point)
            )
        )
        hit = None if orbital_handle else stacked_hit(self.molecule, point, self.selection_mode)
        if hit is not None and (
            hit[0] not in ("orbital", "atom", "bond")
            or hit in self.selected_objects and (
                len(self.selected_objects) > 1
                or self.molecule.selected_atoms or self.selected_bonds
            )
        ):
            if hit not in self.selected_objects:
                if _gesture.get_current_event_state() & (
                    Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK
                ):
                    return
                self.molecule.select_atoms(set())
                self.selected_bond = None
                self.selected_bonds.clear()
                set_selected_objects(self, {hit})
            selected = self.molecule.selected_atoms.copy()
            for bond_index in self.selected_bonds:
                bond = self.molecule.bonds[bond_index]
                selected.update((bond.first, bond.second))
            self.drag_origin = point
            self.drag_atom_positions = {
                index: (self.molecule.atoms[index].x, self.molecule.atoms[index].y)
                for index in selected
            }
            self.drag_objects = self.selected_objects.copy()
            self.drag_state = self.molecule.snapshot()
            self._update_ui()
            return
        orbital_index = (
            self.selected_orbital if orbital_handle
            else hit[1] if hit is not None and hit[0] == "orbital" else None
        )
        if orbital_index is None and hit is None:
            orbital_index = self.molecule.nearest_orbital_rotation_handle(*point)
        if orbital_index is not None:
            if (
                ("orbital", orbital_index) not in self.selected_objects
                and _gesture.get_current_event_state() & (
                    Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK
                )
            ):
                return
            self.molecule.select_atoms(set())
            self.selected_bond = None
            self.selected_bonds.clear()
            set_selected_objects(self, {("orbital", orbital_index)})
            orbital = self.molecule.orbitals[orbital_index]
            self.drag_orbital = orbital_index
            if self.molecule.orbital_rotation_handle(orbital_index, *point):
                self.drag_orbital_mode = "rotate"
            elif self.molecule.orbital_resize_handle(orbital_index, *point):
                self.drag_orbital_mode = "resize"
            else:
                self.drag_orbital_mode = "move"
            self.drag_orbital_geometry = (
                orbital.x,
                orbital.y,
                orbital.width,
                orbital.height,
                orbital.rotation,
            )
            self.drag_orbital_pointer = point
            self.drag_state = self.molecule.snapshot()
            self._update_ui()
            return
        self.selected_orbital = None
        annotation = (
            (hit[1], hit[0])
            if hit is not None and hit[0] in ("charge", "lone_pairs", "radical_electrons")
            else None
        )
        if annotation is not None:
            self.molecule.select_atoms({annotation[0]}, annotation[0])
            self.drag_annotation = annotation
            self.drag_annotation_pair = None
            if annotation[1] == "lone_pairs":
                bounds = lone_pair_label_bounds(self.molecule, annotation[0])
                self.drag_annotation_pair = (
                    self.molecule.nearest_lone_pair(annotation[0], *point), bounds[-2:])
            self.drag_annotation_position = annotation_point(self.molecule, *annotation, point)
            self.drag_state = self.molecule.snapshot()
            self._update_ui()
            return
        index = hit[1] if hit is not None and hit[0] == "atom" else None
        bond_index = hit[1] if hit is not None and hit[0] == "bond" else None
        if bond_index is not None and bond_index in self.selected_bonds:
            selected = self.molecule.selected_atoms.copy()
            for selected_bond in self.selected_bonds:
                bond = self.molecule.bonds[selected_bond]
                selected.update((bond.first, bond.second))
            self.drag_origin = point
            self.drag_atom_positions = {
                i: (self.molecule.atoms[i].x, self.molecule.atoms[i].y)
                for i in selected
            }
            self.drag_objects = self.selected_objects.copy()
            self.drag_state = self.molecule.snapshot()
            self._update_ui()
            return
        if self.selection_mode == "bond":
            return
        if index is not None:
            modifiers = _gesture.get_current_event_state()
            extend = bool(
                modifiers
                & (Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK)
            )
            if index not in self.molecule.selected_atoms:
                if extend:
                    return
                set_selected_objects(self, set())
                self.selected_bond = None
                self.selected_bonds.clear()
                self.molecule.select_atoms({index}, index)
            self.drag_origin = point
            selected = self.molecule.selected_atoms.copy()
            for selected_bond in self.selected_bonds:
                bond = self.molecule.bonds[selected_bond]
                selected.update((bond.first, bond.second))
            self.drag_atom_positions = {
                i: (self.molecule.atoms[i].x, self.molecule.atoms[i].y)
                for i in selected
            }
            self.drag_objects = self.selected_objects.copy()
            self.drag_state = self.molecule.snapshot()
            self._update_ui()
        elif self.selection_mode in ("rectangle", "freeform"):
            self.drag_origin = None
            self.drag_state = None
            # Ctrl/Shift box or lasso adds to the existing selection.
            self.selection_extend = bool(_gesture.get_current_event_state() & (
                Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK
            ))
            self.selection_origin = point
            self.selection_current = point
            self.selection_points = [point]

    def _drag_update(self, _gesture, offset_x: float, offset_y: float) -> None:
        if (lone_pair := getattr(self, "lone_pair_drag", None)) is not None:
            MoleculeWindow._rotate_new_lone_pair(self, lone_pair, offset_x, offset_y)
            return
        if (rotation := self.rotation_3d_drag) is not None and self.drag_state is not None:
            dx, dy = offset_x - rotation.offset[0], offset_y - rotation.offset[1]
            rotation.offset = (offset_x, offset_y)
            shift = _gesture.get_current_event_state() & Gdk.ModifierType.SHIFT_MASK
            if not shift:
                rotation.horizontal = None
            self.rotation_3d_error = None
            if shift and (dx or dy) and rotation.horizontal is None:
                rotation.horizontal = abs(dx) >= abs(dy)
            if rotation.horizontal is not None:
                if rotation.horizontal:
                    dy = 0
                else:
                    dx = 0
            angle_x = math.radians(dy * ROTATION_DEGREES_PER_PIXEL)
            angle_y = math.radians(dx * ROTATION_DEGREES_PER_PIXEL)
            if shift and rotation.attachment is not None:
                try:
                    self.molecule.rotate_atoms_about_bond(
                        rotation.atoms, *rotation.attachment, angle_y or angle_x
                    )
                except ValueError as error:
                    self.rotation_3d_error = str(error)
                    self.status_text.set_text(self.rotation_3d_error)
                    return
            else:
                self.molecule.tumble_atoms(rotation.atoms, angle_x, angle_y)
            if dx or dy:
                self.canvas.queue_draw()
            return
        if self.rotation_drag is not None and self.drag_state is not None:
            selected, pivot, start, reference, candidates = self.rotation_drag
            current = (start[0] + offset_x / self.zoom, start[1] + offset_y / self.zoom)
            if math.dist(current, pivot) < 1e-6:
                return
            angle = math.atan2(current[1] - pivot[1], current[0] - pivot[0]) - math.atan2(
                start[1] - pivot[1], start[0] - pivot[0]
            )
            if (
                math.hypot(offset_x, offset_y) > 1e-6
                and _gesture.get_current_event_state() & Gdk.ModifierType.CONTROL_MASK
            ):
                target = reference + angle
                if candidates:
                    target = min(
                        candidates,
                        key=lambda candidate: abs(
                            (candidate - target + math.pi) % math.tau - math.pi
                        ),
                    )
                else:
                    target = round(target / (math.pi / 6)) * (math.pi / 6)
                angle = target - reference
            self.rotation_drag_angle = angle
            original = Molecule()
            original._restore(self.drag_state)
            self.molecule.transform_selection(
                original, selected, self.drag_objects, pivot, angle, (0, 0)
            )
            self.canvas.queue_draw()
            return
        if self.arrow_origin is not None:
            dx, dy = offset_x / self.zoom, offset_y / self.zoom
            if _gesture.get_current_event_state() & Gdk.ModifierType.SHIFT_MASK:
                directions = (
                    (1, 0), (1, 1), (0, 1), (-1, 1),
                    (-1, 0), (-1, -1), (0, -1), (1, -1),
                )
                direction = directions[round(math.atan2(dy, dx) / (math.pi / 4)) % 8]
                scale = math.hypot(dx, dy) / math.hypot(*direction)
                dx, dy = direction[0] * scale, direction[1] * scale
            self.arrow_preview = (
                self.arrow_origin[0] + dx,
                self.arrow_origin[1] + dy,
            )
            self.canvas.queue_draw()
            return
        if self.bond_drag_origin is not None:
            target = (
                self.bond_drag_origin[0] + offset_x / self.zoom,
                self.bond_drag_origin[1] + offset_y / self.zoom,
            )
            start_atom = self.molecule.nearest_atom(*self.bond_drag_origin)
            end_atom = self.molecule.nearest_atom(*target)
            if end_atom is not None and end_atom != start_atom:
                atom = self.molecule.atoms[end_atom]
                self.bond_drag_preview = (atom.x, atom.y)
            else:
                self.bond_drag_preview = self._bond_endpoint(
                    start_atom, self.bond_drag_origin, target
                )
            self.canvas.queue_draw()
            return
        if self.text_box_origin is not None:
            self.text_box_preview = (
                self.text_box_origin[0] + offset_x / self.zoom,
                self.text_box_origin[1] + offset_y / self.zoom,
            )
            self.canvas.queue_draw()
            return
        if self.shape_origin is not None:
            self.shape_preview = self._shape_drag_end_point(_gesture, offset_x, offset_y)
            self.canvas.queue_draw()
            return
        if self.pen_points:
            point = (
                self.pen_points[0][0] + offset_x / self.zoom,
                self.pen_points[0][1] + offset_y / self.zoom,
            )
            if math.hypot(
                point[0] - self.pen_points[-1][0],
                point[1] - self.pen_points[-1][1],
            ) >= 2.5:
                self.pen_points.append(point)
            self.pen_preview = point
            self.canvas.queue_draw()
            return
        if self.selection_origin is not None:
            point = (
                self.selection_origin[0] + offset_x / self.zoom,
                self.selection_origin[1] + offset_y / self.zoom,
            )
            self.selection_current = point
            selection_mode = (getattr(self, "rotation_selection_mode", "rectangle")
                              if self.tool == "rotate-3d" else self.selection_mode)
            if selection_mode == "freeform":
                if math.hypot(
                    point[0] - self.selection_points[-1][0],
                    point[1] - self.selection_points[-1][1],
                ) >= 4:
                    self.selection_points.append(point)
            self.canvas.queue_draw()
            return
        if (
            self.drag_annotation is not None
            and self.drag_annotation_position is not None
        ):
            index, kind = self.drag_annotation
            x = self.drag_annotation_position[0] + offset_x / self.zoom
            y = self.drag_annotation_position[1] + offset_y / self.zoom
            if (dragged_pair := getattr(self, "drag_annotation_pair", None)) is not None:
                pair, (anchor_x, anchor_y) = dragged_pair
                atom = self.molecule.atoms[index]
                dx, dy = x - atom.x, y - atom.y
                # Keep the dots tangential to the element letter while dragging.
                direction = math.degrees(math.atan2(dy - anchor_y, dx - anchor_x))
                self.molecule.set_lone_pair_offset(
                    index, pair, (dx, dy, direction), commit=False)
            else:
                self.molecule.set_atom_annotation_position(index, kind, x, y, commit=False)
            self.canvas.queue_draw()
            return
        if (
            self.drag_orbital is not None
            and self.drag_orbital_geometry is not None
            and self.drag_orbital_pointer is not None
        ):
            x, y, width, height, rotation = self.drag_orbital_geometry
            if self.drag_orbital_mode == "resize":
                angle = math.radians(rotation)
                local_dx = (
                    offset_x * math.cos(angle) + offset_y * math.sin(angle)
                ) / self.zoom
                local_dy = (
                    -offset_x * math.sin(angle) + offset_y * math.cos(angle)
                ) / self.zoom
                # The handle sits on the drawn outline, so convert its motion into a
                # box-size change that keeps the opposite corner of the outline fixed.
                kind = self.molecule.orbitals[self.drag_orbital].kind
                fx, fy = ORBITAL_EXTENT_FRACTIONS.get(kind, (1.0, 1.0))
                if kind in SQUARE_ORBITAL_KINDS:
                    width = height = min(width, height)
                    size_change = (local_dx + local_dy) / 2
                    new_width = new_height = max(16.0, width + size_change / fx)
                else:
                    new_width = max(16.0, width + local_dx / fx)
                    new_height = max(16.0, height + local_dy / fy)
                shift_x = (new_width - width) * fx / 2
                shift_y = (new_height - height) * fy / 2
                x += shift_x * math.cos(angle) - shift_y * math.sin(angle)
                y += shift_x * math.sin(angle) + shift_y * math.cos(angle)
                width, height = new_width, new_height
            elif self.drag_orbital_mode == "rotate":
                start_x, start_y = self.drag_orbital_pointer
                start_angle = math.atan2(start_y - y, start_x - x)
                current_angle = math.atan2(
                    start_y + offset_y / self.zoom - y,
                    start_x + offset_x / self.zoom - x,
                )
                rotation += math.degrees(current_angle - start_angle)
                rotation = (rotation + 180) % 360 - 180
            else:
                x += offset_x / self.zoom
                y += offset_y / self.zoom
            self.molecule.set_orbital_geometry(
                self.drag_orbital,
                x,
                y,
                width,
                height,
                commit=False,
                rotation=rotation,
            )
            self.canvas.queue_draw()
            return
        if self.drag_origin is None:
            return
        original = Molecule()
        original._restore(self.drag_state)
        delta = (offset_x / self.zoom, offset_y / self.zoom)
        if _gesture.get_current_event_state() & Gdk.ModifierType.SHIFT_MASK:
            delta = self._bond_length_locked_offset(original, delta)
        self.molecule.transform_selection(
            original, set(self.drag_atom_positions), self.drag_objects, (0, 0), 0,
            delta,
        )
        self.canvas.queue_draw()

    def _bond_length_locked_offset(
        self, original: Molecule, delta: tuple[float, float]
    ) -> tuple[float, float]:
        # Only a lone selected atom with exactly one bond keeps its bond length.
        if (
            len(self.drag_atom_positions) != 1
            or self.drag_objects
            or self.selected_bonds
        ):
            return delta
        index = next(iter(self.drag_atom_positions))
        neighbors = {
            bond.second if bond.first == index else bond.first
            for bond in original.bonds
            if index in (bond.first, bond.second)
        }
        if len(neighbors) != 1:
            return delta
        anchor = original.atoms[neighbors.pop()]
        start_x, start_y = self.drag_atom_positions[index]
        length = math.dist((start_x, start_y), (anchor.x, anchor.y))
        target_x = start_x + delta[0] - anchor.x
        target_y = start_y + delta[1] - anchor.y
        distance = math.hypot(target_x, target_y)
        if length < 1e-6 or distance < 1e-6:
            return delta
        scale = length / distance
        return (
            anchor.x + target_x * scale - start_x,
            anchor.y + target_y * scale - start_y,
        )

    def _rotate_new_lone_pair(
        self, drag: tuple[int, int, tuple[float, float], list[int]], offset_x: float, offset_y: float,
    ) -> bool:
        """Swing a just-placed lone pair around its atom toward the pointer."""
        index, pair, origin, hydrogens = drag
        if (index >= len(self.molecule.atoms)
                or pair >= self.molecule.atoms[index].lone_pairs
                or math.hypot(offset_x, offset_y) < 3):
            return False
        atom = self.molecule.atoms[index]
        bounds = lone_pair_label_bounds(self.molecule, index, hydrogens)
        center_x, center_y = atom.x + bounds[-2], atom.y + bounds[-1]
        x, y = origin[0] + offset_x / self.zoom, origin[1] + offset_y / self.zoom
        if math.hypot(x - center_x, y - center_y) < 1e-6:
            return False
        angle = math.atan2(y - center_y, x - center_x)
        entry = self.molecule.lone_pair_offset_at(index, angle, bounds)
        self.molecule.set_lone_pair_offset(index, pair, entry, commit=False)
        self.canvas.queue_draw()
        return True

    def _drag_end(self, _gesture, _offset_x: float, _offset_y: float) -> None:
        if (lone_pair := getattr(self, "lone_pair_drag", None)) is not None:
            self.lone_pair_drag = None
            if MoleculeWindow._rotate_new_lone_pair(self, lone_pair, _offset_x, _offset_y):
                # The click and the rotation form a single undo step.
                self.molecule.amend_commit()
                self._update_ui()
                self.status_text.set_text("Placed lone pair")
            return
        if self.rotation_3d_drag is not None:
            self._drag_update(_gesture, _offset_x, _offset_y)
            if self.drag_state is not None:
                self.molecule.commit(self.drag_state)
            self.rotation_3d_drag = None
            self.drag_state = None
            self._update_ui()
            if self.rotation_3d_error is not None:
                self.status_text.set_text(self.rotation_3d_error)
            return
        if self.tool == "rotate-3d" and self.selection_origin is not None:
            mode = getattr(self, "rotation_selection_mode", "rectangle")
            x1, y1 = self.selection_origin
            x2, y2 = x1 + _offset_x / self.zoom, y1 + _offset_y / self.zoom
            if math.hypot(_offset_x, _offset_y) >= 4 or (
                mode == "freeform" and len(self.selection_points) >= 3
            ):
                if mode == "freeform":
                    self.selection_points.append((x2, y2))
                    atoms = {
                        index for index, atom in enumerate(self.molecule.atoms)
                        if len(self.selection_points) >= 3
                        and point_in_polygon(atom.x, atom.y, self.selection_points)
                    }
                else:
                    atoms = {
                        index for index, atom in enumerate(self.molecule.atoms)
                        if min(x1, x2) <= atom.x <= max(x1, x2)
                        and min(y1, y2) <= atom.y <= max(y1, y2)
                    }
                self.molecule.select_atoms(atoms)
                self.selected_bonds = {
                    index for index, bond in enumerate(self.molecule.bonds)
                    if bond.first in atoms and bond.second in atoms
                }
                self.selected_bond = (
                    next(iter(self.selected_bonds)) if len(self.selected_bonds) == 1
                    else None
                )
                set_selected_objects(self, set())
            self.selection_origin = None
            self.selection_current = None
            self.selection_points = []
            self._update_ui()
            return
        if self.rotation_drag is not None:
            self._drag_update(_gesture, _offset_x, _offset_y)
            if self.drag_state is not None:
                self.molecule.commit(self.drag_state)
            self.rotation_drag = None
            self.rotation_drag_angle = 0.0
            self.drag_state = None
            self.drag_objects = set()
            self._update_ui()
            return
        if self.text_box_origin is not None:
            origin = self.text_box_origin
            end = (origin[0] + _offset_x / self.zoom, origin[1] + _offset_y / self.zoom)
            self.text_box_origin = None
            self.text_box_preview = None
            self.canvas.queue_draw()
            width = abs(end[0] - origin[0])
            if width < 12 or abs(end[1] - origin[1]) < 8:
                # A plain click makes ordinary text that is not wrapped.
                self._show_text_dialog(origin)
            else:
                self._show_text_dialog(origin, box=(min(origin[0], end[0]),
                                                    min(origin[1], end[1]), width))
            return
        if self.shape_origin is not None:
            endpoint = self._shape_drag_end_point(_gesture, _offset_x, _offset_y)
            if self.tool == "shape":
                self.molecule.add_shape(
                    *self.shape_origin, *endpoint, self.active_color,
                    getattr(self, "shape_kind", "rectangle"), **self._shape_style(),
                )
            else:
                self.molecule.add_bracket(
                    *self.shape_origin, *endpoint, self.active_color,
                    getattr(self, "bracket_kind", "square-pair"),
                )
            self.shape_origin = None
            self.shape_preview = None
            self._update_ui()
            return
        if self.pen_points:
            endpoint = (
                self.pen_points[0][0] + _offset_x / self.zoom,
                self.pen_points[0][1] + _offset_y / self.zoom,
            )
            if math.hypot(
                endpoint[0] - self.pen_points[-1][0],
                endpoint[1] - self.pen_points[-1][1],
            ) >= 2.5:
                self.pen_points.append(endpoint)
            self.molecule.add_stroke(self.pen_points, self.active_color)
            self.pen_points = []
            self.pen_preview = None
            self._update_ui()
            return
        if self.arrow_origin is not None and self.arrow_preview is not None:
            self._drag_update(_gesture, _offset_x, _offset_y)
            self.molecule.add_arrow(
                *self.arrow_origin,
                *self.arrow_preview,
                self.arrow_type,
                self.arrow_curvature if self.arrow_type == "curved" else 0.4,
            )
            self.arrow_origin = None
            self.arrow_preview = None
            self._update_ui()
            return
        if self.bond_drag_origin is not None:
            endpoint = (
                self.bond_drag_origin[0] + _offset_x / self.zoom,
                self.bond_drag_origin[1] + _offset_y / self.zoom,
            )
            distance = math.hypot(
                endpoint[0] - self.bond_drag_origin[0],
                endpoint[1] - self.bond_drag_origin[1],
            )
            click_mode = getattr(self, "click_bond_placement", False)
            if (math.hypot(_offset_x, _offset_y) if click_mode else distance) >= 4:
                drew_bond = False
                first = self.molecule.nearest_atom(*self.bond_drag_origin)
                second = self.molecule.nearest_atom(*endpoint)
                if first is None:
                    first = self.molecule.add_atom(
                        "C", *self.bond_drag_origin, self.active_color
                    )
                    self.molecule.clear_selection()
                if second is None:
                    endpoint = self._bond_endpoint(
                        first, self.bond_drag_origin, endpoint
                    )
                    self.bond_start = self.molecule.add_atom_and_bond(
                        first,
                        "C",
                        *endpoint,
                        self.bond_order,
                        self.active_color,
                        self.bond_stereo,
                        self.bond_partial,
                    )
                    drew_bond = True
                elif second != first:
                    self._draw_bond_between(first, second)
                    drew_bond = True
                if drew_bond:
                    self.bond_start = None
                    self.molecule.clear_selection()
            elif click_mode:
                try:
                    self.molecule.add_click_bond(
                        *self.bond_drag_origin, self.bond_order, self.active_color,
                        self.bond_stereo, self.bond_partial,
                    )
                except ValueError as error:
                    self.bond_drag_origin = None
                    self.bond_drag_preview = None
                    self._update_ui()
                    self.status_text.set_text(str(error))
                    return
            self.bond_drag_origin = None
            self.bond_drag_preview = None
            self._update_ui()
            return
        if self.selection_origin is not None:
            end = (
                self.selection_origin[0] + _offset_x / self.zoom,
                self.selection_origin[1] + _offset_y / self.zoom,
            )
            distance = math.hypot(
                end[0] - self.selection_origin[0],
                end[1] - self.selection_origin[1],
            )
            has_selection_gesture = distance >= 4 or (
                self.selection_mode == "freeform" and len(self.selection_points) >= 3
            )
            extend = getattr(self, "selection_extend", False)
            self.selection_extend = False
            if has_selection_gesture:
                previous_atoms = self.molecule.selected_atoms.copy() if extend else set()
                previous_bonds = self.selected_bonds.copy() if extend else set()
                previous_objects = self.selected_objects.copy() if extend else set()
                self.selection_current = end
                if self.selection_mode == "freeform" and (
                    not self.selection_points
                    or self.selection_points[-1] != end
                ):
                    self.selection_points.append(end)
                if self.selection_mode == "rectangle":
                    x1, y1 = self.selection_origin
                    x2, y2 = end
                    selected = {
                        index
                        for index, atom in enumerate(self.molecule.atoms)
                        if min(x1, x2) <= atom.x <= max(x1, x2)
                        and min(y1, y2) <= atom.y <= max(y1, y2)
                    }
                else:
                    selected = {
                        index
                        for index, atom in enumerate(self.molecule.atoms)
                        if len(self.selection_points) >= 3
                        and point_in_polygon(atom.x, atom.y, self.selection_points)
                    }
                self.molecule.select_atoms(selected)
                if self.selection_mode == "rectangle":
                    x1, y1 = self.selection_origin
                    x2, y2 = end
                    midpoint_inside = lambda x, y: (
                        min(x1, x2) <= x <= max(x1, x2)
                        and min(y1, y2) <= y <= max(y1, y2)
                    )
                else:
                    midpoint_inside = lambda x, y: (
                        len(self.selection_points) >= 3
                        and point_in_polygon(x, y, self.selection_points)
                    )
                self.selected_bonds = {
                    bond_index
                    for bond_index, bond in enumerate(self.molecule.bonds)
                    if (
                        bond.first in selected
                        and bond.second in selected
                    )
                    or midpoint_inside(
                        (
                            self.molecule.atoms[bond.first].x
                            + self.molecule.atoms[bond.second].x
                        )
                        / 2,
                        (
                            self.molecule.atoms[bond.first].y
                            + self.molecule.atoms[bond.second].y
                        )
                        / 2,
                    )
                }
                self.selected_bond = (
                    min(self.selected_bonds) if len(self.selected_bonds) == 1 else None
                )
                objects = set()
                for kind, collection in (
                    ("text", self.molecule.texts),
                    ("arrow", self.molecule.arrows),
                    ("bracket", self.molecule.brackets),
                    ("stroke", self.molecule.strokes),
                    ("orbital", self.molecule.orbitals),
                ):
                    for index in range(len(collection)):
                        points = self.molecule.object_points(kind, index)
                        center_x = (min(p[0] for p in points) + max(p[0] for p in points)) / 2
                        center_y = (min(p[1] for p in points) + max(p[1] for p in points)) / 2
                        if midpoint_inside(center_x, center_y):
                            objects.add((kind, index))
                for index, atom in enumerate(self.molecule.atoms):
                    if index in selected:
                        continue
                    for kind, present in (
                        ("charge", atom.formal_charge),
                        ("radical_electrons", atom.radical_electrons),
                    ):
                        if present and midpoint_inside(
                            *self.molecule.atom_annotation_position(index, kind)
                        ):
                            objects.add((kind, index))
                    if atom.lone_pairs and any(
                        midpoint_inside(x, y)
                        for x, y, _ in self.molecule.lone_pair_positions(index)
                    ):
                        objects.add(("lone_pairs", index))
                if extend:
                    selected |= previous_atoms
                    self.molecule.select_atoms(selected)
                    self.selected_bonds |= previous_bonds | {
                        bond_index for bond_index, bond in enumerate(self.molecule.bonds)
                        if bond.first in selected and bond.second in selected
                    }
                    self.selected_bond = (
                        min(self.selected_bonds) if len(self.selected_bonds) == 1 else None
                    )
                    objects |= previous_objects
                set_selected_objects(self, objects)
            self.selection_origin = None
            self.selection_current = None
            self.selection_points = []
            self._update_ui()
            return
        if self.drag_state is not None:
            if (
                self.drag_origin is not None or self.drag_orbital is not None
                or self.drag_annotation is not None
            ):
                self._drag_update(_gesture, _offset_x, _offset_y)
            self.molecule.commit(self.drag_state)
        self.drag_state = None
        self.drag_origin = None
        self.drag_atom_positions = {}
        self.drag_objects = set()
        self.drag_annotation = None
        self.drag_annotation_position = None
        self.drag_annotation_pair = None
        self.drag_orbital = None
        self.drag_orbital_mode = None
        self.drag_orbital_geometry = None
        self.drag_orbital_pointer = None
        self._update_ui()

    def _build_ring_preview(
        self, point: tuple[float, float]
    ) -> tuple[Molecule, set[int], set[int], set[int]] | None:
        preview = Molecule()
        preview.default_vertex_dots = self.molecule.default_vertex_dots
        if self.ring_template == "cp-metal-fragment":
            if (
                self.molecule.nearest_atom(*point) is not None
                or self.molecule.nearest_bond(*point) is not None
            ):
                return None
            preview.add_cp_metal_fragment(
                *point,
                metal=self.cp_metal,
                color="black",
            )
            return (
                preview,
                set(range(len(preview.atoms))),
                set(range(len(preview.bonds))),
                set(range(len(preview.aromatic_cycles))),
            )

        bond_index = self.molecule.nearest_bond(*point)
        atom_index = self.molecule.nearest_atom(*point, radius=12.0)
        initial_atom_count = 0
        initial_bond_count = 0
        initial_cycle_count = 0
        if bond_index is not None and atom_index is None:
            bond = self.molecule.bonds[bond_index]
            if bond.order == 3:
                return None
            preview._restore(self.molecule.snapshot())
            initial_atom_count = len(preview.atoms)
            initial_bond_count = len(preview.bonds)
            initial_cycle_count = len(preview.aromatic_cycles)
            try:
                preview.add_ring_fused_to_bond(
                    bond_index,
                    self.ring_template,
                    "black",
                    self._fusion_preview_side_point(bond_index, point),
                )
            except ValueError:
                return None
            bond_indices = set(range(initial_bond_count, len(preview.bonds)))
            bond_indices.add(bond_index)
        elif atom_index is not None:
            preview._restore(self.molecule.snapshot())
            initial_atom_count = len(preview.atoms)
            initial_bond_count = len(preview.bonds)
            initial_cycle_count = len(preview.aromatic_cycles)
            try:
                preview.add_ring_attached_to_atom(atom_index, self.ring_template, "black")
            except ValueError:
                return None
            bond_indices = set(range(initial_bond_count, len(preview.bonds)))
        else:
            preview.add_ring(*point, color="black", template=self.ring_template)
            return (
                preview,
                set(range(len(preview.atoms))),
                set(range(len(preview.bonds))),
                set(range(len(preview.aromatic_cycles))),
            )

        atom_indices = set(range(initial_atom_count, len(preview.atoms)))
        cycle_indices = set(range(initial_cycle_count, len(preview.aromatic_cycles)))
        return preview, atom_indices, bond_indices, cycle_indices

    def _build_benzene_preview(
        self, point: tuple[float, float]
    ) -> tuple[Molecule, set[int], set[int], set[int]] | None:
        preview = Molecule()
        preview.default_vertex_dots = self.molecule.default_vertex_dots
        preview._restore(self.molecule.snapshot())
        initial_atom_count = len(preview.atoms)
        initial_bond_count = len(preview.bonds)
        initial_cycle_count = len(preview.aromatic_cycles)
        atom_index = self.molecule.nearest_atom(*point, radius=12.0)
        bond_index = self.molecule.nearest_bond(*point)
        try:
            if atom_index is not None:
                preview.add_ring_attached_to_atom(atom_index, "benzene")
            elif bond_index is not None:
                add_benzene_fused_to_bond(preview, bond_index, side_point=point)
            else:
                preview.add_ring(*point, template="benzene")
        except ValueError:
            return None
        bond_indices = set(range(initial_bond_count, len(preview.bonds)))
        if atom_index is None and bond_index is not None:
            bond_indices.add(bond_index)
        return (
            preview,
            set(range(initial_atom_count, len(preview.atoms))),
            bond_indices,
            set(range(initial_cycle_count, len(preview.aromatic_cycles))),
        )

    def _fusion_preview_side_point(
        self, bond_index: int, point: tuple[float, float]
    ) -> tuple[float, float]:
        bond = self.molecule.bonds[bond_index]
        first = self.molecule.atoms[bond.first]
        second = self.molecule.atoms[bond.second]
        dx, dy = second.x - first.x, second.y - first.y
        length = math.hypot(dx, dy)
        if length == 0:
            return point
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        side = dx * (point[1] - midpoint[1]) - dy * (point[0] - midpoint[0])
        if abs(side) > 1e-6:
            return point

        others = [
            atom
            for index, atom in enumerate(self.molecule.atoms)
            if index not in (bond.first, bond.second)
        ]
        if others:
            center_x = sum(atom.x for atom in others) / len(others)
            center_y = sum(atom.y for atom in others) / len(others)
            structure_side = dx * (center_y - midpoint[1]) - dy * (
                center_x - midpoint[0]
            )
            side = 1 if structure_side > 0 else -1
        else:
            side = 1
        return (
            midpoint[0] - dy / length * side,
            midpoint[1] + dx / length * side,
        )

    def _canvas_motion(self, _controller, x: float, y: float) -> None:
        point = self._point(x, y)
        self.last_canvas_point = point
        if getattr(self, "_pan_origin", None) is not None:
            self.canvas.set_cursor_from_name("grabbing")
            return
        if self.tool in ("ring", "benzene"):
            self.ring_preview = (
                self._build_ring_preview(point) if self.tool == "ring"
                else self._build_benzene_preview(point)
            )
            self.canvas.queue_draw()
        elif self.ring_preview is not None:
            self.ring_preview = None
            self.canvas.queue_draw()
        hit = (
            stacked_hit(self.molecule, point, self.selection_mode if self.tool == "select"
                        else "rectangle")
            if self.tool in ("select", "erase", "rotate-3d") else None
        )
        orbital = hit[1] if hit is not None and hit[0] == "orbital" else None
        rotation_handle = self.molecule.nearest_orbital_rotation_handle(*point)
        selection_geometry = (
            selection_rotation_geometry(
                self.molecule, self.selected_bonds, self.zoom, self._point(0, 0)[1],
                self.selected_objects,
            )
            if self.tool == "select" and self.selected_orbital is None
            else None
        )
        if selection_geometry is not None and math.dist(
            point, selection_geometry[3]
        ) <= 10 / self.zoom:
            self.canvas.set_cursor_from_name("crosshair")
        elif (self.tool == "select" and rotation_handle is not None
              and (hit is None or rotation_handle == self.selected_orbital)):
            self.canvas.set_cursor_from_name("crosshair")
        elif (
            self.tool == "select"
            and orbital is not None
            and self.molecule.orbital_resize_handle(orbital, *point)
        ):
            self.canvas.set_cursor_from_name("nwse-resize")
        elif self.tool == "rotate-3d":
            selected = hit is not None and (
                hit[0] == "atom" and hit[1] in self.molecule.selected_atoms
                or hit[0] == "bond" and hit[1] in self.selected_bonds
            )
            self.canvas.set_cursor_from_name("grab" if selected else "crosshair")
        elif self.tool in ("select", "erase") and hit is not None:
            self.canvas.set_cursor_from_name("pointer" if self.tool == "erase" else "grab")
        elif self.tool in (
            "bond",
            "charge",
            "ring",
            "benzene",
            "arrow",
            "bracket",
            "pen",
            "orbital",
        ):
            self.canvas.set_cursor_from_name("crosshair")
        elif self.tool == "text":
            self.canvas.set_cursor_from_name("text")
        else:
            self.canvas.set_cursor_from_name("default")

    def _canvas_leave(self, _controller) -> None:
        self.last_canvas_point = None
        if self.ring_preview is not None:
            self.ring_preview = None
            self.canvas.queue_draw()

    def _pan_begin(self, gesture, x: float, y: float) -> None:
        if self.canvas_primary_drag.is_active():
            gesture.set_state(Gtk.EventSequenceState.DENIED)
            return
        self._pan_origin = (self.pan_x, self.pan_y)
        self._pan_pointer = (x, y)
        self.canvas.grab_focus()
        self.canvas.set_cursor_from_name("grabbing")

    def _pan_update(self, _gesture, offset_x: float, offset_y: float) -> None:
        if self._pan_origin is None or self._pan_pointer is None:
            return
        self.pan_x = max(-10_000_000, min(10_000_000, self._pan_origin[0] + offset_x))
        self.pan_y = max(-10_000_000, min(10_000_000, self._pan_origin[1] + offset_y))
        self.last_canvas_point = self._point(
            self._pan_pointer[0] + offset_x, self._pan_pointer[1] + offset_y
        )
        self.canvas.queue_draw()

    def _pan_end(self, gesture, offset_x: float, offset_y: float) -> None:
        if self._pan_origin is None or self._pan_pointer is None:
            return
        pointer = (self._pan_pointer[0] + offset_x, self._pan_pointer[1] + offset_y)
        self._pan_update(gesture, offset_x, offset_y)
        self._pan_origin = None
        self._pan_pointer = None
        self._canvas_motion(None, *pointer)

    def _pan_cancel(self, _gesture, _sequence) -> None:
        self._pan_origin = None
        self._pan_pointer = None
        self.canvas.set_cursor_from_name("default")

    def _cancel_3d_rotation(self) -> None:
        if self.rotation_3d_drag is not None and self.drag_state is not None:
            self.molecule._restore(self.drag_state)
        self.rotation_3d_drag = None
        self.rotation_3d_error = None
        self.drag_state = None
        self.selection_origin = None
        self.selection_current = None
        self.selection_points = []

    def _tool_toggled(self, button: Gtk.ToggleButton, tool: str) -> None:
        if getattr(self, "_restoring_session", False) or not button.get_active():
            return
        if self.tool == "rotate-3d":
            self._cancel_3d_rotation()
        if self.atom_label_buffer:
            self._commit_typed_atom_label()
        if self.atom_label_popover is not None:
            self.atom_label_popover.popdown()
        if tool.startswith("ring:"):
            self.ring_template = tool[5:]
            tool = "ring"
        previous_tool = self.tool
        self.tool = tool
        if tool == "select" and previous_tool != "select":
            self._select_last_drawn()
        if tool == "rotate-3d":
            self.selection_origin = None
            self.selection_current = None
            self.selection_points = []
            self.molecule.select_atoms(set())
            self.selected_bond = None
            self.selected_bonds.clear()
            set_selected_objects(self, set())
        self.ring_preview = None
        if self.last_canvas_point is not None:
            if tool == "ring":
                self.ring_preview = self._build_ring_preview(self.last_canvas_point)
            elif tool == "benzene":
                self.ring_preview = self._build_benzene_preview(self.last_canvas_point)
        self.bond_start = None
        self.bond_drag_origin = None
        self.bond_drag_preview = None
        self.shape_origin = None
        self.shape_preview = None
        self.pen_points = []
        self.pen_preview = None
        self.text_box_origin = None
        self.text_box_preview = None
        self._update_ui()
        if tool == "text" and len(self.molecule.selected_atoms) == 1:
            self._show_atom_label_editor(self.molecule.selected)

    def _select_all(self) -> None:
        """Select every atom, bond and annotation, switching to the Select tool."""
        buttons = getattr(self, "tool_buttons", None)
        if self.tool != "select" and buttons is not None:
            buttons["select"].set_active(True)
        molecule = self.molecule
        objects = {(kind, index)
                   for kind, items in (("text", molecule.texts), ("arrow", molecule.arrows),
                                       ("orbital", molecule.orbitals),
                                       ("bracket", molecule.brackets),
                                       ("stroke", molecule.strokes))
                   for index in range(len(items))}
        molecule.select_atoms(set(range(len(molecule.atoms))))
        self.selected_bonds = set(range(len(molecule.bonds)))
        self.selected_bond = None
        set_selected_objects(self, objects)
        self._update_ui()
        count = len(molecule.atoms) + len(molecule.bonds) + len(objects)
        self.status_text.set_text(f"Selected all ({count} items)" if count
                                  else "The sketchpad is empty")

    def _select_last_drawn(self) -> bool:
        """Select the atoms, bonds or annotations created by the most recent drawing edit."""
        last = self.molecule.last_drawn_selection()
        if last is None:
            return False
        atoms, bonds, objects = last
        self.molecule.select_atoms(atoms)
        self.selected_bonds = bonds
        self.selected_bond = next(iter(bonds)) if len(bonds) == 1 else None
        set_selected_objects(self, objects)
        return True

    def _apply_element(self, symbol: str, selected: int | None) -> None:
        self.element = symbol
        targets = self.molecule.selected_atoms.copy()
        if selected is not None and selected not in targets:
            targets = {selected}
        if targets:
            self.molecule.set_symbols(targets, symbol)
        self._update_ui()

    def _queue_typed_atom_label(self, character: str) -> None:
        candidate = (
            self.atom_label_buffer + character
            if self.atom_label_buffer
            else character.upper()
        )
        normalized = candidate.capitalize()
        if self.atom_label_buffer and normalized not in ELEMENT_SYMBOLS:
            self._cancel_typed_atom_label()
            self.status_text.set_text(f"Unknown element: {normalized}")
            return
        self.atom_label_buffer = normalized
        if normalized in ELEMENT_SYMBOLS and len(normalized) == 2:
            self._commit_typed_atom_label()
            return
        if self.atom_label_timeout:
            GLib.source_remove(self.atom_label_timeout)
        self.atom_label_timeout = GLib.timeout_add(
            650, self._typed_atom_label_timeout
        )
        self.status_text.set_text(f"Element {normalized}… · Enter to apply")

    def _typed_atom_label_timeout(self) -> bool:
        self.atom_label_timeout = 0
        return self._commit_typed_atom_label()

    def _commit_typed_atom_label(self) -> bool:
        if self.atom_label_timeout:
            GLib.source_remove(self.atom_label_timeout)
            self.atom_label_timeout = 0
        symbol = self.atom_label_buffer.capitalize()
        self.atom_label_buffer = ""
        if symbol not in ELEMENT_SYMBOLS:
            self.status_text.set_text(f"Unknown element: {symbol}")
            return GLib.SOURCE_REMOVE
        if len(self.molecule.selected_atoms) != 1:
            return GLib.SOURCE_REMOVE
        if symbol in FUNCTIONAL_GROUPS:
            self._show_atom_label_editor(self.molecule.selected, symbol)
            return GLib.SOURCE_REMOVE
        self._apply_element(symbol, self.molecule.selected)
        return GLib.SOURCE_REMOVE

    def _cancel_typed_atom_label(self) -> None:
        if self.atom_label_timeout:
            GLib.source_remove(self.atom_label_timeout)
            self.atom_label_timeout = 0
        self.atom_label_buffer = ""

    def _draw_custom_color_swatch(self, _area, context, width: int, height: int) -> None:
        set_source_color(context, self.custom_color)
        context.arc(width / 2, height / 2, min(width, height) * 0.34, 0, math.tau)
        context.fill()

    def _show_custom_color_dialog(self, *_args) -> None:
        dialog = Adw.Window(transient_for=self, modal=True, title="Custom CMYK color")
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for setter in (content.set_margin_top, content.set_margin_bottom,
                       content.set_margin_start, content.set_margin_end):
            setter(18)
        content.append(Gtk.Label(
            label="Choose a color or enter ink percentages (0–100). "
                  "The screen color is approximate.",
            wrap=True, xalign=0,
        ))
        color_controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=18)
        picker = Gtk.ColorChooserWidget.new()
        picker.set_property("use-alpha", False)
        picker.set_property("show-editor", True)
        rgba = Gdk.RGBA()
        rgba.parse(self.custom_color)
        picker.set_property("rgba", rgba)
        color_controls.append(picker)
        grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        grid.set_valign(Gtk.Align.START)
        entries = []
        for row, (label, value) in enumerate(zip(
            ("Cyan (%)", "Magenta (%)", "Yellow (%)", "Black (%)"), self.custom_cmyk
        )):
            grid.attach(Gtk.Label(label=label, xalign=0), 0, row, 1, 1)
            entry = Gtk.Entry()
            entry.set_input_purpose(Gtk.InputPurpose.NUMBER)
            entry.set_text(str(value).removesuffix(".0"))
            entry.set_width_chars(10)
            grid.attach(entry, 1, row, 1, 1)
            entries.append(entry)
        color_controls.append(grid)
        content.append(color_controls)
        preview_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        preview_row.set_hexpand(True)
        preview = Gtk.DrawingArea()
        preview.set_content_width(48)
        preview.set_content_height(24)
        preview_color = self.custom_color

        def draw_preview(_area, context, width, height) -> None:
            set_source_color(context, preview_color)
            context.rectangle(0, 0, width, height)
            context.fill()

        preview.set_draw_func(draw_preview)
        preview_row.append(preview)
        preview_label = Gtk.Label(label=f"Approximate RGB: {preview_color}", xalign=0)
        preview_row.append(preview_label)
        error = Gtk.Label(xalign=0, wrap=True)
        error.add_css_class("error")
        content.append(error)
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        footer.append(preview_row)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: dialog.close())
        buttons.append(cancel)
        apply = Gtk.Button(label="Apply")
        apply.add_css_class("suggested-action")

        def read_color() -> tuple[tuple[float, float, float, float], str]:
            values = [float(entry.get_text().strip().replace(",", ".")) for entry in entries]
            cmyk = (values[0], values[1], values[2], values[3])
            return cmyk, cmyk_to_rgb_hex(*cmyk)

        updating = False

        def update_preview(*_args, sync_picker=True) -> None:
            nonlocal preview_color, updating
            if updating:
                return
            try:
                _, preview_color = read_color()
            except ValueError:
                preview_label.set_text("Enter valid CMYK percentages")
                preview.set_visible(False)
                return
            error.set_text("")
            preview_label.set_text(f"Approximate RGB: {preview_color}")
            preview.set_visible(True)
            preview.queue_draw()
            if sync_picker:
                rgba = Gdk.RGBA()
                rgba.parse(preview_color)
                updating = True
                try:
                    picker.set_property("rgba", rgba)
                finally:
                    updating = False

        def picker_changed(*_args) -> None:
            nonlocal updating
            if updating:
                return
            rgba = picker.get_property("rgba")
            channels = tuple(round(channel * 255) for channel in (
                rgba.red, rgba.green, rgba.blue
            ))
            maximum = max(channels)
            inks = (
                tuple(100 * (maximum - channel) / maximum for channel in channels)
                if maximum else (0.0, 0.0, 0.0)
            )
            values = (*inks, 100 * (255 - maximum) / 255)
            updating = True
            try:
                for entry, value in zip(entries, values):
                    entry.set_text(f"{value:.6f}".rstrip("0").rstrip("."))
            finally:
                updating = False
            update_preview(sync_picker=False)

        for entry in entries:
            entry.connect("changed", update_preview)
        picker.connect("notify::rgba", picker_changed)

        def apply_color(*_args) -> None:
            try:
                values, color = read_color()
            except ValueError:
                error.set_text("Enter a number from 0 to 100 for each CMYK component.")
                return
            self.custom_cmyk = values
            self.custom_color = color
            self.custom_color_button.set_tooltip_text(f"Custom CMYK color ({color})")
            self.custom_color_preview.queue_draw()
            if self.custom_color_button.get_active():
                self._choose_color(self.custom_color_button, color)
            else:
                self.custom_color_button.set_active(True)
            dialog.close()

        apply.connect("clicked", apply_color)
        buttons.append(apply)
        footer.append(buttons)
        content.append(footer)
        dialog.set_content(content)
        dialog.present()

    def _choose_color(self, button: Gtk.ToggleButton, color: str) -> None:
        if getattr(self, "_restoring_session", False) or not button.get_active():
            return
        self.active_color = color
        if (
            self.selected_arrow is not None
            and 0 <= self.selected_arrow < len(self.molecule.arrows)
        ):
            self.molecule.set_arrow_color(self.selected_arrow, color)
            self._update_ui()
        elif self.molecule.selected_atoms or self.selected_bonds:
            self.molecule.set_molecular_color(
                self.molecule.selected_atoms, self.selected_bonds, color
            )
            self._update_ui()

    def _open_periodic_table(self, selected: int | None = None) -> None:
        window = Adw.Window(transient_for=self, modal=True, title="Periodic table")
        window.set_default_size(890, 470)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content.set_margin_top(18)
        content.set_margin_bottom(16)
        content.set_margin_start(18)
        content.set_margin_end(18)
        title = Gtk.Label(label="Choose an element")
        title.add_css_class("periodic-title")
        title.set_halign(Gtk.Align.START)
        content.append(title)

        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        grid = Gtk.Grid()
        grid.set_column_spacing(4)
        grid.set_row_spacing(4)
        grid.add_css_class("periodic-grid")
        for row_index, row in enumerate(PERIODIC_ROWS):
            for column, symbol in row:
                self._add_periodic_cell(grid, column, row_index, symbol, selected, window)
        for series_index, (series_name, symbols) in enumerate(PERIODIC_SERIES):
            row_index = 7 + series_index
            label = Gtk.Label(label=series_name)
            label.add_css_class("periodic-series-label")
            label.set_halign(Gtk.Align.START)
            grid.attach(label, 0, row_index, 3, 1)
            for offset, symbol in enumerate(symbols, start=3):
                self._add_periodic_cell(
                    grid, offset, row_index, symbol, selected, window
                )
        scroll.set_child(grid)
        content.append(scroll)

        close_button = Gtk.Button(label="Close")
        close_button.set_halign(Gtk.Align.END)
        close_button.connect("clicked", lambda *_: window.close())
        content.append(close_button)
        window.set_content(content)
        window.present()

    def _add_periodic_cell(
        self,
        grid: Gtk.Grid,
        column: int,
        row: int,
        symbol: str,
        selected: int | None,
        window: Adw.Window,
    ) -> None:
        number = ELEMENT_SYMBOLS.index(symbol) + 1
        button = Gtk.Button()
        button.add_css_class("periodic-element")
        button.add_css_class(self._element_category(symbol))
        button.set_tooltip_text(f"{number} · {symbol}")
        cell = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        atomic_number = Gtk.Label(label=str(number))
        atomic_number.add_css_class("periodic-number")
        symbol_label = Gtk.Label(label=symbol)
        symbol_label.add_css_class("periodic-symbol")
        cell.append(atomic_number)
        cell.append(symbol_label)
        button.set_child(cell)
        button.connect(
            "clicked",
            lambda _button: (
                self._apply_element(symbol, selected),
                window.close(),
            ),
        )
        grid.attach(button, column, row, 1, 1)

    @staticmethod
    def _element_category(symbol: str) -> str:
        if symbol in {"Li", "Na", "K", "Rb", "Cs", "Fr"}:
            return "alkali-metal"
        if symbol in {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}:
            return "alkaline-earth"
        if symbol in {"F", "Cl", "Br", "I", "At", "Ts"}:
            return "halogen"
        if symbol in {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "Og"}:
            return "noble-gas"
        if symbol in {"B", "Si", "Ge", "As", "Sb", "Te", "Po"}:
            return "metalloid"
        if symbol in {"C", "N", "O", "P", "S", "Se", "H"}:
            return "nonmetal"
        if symbol in {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
                      "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}:
            return "lanthanide"
        if symbol in {"Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
                      "Cf", "Es", "Fm", "Md", "No", "Lr"}:
            return "actinide"
        if symbol in {"Al", "Ga", "In", "Sn", "Tl", "Pb", "Bi", "Nh", "Fl",
                      "Mc", "Lv"}:
            return "post-transition"
        return "transition-metal"

    def _set_arrow_curvature(self, scale: Gtk.Scale) -> None:
        self.arrow_curvature = scale.get_value()
        self._update_arrow_tool_preview()
        if self.arrow_origin is not None:
            self.canvas.queue_draw()

    def _set_bond_stereo(self, dropdown, _property) -> None:
        if self._updating_bond_controls:
            return
        selected = dropdown.get_selected()
        styles = tuple(style for style, _label in BOND_STEREO_CHOICES)
        if selected < len(styles):
            self.bond_stereo = styles[selected]
            if self.bond_stereo != "plain" and (self.bond_order != 1 or self.bond_partial):
                self.bond_order = 1
                self.bond_partial = False
                self.bond_buttons[1].set_active(True)
            self._apply_selected_bond_style()
            self._update_bond_tool_preview()

    def _set_bond_order(self, button: Gtk.ToggleButton, kind: float) -> None:
        if button.get_active() and not self._updating_bond_controls:
            order = int(kind)
            self.bond_order = order
            self.bond_partial = kind != order
            if (order != 1 or self.bond_partial) and self.bond_stereo != "plain":
                self.bond_stereo = "plain"
                self.bond_stereo_dropdown.set_selected(0)
            self._apply_selected_bond_style()
            self._update_bond_tool_preview()

    def _set_standard_bond_placement(self, button: Gtk.CheckButton) -> None:
        self.standard_bond_placement = not button.get_active()
        self._update_bond_tool_preview()

    def _set_click_bond_placement(self, button: Gtk.CheckButton) -> None:
        if self._restoring_session:
            return
        self.click_bond_placement = button.get_active()
        self.bond_start = None
        self.bond_drag_origin = None
        self.bond_drag_preview = None
        self._update_ui()

    def _toggle_atom_selection(self, index: int) -> None:
        """Ctrl/Shift-click: add an atom (with bonds to selected atoms) or remove it."""
        selection = self.molecule.selected_atoms.copy()
        bonds = self.molecule.bonds
        if index in selection:
            selection.remove(index)
            self.selected_bonds = {
                bond_index for bond_index in self.selected_bonds
                if index not in (bonds[bond_index].first, bonds[bond_index].second)
            }
        else:
            selection.add(index)
            self.selected_bonds |= {
                bond_index for bond_index, bond in enumerate(bonds)
                if index in (bond.first, bond.second)
                and bond.first in selection and bond.second in selection
            }
        self.selected_bond = (
            min(self.selected_bonds) if len(self.selected_bonds) == 1 else None
        )
        self.molecule.select_atoms(selection, index if index in selection else None)

    def _select_bond(self, index: int, extend: bool = False) -> None:
        self.selected_orbital = None
        if extend and index in self.selected_bonds:
            self.selected_bonds.remove(index)
        elif extend:
            self.selected_bonds.add(index)
        else:
            self.selected_bonds = {index}
        self.selected_bond = index if index in self.selected_bonds else (
            min(self.selected_bonds) if self.selected_bonds else None
        )
        if not extend:
            self.molecule.select_atoms(set())
        self._sync_selected_bond_controls()

    def _sync_selected_bond_controls(self) -> None:
        if self.selected_bond is None:
            return
        bond = self.molecule.bonds[self.selected_bond]
        self.bond_order = bond.order
        self.bond_partial = bond.partial
        self.bond_stereo = bond.stereo
        self._updating_bond_controls = True
        try:
            self.bond_buttons[bond.order + 0.5 * bond.partial].set_active(True)
            self.bond_stereo_dropdown.set_selected(
                {"plain": 0, "wedge": 1, "hashed": 2, "wavy": 3}.get(bond.stereo, 0)
            )
        finally:
            self._updating_bond_controls = False
        self._update_bond_tool_preview()

    def _object_selection(self) -> tuple[set[int], set[tuple[str, int]]]:
        atoms = self.molecule.selected_atoms.copy()
        for index in self.selected_bonds:
            if 0 <= index < len(self.molecule.bonds):
                bond = self.molecule.bonds[index]
                atoms.update((bond.first, bond.second))
        objects = self.selected_objects.copy()
        if self.selected_orbital is not None:
            objects.add(("orbital", self.selected_orbital))
        if self.selected_arrow is not None:
            objects.add(("arrow", self.selected_arrow))
        return atoms, objects

    def _reorder_selection(self, *, front: bool) -> None:
        objects = self.selected_objects.copy()
        if self.selected_orbital is not None:
            objects.add(("orbital", self.selected_orbital))
        if self.selected_arrow is not None:
            objects.add(("arrow", self.selected_arrow))
        changed = self.molecule.reorder_selection(
            self.molecule.selected_atoms, self.selected_bonds, objects, front=front
        )
        self._update_ui()
        self.status_text.set_text(
            ("Selection brought to front" if front else "Selection sent to back")
            if changed else "Selection is already at that stacking position"
        )

    def _apply_object_transform(
        self, *, angle: float = 0, scale: float = 1, flip: str | None = None,
        scale_formatting: bool = False, invert: bool = False,
    ) -> bool:
        atoms, objects = self._object_selection()
        if not atoms and not objects:
            self.status_text.set_text("Select an object, atom or bond first")
            return False
        points = [(self.molecule.atoms[i].x, self.molecule.atoms[i].y) for i in atoms]
        for kind, index in objects:
            if index not in atoms or kind not in ("charge", "lone_pairs", "radical_electrons"):
                points.extend(self.molecule.object_points(kind, index))
        pivot = (
            (min(x for x, _ in points) + max(x for x, _ in points)) / 2,
            (min(y for _, y in points) + max(y for _, y in points)) / 2,
        )
        if invert:
            self.molecule.invert_selection(atoms, objects, pivot)
            self._sync_selected_bond_controls()
        elif angle:
            before = self.molecule.snapshot()
            source = Molecule()
            source._restore(before)
            self.molecule.transform_selection(
                source, atoms, objects, pivot, math.radians(angle), (0, 0)
            )
            self.molecule.commit(before)
        else:
            self.molecule.resize_or_flip_selection(
                atoms, objects, pivot, scale, flip, scale_formatting
            )
        self._update_ui()
        self.status_text.set_text("Selection inverted" if invert else "Selection transformed")
        return True

    def _show_object_transform_dialog(self, kind: str) -> None:
        dialog = Adw.Window(transient_for=self, modal=True)
        dialog.set_title("Scale selection" if kind == "scale" else "Rotate selection")
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for setter in (content.set_margin_top, content.set_margin_bottom,
                       content.set_margin_start, content.set_margin_end):
            setter(18)
        content.append(Gtk.Label(
            label="Size (% of current size)" if kind == "scale" else "Angle (degrees)",
            xalign=0,
        ))
        value = Gtk.SpinButton.new_with_range(1, 10000, 1) if kind == "scale" else (
            Gtk.SpinButton.new_with_range(0, 360, 1)
        )
        value.set_digits(2)
        value.set_numeric(True)
        value.set_value(100 if kind == "scale" else 90)
        content.append(value)
        direction = None
        if kind == "rotate":
            direction = Gtk.DropDown.new_from_strings(("Clockwise", "Counterclockwise"))
            content.append(direction)
        scale_formatting = None
        if kind == "scale":
            scale_formatting = Gtk.CheckButton(label="Also scale atom labels, marks and bond widths")
            scale_formatting.set_tooltip_text(
                "By default molecular labels and bond widths keep their formatting sizes."
            )
            content.append(scale_formatting)
        error = Gtk.Label(xalign=0, wrap=True)
        error.add_css_class("error")
        content.append(error)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: dialog.close())
        buttons.append(cancel)
        apply = Gtk.Button(label="Apply")
        apply.add_css_class("suggested-action")

        def apply_transform(*_args) -> None:
            value.update()
            try:
                if direction is None:
                    applied = self._apply_object_transform(
                        scale=value.get_value() / 100,
                        scale_formatting=scale_formatting.get_active(),
                    )
                else:
                    angle = value.get_value() * (1 if direction.get_selected() == 0 else -1)
                    applied = self._apply_object_transform(angle=angle)
            except ValueError as exc:
                error.set_text(str(exc))
                return
            if applied:
                dialog.close()
            else:
                error.set_text("Select an object, atom or bond first.")

        apply.connect("clicked", apply_transform)
        buttons.append(apply)
        content.append(buttons)
        dialog.set_content(content)
        dialog.present()

    def _apply_selected_bond_style(self) -> None:
        if self.selected_bond is None:
            return
        if self.selected_bond >= len(self.molecule.bonds):
            self.selected_bond = None
            return
        self.molecule.set_bond_properties(
            self.selected_bond, self.bond_order, self.bond_stereo, self.bond_partial
        )
        self._update_ui()

    def _atom_properties_changed(self, *_args) -> None:
        if self._updating_atom_properties or len(self.molecule.selected_atoms) != 1:
            return
        index = next(iter(self.molecule.selected_atoms))
        chirality_index = self.chirality_dropdown.get_selected()
        chirality = {0: None, 1: "R", 2: "S"}.get(chirality_index)
        added_pairs = self.lone_pairs_spin.get_value_as_int() > self.molecule.atoms[index].lone_pairs
        previous_radicals = self.molecule.atoms[index].radical_electrons
        previous_charge = self.molecule.atoms[index].formal_charge
        added_radicals = self.radical_spin.get_value_as_int() > previous_radicals
        self.molecule.set_atom_properties(
            index,
            self.charge_spin.get_value_as_int(),
            self.lone_pairs_spin.get_value_as_int(),
            self.radical_spin.get_value_as_int(),
            chirality,
        )
        if added_pairs:
            # Pin new pairs into open space using the exact drawn label size.
            self.molecule.fix_lone_pair_offsets(
                index, lone_pair_label_bounds(self.molecule, index, implicit_hydrogen_counts(self.molecule)))
            self.molecule.amend_commit()
        if added_radicals:
            MoleculeWindow._place_new_radical(self, index, previous_radicals)
        if self.molecule.atoms[index].formal_charge not in (0, previous_charge):
            MoleculeWindow._place_new_charge(self, index, previous_charge)
        self._update_ui()

    def _place_new_radical(self, index: int, previous: int) -> None:
        """Pin added radical electrons with the lone-pair rules, using the drawn label size.

        A new radical goes into the most open space; extra electrons keep its direction.
        """
        self.molecule.pin_radical(
            index, lone_pair_label_bounds(self.molecule, index, extra_pairs=0),
            keep_direction=previous > 0)
        self.molecule.amend_commit()

    def _place_new_charge(self, index: int, previous: int) -> None:
        """Pin a changed charge in open space near its atom, using the drawn label size.

        A new charge goes into the clearest spot; a changed one keeps its direction.
        """
        self.molecule.pin_charge(
            index, lone_pair_label_bounds(self.molecule, index, extra_pairs=0),
            keep_direction=previous != 0)
        self.molecule.amend_commit()

    OFFSCREEN_NOTE = ("placed outside the visible area; zoom out or scroll right"
                      " to see it")

    def _insert_input_structure(self, structure: Molecule) -> bool:
        """Add a structure in free visible space; return False if it went off-screen."""
        width, height = self.canvas.get_width(), self.canvas.get_height()
        left, top = self._point(0, 0)
        right, bottom = self._point(width, height)
        center = self._point(width / 2, height / 2)
        half_width = (
            max(atom.x for atom in structure.atoms)
            - min(atom.x for atom in structure.atoms)
        ) / 2
        half_height = (
            max(atom.y for atom in structure.atoms)
            - min(atom.y for atom in structure.atoms)
        ) / 2
        if self.molecule.atoms:
            candidates = (
                (max(a.x for a in self.molecule.atoms) + 60 + half_width, center[1]),
                (min(a.x for a in self.molecule.atoms) - 60 - half_width, center[1]),
                (center[0], max(a.y for a in self.molecule.atoms) + 60 + half_height),
                (center[0], min(a.y for a in self.molecule.atoms) - 60 - half_height),
            )
        else:
            candidates = (center,)
        center = next(
            (
                (x, y) for x, y in candidates
                if left + 20 <= x - half_width and x + half_width <= right - 20
                and top + 20 <= y - half_height and y + half_height <= bottom - 20
            ),
            None,
        )
        visible = center is not None
        if not visible:
            molecule = self.molecule
            xs = [atom.x for atom in molecule.atoms]
            xs += [text.x for text in molecule.texts] + [orbital.x for orbital in molecule.orbitals]
            xs += [x for item in (*molecule.arrows, *molecule.brackets) for x in (item.x1, item.x2)]
            xs += [x for stroke in molecule.strokes for x, _ in stroke.points]
            rightmost = max(xs, default=right)
            center = (max(rightmost, right) + 60 + half_width, (top + bottom) / 2)
        base = len(self.molecule.atoms)
        self.molecule.append_structure(structure, *center)
        self.bond_start = None
        self.ring_preview = None
        MoleculeWindow._select_pasted(self, set(range(base, len(self.molecule.atoms))), set())
        return visible

    def _select_pasted(self, atoms: set[int], objects: set[tuple[str, int]]) -> None:
        """Select newly pasted items with the Select tool so they can be moved at once."""
        buttons = getattr(self, "tool_buttons", None)
        if getattr(self, "tool", "select") != "select" and buttons is not None:
            buttons["select"].set_active(True)
        self.molecule.select_atoms(atoms)
        self.selected_bonds = {index for index, bond in enumerate(self.molecule.bonds)
                               if bond.first in atoms and bond.second in atoms}
        self.selected_bond = None
        set_selected_objects(self, objects)
        self._update_ui()

    def _show_help(self, *_args) -> None:
        window = getattr(self, "help_window", None)
        if window is not None:
            window.present()
            return
        window = Adw.Window(transient_for=self, title="JDRaw Help")
        window.set_default_size(720, 640)
        window.set_hide_on_close(True)
        layout = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        layout.append(Adw.HeaderBar())
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        content.add_css_class("help-content")
        for margin in ("top", "bottom", "start", "end"):
            getattr(content, f"set_margin_{margin}")(24)
        for title, entries in HELP_SECTIONS:
            heading = Gtk.Label(xalign=0)
            heading.set_markup(f"<span size='large' weight='bold'>{GLib.markup_escape_text(title)}</span>")
            heading.add_css_class("help-heading")
            heading.set_margin_top(10)
            content.append(heading)
            grid = Gtk.Grid(column_spacing=18, row_spacing=10)
            grid.set_margin_start(12)
            for row, (topic, description) in enumerate(entries):
                name = Gtk.Label(xalign=0, yalign=0, wrap=True)
                name.set_markup(f"<b>{GLib.markup_escape_text(topic)}</b>")
                name.set_size_request(150, -1)
                name.set_max_width_chars(18)
                name.add_css_class("help-topic")
                text = Gtk.Label(label=description, xalign=0, yalign=0, wrap=True)
                text.set_hexpand(True)
                text.set_max_width_chars(70)
                text.add_css_class("help-text")
                grid.attach(name, 0, row, 1, 1)
                grid.attach(text, 1, row, 1, 1)
            content.append(grid)
        scroller = Gtk.ScrolledWindow(vexpand=True)
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_child(content)
        layout.append(scroller)
        window.set_content(layout)
        self.help_window = window
        window.present()

    def _show_molecule_input(self, *_args) -> None:
        dialog = Adw.Window(transient_for=self, modal=True, title="Molecule input")
        dialog.set_default_size(540, 230)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content.set_margin_top(18)
        content.set_margin_bottom(18)
        content.set_margin_start(18)
        content.set_margin_end(18)
        input_type = Gtk.DropDown.new_from_strings(("SMILES", "IUPAC name"))
        content.append(input_type)
        entry = Gtk.Entry()
        entry.set_placeholder_text("Enter a SMILES string or chemical name")
        content.append(entry)
        error_label = Gtk.Label(xalign=0, wrap=True)
        error_label.add_css_class("error")
        content.append(error_label)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: dialog.close())
        buttons.append(cancel)
        add = Gtk.Button(label="Add to sketch")
        add.add_css_class("suggested-action")
        buttons.append(add)
        content.append(buttons)

        def finish(future) -> bool:
            if not dialog.get_visible():
                return False
            add.set_sensitive(True)
            entry.set_sensitive(True)
            input_type.set_sensitive(True)
            error = future.exception()
            if error is not None:
                prefix = "" if isinstance(error, ChemistryInputError) else "Input failed: "
                error_label.set_text(prefix + str(error))
                return False
            try:
                visible = self._insert_input_structure(future.result())
            except ChemistryInputError as error:
                error_label.set_text(str(error))
                return False
            if not visible:
                self.status_text.set_text(
                    f"The sketchpad is full, so the molecule was {self.OFFSCREEN_NOTE}"
                )
            dialog.close()
            return False

        def submit(*_args) -> None:
            add.set_sensitive(False)
            entry.set_sensitive(False)
            input_type.set_sensitive(False)
            error_label.set_text("Processing…")
            future = self.input_executor.submit(
                molecule_from_input,
                entry.get_text(),
                "smiles" if input_type.get_selected() == 0 else "name",
            )
            future.add_done_callback(lambda completed: GLib.idle_add(finish, completed))

        add.connect("clicked", submit)
        entry.connect("activate", submit)
        dialog.set_content(content)
        dialog.present()
        entry.grab_focus()

    def _show_atom_label_editor(
        self, index: int, initial_label: str | None = None
    ) -> None:
        if self.atom_label_popover is not None:
            self.atom_label_popover.popdown()
        molecule = self.molecule
        atom = molecule.atoms[index]
        popover = Gtk.Popover()
        popover.set_parent(self.canvas)
        popover.set_position(Gtk.PositionType.BOTTOM)
        width, height = self.canvas.get_width(), self.canvas.get_height()
        rect = Gdk.Rectangle()
        rect.x = round((atom.x - width / 2) * self.zoom + width / 2)
        rect.y = round((atom.y - height / 2) * self.zoom + height / 2)
        rect.width = rect.height = 1
        popover.set_pointing_to(rect)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        entry = Gtk.Entry()
        entry.set_placeholder_text("Element or abbreviation, e.g. Fe or iPr")
        entry.set_text(atom.symbol if initial_label is None else initial_label)
        box.append(entry)
        choices = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        choices.set_visible(False)
        element_choice = Gtk.Button()
        group_choice = Gtk.Button()
        choices.append(element_choice)
        choices.append(group_choice)
        box.append(choices)
        save = Gtk.Button(label="Apply")
        save.add_css_class("suggested-action")
        box.append(save)
        popover.set_child(box)
        self.atom_label_popover = popover

        def closed(_popover) -> None:
            if self.atom_label_popover is popover:
                self.atom_label_popover = None
            popover.unparent()

        def apply_label(kind: str) -> None:
            if (
                self.molecule is not molecule or index >= len(molecule.atoms)
                or molecule.atoms[index] is not atom
            ):
                popover.popdown()
                self.status_text.set_text("The atom changed; select it again to edit its label")
                return
            label = entry.get_text().strip()
            molecule.set_atom_label(index, label, kind)
            popover.popdown()
            self._update_ui()
            issue = molecule.atom_label_issue(index)
            if issue:
                self.status_text.set_text(issue)

        def submit(*_args) -> None:
            label = entry.get_text().strip()
            if not label:
                self.status_text.set_text("Enter an element or abbreviation")
                return
            is_element = label in ELEMENT_SYMBOLS
            is_group = group_definition(label) is not None or label in FUNCTIONAL_GROUPS
            if is_element and is_group:
                element_choice.set_label(f"Element {label}")
                group_choice.set_label(f"Group: {group_description(label)}")
                choices.set_visible(True)
                self.status_text.set_text(f"Choose the meaning of {label}")
            else:
                apply_label("element" if is_element else "group" if is_group else "undefined")

        entry.connect("changed", lambda *_: choices.set_visible(False))
        entry.connect("activate", submit)
        save.connect("clicked", submit)
        element_choice.connect("clicked", lambda *_: apply_label("element"))
        group_choice.connect("clicked", lambda *_: apply_label("group"))
        popover.connect("closed", closed)
        popover.popup()
        entry.grab_focus()
        entry.select_region(0, -1)
        if initial_label is not None:
            submit()

    def _show_text_dialog(
        self, point: tuple[float, float], note_index: int | None = None,
        box: tuple[float, float, float] | None = None,
    ) -> None:
        note = self.molecule.texts[note_index] if note_index is not None else None
        dialog = Adw.Window(
            transient_for=self,
            modal=True,
            title="Edit sketch label" if note else "Add sketch label",
        )
        dialog.set_default_size(500, 340)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content.set_margin_top(18)
        content.set_margin_bottom(18)
        content.set_margin_start(18)
        content.set_margin_end(18)
        entry = Gtk.TextView()
        entry.set_wrap_mode(Gtk.WrapMode.NONE)
        entry.set_size_request(-1, 90)
        entry.set_tooltip_text(
            "Enter a sketch label; Shift+Enter starts a new line, Enter saves"
        )
        buffer = entry.get_buffer()
        superscript = buffer.create_tag("superscript", scale=0.7, rise=5000)
        subscript = buffer.create_tag("subscript", scale=0.7, rise=-3000)
        if note:
            buffer.set_text(note.text)
            for start, end, style in note.script_spans:
                buffer.apply_tag(
                    superscript if style == "superscript" else subscript,
                    buffer.get_iter_at_offset(start), buffer.get_iter_at_offset(end),
                )
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_child(entry)
        content.append(scroller)
        style_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        size = Gtk.SpinButton.new_with_range(1, 1000, 1)
        size.set_digits(2)
        size.set_value(note.font_size if note else self.text_format["font_size"])
        size.set_width_chars(3)
        size.set_tooltip_text("Font size")
        style_row.append(Gtk.Label(label="Size"))
        style_row.append(size)
        bold = Gtk.CheckButton(label="Bold")
        italic = Gtk.CheckButton(label="Italic")
        underline = Gtk.CheckButton(label="Underline")
        bold.set_active(note.bold if note else self.text_format["bold"])
        italic.set_active(note.italic if note else self.text_format["italic"])
        underline.set_active(note.underline if note else self.text_format["underline"])
        style_row.append(bold)
        style_row.append(italic)
        style_row.append(underline)
        content.append(style_row)
        script_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        script_row.append(Gtk.Label(label="Selected characters:"))
        error = Gtk.Label(xalign=0, wrap=True)
        error.add_css_class("error")

        def apply_script(tag) -> None:
            bounds = buffer.get_selection_bounds()
            if not bounds:
                error.set_text("Select characters in the text to change their script.")
                return
            start, end = bounds
            buffer.remove_tag(superscript, start, end)
            buffer.remove_tag(subscript, start, end)
            if tag is not None:
                buffer.apply_tag(tag, start, end)
            error.set_text("")
            entry.grab_focus()

        for label, tag, tooltip in (
            ("x²", superscript, "Superscript"),
            ("x₂", subscript, "Subscript"),
            ("Normal", None, "Normal baseline"),
        ):
            button = Gtk.Button(label=label)
            button.set_tooltip_text(tooltip)
            button.connect("clicked", lambda _button, selected=tag: apply_script(selected))
            script_row.append(button)
        greek_button = Gtk.MenuButton(label="Greek")
        greek_button.set_tooltip_text("Insert a Greek letter")
        greek_popover = Gtk.Popover()
        greek_grid = Gtk.Grid()
        greek_grid.set_column_spacing(2)
        greek_grid.set_row_spacing(2)
        letters = (
            "αβγδεζηθικλμνξοπρστυφχψω",
            "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        )
        names = (
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
            "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
            "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
        )

        def insert_greek(_button, character: str) -> None:
            buffer.delete_selection(True, True)
            buffer.insert_at_cursor(character)
            greek_popover.popdown()
            entry.grab_focus()

        for row, alphabet in enumerate(letters):
            for index, character in enumerate(alphabet):
                button = Gtk.Button(label=character)
                button.set_tooltip_text(f"{'Lowercase' if row == 0 else 'Uppercase'} {names[index]}")
                button.connect("clicked", insert_greek, character)
                greek_grid.attach(button, index % 12, row * 2 + index // 12, 1, 1)
        greek_popover.set_child(greek_grid)
        greek_button.set_popover(greek_popover)
        script_row.append(greek_button)
        content.append(script_row)
        content.append(error)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: dialog.close())
        buttons.append(cancel)
        add = Gtk.Button(label="Save changes" if note else "Add label")
        add.add_css_class("suggested-action")

        def add_text(*_args) -> None:
            text = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)
            if not text.strip() or any(ord(char) < 32 and char != "\n" for char in text):
                error.set_text("Enter a nonempty label without control characters.")
                return
            spans = []
            start = None
            current = None
            for index in range(len(text) + 1):
                iterator = buffer.get_iter_at_offset(index)
                style = (
                    "superscript" if index < len(text) and iterator.has_tag(superscript)
                    else "subscript" if index < len(text) and iterator.has_tag(subscript)
                    else None
                )
                if style != current:
                    if current is not None:
                        spans.append((start, index, current))
                    start, current = index, style
            if note_index is None:
                position, box_width = point, 0.0
                if box is not None:
                    # The first baseline sits one text line below the box's top edge.
                    position = (box[0], box[1] + size.get_value() * 0.85)
                    box_width = box[2]
                self.molecule.add_text(
                    text, *position, size.get_value(), bold.get_active(),
                    italic.get_active(), underline.get_active(), tuple(spans),
                    self.text_format["font_family"], self.text_format["align"],
                    box_width,
                )
            else:
                self.molecule.update_text(
                    note_index, text, size.get_value(), bold.get_active(),
                    italic.get_active(), underline.get_active(), tuple(spans),
                )
            self._update_ui()
            dialog.close()

        add.connect("clicked", add_text)
        entry_keys = Gtk.EventControllerKey()
        entry_keys.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)

        def text_key_pressed(_controller, keyval, _keycode, state) -> bool:
            if (keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter)
                and not state & (Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.CONTROL_MASK)):
                add_text()
                return True
            return False

        entry_keys.connect("key-pressed", text_key_pressed)
        entry.add_controller(entry_keys)
        buttons.append(add)
        content.append(buttons)
        dialog.set_content(content)
        dialog.present()
        entry.grab_focus()

    def _history_action(self, action: str) -> None:
        if self.tool == "rotate-3d":
            self._cancel_3d_rotation()
        if self.atom_label_popover is not None:
            self.atom_label_popover.popdown()
        if self.atom_label_buffer:
            self._commit_typed_atom_label()
        self.bond_start = None
        self.selected_bond = None
        self.selected_bonds.clear()
        set_selected_objects(self, set())
        self.bond_drag_origin = None
        self.bond_drag_preview = None
        getattr(self.molecule, action)()
        if self.tool == "rotate-3d":
            self.selected_bonds = {
                index for index, bond in enumerate(self.molecule.bonds)
                if bond.first in self.molecule.selected_atoms
                and bond.second in self.molecule.selected_atoms
            }
        self._update_ui()

    def _clean_up(self, mode: str = "flat", then: Callable[[bool], None] | None = None) -> None:
        """Clean up the selection (or drawing); ``then(succeeded)`` runs after a 3D cleanup."""
        selected = self.molecule.selected_atoms.copy()
        for bond_index in self.selected_bonds:
            if 0 <= bond_index < len(self.molecule.bonds):
                bond = self.molecule.bonds[bond_index]
                selected.update((bond.first, bond.second))
        subset = selected if selected and len(selected) < len(self.molecule.atoms) else None
        original = self.molecule
        before = original.snapshot()
        source = Molecule()
        source._restore(before)

        def finish(candidate: Molecule, warnings: list[str]) -> bool:
            if self.molecule is not original or original.snapshot() != before:
                self.status_text.set_text("Cleanup cancelled because the drawing changed.")
                return False
            try:
                preserve_cleanup_stereochemistry(source, candidate)
            except ChemistryExportError as error:
                self.status_text.set_text(str(error))
                return False
            if candidate.snapshot() == before:
                self.status_text.set_text("No bonded atoms needed cleanup.")
                return False
            original._restore(candidate.snapshot())
            original.commit(before)
            self._update_ui()
            message = "Selected atoms cleaned up" if subset is not None else "Cleanup complete"
            if warnings:
                message += " · " + " ".join(warnings)
            self.status_text.set_text(message)
            return True

        if mode == "3d":
            def completed(future) -> bool:
                error = future.exception()
                if error is not None:
                    prefix = "" if isinstance(error, ChemistryExportError) else "3D cleanup failed: "
                    self.status_text.set_text(prefix + str(error))
                    if then is not None:
                        then(False)
                    return False
                positions, warnings = future.result()
                candidate = Molecule()
                candidate._restore(before)
                for index, (x, y, z) in positions.items():
                    candidate.atoms[index].x = x
                    candidate.atoms[index].y = y
                    candidate.atoms[index].z = z
                if then is not None:
                    then(finish(candidate, warnings) or self.molecule.snapshot() == candidate.snapshot())
                elif finish(candidate, warnings):
                    self._start_3d_rotation_after_cleanup(set(positions))
                return False

            self.status_text.set_text("Generating 3D conformer…")
            future = self.input_executor.submit(cleanup_3d_coordinates, source, subset)
            future.add_done_callback(lambda result: GLib.idle_add(completed, result))
        elif mode in {"flat", "chair"}:
            candidate = Molecule()
            candidate._restore(before)
            try:
                candidate.standardize_geometry(atoms=subset, chairs=mode == "chair")
            except (ValueError, RuntimeError) as error:
                self.status_text.set_text(f"Cleanup failed: {error}")
                return
            warnings = ["Attachment geometry may be distorted."] if subset else []
            finish(candidate, warnings)
        else:
            raise ValueError(f"Unknown cleanup mode: {mode}")

    def _start_3d_rotation_after_cleanup(self, atoms: set[int]) -> None:
        """Switch to 3D rotate with the cleaned atoms selected so they can be turned at once."""
        message = self.status_text.get_text()
        self.tool_buttons["rotate-3d"].set_active(True)
        self.molecule.select_atoms(atoms)
        self.selected_bonds = {
            index for index, bond in enumerate(self.molecule.bonds)
            if bond.first in atoms and bond.second in atoms
        }
        self.selected_bond = None
        set_selected_objects(self, set())
        self._update_ui()
        self.status_text.set_text(f"{message} · 3D rotate active: drag the selection to turn it")

    def _new_molecule(self, *_args) -> None:
        self._confirm_replacement(self._reset_molecule)

    def _reset_molecule(self) -> None:
        self._reset_interactions()
        default_vertex_dots = self.molecule.default_vertex_dots
        self.molecule = Molecule()
        self.molecule.default_vertex_dots = default_vertex_dots
        self.bond_start = None
        self.selected_bond = None
        self.selected_bonds.clear()
        set_selected_objects(self, set())
        self._update_ui()
        self.session_path = None
        self._saved_session = encode_session(self._capture_session())

    def _capture_session(self) -> Session:
        settings = SessionSettings(
            self.tool, self.element, self.atom_modifier, self.bond_order, self.bond_partial,
            self.bond_stereo, self.standard_bond_placement, self.ring_template, self.cp_metal,
            self.arrow_type, self.bracket_kind, self.arrow_curvature, self.orbital_kind,
            self.orbital_appearance, self.orbital_phase_style, self.active_color,
            self.custom_cmyk, self.custom_color, self.selection_mode, self.zoom,
            self.text_format["font_family"], self.text_format["font_size"],
            self.text_format["bold"], self.text_format["italic"],
            self.text_format["underline"], self.text_format["align"],
            self.selected_bond, sorted(self.selected_bonds), sorted(self.selected_objects),
            self.selected_arrow, self.selected_orbital, self.bond_start, self.pan_x, self.pan_y,
            self.rotation_selection_mode, self.click_bond_placement,
            self.shape_kind, self.shape_dashed, self.shape_shadow, self.shape_filled,
            self.metallocene_kind,
        )
        return Session.capture(self.molecule, settings)

    def _reset_interactions(self) -> None:
        self._cancel_typed_atom_label()
        if self.atom_label_popover is not None:
            self.atom_label_popover.popdown()
        self._cancel_3d_rotation()
        self.last_canvas_point = None
        self.ring_preview = None
        self.drag_origin = self.drag_state = self.rotation_drag = self.rotation_3d_drag = None
        self.drag_atom_positions = {}
        self.drag_objects = set()
        self.rotation_drag_angle = 0.0
        self.drag_annotation = self.drag_annotation_position = self.drag_annotation_pair = None
        self.lone_pair_drag = None
        self.drag_orbital = self.drag_orbital_mode = self.drag_orbital_geometry = self.drag_orbital_pointer = None
        self.bond_drag_origin = self.bond_drag_preview = None
        self.selection_origin = self.selection_current = None
        self.selection_points = []
        self.arrow_origin = self.arrow_preview = None
        self.shape_origin = self.shape_preview = None
        self.text_box_origin = self.text_box_preview = None
        self.pen_points = []
        self.pen_preview = None
        self._pan_origin = None
        self._pan_pointer = None

    def _restore_session(self, session: Session) -> None:
        session.validate()
        settings = session.settings
        tool_key = f"ring:{settings.ring_template}" if settings.tool == "ring" else settings.tool
        if tool_key not in self.tool_buttons:
            raise ValueError("This session uses an unavailable ring tool.")
        molecule = session.molecule()
        self._reset_interactions()
        self.molecule = molecule
        for name in (
            "tool", "element", "atom_modifier", "bond_order", "bond_partial", "bond_stereo",
            "standard_bond_placement", "ring_template", "cp_metal", "arrow_type", "bracket_kind",
            "arrow_curvature", "orbital_kind", "orbital_appearance", "orbital_phase_style",
            "active_color", "custom_cmyk", "custom_color", "selection_mode", "zoom", "pan_x", "pan_y",
            "rotation_selection_mode",
            "click_bond_placement", "shape_kind", "shape_dashed", "shape_shadow", "shape_filled",
            "metallocene_kind", "selected_bond", "bond_start",
        ):
            setattr(self, name, getattr(settings, name))
        self.selected_bonds = set(settings.selected_bonds)
        self.selected_objects = set(settings.selected_objects)
        self.selected_arrow = settings.selected_arrow
        self.selected_orbital = settings.selected_orbital
        self.text_format = {
            "font_family": settings.font_family, "font_size": settings.font_size,
            "bold": settings.font_bold, "italic": settings.font_italic,
            "underline": settings.font_underline, "align": settings.text_align,
        }
        self._restoring_session = True
        self._syncing_format = True
        self._updating_bond_controls = True
        try:
            self.tool_buttons[tool_key].set_active(True)
            self.bond_buttons[settings.bond_order + 0.5 * settings.bond_partial].set_active(True)
            self.bond_stereo_dropdown.set_selected(
                [key for key, _ in BOND_STEREO_CHOICES].index(settings.bond_stereo)
            )
            self.standard_bond_button.set_active(not settings.standard_bond_placement)
            self.click_bond_button.set_active(settings.click_bond_placement)
            self.arrow_curvature_scale.set_value(settings.arrow_curvature)
            self.arrow_curvature_scale.set_sensitive(settings.arrow_type == "curved")
            self.color_buttons.get(settings.active_color, self.custom_color_button).set_active(True)
            self.custom_color_preview.queue_draw()
            self.custom_color_button.set_tooltip_text(f"Custom CMYK color ({self.custom_color})")
            mode = self.selection_mode_popover.get_child().get_first_child()
            for key, _label in SELECTION_MODES:
                mode.set_active(key == settings.selection_mode)
                mode = mode.get_next_sibling()
            self.rotation_selection_buttons[settings.rotation_selection_mode].set_active(True)
            for name, toggle in self.shape_style_buttons.items():
                toggle.set_active(getattr(settings, f"shape_{name}"))
            self.metallocene_tool_preview.queue_draw()
            model = self.font_family_dropdown.get_model()
            names = [model.get_string(i) for i in range(model.get_n_items())]
            if settings.font_family not in names:
                model.append(settings.font_family)
                names.append(settings.font_family)
            self.font_family_dropdown.set_selected(names.index(settings.font_family))
            self.font_size_dropdown.set_selected(
                self.FONT_SIZES.index(settings.font_size)
                if settings.font_size in self.FONT_SIZES else Gtk.INVALID_LIST_POSITION
            )
            for key, button in self.style_buttons.items():
                button.set_active(self.text_format[key])
            self.align_buttons[settings.text_align].set_active(True)
            if molecule.bond_width in self.BOND_WIDTHS:
                self.bond_width_dropdown.set_selected(self.BOND_WIDTHS.index(molecule.bond_width))
        finally:
            self._restoring_session = False
            self._syncing_format = False
            self._updating_bond_controls = False
        self.zoom_label.set_text(f"{round(self.zoom * 100)}%")
        self.bracket_tool_preview.queue_draw()
        self.shape_tool_preview.queue_draw()
        self._update_ui()

    def _confirm_replacement(self, action) -> None:
        save_error = None
        try:
            changed = encode_session(self._capture_session()) != self._saved_session
        except ValueError as error:
            changed = True
            save_error = str(error)
        if not changed:
            action()
            return
        dialog = Adw.AlertDialog(
            heading="Save changes?" if save_error is None else "Cannot save current session",
            body=("Save the current session before continuing?" if save_error is None else
                  f"{save_error}\nDiscard the current session anyway?"),
        )
        dialog.add_response("cancel", "_Cancel")
        dialog.add_response("discard", "_Discard")
        dialog.set_response_appearance("discard", Adw.ResponseAppearance.DESTRUCTIVE)
        if save_error is None:
            dialog.add_response("save", "_Save")
            dialog.set_response_appearance("save", Adw.ResponseAppearance.SUGGESTED)
            dialog.set_default_response("save")
        else:
            dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        def response(_dialog, choice):
            if choice == "discard":
                action()
            elif choice == "save":
                self._save_session(after_save=action)
        dialog.connect("response", response)
        dialog.present(self)

    def _close_requested(self, *_args) -> bool:
        self._confirm_replacement(self.destroy)
        return True

    def _open_session(self, *_args) -> None:
        self._confirm_replacement(self._choose_session_to_open)

    def _show_file_chooser(self, chooser: Gtk.FileChooserNative, callback, *args) -> None:
        # Native dialogs do not retain themselves while shown.
        self._native_file_choosers.add(chooser)
        def response(dialog, result):
            try:
                callback(dialog, result, *args)
            finally:
                self._native_file_choosers.discard(dialog)
        chooser.connect("response", response)
        chooser.show()

    def _choose_session_to_open(self) -> None:
        chooser = Gtk.FileChooserNative.new(
            "Open JDRaw session", self, Gtk.FileChooserAction.OPEN, "_Open", "_Cancel"
        )
        file_filter = Gtk.FileFilter()
        file_filter.set_name("JDRaw sessions (*.jdr)")
        file_filter.add_pattern("*.jdr")
        chooser.add_filter(file_filter)
        self._show_file_chooser(chooser, self._open_session_response)

    def _open_session_response(self, chooser, response: int) -> None:
        if response == Gtk.ResponseType.ACCEPT:
            file = chooser.get_file()
            path = file.get_path() if file else None
            if path:
                try:
                    with open(path, "rb") as source:
                        data = source.read(MAX_SESSION_BYTES + 1)
                    session = decode_session(data)
                    self._restore_session(session)
                    self.session_path = path
                    self._saved_session = encode_session(self._capture_session())
                    self.status_text.set_text(f"Opened {Path(path).name}")
                except (OSError, ValueError) as error:
                    self._show_error(f"Could not open session: {error}")
            else:
                self._show_error("Could not open session: only local files are supported.")
        chooser.destroy()

    def _save_session(self, *_args, after_save=None) -> None:
        if self.session_path is None:
            self._save_session_as(after_save=after_save)
        else:
            self._write_session(self.session_path, after_save)

    def _save_session_as(self, *_args, after_save=None) -> None:
        chooser = Gtk.FileChooserNative.new(
            "Save JDRaw session", self, Gtk.FileChooserAction.SAVE, "_Save", "_Cancel"
        )
        chooser.set_current_name(Path(self.session_path).name if self.session_path else "molecule.jdr")
        self._show_file_chooser(chooser, self._save_session_response, after_save)

    def _save_session_response(self, chooser, response: int, after_save) -> None:
        if response == Gtk.ResponseType.ACCEPT:
            file = chooser.get_file()
            path = file.get_path() if file else None
            if path:
                if not path.lower().endswith(".jdr"):
                    path += ".jdr"
                self._confirm_overwrite(path, lambda: self._write_session(path, after_save))
            else:
                self._show_error("Could not save session: only local files are supported.")
        chooser.destroy()

    def _confirm_overwrite(self, path: str, action) -> None:
        if not os.path.exists(path):
            action()
            return
        dialog = Adw.AlertDialog(
            heading="Replace existing file?", body=f"{Path(path).name} already exists."
        )
        dialog.add_response("cancel", "_Cancel")
        dialog.add_response("replace", "_Replace")
        dialog.set_response_appearance("replace", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_close_response("cancel")
        dialog.connect("response", lambda _dialog, choice: action() if choice == "replace" else None)
        dialog.present(self)

    def _write_session(self, path: str, after_save=None) -> None:
        try:
            data = encode_session(self._capture_session())
            atomic_write(path, data)
        except (OSError, ValueError) as error:
            self._show_error(f"Could not save session: {error}")
            return
        self.session_path = path
        self._saved_session = data
        self.status_text.set_text(f"Saved {Path(path).name}")
        if after_save is not None:
            after_save()

    def _change_zoom(self, delta: float) -> None:
        zoom = min(2.0, max(0.5, self.zoom + delta))
        ratio = zoom / self.zoom
        self.pan_x = max(-10_000_000, min(10_000_000, self.pan_x * ratio))
        self.pan_y = max(-10_000_000, min(10_000_000, self.pan_y * ratio))
        self.zoom = zoom
        self.zoom_label.set_text(f"{round(self.zoom * 100)}%")
        self.canvas.queue_draw()

    def _zoom_at(self, zoom: float, x: float, y: float) -> bool:
        """Zoom so the sketch point under widget position (x, y) stays fixed."""
        zoom = min(2.0, max(0.5, zoom))
        if math.isclose(zoom, self.zoom):
            return False
        width, height = self.canvas.get_width(), self.canvas.get_height()
        anchor_x, anchor_y = self._point(x, y)
        self.pan_x = max(-10_000_000, min(10_000_000,
                                          x - width / 2 - (anchor_x - width / 2) * zoom))
        self.pan_y = max(-10_000_000, min(10_000_000,
                                          y - height / 2 - (anchor_y - height / 2) * zoom))
        self.zoom = zoom
        self.zoom_label.set_text(f"{round(self.zoom * 100)}%")
        self.canvas.queue_draw()
        return True

    def _canvas_scroll(self, controller, _dx: float, dy: float) -> bool:
        if (not dy or self.canvas_primary_drag.is_active()
                or getattr(self, "_pan_origin", None) is not None):
            return False
        width, height = self.canvas.get_width(), self.canvas.get_height()
        if self.last_canvas_point is None:
            pointer = (width / 2, height / 2)
        else:
            pointer = (
                (self.last_canvas_point[0] - width / 2) * self.zoom + self.pan_x + width / 2,
                (self.last_canvas_point[1] - height / 2) * self.zoom + self.pan_y + height / 2,
            )
        # Wheel notches report |dy| == 1; touchpads report smaller smooth deltas.
        self._zoom_at(self.zoom * 1.1 ** -dy, *pointer)
        self.last_canvas_point = self._point(*pointer)
        return True

    def _copy_selection(self, *_args) -> None:
        objects = self.selected_objects.copy()
        if self.selected_orbital is not None:
            objects.add(("orbital", self.selected_orbital))
        if self.selected_arrow is not None:
            objects.add(("arrow", self.selected_arrow))
        try:
            data = encode(copy_selection(self.molecule, self.selected_bonds, objects))
            provider = Gdk.ContentProvider.new_for_bytes(MIME_TYPE, GLib.Bytes.new(data))
            if not self.get_clipboard().set_content(provider):
                raise ValueError("Could not place the selection on the clipboard.")
        except ValueError as error:
            self.status_text.set_text(str(error))
            return
        self._clipboard_paste_data = data
        self._clipboard_paste_count = 0
        self.status_text.set_text("Selection copied")

    def _paste_selection(self, *_args) -> None:
        clipboard = self.get_clipboard()
        if not clipboard.get_formats().contain_mime_type(MIME_TYPE):
            self._paste_structure_text(clipboard)
            return
        chunks: list[bytes] = []
        size = 0

        def read_chunk(stream, result, _user_data) -> None:
            nonlocal size
            try:
                data = stream.read_bytes_finish(result).get_data()
                if data:
                    size += len(data)
                    if size > MAX_BYTES:
                        raise ValueError("The clipboard selection is too large.")
                    chunks.append(data)
                    stream.read_bytes_async(65536, GLib.PRIORITY_DEFAULT, None, read_chunk, None)
                    return
                raw = b"".join(chunks)
                selection = decode(raw)
                count = self._clipboard_paste_count if raw == self._clipboard_paste_data else 0
                atoms, objects = paste_selection(self.molecule, selection, 24 * (count + 1))
                self._clipboard_paste_data = raw
                self._clipboard_paste_count = count + 1
                MoleculeWindow._select_pasted(self, atoms, objects)
                self.status_text.set_text("Selection pasted")
            except (GLib.Error, ValueError) as error:
                self.status_text.set_text(f"Cannot paste: {error}")
                stream.close_async(GLib.PRIORITY_DEFAULT, None, None, None)
                return
            stream.close_async(GLib.PRIORITY_DEFAULT, None, None, None)

        def read_clipboard(source, result, _user_data) -> None:
            try:
                stream, _mime_type = source.read_finish(result)
                if stream is None:
                    raise ValueError("The clipboard selection is unavailable.")
                stream.read_bytes_async(65536, GLib.PRIORITY_DEFAULT, None, read_chunk, None)
            except (GLib.Error, ValueError) as error:
                self.status_text.set_text(f"Cannot paste: {error}")

        clipboard.read_async([MIME_TYPE], GLib.PRIORITY_DEFAULT, None, read_clipboard, None)

    def _paste_structure_text(self, clipboard) -> None:
        """Paste clipboard text as a SMILES or InChI structure."""
        formats = clipboard.get_formats()
        if not (formats.contain_gtype(GObject.TYPE_STRING)
                or formats.contain_mime_type("text/plain")
                or formats.contain_mime_type("text/plain;charset=utf-8")):
            self.status_text.set_text(
                "Cannot paste: the clipboard has no JDRaw selection, SMILES, or InChI."
            )
            return
        molecule = self.molecule

        def converted(future) -> bool:
            if self.molecule is not molecule:
                return False
            error = future.exception()
            try:
                if error is not None:
                    raise error
                visible = self._insert_input_structure(future.result())
            except Exception as failure:  # noqa: BLE001 - any conversion failure is reported
                self.status_text.set_text(f"Cannot paste: {failure}")
                return False
            note = "" if visible else f" — the sketchpad is full, so it was {self.OFFSCREEN_NOTE}"
            self.status_text.set_text(f"Pasted {kind} structure{note}")
            return False

        kind = "SMILES"

        def read_text(source, result, _user_data) -> None:
            nonlocal kind
            try:
                text = source.read_text_finish(result)
            except GLib.Error as error:
                self.status_text.set_text(f"Cannot paste: {error.message}")
                return
            if not text or not text.strip():
                self.status_text.set_text("Cannot paste: the clipboard text is empty.")
                return
            kind = "InChI" if text.strip().startswith("InChI=") else "SMILES"
            self.status_text.set_text(f"Reading {kind} from the clipboard…")
            future = self.input_executor.submit(molecule_from_clipboard_text, text)
            future.add_done_callback(lambda done: GLib.idle_add(converted, done))

        clipboard.read_text_async(None, read_text, None)

    def _apply_hovered_bond_key(self, key: str) -> bool:
        style = HOVER_BOND_KEYS.get(key)
        if style is None or getattr(self, "atom_label_buffer", ""):
            return False
        point = self.last_canvas_point
        # The ends of a bond belong to its atoms, where letters keep changing the element.
        if key.isalpha() and self.molecule.nearest_atom(*point, radius=HOVER_BOND_ATOM_RADIUS) is not None:
            return False
        index = self.molecule.nearest_bond(*point, radius=HOVER_BOND_RADIUS)
        if index is None or self.molecule.bonds[index].stereo == "haptic":
            return False
        bond = self.molecule.bonds[index]
        order, stereo = style
        # Pressing w or h again on the same wedge/hash flips which end is narrow.
        reverse = stereo in ("wedge", "hashed") and bond.stereo == stereo
        partial = bond.partial and order != 3 and stereo == "plain"
        if (bond.order, bond.stereo, bond.partial) == (order, stereo, partial) and not reverse:
            return True
        self.molecule.set_bond_properties(index, order, stereo, partial, reverse=reverse)
        self._update_ui()
        names = {
            "wedge": "wedge (toward viewer)", "hashed": "hashed (away from viewer)",
            "wavy": "wavy (unspecified stereochemistry)",
        }
        name = names.get(stereo, ("single", "double", "triple")[order - 1])
        self.status_text.set_text(
            f"Bond direction reversed: {name}" if reverse else f"Bond changed to {name}"
        )
        return True

    def _key_pressed(self, _controller, keyval, _keycode, state) -> bool:
        control = state & Gdk.ModifierType.CONTROL_MASK
        shift = state & Gdk.ModifierType.SHIFT_MASK
        if isinstance(self, Gtk.Window):
            focus = self.get_focus()
            if isinstance(focus, (Gtk.Editable, Gtk.TextView)):
                return False
        if control and not shift and keyval in (Gdk.KEY_a, Gdk.KEY_A):
            MoleculeWindow._select_all(self)
            return True
        if keyval == Gdk.KEY_F1:
            self._show_help()
            return True
        if control and not shift and keyval == Gdk.KEY_c:
            self._copy_selection()
            return True
        if control and not shift and keyval == Gdk.KEY_v:
            self._paste_selection()
            return True
        if control and not shift and keyval == Gdk.KEY_o:
            self._open_session()
            return True
        if control and keyval in (Gdk.KEY_s, Gdk.KEY_S):
            if shift:
                self._save_session_as()
            else:
                self._save_session()
            return True
        if control and keyval == Gdk.KEY_z:
            self._history_action("redo" if shift else "undo")
            return True
        if control and keyval == Gdk.KEY_y:
            self._history_action("redo")
            return True
        character = Gdk.keyval_to_unicode(keyval)
        if (
            character and not control
            and getattr(self, "last_canvas_point", None) is not None
            and MoleculeWindow._apply_hovered_bond_key(self, chr(character).lower())
        ):
            return True
        if (
            character and not control
            and getattr(self, "last_canvas_point", None) is not None
        ):
            symbol = HOVER_ELEMENT_KEYS.get(chr(character).lower())
            hovered = (
                self.molecule.nearest_atom(*self.last_canvas_point) if symbol else None
            )
            if hovered is not None:
                self._cancel_typed_atom_label()
                atom = self.molecule.atoms[hovered]
                if (
                    atom.label_kind == "element" and atom.symbol == symbol
                    and (symbol not in ("C", "H") or symbol == "C" and atom.show_label)
                ):
                    hydrogens = (
                        explicit_hydrogen_count(atom)
                        + implicit_hydrogen_counts(self.molecule)[hovered]
                    )
                    if hydrogens:
                        self.molecule.set_atom_hydrogen_reduction(
                            hovered, atom.hydrogen_reduction + 1
                        )
                        message = f"{symbol}: {hydrogens - 1} hydrogen(s)"
                    else:
                        message = f"{symbol} has no hydrogens to remove; use Undo to restore"
                else:
                    self.molecule.set_atom_element(hovered, symbol)
                    message = f"Atom changed to {symbol}"
                self._update_ui()
                self.status_text.set_text(message)
                return True
        if self.atom_label_buffer:
            if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
                self._commit_typed_atom_label()
                return True
            if keyval in (Gdk.KEY_BackSpace, Gdk.KEY_Delete):
                self._cancel_typed_atom_label()
                self._update_ui()
                return True
            character = Gdk.keyval_to_unicode(keyval)
            if character and chr(character).isalpha() and not control:
                self._queue_typed_atom_label(chr(character))
                return True
            if keyval != Gdk.KEY_Escape:
                self._commit_typed_atom_label()
        nudges = {
            Gdk.KEY_Left: (-1, 0), Gdk.KEY_Right: (1, 0),
            Gdk.KEY_Up: (0, -1), Gdk.KEY_Down: (0, 1),
        }
        if (
            keyval in nudges and not control
            and not state & (Gdk.ModifierType.ALT_MASK | Gdk.ModifierType.SUPER_MASK)
            and getattr(self, "drag_state", None) is None
            and getattr(self, "_pan_origin", None) is None
            and not (isinstance(self, Gtk.Window) and self.canvas_primary_drag.is_active())
        ):
            atoms, objects = self._object_selection()
            if atoms or objects:
                before = self.molecule.snapshot()
                source = Molecule()
                source._restore(before)
                self.molecule.transform_selection(source, atoms, objects, (0, 0), 0, nudges[keyval])
                self.molecule.commit(before)
                self._update_ui()
                return True
        if keyval in (Gdk.KEY_Delete, Gdk.KEY_BackSpace):
            selected = self.molecule.selected_atoms.copy()
            selected_bonds = self.selected_bonds.copy()
            objects = self.selected_objects.copy()
            if self.selected_orbital is not None:
                objects.add(("orbital", self.selected_orbital))
            if self.selected_arrow is not None:
                objects.add(("arrow", self.selected_arrow))
            if selected or selected_bonds or objects:
                self.molecule.remove_selection(selected, selected_bonds, objects)
            self.selected_bond = None
            self.selected_bonds.clear()
            set_selected_objects(self, set())
            if selected or selected_bonds or objects:
                self._update_ui()
            return True
        shortcuts = {
            Gdk.KEY_v: "select",
            Gdk.KEY_b: "bond",
            Gdk.KEY_r: "ring:cyclohexane",
            Gdk.KEY_t: "text",
            Gdk.KEY_g: "arrow",
            Gdk.KEY_j: "bracket",
            Gdk.KEY_u: "shape",
            Gdk.KEY_m: "metallocene",
            Gdk.KEY_q: "pen",
            Gdk.KEY_e: "erase",
        }
        if keyval in shortcuts:
            self.tool_buttons[shortcuts[keyval]].set_active(True)
            return True
        if keyval == Gdk.KEY_Escape:
            if self.tool == "rotate-3d":
                if self.rotation_3d_drag is not None or self.selection_origin is not None:
                    self._cancel_3d_rotation()
                    self._update_ui()
                else:
                    self.tool_buttons["select"].set_active(True)
                return True
            if self.atom_label_buffer:
                self._cancel_typed_atom_label()
            self.bond_start = None
            self.bond_drag_origin = None
            self.bond_drag_preview = None
            self.shape_origin = None
            self.shape_preview = None
            self.pen_points = []
            self.pen_preview = None
            self.text_box_origin = None
            self.text_box_preview = None
            self.canvas.queue_draw()
            self._update_ui()
            return True
        if keyval in (Gdk.KEY_1, Gdk.KEY_2, Gdk.KEY_3):
            order = int(chr(Gdk.keyval_to_unicode(keyval)))
            self.bond_buttons[order].set_active(True)
            self.tool_buttons["bond"].set_active(True)
            return True
        if keyval in (Gdk.KEY_w, Gdk.KEY_h):
            self.bond_stereo_dropdown.set_selected(
                1 if keyval == Gdk.KEY_w else 2
            )
            self.tool_buttons["bond"].set_active(True)
            return True
        if keyval in (Gdk.KEY_plus, Gdk.KEY_equal, Gdk.KEY_KP_Add):
            self._change_zoom(0.1)
            return True
        if keyval in (Gdk.KEY_minus, Gdk.KEY_KP_Subtract):
            self._change_zoom(-0.1)
            return True
        character = Gdk.keyval_to_unicode(keyval)
        if (
            character
            and chr(character).isalpha()
            and not control
            and len(self.molecule.selected_atoms) == 1
            and self.tool == "select"
        ):
            self._queue_typed_atom_label(chr(character))
            return True
        return False

    def _update_ui(self) -> None:
        if (
            self.selected_arrow is not None
            and not 0 <= self.selected_arrow < len(self.molecule.arrows)
        ):
            self.selected_arrow = None
        self.canvas.queue_draw()
        self.tool_buttons["select"].set_tooltip_text(
            f"Select: {dict(SELECTION_MODES)[self.selection_mode]} · "
            "double-click for selection modes"
        )
        self.tool_buttons["rotate-3d"].set_tooltip_text(
            f"3D rotate: {dict(SELECTION_MODES)[self.rotation_selection_mode]} · "
            "double-click for selection modes"
        )
        self._sync_format_controls()
        self._update_bond_tool_preview()
        self._update_atom_modifier_tool_preview()
        self._update_arrow_tool_preview()
        self._update_orbital_tool_preview()
        self.undo_button.set_sensitive(self.molecule.can_undo)
        self.redo_button.set_sensitive(self.molecule.can_redo)
        self.copy_button.set_sensitive(bool(
            self.molecule.selected_atoms or self.selected_bonds or self.selected_objects
            or self.selected_arrow is not None or self.selected_orbital is not None
        ))
        tool_label = next(label.upper() for tool, label, _ in TOOLS if tool == self.tool)
        self.mode_badge.set_text(f"{tool_label} TOOL")
        self.status_text.set_text(
            {
                "bond": (
                    "Click to add bonds at 120° increments · drag to draw"
                    if self.click_bond_placement
                    else "Click an endpoint to draw the bond · Esc to cancel"
                    if self.bond_start is not None
                    else "Click a start and endpoint, or drag to draw a bond"
                ),
                "charge": (
                    "Click an atom to apply "
                    f"{ATOM_MODIFIER_LABELS[self.atom_modifier].lower()}"
                ),
                "ring": (
                    f"{self.ring_template_labels[self.ring_template]}: "
                    + (
                        f"click empty canvas to place Cp–{self.cp_metal}"
                        if self.ring_template == "cp-metal-fragment"
                        else (
                            "click empty canvas to place, click an atom to attach, "
                            "or hover and click a bond to fuse"
                        )
                    )
                ),
                "benzene": "Click empty canvas, a carbon atom, or a bond to place benzene",
                "orbital": "Click to place an orbital",
                "text": "Click an atom to edit its label · drag on empty canvas to draw a text box",
                "arrow": f"Drag to draw a {dict(ARROW_TYPES)[self.arrow_type].lower()} arrow",
                "bracket": "Drag to place brackets or symbols · double-click for types",
                "shape": (
                    f"Drag to draw a {dict(SHAPE_CHOICES)[self.shape_kind].lower()} · "
                    "hold Ctrl to constrain · double-click for shapes and styles"
                ),
                "pen": "Drag to draw a freeform line",
                "metallocene": (
                    f"Click empty canvas to place: {dict(METALLOCENE_CHOICES)[self.metallocene_kind]}"
                    " · change Fe or ring atoms like any atom · double-click for types"
                ),
                "rotate-3d": (
                    "Drag a lasso around atoms to rotate" if self.rotation_selection_mode == "freeform"
                    else "Drag a rectangle around atoms to rotate"
                ),
                "select": {
                    "rectangle": "Drag a rectangle to select · drag atoms to move",
                    "freeform": "Drag a lasso to select · drag atoms to move",
                    "atom": "Click atoms to add · Shift-click to remove · drag to move",
                    "bond": "Click bonds to add · Shift-click to remove",
                }[self.selection_mode],
                "erase": "Click an atom, bond, or object to erase it",
            }[self.tool]
        )
        if (
            self.selected_bond is not None
            and self.selected_bond < len(self.molecule.bonds)
        ):
            bond = self.molecule.bonds[self.selected_bond]
            style = {
                "plain": "plain",
                "wedge": "solid wedge",
                "hashed": "hashed wedge",
                "wavy": "wavy (undefined stereochemistry)",
            }[bond.stereo]
            self.status_text.set_text(
                f"Bond selected · {style}, order {bond.order} · "
                "change bond order or stereochemistry on the left"
            )
        self.selected_bonds = {
            index for index in self.selected_bonds
            if 0 <= index < len(self.molecule.bonds)
        }
        has_object_selection = bool(
            self.molecule.selected_atoms or self.selected_bonds or self.selected_objects
            or self.selected_orbital is not None or self.selected_arrow is not None
        )
        for button in self.object_buttons:
            button.set_sensitive(has_object_selection)
        selected = self.molecule.selected
        if selected is None:
            self.selection_text.set_text(
                "Arrow selected"
                if self.selected_arrow is not None
                else "Orbital selected"
                if self.selected_orbital is not None
                and self.selected_orbital < len(self.molecule.orbitals)
                else (
                    f"{len(self.selected_objects)} object(s) selected"
                    if self.selected_objects
                    else f"{len(self.selected_bonds)} bonds selected"
                    if self.selected_bonds
                    else "No atoms selected"
                )
            )
            self.inspector_periodic_button.set_sensitive(False)
            self.inspector_periodic_button.set_label("Choose element…")
        else:
            if len(self.molecule.selected_atoms) > 1:
                self.selection_text.set_text(
                    f"{len(self.molecule.selected_atoms)} atoms selected"
                )
                element_label = "Change selected elements…"
            else:
                atom = self.molecule.atoms[selected]
                self.selection_text.set_text(f"Atom {selected + 1}  ·  {atom.symbol}")
                element_label = f"Change element ({atom.symbol})…"
            self.inspector_periodic_button.set_sensitive(True)
            self.inspector_periodic_button.set_label(element_label)
            if self.tool == "select" and len(self.molecule.selected_atoms) == 1:
                self.status_text.set_text(
                    f"Selected {self.molecule.atoms[selected].symbol} · "
                    "type an element symbol to relabel"
                )
        if (
            self.selected_orbital is not None
            and self.selected_orbital < len(self.molecule.orbitals)
        ):
            orbital = self.molecule.orbitals[self.selected_orbital]
            self.status_text.set_text(
                f"{dict(ORBITAL_KINDS)[orbital.kind].capitalize()} selected · drag to move, "
                "top handle to rotate, lower-right handle to resize"
            )
        elif self.selected_arrow is not None:
            self.status_text.set_text(
                "Arrow selected · drag to move or use the rotation handle"
            )
        elif self.selected_objects:
            self.status_text.set_text(
                "Drag the selection to move · drag its circle to rotate"
            )
        elif self.selected_bonds and not self.molecule.selected_atoms:
            self.status_text.set_text(
                f"{len(self.selected_bonds)} bond(s) selected · use 3D rotate "
                "to change perspective"
            )
        elif self.tool == "orbital":
            self.status_text.set_text(
                f"Click to place a {dict(ORBITAL_KINDS)[self.orbital_kind]}"
            )
        if self.tool == "rotate-3d":
            self.status_text.set_text(
                "Drag selected atoms or bonds to rotate · Shift constrains direction · Esc to exit"
                if self.molecule.selected_atoms
                else (
                    "Drag a lasso around atoms to rotate in 3D · Esc to exit"
                    if self.rotation_selection_mode == "freeform"
                    else "Drag a rectangle around atoms to rotate in 3D · Esc to exit"
                )
            )
        single_atom_selected = len(self.molecule.selected_atoms) == 1
        self._updating_atom_properties = True
        for control in (
            self.charge_spin,
            self.lone_pairs_spin,
            self.radical_spin,
            self.chirality_dropdown,
        ):
            control.set_sensitive(single_atom_selected)
        if single_atom_selected:
            atom = self.molecule.atoms[self.molecule.selected]
            self.charge_spin.set_value(atom.formal_charge)
            self.lone_pairs_spin.set_value(atom.lone_pairs)
            self.radical_spin.set_value(atom.radical_electrons)
            chirality_index = {None: 0, "R": 1, "S": 2}[atom.chirality]
            self.chirality_dropdown.set_selected(chirality_index)
        self._updating_atom_properties = False
        self.atom_count.set_text(str(len(self.molecule.atoms)))
        self.bond_count.set_text(str(len(self.molecule.bonds)))
        self.annotation_count.set_text(
            str(
                len(self.molecule.texts)
                + len(self.molecule.arrows)
                + len(self.molecule.brackets)
                + len(self.molecule.strokes)
            )
        )
        counts: dict[str, int] = {}
        for atom in self.molecule.atoms:
            counts[atom.symbol] = counts.get(atom.symbol, 0) + 1
        self.element_summary.set_text(
            " · ".join(f"{symbol} {count}" for symbol, count in sorted(counts.items()))
            or "—"
        )
        self._update_molecular_analysis()

    def _update_molecular_analysis(self) -> None:
        selected = bool(self.molecule.selected_atoms or self.selected_bonds)
        self.analysis_scope.set_text(
            "Selected structure" if selected else "Whole molecule"
        )
        try:
            analysis = analyze_molecule(
                self.molecule,
                self.molecule.selected_atoms if selected else None,
                self.selected_bonds if selected else None,
            )
        except ChemistryExportError as error:
            self.analysis_formula.set_text("—")
            self.analysis_exact_mass.set_text("—")
            self.analysis_molecular_weight.set_text("—")
            self.analysis_elements.set_text(f"Unavailable: {error}")
            return
        if analysis is None:
            self.analysis_formula.set_text("—")
            self.analysis_exact_mass.set_text("—")
            self.analysis_molecular_weight.set_text("—")
            self.analysis_elements.set_text("Draw a molecule to view analysis")
            return
        self.analysis_formula.set_text(analysis.formula)
        self.analysis_exact_mass.set_text(f"{analysis.exact_mass:.4f}")
        self.analysis_molecular_weight.set_text(
            f"{analysis.molecular_weight:.4f}"
        )
        self.analysis_elements.set_text(
            "\n".join(
                f"{symbol}  {percentage:.2f}%"
                for symbol, percentage in analysis.elemental_percentages
            )
        )

    def _export_selection(self) -> tuple[set[int] | None, set[int] | None]:
        if self.molecule.selected_atoms or self.selected_bonds:
            return self.molecule.selected_atoms.copy(), self.selected_bonds.copy()
        return None, None

    def _svg_source(self) -> Molecule:
        """The whole sketch, or only the selected atoms, bonds and objects."""
        objects = self.selected_objects.copy()
        if self.selected_orbital is not None:
            objects.add(("orbital", self.selected_orbital))
        if self.selected_arrow is not None:
            objects.add(("arrow", self.selected_arrow))
        if not (self.molecule.selected_atoms or self.selected_bonds or objects):
            return self.molecule
        subset = Molecule()
        subset.bond_width = self.molecule.bond_width
        regular_objects = {item for item in objects if item[0] in (
            "arrow", "text", "bracket", "stroke", "orbital"
        )}
        annotations = objects - regular_objects
        included_atoms = self.molecule.selected_atoms.copy()
        for index in self.selected_bonds:
            if not 0 <= index < len(self.molecule.bonds):
                raise ValueError("A selected bond no longer exists.")
            bond = self.molecule.bonds[index]
            included_atoms.update((bond.first, bond.second))
        if included_atoms or regular_objects:
            selection = copy_selection(self.molecule, self.selected_bonds, regular_objects)
            paste_selection(subset, selection, 0.0)
        hidden_atoms = set()
        by_atom: dict[int, set[str]] = {}
        for kind, index in annotations:
            field = {"charge": "formal_charge", "lone_pairs": "lone_pairs",
                     "radical_electrons": "radical_electrons"}.get(kind)
            if (field is None or not 0 <= index < len(self.molecule.atoms)
                or not getattr(self.molecule.atoms[index], field)):
                raise ValueError("A selected annotation no longer exists.")
            if index not in included_atoms:
                by_atom.setdefault(index, set()).add(kind)
        for index, kinds in by_atom.items():
            atom = self.molecule.atoms[index]
            changes = {
                field: getattr(atom, field) if kind in kinds else 0
                for kind, field in (("charge", "formal_charge"), ("lone_pairs", "lone_pairs"),
                                    ("radical_electrons", "radical_electrons"))
            }
            for kind, field in (("charge", "charge_offset"), ("lone_pairs", "lone_pair_offset"),
                                ("radical_electrons", "radical_offset")):
                if kind in kinds:
                    x, y = self.molecule.atom_annotation_position(index, kind)
                    changes[field] = (x - atom.x, y - atom.y)
            if "lone_pairs" in kinds:
                changes["lone_pair_offsets"] = tuple(self.molecule.lone_pair_offsets(index))
            hidden_atoms.add(len(subset.atoms))
            subset.atoms.append(replace(atom, **changes))
        subset._export_hidden_atom_labels = hidden_atoms
        subset.clear_selection()
        return subset

    def _export_svg(self, *_args) -> None:
        self._choose_drawing_export("svg")

    def _export_pdf(self, *_args) -> None:
        self._choose_drawing_export("pdf")

    def _export_png(self, *_args) -> None:
        dialog = Adw.Window(transient_for=self, modal=True, title="PNG image options")
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for setter in (content.set_margin_top, content.set_margin_bottom,
                       content.set_margin_start, content.set_margin_end):
            setter(18)
        controls = []
        for label, minimum, maximum, value in (
            ("Width (pixels)", 16, 16384, 1200),
            ("Height (pixels)", 16, 16384, 800),
            ("Resolution (DPI)", 1, 2400, 300),
        ):
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            text = Gtk.Label(label=label, xalign=0)
            text.set_hexpand(True)
            row.append(text)
            spin = Gtk.SpinButton.new_with_range(minimum, maximum, 1)
            spin.set_value(value)
            row.append(spin)
            controls.append(spin)
            content.append(row)
        content.append(Gtk.Label(
            label="DPI is saved as image metadata; pixel dimensions remain exact.",
            wrap=True, xalign=0,
        ))
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.END)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: dialog.close())
        buttons.append(cancel)
        export = Gtk.Button(label="Choose file…")
        export.add_css_class("suggested-action")
        def proceed(*_args):
            width, height, dpi = (control.get_value_as_int() for control in controls)
            if width * height > 100_000_000:
                self._show_error("PNG images cannot exceed 100 million pixels.")
                return
            dialog.close()
            self._choose_drawing_export("png", width, height, dpi)
        export.connect("clicked", proceed)
        buttons.append(export)
        content.append(buttons)
        dialog.set_content(content)
        dialog.present()

    def _choose_drawing_export(
        self, kind: str, width: int = 1200, height: int = 800, dpi: int = 300,
    ) -> None:
        try:
            data = render_drawing(self._svg_source(), kind, width, height, dpi)
        except (ValueError, cairo.Error) as error:
            self._show_error(f"Could not export {kind.upper()}: {error}")
            return
        chooser = Gtk.FileChooserNative.new(
            f"Export drawing as {kind.upper()}", self, Gtk.FileChooserAction.SAVE,
            "_Export", "_Cancel",
        )
        chooser.set_current_name(f"molecule.{kind}")
        self._show_file_chooser(chooser, self._drawing_export_response, kind, data)

    def _drawing_export_response(self, chooser, response: int, kind: str, data: bytes) -> None:
        if response == Gtk.ResponseType.ACCEPT:
            file = chooser.get_file()
            path = file.get_path() if file else None
            if path:
                if not path.lower().endswith(f".{kind}"):
                    path += f".{kind}"
                self._confirm_overwrite(path, lambda: self._write_drawing(path, kind, data))
            else:
                self._show_error("Could not export: only local files are supported.")
        chooser.destroy()

    def _write_drawing(self, path: str, kind: str, data: bytes) -> None:
        try:
            atomic_write(path, data)
        except OSError as error:
            self._show_error(f"Could not export {kind.upper()}: {error}")
            return
        self.status_text.set_text(f"Exported {Path(path).name}")

    def _export_smiles(self, *_args) -> None:
        try:
            self._show_text_output(
                "Canonical SMILES",
                canonical_smiles(self.molecule, *self._export_selection()),
            )
        except ChemistryExportError as error:
            self._show_error(str(error))

    def _show_iupac_name(self, *_args) -> None:
        selection = self._export_selection()
        dialog = Adw.Window(transient_for=self, modal=True, title="IUPAC Name")
        dialog.set_default_size(620, 240)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for margin in ("top", "bottom", "start", "end"):
            getattr(content, f"set_margin_{margin}")(18)
        status = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        spinner = Gtk.Spinner(spinning=True)
        status.append(spinner)
        note = Gtk.Label(label="Looking up the IUPAC name on PubChem…", xalign=0, wrap=True)
        note.set_hexpand(True)
        status.append(note)
        content.append(status)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        text_view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroll.set_child(text_view)
        content.append(scroll)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        copy_button = Gtk.Button(label="Copy", sensitive=False)
        buttons.append(copy_button)
        close_button = Gtk.Button(label="Close")
        close_button.connect("clicked", lambda *_: dialog.close())
        buttons.append(close_button)
        content.append(buttons)
        dialog.set_content(content)
        self.iupac_dialog = dialog

        def finish(future) -> bool:
            spinner.set_spinning(False)
            spinner.set_visible(False)
            try:
                result = future.result()
            except IupacNameError as error:
                note.set_text("No IUPAC name could be generated for this structure.")
                text_view.get_buffer().set_text(str(error))
                self.status_text.set_text("No IUPAC name available")
                return False
            except Exception as error:  # noqa: BLE001 - report unexpected failures in the dialog
                note.set_text("No IUPAC name could be generated for this structure.")
                text_view.get_buffer().set_text(f"Unexpected error: {error}")
                return False
            source = f"PubChem CID {result.cid}" if result.cid else "PubChem"
            note.set_text(
                f"From {source}; verified with OPSIN to match the drawn structure."
                if result.verified else
                f"From {source}. OPSIN could not parse this name back, so it was not "
                "independently checked."
            )
            text_view.get_buffer().set_text(result.name)
            copy_button.set_sensitive(True)
            copy_button.connect("clicked", lambda button: self._copy_output(button, result.name))
            self.status_text.set_text("IUPAC name generated")
            return False

        source = Molecule()
        source._restore(self.molecule.snapshot())
        future = self.input_executor.submit(iupac_name, source, *selection)
        future.add_done_callback(lambda done: GLib.idle_add(finish, done))
        dialog.present()

    def _export_inchi(self, *_args) -> None:
        try:
            self._show_text_output(
                "InChI",
                inchi_string(self.molecule, *self._export_selection()),
            )
        except ChemistryExportError as error:
            self._show_error(str(error))

    def _export_xyz(self, *_args) -> None:
        """Export XYZ, running a 3D cleanup first unless the molecule already has one."""
        atoms, bonds = self._export_selection()
        chosen = None
        if atoms or bonds:
            chosen = set(atoms or ())
            for index in bonds or ():
                if 0 <= index < len(self.molecule.bonds):
                    chosen.update((self.molecule.bonds[index].first,
                                   self.molecule.bonds[index].second))
        if has_3d_cleanup(self.molecule, chosen):
            self._write_xyz(True)
            return

        def cleaned(succeeded: bool) -> None:
            if not succeeded:
                note = self.status_text.get_text()
                self.status_text.set_text(
                    f"{note} · XYZ uses a generated conformer instead" if note
                    else "XYZ uses a generated conformer")
            self._write_xyz(succeeded)

        self._clean_up("3d", then=cleaned)

    def _write_xyz(self, drawn_3d: bool) -> None:
        try:
            content = xyz_coordinates(
                self.molecule, *self._export_selection(), drawn_3d=drawn_3d)
        except ChemistryExportError as error:
            self._show_error(str(error))
            return
        chooser = Gtk.FileChooserNative.new(
            "Export 3D coordinates",
            self,
            Gtk.FileChooserAction.SAVE,
            "_Export",
            "_Cancel",
        )
        chooser.set_current_name("molecule.xyz")
        self._show_file_chooser(chooser, self._xyz_response, content)

    def _xyz_response(self, chooser, response: int, content: str) -> None:
        if response == Gtk.ResponseType.ACCEPT:
            file = chooser.get_file()
            path = file.get_path() if file else None
            if path:
                if not path.lower().endswith(".xyz"):
                    path += ".xyz"
                try:
                    Path(path).write_text(content + "\n", encoding="utf-8")
                except OSError as error:
                    self._show_error(f"Could not export XYZ: {error}")
        chooser.destroy()

    def _show_text_output(self, title: str, text: str) -> None:
        dialog = Adw.Window(transient_for=self, modal=True, title=title)
        dialog.set_default_size(620, 220)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content.set_margin_top(18)
        content.set_margin_bottom(18)
        content.set_margin_start(18)
        content.set_margin_end(18)
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        text_view = Gtk.TextView()
        text_view.set_editable(False)
        text_view.set_cursor_visible(False)
        text_view.set_monospace(True)
        text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        text_view.get_buffer().set_text(text)
        scroll.set_child(text_view)
        content.append(scroll)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        copy_button = Gtk.Button(label="Copy")
        copy_button.connect(
            "clicked",
            lambda button, *_: self._copy_output(button, text),
        )
        buttons.append(copy_button)
        close_button = Gtk.Button(label="Close")
        close_button.connect("clicked", lambda *_: dialog.close())
        buttons.append(close_button)
        content.append(buttons)
        dialog.set_content(content)
        dialog.present()

    def _copy_output(self, button: Gtk.Button, text: str) -> None:
        value = GObject.Value()
        value.init(str)
        value.set_string(text)
        clipboard = Gdk.Display.get_default().get_clipboard()
        if not clipboard.set_content(Gdk.ContentProvider.new_for_value(value)):
            self._show_error("Could not copy the output to the clipboard.")
            return
        button.set_label("Copied")

    def _show_error(self, message: str) -> None:
        dialog = Adw.AlertDialog(heading="Operation failed", body=message)
        dialog.add_response("close", "_Close")
        dialog.present(self)


def fitted_window_height(needed: int, current: int, monitor_height: int | None) -> int:
    """Default height that shows ``needed`` pixels, without exceeding the monitor."""
    height = max(current, needed)
    if monitor_height:
        # Leave room for the desktop's panels and the window decorations.
        height = min(height, max(WINDOW_MIN_HEIGHT, monitor_height - WINDOW_SCREEN_MARGIN))
    return height


class JDRawApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.window: MoleculeWindow | None = None

    def do_activate(self) -> None:
        load_styles()
        if self.window is None:
            self.window = MoleculeWindow(self)
        self.window.present()


if __name__ == "__main__":
    raise SystemExit(JDRawApp().run(sys.argv))
