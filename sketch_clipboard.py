"""Transfer selected sketch objects through the system clipboard."""

from __future__ import annotations

import json
import math
import types
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from typing import get_args, get_origin, get_type_hints

from model import (
    MAX_ARROW_CURVATURE, BOND_STEREO_STYLES,
    ATOM_ANNOTATION_SCALE_FIELDS, AromaticCycle, ArrowAnnotation, Atom, Bond, BracketAnnotation, is_valid_color,
    ANNOTATION_KINDS, ORBITAL_KIND_IDS, FreeformStroke, Molecule, OrbitalAnnotation, TEXT_ALIGNMENTS, TextNote,
)


MIME_TYPE = "application/x-jdraw-selection+json"
MAX_BYTES = 2_000_000
OBJECT_FIELDS = {
    "text": "texts", "arrow": "arrows", "orbital": "orbitals",
    "bracket": "brackets", "stroke": "strokes",
}
ANNOTATION_FIELDS = {
    "charge": ("formal_charge", "charge_offset", "charge_rotation"),
    "lone_pairs": ("lone_pairs", "lone_pair_offset", "lone_pair_rotation"),
    "radical_electrons": ("radical_electrons", "radical_offset", "radical_rotation"),
}
ANNOTATION_SCALE_FIELDS = ATOM_ANNOTATION_SCALE_FIELDS
ANNOTATION_LAYER_FIELDS = {
    "charge": "charge_layer", "lone_pairs": "lone_pair_layer",
    "radical_electrons": "radical_layer",
}


@dataclass
class CopiedAnnotation:
    kind: str
    value: int
    offset: tuple[float, float]
    rotation: float
    size_scale: float = 1.0
    layer: int = 0
    offsets: tuple[tuple[float, float, float], ...] = ()


@dataclass
class ClipboardSelection:
    atoms: list[Atom]
    bonds: list[Bond]
    cycles: list[AromaticCycle]
    texts: list[TextNote]
    arrows: list[ArrowAnnotation]
    orbitals: list[OrbitalAnnotation]
    brackets: list[BracketAnnotation]
    strokes: list[FreeformStroke]
    annotations: list[CopiedAnnotation]


def copy_selection(
    molecule: Molecule, selected_bonds: set[int], objects: set[tuple[str, int]]
) -> ClipboardSelection:
    selected_atoms = set(molecule.selected_atoms)
    atoms = selected_atoms.copy()
    if any(not 0 <= index < len(molecule.bonds) for index in selected_bonds):
        raise ValueError("A selected bond no longer exists.")
    for index in selected_bonds:
        bond = molecule.bonds[index]
        atoms.update((bond.first, bond.second))
    if any(not 0 <= index < len(molecule.atoms) for index in atoms):
        raise ValueError("A selected atom no longer exists.")
    ordered = sorted(atoms)
    remap = {old: new for new, old in enumerate(ordered)}
    bonds = [
        replace(bond, first=remap[bond.first], second=remap[bond.second])
        for index, bond in enumerate(molecule.bonds)
        if index in selected_bonds or bond.first in selected_atoms and bond.second in selected_atoms
    ]
    edges = {frozenset((bond.first, bond.second)) for bond in bonds}
    cycles = [
        replace(cycle, atom_indices=tuple(remap[i] for i in cycle.atom_indices))
        for cycle in molecule.aromatic_cycles
        if all(i in atoms for i in cycle.atom_indices)
        and all(frozenset((remap[cycle.atom_indices[i]],
                           remap[cycle.atom_indices[(i + 1) % len(cycle.atom_indices)]])) in edges
                for i in range(len(cycle.atom_indices)))
    ]
    selection = ClipboardSelection(
        [replace(molecule.atoms[i]) for i in ordered], bonds, cycles,
        [], [], [], [], [], [],
    )
    for kind, index in sorted(objects):
        if kind in ANNOTATION_FIELDS:
            if not 0 <= index < len(molecule.atoms):
                raise ValueError("A selected annotation no longer exists.")
            if index in atoms:
                continue
            atom = molecule.atoms[index]
            value_field, _, rotation_field = ANNOTATION_FIELDS[kind]
            value = getattr(atom, value_field)
            if not value:
                raise ValueError("A selected annotation no longer exists.")
            x, y = molecule.atom_annotation_position(index, kind)
            selection.annotations.append(CopiedAnnotation(
                kind, value, (x - atom.x, y - atom.y), getattr(atom, rotation_field),
                getattr(atom, ANNOTATION_SCALE_FIELDS[kind]),
                getattr(atom, ANNOTATION_LAYER_FIELDS[kind]),
                tuple(molecule.lone_pair_offsets(index)) if kind == "lone_pairs" else (),
            ))
        elif kind in OBJECT_FIELDS:
            source = getattr(molecule, OBJECT_FIELDS[kind])
            if not 0 <= index < len(source):
                raise ValueError("A selected object no longer exists.")
            item = source[index]
            item = replace(item, points=item.points.copy()) if kind == "stroke" else replace(item)
            getattr(selection, OBJECT_FIELDS[kind]).append(item)
        else:
            raise ValueError(f"Unknown selected object: {kind}")
    if not any(getattr(selection, field.name) for field in fields(selection)):
        raise ValueError("Select something to copy first.")
    _validate(selection)
    return selection


def _decode(value, expected, *, max_items: int = 10000, max_string: int = 10000):
    origin, args = get_origin(expected), get_args(expected)
    if origin is types.UnionType:
        for option in args:
            try:
                return _decode(value, option, max_items=max_items, max_string=max_string)
            except ValueError:
                continue
        raise ValueError("Invalid clipboard value.")
    if origin in (list, tuple):
        if not isinstance(value, list) or len(value) > max_items:
            raise ValueError("Invalid clipboard list.")
        if origin is list or len(args) == 2 and args[1] is Ellipsis:
            converted = [_decode(item, args[0], max_items=max_items, max_string=max_string)
                         for item in value]
        else:
            if len(value) != len(args):
                raise ValueError("Invalid clipboard tuple.")
            converted = [_decode(item, arg, max_items=max_items, max_string=max_string)
                         for item, arg in zip(value, args)]
        return converted if origin is list else tuple(converted)
    if isinstance(expected, type) and is_dataclass(expected):
        if expected in (Atom, Bond, TextNote, ArrowAnnotation, OrbitalAnnotation,
                        BracketAnnotation, FreeformStroke, CopiedAnnotation) and isinstance(value, dict):
            value = {"layer": 0, **value}
        if expected is Atom and isinstance(value, dict):
            value = {
                "label_scale": 1.0, "charge_scale": 1.0, "lone_pair_scale": 1.0,
                "radical_scale": 1.0, "charge_layer": 0, "lone_pair_layer": 0,
                "radical_layer": 0, "font_family": "Sans", "font_size": 0.0,
                "font_bold": True, "font_italic": False, "font_underline": False,
                "show_vertex": False, "hydrogen_reduction": 0, "lone_pair_offsets": [],
                **value,
            }
        if expected is Bond and isinstance(value, dict):
            value = {"partial": False, **value}
        if expected is CopiedAnnotation and isinstance(value, dict):
            value = {"size_scale": 1.0, "offsets": [], **value}
        if expected is BracketAnnotation and isinstance(value, dict):
            value = {"kind": "square-pair", "size_scale": 1.0, "dashed": False,
                     "shadow": False, "filled": False, **value}
        if expected is TextNote and isinstance(value, dict) and "mirrored" not in value:
            value = {**value, "mirrored": False}
        if expected is TextNote and isinstance(value, dict):
            value = {"box_width": 0.0, **value}
        if expected is ArrowAnnotation and isinstance(value, dict):
            value = {"size_scale": 1.0, "mirrored": False, **value}
        if not isinstance(value, dict) or set(value) != {f.name for f in fields(expected)}:
            raise ValueError("Invalid clipboard object.")
        hints = get_type_hints(expected)
        return expected(**{field.name: _decode(value[field.name], hints[field.name],
                                               max_items=max_items, max_string=max_string)
                           for field in fields(expected)})
    if expected is float:
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 10_000_000:
            raise ValueError("Invalid clipboard number.")
        return float(value)
    if expected is int:
        if type(value) is not int or abs(value) > 10_000_000:
            raise ValueError("Invalid clipboard integer.")
        return value
    if expected is str:
        if not isinstance(value, str) or len(value) > max_string:
            raise ValueError("Invalid clipboard string.")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Invalid clipboard text encoding.") from error
        return value
    if expected is bool and type(value) is bool:
        return value
    if expected is type(None) and value is None:
        return None
    raise ValueError("Invalid clipboard value.")


def _validate(selection: ClipboardSelection, *, allow_empty: bool = False) -> None:
    if not allow_empty and not any(getattr(selection, field.name) for field in fields(selection)):
        raise ValueError("The clipboard selection is empty.")
    for atom in selection.atoms:
        if (not is_valid_color(atom.color) or atom.label_kind not in ("element", "group", "undefined")
            or not atom.symbol or any(ord(char) < 32 for char in atom.symbol)
            or atom.chirality not in (None, "R", "S")
            or not -128 <= atom.formal_charge <= 127 or not 0 <= atom.lone_pairs <= 6
            or not 0 <= atom.radical_electrons <= 127
            or not 0 <= atom.explicit_hydrogens <= 255
            or not 0 <= atom.hydrogen_reduction <= 255
            or len(atom.lone_pair_offsets) > 6
            or any(not 0.01 <= getattr(atom, field) <= 100 for field in (
                "label_scale", "charge_scale", "lone_pair_scale", "radical_scale"
            )) or not (atom.font_size == 0 or 1 <= atom.font_size <= 1000)
            or not atom.font_family or len(atom.font_family) > 200
            or any(ord(char) < 32 for char in atom.font_family)):
            raise ValueError("Invalid atom in clipboard.")
    edges = set()
    for bond in selection.bonds:
        edge = frozenset((bond.first, bond.second))
        if (len(edge) != 2 or min(edge) < 0 or max(edge) >= len(selection.atoms)
            or edge in edges or bond.order not in (1, 2, 3) or not is_valid_color(bond.color)
            or bond.stereo not in BOND_STEREO_STYLES
            or bond.stereo != "plain" and bond.order != 1
            or bond.partial and (bond.order == 3 or bond.stereo != "plain")
            or not 0 <= bond.width <= 1200):
            raise ValueError("Invalid bond in clipboard.")
        edges.add(edge)
    for cycle in selection.cycles:
        vertices = cycle.atom_indices
        if (len(vertices) < 3 or len(set(vertices)) != len(vertices)
            or cycle.style not in ("circle", "kekule")
            or any(frozenset((vertices[i], vertices[(i + 1) % len(vertices)])) not in edges
                   for i in range(len(vertices)))):
            raise ValueError("Invalid aromatic cycle in clipboard.")
    for note in selection.texts:
        if (not note.text or any(ord(char) < 32 and char != "\n" for char in note.text)
            or not 1 <= note.font_size <= 1000 or note.align not in TEXT_ALIGNMENTS
            or not note.font_family or len(note.font_family) > 200
            or any(ord(char) < 32 for char in note.font_family)
            or not 0 <= note.box_width <= 100000):
            raise ValueError("Invalid text in clipboard.")
        Molecule._normalize_text_scripts(note.text, note.script_spans)
    for arrow in selection.arrows:
        if (not is_valid_color(arrow.color) or arrow.kind not in (
            "reaction", "equilibrium", "biased-equilibrium", "resonance",
            "hypothetical", "retrosynthetic", "curved",
        ) or not -MAX_ARROW_CURVATURE <= arrow.curvature <= MAX_ARROW_CURVATURE or not 0.01 <= arrow.size_scale <= 100):
            raise ValueError("Invalid arrow in clipboard.")
    for orbital in selection.orbitals:
        if (orbital.kind not in ORBITAL_KIND_IDS
            or orbital.appearance not in ("black-white", "white-black")
            or orbital.phase_style not in ("solid", "shaded")
            or orbital.width <= 0 or orbital.height <= 0):
            raise ValueError("Invalid orbital in clipboard.")
    for bracket in selection.brackets:
        if (not is_valid_color(bracket.color) or bracket.kind not in ANNOTATION_KINDS
            or not 0.01 <= bracket.size_scale <= 100):
            raise ValueError("Invalid bracket in clipboard.")
    for stroke in selection.strokes:
        if not is_valid_color(stroke.color) or stroke.width <= 0 or len(stroke.points) < 2:
            raise ValueError("Invalid stroke in clipboard.")
    for annotation in selection.annotations:
        limits = {"charge": (-128, 127), "lone_pairs": (1, 6), "radical_electrons": (1, 127)}
        if (annotation.kind not in limits or not annotation.value
            or not limits[annotation.kind][0] <= annotation.value <= limits[annotation.kind][1]
            or not 0.01 <= annotation.size_scale <= 100
            or len(annotation.offsets) > 6):
            raise ValueError("Invalid atom annotation in clipboard.")


def encode(selection: ClipboardSelection) -> bytes:
    _validate(selection)
    data = json.dumps({"version": 1, "selection": asdict(selection)},
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("The selection is too large to copy.")
    return data


def decode(data: bytes) -> ClipboardSelection:
    if len(data) > MAX_BYTES:
        raise ValueError("The clipboard selection is too large.")
    try:
        payload = json.loads(data)
        if (not isinstance(payload, dict) or set(payload) != {"version", "selection"}
            or type(payload["version"]) is not int or payload["version"] != 1):
            raise ValueError("Unsupported clipboard format.")
        selection = _decode(payload["selection"], ClipboardSelection)
        _validate(selection)
        return selection
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError("Invalid JDRaw clipboard data.") from error


def paste_selection(
    molecule: Molecule, selection: ClipboardSelection, offset: float
) -> tuple[set[int], set[tuple[str, int]]]:
    _validate(selection)
    target = None
    if selection.annotations:
        if len(molecule.selected_atoms) != 1:
            raise ValueError("Select exactly one target atom to paste atom annotations.")
        target = next(iter(molecule.selected_atoms))
        if not 0 <= target < len(molecule.atoms):
            raise ValueError("The target atom no longer exists.")
        kinds = [annotation.kind for annotation in selection.annotations]
        if len(set(kinds)) != len(kinds):
            raise ValueError("Cannot paste multiple annotations of the same kind onto one atom.")
        for kind in kinds:
            value_field, _, _ = ANNOTATION_FIELDS[kind]
            if getattr(molecule.atoms[target], value_field):
                raise ValueError(f"The target atom already has a {kind.replace('_', ' ')} annotation.")

    before = molecule.snapshot()
    base = len(molecule.atoms)
    molecule.atoms.extend(replace(atom, x=atom.x + offset, y=atom.y + offset)
                          for atom in selection.atoms)
    molecule.bonds.extend(replace(bond, first=bond.first + base, second=bond.second + base)
                          for bond in selection.bonds)
    molecule.aromatic_cycles.extend(
        replace(cycle, atom_indices=tuple(index + base for index in cycle.atom_indices))
        for cycle in selection.cycles
    )
    objects = set()
    for kind, field in OBJECT_FIELDS.items():
        destination = getattr(molecule, field)
        for item in getattr(selection, field):
            index = len(destination)
            if kind in ("text", "orbital"):
                item = replace(item, x=item.x + offset, y=item.y + offset)
            elif kind in ("arrow", "bracket"):
                item = replace(item, x1=item.x1 + offset, y1=item.y1 + offset,
                               x2=item.x2 + offset, y2=item.y2 + offset)
            else:
                item = replace(item, points=[(x + offset, y + offset) for x, y in item.points])
            destination.append(item)
            objects.add((kind, index))
    if target is not None:
        atom = molecule.atoms[target]
        for annotation in selection.annotations:
            value_field, offset_field, rotation_field = ANNOTATION_FIELDS[annotation.kind]
            setattr(atom, value_field, annotation.value)
            setattr(atom, offset_field, annotation.offset)
            setattr(atom, rotation_field, annotation.rotation)
            setattr(atom, ANNOTATION_SCALE_FIELDS[annotation.kind], annotation.size_scale)
            setattr(atom, ANNOTATION_LAYER_FIELDS[annotation.kind], annotation.layer)
            if annotation.kind == "lone_pairs":
                atom.lone_pair_offsets = annotation.offsets[:annotation.value]
            objects.add((annotation.kind, target))
    molecule.select_atoms(set(range(base, len(molecule.atoms))))
    molecule.commit(before)
    return molecule.selected_atoms.copy(), objects
