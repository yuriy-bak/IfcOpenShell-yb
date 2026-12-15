# Bonsai - OpenBIM Blender Add-on
# Copyright (C) 2026 Bonsai contributors
#
# This file is part of Bonsai.
#
# Bonsai is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Bonsai is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Bonsai.  If not, see <http://www.gnu.org/licenses/>.

"""Icon toolbar: one horizontal row for every action icon.

With ``Preferences > Gizmos > Icon Placement = Toolbar`` the action icons of
all Bonsai gizmo groups (pen / validate / cancel, join, split, extend, port
locks, unjoin, add opening...) are taken off the model and laid out in one
row with a constant on-screen size, either just above the selection or at
the top centre of the viewport. Hovering an icon draws a leader from the
icon to the place in the model it acts on.

The gizmo groups keep owning their gizmos, operators and visibility logic:
each group positions its icons as usual and then calls :func:`collect`,
which records where every visible icon was anchored and moves it into its
toolbar slot. Slots come from the previous frame's collection (finalised in
a ``POST_VIEW`` handler), so the row is assembled across groups without the
groups knowing about each other. Layout is kept in region pixels and
converted to world space with the current view on every placement, so the
row does not swim while orbiting.

Icons that do the same thing at several places (port locks, unjoin at
every wall connection) can be merged by a group via
``TOOLBAR_MERGE_TYPES``: one toolbar button stands for all of them; hovering
it shows every place, clicking it puts the individual icons back on the
model (at toolbar size) so the right one can be clicked. A single candidate
is never merged. Dimension handles, door swing arcs, count labels and other
direct-manipulation gizmos stay on the model."""

from __future__ import annotations

import math
from typing import Any, Optional

import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

import bonsai.tool as tool

# Sizes in toolbar units: 1 unit = Viewport > Gizmo Size px * UI scale * Toolbar Scale.
GLYPH_SCALE = 0.5  # icon tris span about +-0.4, so ~0.4 unit wide
SLOT_WIDTH = 0.6
GROUP_GAP = 0.3
ROW_CLEARANCE = 0.55  # icon centre above / below the selection outline
TOP_CLEARANCE = 0.55  # icon centre below the top of the viewport (Viewport Top)
GLYPH_EXTENT = 0.8  # glyphs are normalised to this width / height (local units)
BORDER = 0.4  # keep icon centres this far inside the region
LEADER_RING = 0.12  # ring radius at the action place
BACKDROP_HEIGHT = 0.75  # dark rounded strip behind the row, for contrast
BACKDROP_PAD = 0.4  # strip extends this far past the first / last icon centre
BACKDROP_ALPHA = 0.45

# Gizmo groups declare an order (lower first); the parametric edit row leads.
DEFAULT_ORDER = 50

PROXY_POOL_SIZE = 8


# --- preferences ---------------------------------------------------------------


def _gizmo_prefs():
    try:
        return tool.Blender.get_addon_preferences().gizmos
    except Exception:
        return None


def is_enabled() -> bool:
    prefs = _gizmo_prefs()
    return prefs is not None and getattr(prefs, "icon_placement", "ELEMENT") == "TOOLBAR"


def unit_px(context: bpy.types.Context) -> float:
    prefs = _gizmo_prefs()
    view = context.preferences.view
    ui_scale = getattr(context.preferences.system, "ui_scale", 1.0) or 1.0
    return view.gizmo_size * ui_scale * (getattr(prefs, "toolbar_scale", 1.0) if prefs else 1.0)


# --- view helpers ------------------------------------------------------------------


def _region_ok(context) -> bool:
    region = getattr(context, "region", None)
    return region is not None and region.type == "WINDOW" and getattr(context, "region_data", None) is not None


def pixel_size(context: bpy.types.Context, world: Vector) -> float | None:
    """World length of one region pixel at ``world`` depth (analytic, double
    precision: a 1 px project / unproject difference loses its digits in
    single precision far from the origin)."""
    region = context.region
    rv3d = context.region_data
    sx = float(rv3d.window_matrix[0][0])
    if sx == 0.0 or region.width <= 0:
        return None
    if rv3d.is_perspective:
        row = rv3d.view_matrix[2]
        x, y, z = (float(c) for c in world)
        depth = -(float(row[0]) * x + float(row[1]) * y + float(row[2]) * z + float(row[3]))
        if depth <= 0.0:
            return None
        return 2.0 * depth / (region.width * sx)
    return 2.0 / (region.width * sx)


def unproject(context: bpy.types.Context, xy: tuple[float, float], reference: Vector) -> Vector | None:
    """World point under region pixel ``xy`` at the view depth of
    ``reference``. Done in double precision in view space: bpy_extras'
    ``region_2d_to_location_3d`` goes through the inverted perspective matrix
    in single precision and falls apart far from the origin."""
    region = context.region
    rv3d = context.region_data
    vm = [[float(v) for v in row] for row in rv3d.view_matrix]
    pm = [[float(v) for v in row] for row in rv3d.window_matrix]
    if pm[0][0] == 0.0 or pm[1][1] == 0.0 or region.width <= 0 or region.height <= 0:
        return None
    x, y, z = (float(c) for c in reference)
    ze = vm[2][0] * x + vm[2][1] * y + vm[2][2] * z + vm[2][3]
    ndc_x = 2.0 * xy[0] / region.width - 1.0
    ndc_y = 2.0 * xy[1] / region.height - 1.0
    if rv3d.is_perspective:
        d = -ze
        if d <= 0.0:
            return None
        xe = (ndc_x * d - pm[0][2] * ze) / pm[0][0]
        ye = (ndc_y * d - pm[1][2] * ze) / pm[1][1]
    else:
        xe = (ndc_x - pm[0][3] - pm[0][2] * ze) / pm[0][0]
        ye = (ndc_y - pm[1][3] - pm[1][2] * ze) / pm[1][1]
    # world = R^T (eye_point - t)
    ex, ey, ez = xe - vm[0][3], ye - vm[1][3], ze - vm[2][3]
    return Vector(
        (
            vm[0][0] * ex + vm[1][0] * ey + vm[2][0] * ez,
            vm[0][1] * ex + vm[1][1] * ey + vm[2][1] * ez,
            vm[0][2] * ex + vm[1][2] * ey + vm[2][2] * ez,
        )
    )


def billboard_rotation(context: bpy.types.Context) -> Matrix:
    return context.region_data.view_matrix.to_3x3().transposed().to_4x4()


def _depth_reference(context: bpy.types.Context) -> Vector:
    """World point whose depth the toolbar is drawn at: the centre of the
    selection when it is in front of the camera, else the view pivot."""
    rv3d = context.region_data
    objs = [o for o in getattr(context, "selected_objects", []) or [] if o is not None]
    if objs:
        centre = Vector((0.0, 0.0, 0.0))
        for o in objs[:32]:
            centre += o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8.0)
        centre /= min(len(objs), 32)
        if pixel_size(context, centre) is not None:
            return centre
    return Vector(rv3d.view_location)


def _top_limit(context: bpy.types.Context) -> float:
    """Top of the free part of the region: overlapping (transparent) header
    and tool settings regions are excluded."""
    region = context.region
    top = float(region.height)
    area = getattr(context, "area", None)
    if area is None:
        return top
    for r in area.regions:
        if r.type in {"HEADER", "TOOL_HEADER"} and r.height > 1 and r.width > 1:
            if region.y <= r.y < region.y + region.height:
                top = min(top, float(r.y - region.y))
    return top


def _free_bounds(context: bpy.types.Context) -> tuple[float, float, float]:
    """(left, right, bottom) of the region part not covered by overlapping
    (transparent) toolbar, sidebar, footer and asset shelf regions."""
    region = context.region
    left, right, bottom = 0.0, float(region.width), 0.0
    area = getattr(context, "area", None)
    if area is None:
        return left, right, bottom
    for r in area.regions:
        if r.width <= 1 or r.height <= 1 or r == region:
            continue
        if not (region.x <= r.x < region.x + region.width and region.y <= r.y < region.y + region.height):
            continue
        rx, ry = r.x - region.x, r.y - region.y
        if r.type == "TOOLS":
            left = max(left, float(rx + r.width))
        elif r.type == "UI":
            right = min(right, float(rx))
        elif r.type in {"FOOTER", "ASSET_SHELF", "ASSET_SHELF_HEADER", "TOOL_PROPS"} and ry < region.height / 2:
            bottom = max(bottom, float(ry + r.height))
    return left, right, bottom


def _navigate_width(context: bpy.types.Context) -> float:
    space = getattr(context, "space_data", None)
    if space is None or not getattr(space, "show_gizmo", True) or not getattr(space, "show_gizmo_navigate", True):
        return 0.0
    ui = getattr(context.preferences.system, "ui_scale", 0.0) or 1.0
    return (getattr(context.preferences.view, "gizmo_size_navigate_v3d", 80) + 30.0) * ui


def _text_info_rect(context: bpy.types.Context) -> tuple[float, float, float, float] | None:
    """Approximate (x0, y0, x1, y1) of the viewport text info (view name,
    object name, statistics) drawn in the top-left corner."""
    space = getattr(context, "space_data", None)
    overlay = getattr(space, "overlay", None)
    if overlay is None:
        return None
    if not (getattr(overlay, "show_overlays", True) and (overlay.show_text or overlay.show_stats)):
        return None
    region = context.region
    # System UI scale: Resolution Scale times the display DPI factor (UI_SCALE_FAC).
    ui = getattr(context.preferences.system, "ui_scale", 0.0) or 1.0
    line_h = 20.0 * ui  # U.widget_unit
    left = 0.0
    area = getattr(context, "area", None)
    if area is not None:
        for r in area.regions:
            if r.type == "TOOLS" and r.width > 1 and region.x <= r.x < region.x + region.width / 2:
                left = max(left, float(r.x + r.width - region.x))
    left += 10.0 * ui
    lines = []
    if overlay.show_text:
        obj = getattr(context, "active_object", None)
        lines.append("User Orthographic")
        # The line names the active object's collection (Bonsai: its storey);
        # without an active object, the active collection.
        names = [c.name for c in (getattr(obj, "users_collection", None) or ())[:1]]
        if not names:
            try:
                names.append(context.view_layer.active_layer_collection.name)
            except AttributeError:
                pass
        for coll in names or [""]:
            lines.append(f"({context.scene.frame_current}) {coll} | {obj.name if obj else ''}")
    n_lines = len(lines) + (9 if overlay.show_stats else 0)
    width = 0.0
    try:
        import blf

        blf.size(0, 11.0 * ui)
        width = max((blf.dimensions(0, t)[0] for t in lines), default=0.0)
    except Exception:
        width = max((len(t) for t in lines), default=0) * 7.0 * ui
    if overlay.show_stats:
        width = max(width, 180.0 * ui)
    top = _top_limit(context)
    return (left - 5.0 * ui, top - n_lines * line_h - 0.5 * line_h, left + width + 8.0 * ui, top)


def _selection_points(context: bpy.types.Context) -> list[Vector]:
    """Screen points along the bounding-box edges of the selection."""
    region = context.region
    rv3d = context.region_data
    points = []
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    for o in (getattr(context, "selected_objects", []) or [])[:32]:
        corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
        for a, b in edges:
            for i in range(7):
                t = i / 6.0
                p = view3d_utils.location_3d_to_region_2d(region, rv3d, corners[a].lerp(corners[b], t))
                if p is not None:
                    points.append(p)
    return points


# --- per-region state -------------------------------------------------------------


class Entry:
    __slots__ = ("key", "order", "group_id", "members", "anchors", "merged", "icon_cls")

    def __init__(self, key, order, group_id, members, anchors, merged, icon_cls):
        self.key = key
        self.order = order
        self.group_id = group_id
        self.members = members
        self.anchors = anchors
        self.merged = merged
        self.icon_cls = icon_cls


class ToolbarState:
    def __init__(self):
        self.collected: dict[str, list[Entry]] = {}  # group id -> entries, this frame
        self.group_seen: dict[str, int] = {}
        self.entries: list[Entry] = []  # last finalised frame
        self.slots: dict[tuple, tuple[float, float]] = {}  # entry key -> region px
        self.signature: tuple = ()

    def finalize(self, context: bpy.types.Context) -> bool:
        """Turn this frame's collection into slots. Returns True when the
        layout changed (a redraw is then needed to apply it)."""
        entries = [e for gid in self.collected for e in self.collected[gid]]
        self.collected = {}
        entries.sort(key=lambda e: e.order)
        self.entries = entries
        slots = _layout(context, entries) if entries else {}
        signature = tuple((k, round(x), round(y)) for k, (x, y) in sorted(slots.items(), key=lambda kv: str(kv[0])))
        changed = signature != self.signature
        self.signature = signature
        self.slots = slots
        return changed


_states: dict[int, ToolbarState] = {}
_expanded: dict[str, Any] = {"key": None, "token": None}


def _state(context) -> ToolbarState:
    key = context.region.as_pointer()
    st = _states.get(key)
    if st is None:
        st = _states[key] = ToolbarState()
    return st


def _selection_token() -> tuple:
    try:
        names = tuple(sorted(o.name for o in tool.Blender.get_selected_objects()))
    except Exception:
        names = ()
    try:
        gen = tool.Parametric.get_geom_generation()
    except Exception:
        gen = None
    return names, gen


# --- collection (called by gizmo groups) ------------------------------------------


def _is_toolbar_icon(gz: bpy.types.Gizmo) -> bool:
    from bonsai.bim.module.drawing import gizmos

    if not isinstance(gz, gizmos.StaticTrisGizmoMixin):
        return False
    if isinstance(gz, gizmos.GizmoArc):  # door swing arcs act in place
        return False
    if isinstance(gz, GizmoToolbarProxy):
        return False
    return True


def _group_id(group) -> str:
    return getattr(type(group), "bl_idname", type(group).__name__)


def collect(group, context: bpy.types.Context) -> None:
    """Record the visible action icons of ``group`` and move them into their
    toolbar slots. Call at the end of a group's ``refresh`` / ``draw_prepare``
    positioning pass. No-op unless the toolbar is enabled."""
    if not is_enabled() or not _region_ok(context):
        return
    try:
        _collect(group, context)
    except ReferenceError:
        pass


def _collect(group, context) -> None:
    st = _state(context)
    gid = _group_id(group)
    order_base = getattr(group, "TOOLBAR_ORDER", DEFAULT_ORDER)
    if gid not in st.group_seen:
        st.group_seen[gid] = len(st.group_seen)
    merge_types = set(getattr(group, "TOOLBAR_MERGE_TYPES", ()) or ())

    icons = [(i, gz) for i, gz in enumerate(group.gizmos) if _is_toolbar_icon(gz) and not gz.hide]
    anchor_of = {id(gz): _anchor(gz) for _, gz in icons}
    entries: list[Entry] = []
    merged: dict[str, list[tuple[int, Any]]] = {}
    for i, gz in icons:
        idname = getattr(type(gz), "bl_idname", "")
        if idname in merge_types:
            merged.setdefault(idname, []).append((i, gz))
            continue
        entries.append(
            Entry((gid, i), (order_base, st.group_seen[gid], i), gid, [gz], [anchor_of[id(gz)]], False, type(gz))
        )
    for idname, items in merged.items():
        if len(items) == 1:
            i, gz = items[0]
            entries.append(
                Entry((gid, i), (order_base, st.group_seen[gid], i), gid, [gz], [anchor_of[id(gz)]], False, type(gz))
            )
            continue
        first = items[0][0]
        entries.append(
            Entry(
                (gid, "merged", idname),
                (order_base, st.group_seen[gid], first),
                gid,
                [gz for _, gz in items],
                [anchor_of[id(gz)] for _, gz in items],
                True,
                type(items[0][1]),
            )
        )
    st.collected[gid] = entries

    rot = billboard_rotation(context)
    upx = unit_px(context)
    expanded_key = _expanded["key"]
    for entry in entries:
        if entry.merged:
            if expanded_key == entry.key:
                # Expanded: the individual icons go back to their places at toolbar size.
                for gz, anchor in zip(entry.members, entry.anchors):
                    px = pixel_size(context, anchor)
                    if px is not None:
                        _place(gz, glyph_matrix(anchor, rot, GLYPH_SCALE * upx * px, type(gz)), anchor)
            else:
                # Collapsed: shrink in place (hidden icons may never be re-shown
                # by groups that only toggle ``hide`` on state changes).
                for gz, anchor in zip(entry.members, entry.anchors):
                    _place(gz, Matrix.Translation(anchor) @ Matrix.Scale(1e-6, 4), anchor)
            continue
        slot = st.slots.get(entry.key)
        if slot is None:
            # New icon: hidden (shrunk in place) until the next frame lays it
            # out, so it never flashes at its on-element position.
            gz = entry.members[0]
            _place(gz, Matrix.Translation(entry.anchors[0]) @ Matrix.Scale(1e-6, 4), entry.anchors[0])
            continue
        world, scale = slot_world(context, slot)
        if world is None:
            continue
        gz = entry.members[0]
        _place(gz, glyph_matrix(world, rot, scale, type(gz)), entry.anchors[0])


# Gizmo -> (matrix we set, its anchor). A group that does not rewrite an
# icon's matrix every frame would otherwise hand us our own toolbar position
# as the anchor.
_placed: dict[int, tuple[Matrix, Vector]] = {}


def _gizmo_id(gz) -> int:
    try:
        return gz.as_pointer()
    except AttributeError:
        return id(gz)


def _anchor(gz) -> Vector:
    placed = _placed.get(_gizmo_id(gz))
    if placed is not None and placed[0] == gz.matrix_basis:
        return placed[1].copy()
    return gz.matrix_basis.translation.copy()


# Gizmo -> where its action happens, for the hover leader. Groups set it when
# the icon sits off the action point (stacked cursor icons); ``NO_LEADER``
# for icons that act on the whole element (edit row). Unset: the icon's own
# on-element position.
NO_LEADER = object()
_targets: dict[int, Any] = {}
_spans: dict[int, tuple[Vector, Vector, bool]] = {}
_outlines: dict[int, tuple[list[Vector], bool]] = {}
TRIM_COLOR = (0.9, 0.2, 0.2, 1.0)
# Icons that act on the whole element: no leader unless a group says otherwise.
NO_LEADER_TYPES = {"VIEW3D_GT_pen", "VIEW3D_GT_validate", "VIEW3D_GT_cancel", "VIEW3D_GT_array_all", "VIEW3D_GT_cycle"}


def set_target(
    gz, point: Optional[Vector], span_from: Optional[Vector] = None, trim: bool = False, outline=None
) -> None:
    """``span_from``: also highlight the stretch from there to ``point`` on
    hover, red when it is cut off (``trim``), in the hover colour when it grows.
    ``outline``: closed loop drawn on hover (e.g. the section at a cut)."""
    if len(_targets) > 4096:
        _targets.clear()
        _spans.clear()
        _outlines.clear()
    pid = _gizmo_id(gz)
    _targets[pid] = NO_LEADER if point is None else point.copy()
    if span_from is None or point is None:
        _spans.pop(pid, None)
    else:
        _spans[pid] = (span_from.copy(), point.copy(), trim)
    if not outline or point is None:
        _outlines.pop(pid, None)
    else:
        _outlines[pid] = ([v.copy() for v in outline], trim)


def _leader_target(gz, anchor: Vector) -> Optional[Vector]:
    try:
        target = _targets.get(_gizmo_id(gz))
    except ReferenceError:
        return None
    if target is NO_LEADER:
        return None
    if target is None and getattr(type(gz), "bl_idname", "") in NO_LEADER_TYPES:
        return None
    return anchor if target is None else target


def _place(gz, matrix: Matrix, anchor: Vector) -> None:
    gz.matrix_basis = matrix
    _placed[_gizmo_id(gz)] = (gz.matrix_basis.copy(), anchor.copy())


_glyph_fit: dict[type, tuple[float, float, float]] = {}


def glyph_fit(icon_cls: type) -> tuple[float, float, float]:
    """(scale factor, centre x, centre y) that make a glyph ``GLYPH_EXTENT``
    wide or tall and centre it on its slot: glyphs are authored at different
    sizes and around different origins (the padlock sits above its origin)."""
    fit = _glyph_fit.get(icon_cls)
    if fit is None:
        tris = getattr(icon_cls, "tris", None) or ()
        if tris:
            xs = [v[0] for v in tris]
            ys = [v[1] for v in tris]
            extent = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
            factor = min(max(GLYPH_EXTENT / extent, 0.5), 2.0)
            fit = (factor, (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
        else:
            fit = (1.0, 0.0, 0.0)
        _glyph_fit[icon_cls] = fit
    return fit


def glyph_matrix(world: Vector, rot: Matrix, scale: float, icon_cls: type) -> Matrix:
    factor, cx, cy = glyph_fit(icon_cls)
    s = scale * factor
    return Matrix.Translation(world) @ rot @ Matrix.Scale(s, 4) @ Matrix.Translation((-cx, -cy, 0.0))


def slot_world(context, slot: tuple[float, float]) -> tuple[Vector | None, float]:
    """World position and icon scale for a slot in region pixels."""
    ref = _depth_reference(context)
    px = pixel_size(context, ref)
    if px is None:
        return None, 1.0
    world = unproject(context, slot, ref)
    return world, GLYPH_SCALE * unit_px(context) * px


# --- layout ------------------------------------------------------------------------


def _layout(context, entries: list[Entry]) -> dict[tuple, tuple[float, float]]:
    upx = unit_px(context)
    region = context.region
    xs = []
    x = 0.0
    prev_group = None
    for e in entries:
        if prev_group is not None and e.group_id != prev_group:
            x += GROUP_GAP * upx
        xs.append(x)
        x += SLOT_WIDTH * upx
        prev_group = e.group_id
    width = x - SLOT_WIDTH * upx  # first to last icon centre
    top = _top_limit(context)
    margin = BORDER * upx
    prefs = _gizmo_prefs()
    position = getattr(prefs, "toolbar_position", "SELECTION") if prefs else "SELECTION"

    left, right, bottom = _free_bounds(context)
    cx = (left + right) / 2.0
    y = top - TOP_CLEARANCE * upx
    if position == "TOP":
        # Right-aligned: the left end stays put whatever the object name length.
        cx = right - _navigate_width(context) - width / 2.0 - BACKDROP_PAD * upx
        cx = max(cx, left + width / 2.0 + margin)
    elif position == "BOTTOM":
        y = bottom + TOP_CLEARANCE * upx
    if position == "SELECTION":
        points = [p for p in _selection_points(context) if 0 <= p.x <= region.width and 0 <= p.y <= region.height]
        if points:
            min_x = min(p.x for p in points)
            max_x = max(p.x for p in points)
            cx = (min_x + max_x) / 2.0
            cx = min(max(cx, width / 2.0 + margin), region.width - width / 2.0 - margin)
            half = width / 2.0 + SLOT_WIDTH * upx
            under = [p for p in points if cx - half <= p.x <= cx + half] or points
            above = max(p.y for p in under) + ROW_CLEARANCE * upx
            below = min(p.y for p in under) - ROW_CLEARANCE * upx
            if above <= top - margin:
                y = above
            elif below >= margin:
                y = below
            else:
                y = top - TOP_CLEARANCE * upx
    y = min(max(y, bottom + margin), top - TOP_CLEARANCE * upx)
    # Keep clear of the text info in the top-left corner: move right past it,
    # or below it when the row does not fit beside it.
    text = _text_info_rect(context) if position != "BOTTOM" else None
    if text is not None:
        half_w = width / 2.0 + BACKDROP_PAD * upx
        half_h = BACKDROP_HEIGHT * upx / 2.0
        if cx - half_w < text[2] and y + half_h > text[1]:
            shifted = text[2] + half_w
            if position != "TOP" and shifted + half_w <= region.width - margin * 0.5:
                cx = max(cx, shifted)
            else:
                y = min(y, text[1] - half_h)
    x0 = cx - width / 2.0
    return {e.key: (x0 + dx, y) for e, dx in zip(entries, xs)}


# --- hover leaders -----------------------------------------------------------------


def _draw_backdrop(context, st: ToolbarState) -> None:
    """Dark rounded strip behind the row so the white glyphs read over any
    model or background. Drawn in the view at the toolbar depth, before the
    gizmos, so the icons stay on top."""
    slots = [st.slots[e.key] for e in st.entries if e.key in st.slots]
    if not slots:
        return
    upx = unit_px(context)
    ref = _depth_reference(context)
    xs = [x for x, _ in slots]
    y = slots[0][1]
    x0 = min(xs) - BACKDROP_PAD * upx
    x1 = max(xs) + BACKDROP_PAD * upx
    h = BACKDROP_HEIGHT * upx / 2.0
    rad = min(h, (x1 - x0) / 2.0)
    pts2d = []
    for cxy, a0 in (((x1 - rad, y + h - rad), 0.0), ((x0 + rad, y + h - rad), 90.0), ((x0 + rad, y - h + rad), 180.0), ((x1 - rad, y - h + rad), 270.0)):
        for i in range(7):
            a = math.radians(a0 + 15.0 * i)
            pts2d.append((cxy[0] + rad * math.cos(a), cxy[1] + rad * math.sin(a)))
    centre = unproject(context, ((x0 + x1) / 2.0, y), ref)
    if centre is None:
        return
    pts = [unproject(context, p, ref) for p in pts2d]
    if any(p is None for p in pts):
        return
    tris = []
    for a, b in zip(pts, pts[1:] + pts[:1]):
        tris.extend((tuple(centre), tuple(a), tuple(b)))
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "TRIS", {"pos": tris})
    old_depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("color", (0.0, 0.0, 0.0, BACKDROP_ALPHA))
    batch.draw(shader)
    gpu.state.depth_test_set(old_depth)
    gpu.state.blend_set("NONE")


def _ring(center: Vector, rot: Matrix, radius: float, segments: int = 24) -> list[Vector]:
    right = rot @ Vector((1.0, 0.0, 0.0))
    up = rot @ Vector((0.0, 1.0, 0.0))
    return [
        center + right * (radius * math.cos(2 * math.pi * i / segments)) + up * (radius * math.sin(2 * math.pi * i / segments))
        for i in range(segments + 1)
    ]


def _draw_leaders(context, st: ToolbarState) -> None:
    hovered = []
    for e in st.entries:
        try:
            if any(gz.is_highlight for gz in e.members):
                hovered.append(e)
        except ReferenceError:
            continue
    for proxy_entry in _hovered_proxies:
        hovered.append(proxy_entry)
    if not hovered:
        return
    rot = billboard_rotation(context)
    upx = unit_px(context)
    prefs = tool.Blender.get_addon_preferences()
    color = (*prefs.decorator_color_selected[:3], 1.0)
    lines = []
    trim_lines = []
    grow_lines = []
    for e in hovered:
        slot = st.slots.get(e.key)
        start = slot_world(context, slot)[0] if slot is not None else None
        for gz, anchor in zip(e.members, e.anchors):
            anchor = _leader_target(gz, anchor)
            if anchor is None:
                continue
            px = pixel_size(context, anchor)
            if px is None:
                continue
            ring = _ring(anchor, rot, LEADER_RING * upx * px)
            lines.extend(v for a, b in zip(ring, ring[1:]) for v in (a, b))
            if start is not None and not (e.merged and _expanded["key"] == e.key):
                lines.extend((start, anchor))
            span = _spans.get(_gizmo_id(gz))
            if span is not None and (span[0] - span[1]).length > 1e-6:
                (trim_lines if span[2] else grow_lines).extend((span[0], span[1]))
            loop = _outlines.get(_gizmo_id(gz))
            if loop is not None and len(loop[0]) > 1:
                pts = loop[0]
                (trim_lines if loop[1] else grow_lines).extend(
                    v for a, b in zip(pts, pts[1:] + pts[:1]) for v in (a, b)
                )
    if not lines and not trim_lines and not grow_lines:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    region = context.region
    old_depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("viewportSize", (region.width, region.height))
    for pts, col, width in ((lines, color, 2.0), (grow_lines, color, 4.0), (trim_lines, TRIM_COLOR, 4.0)):
        if not pts:
            continue
        batch = batch_for_shader(shader, "LINES", {"pos": [tuple(v) for v in pts]})
        shader.uniform_float("lineWidth", width)
        shader.uniform_float("color", col)
        batch.draw(shader)
    gpu.state.depth_test_set(old_depth)
    gpu.state.blend_set("NONE")


_hovered_proxies: list[Entry] = []


# --- frame handler ----------------------------------------------------------------

_handler = None


def _redraw_views() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


def _on_post_view() -> None:
    context = bpy.context
    if not is_enabled() or not _region_ok(context):
        return
    st = _state(context)
    # Collapse an expanded merged button once the selection or the model changed.
    if _expanded["key"] is not None and _expanded["token"] != _selection_token():
        _expanded["key"] = None
        _expanded["token"] = None
    if st.finalize(context):
        bpy.app.timers.register(_redraw_views, first_interval=0.0)
    try:
        _draw_backdrop(context, st)
    except Exception:
        pass
    try:
        _draw_leaders(context, st)
    except Exception:
        pass


def install() -> None:
    global _handler
    if _handler is None and not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(_on_post_view, (), "WINDOW", "POST_VIEW")


def uninstall() -> None:
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    _states.clear()
    _placed.clear()
    _targets.clear()
    _spans.clear()
    _outlines.clear()


# --- merged buttons -----------------------------------------------------------------


class GizmoToolbarProxy(bpy.types.Gizmo):
    """Toolbar button standing for several icons of one kind (merged)."""

    bl_idname = "VIEW3D_GT_bim_toolbar_proxy"
    __slots__ = ("custom_shape",)

    def setup(self) -> None:
        from bonsai.bim.module.drawing.gizmos import rect_tris

        self.custom_shape = self.new_custom_shape("TRIS", rect_tris(-0.45, -0.45, 0.45, 0.45))

    def draw(self, context: bpy.types.Context) -> None:
        from bonsai.bim.module.drawing import gizmos

        icon_cls = _proxy_icon_cls.get(self.as_pointer())
        if icon_cls is None:
            return
        color = (*(self.color_highlight if self.is_highlight else self.color), 1.0)
        gizmos.draw_tris_with_outline(
            gizmos._get_static_tris_batch(icon_cls),
            self.matrix_basis @ self.matrix_offset,
            color,
            getattr(icon_cls, "outline_width", 0.03),
            getattr(icon_cls, "outline_alpha", 0.4),
        )

    def draw_select(self, context: bpy.types.Context, select_id: int) -> None:
        self.draw_custom_shape(self.custom_shape, select_id=select_id)


_proxy_icon_cls: dict[int, type] = {}


class BIM_OT_icon_toolbar_expand(bpy.types.Operator):
    bl_idname = "bim.icon_toolbar_expand"
    bl_label = "Show Icons In Model"
    bl_description = "Show the individual icons of this toolbar button at their places in the model; click one of them"
    bl_options = {"INTERNAL"}

    key: bpy.props.StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        if _expanded["key"] is not None and repr(_expanded["key"]) == self.key:
            _expanded["key"] = None
            _expanded["token"] = None
        else:
            match = None
            for st in _states.values():
                for e in st.entries:
                    if e.merged and repr(e.key) == self.key:
                        match = e.key
            _expanded["key"] = match
            _expanded["token"] = _selection_token() if match is not None else None
        _redraw_views()
        return {"FINISHED"}


class GizmoIconToolbar(bpy.types.GizmoGroup):
    """Holds the buttons that stand for merged icons and installs the frame
    handler. Real icons stay in their own groups."""

    bl_idname = "OBJECT_GGT_bim_icon_toolbar"
    bl_label = "Bonsai Icon Toolbar"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return is_enabled() and tool.Blender.are_viewport_gizmos_enabled()

    def setup(self, context):
        install()
        prefs = tool.Blender.get_addon_preferences()
        self.proxies = []
        self.proxy_props = []
        for _ in range(PROXY_POOL_SIZE):
            gz = self.gizmos.new(GizmoToolbarProxy.bl_idname)
            gz.use_draw_scale = False
            gz.color = tuple(prefs.decorations_colour[:3])
            gz.color_highlight = tuple(prefs.decorator_color_selected[:3])
            gz.alpha = 0.8
            gz.hide = True
            self.proxy_props.append(gz.target_set_operator(BIM_OT_icon_toolbar_expand.bl_idname))
            self.proxies.append(gz)

    def refresh(self, context):
        self._position(context)

    def draw_prepare(self, context):
        self._position(context)

    def _position(self, context):
        global _hovered_proxies
        if not _region_ok(context):
            return
        st = _state(context)
        merged = [e for e in st.entries if e.merged]
        rot = billboard_rotation(context)
        hovered = []
        for i, gz in enumerate(self.proxies):
            entry = merged[i] if i < len(merged) else None
            slot = st.slots.get(entry.key) if entry is not None else None
            if entry is None or slot is None:
                gz.hide = True
                continue
            world, scale = slot_world(context, slot)
            if world is None:
                gz.hide = True
                continue
            gz.hide = False
            _proxy_icon_cls[gz.as_pointer()] = entry.icon_cls
            self.proxy_props[i].key = repr(entry.key)
            gz.matrix_basis = glyph_matrix(world, rot, scale, entry.icon_cls)
            if gz.is_highlight:
                hovered.append(entry)
        _hovered_proxies = hovered
