"""Position editable HUD elements in monitor pixels, with offsets stored in reference units."""

import math
from typing import NamedTuple

SCREEN_POINTS = ("center", "left", "right", "top", "bottom")
EDGES = ("above", "below", "left", "right")
SNAP_ROLES = ("snap_x", "snap_y")
SNAP_GAP = 1
_AXIS_EDGES = (("left", "right"), ("above", "below"))
_SNAP_DISTANCE = 8
_SNAP_HOLD = 3


class SnapGuide(NamedTuple):
    coordinate: int
    element: str | None
    edge: str | None = None


def clean_anchors(value):
    anchors = {}
    if not isinstance(value, dict):
        return anchors
    for name, placement in value.items():
        if not isinstance(placement, dict):
            continue
        links = {}
        for role in ("primary", "fallback", *SNAP_ROLES):
            link = placement.get(role)
            if not isinstance(link, dict) or not isinstance(link.get("target"), str):
                continue
            target = link["target"]
            if role in SNAP_ROLES:
                if target != name and target != "screen" and link.get("edge") in _AXIS_EDGES[SNAP_ROLES.index(role)]:
                    links[role] = dict(target=target, edge=link["edge"])
                continue
            edges = SCREEN_POINTS if target == "screen" else EDGES
            if target == name or link.get("edge") not in edges:
                continue
            try:
                x, y = float(link["x"]), float(link["y"])
                if not all(math.isfinite(n) and abs(n) <= 10000 for n in (x, y)):
                    continue
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
            links[role] = dict(target=target, edge=link["edge"], x=x, y=y)
            if target != "screen" and link.get("gap") is True:
                links[role]["gap"] = True
        if "primary" in links:
            anchors[name] = links
    return anchors


def attachment_origin(rect, target, edge, screen=False, *, gap=0):
    _, _, w, h = rect
    x, y, tw, th = target
    cx, cy = x + (tw - w) / 2, y + (th - h) / 2
    if screen:
        return {"center": (cx, cy), "left": (x, cy), "right": (x + tw - w, cy),
                "top": (cx, y), "bottom": (cx, y + th - h)}[edge]
    return {"above": (cx, y - h - gap), "below": (cx, y + th + gap),
            "left": (x - w - gap, cy), "right": (x + tw + gap, cy)}[edge]


def anchor_link(rect, destination, target="screen", edge="center", *, sx=1.0, sy=1.0, gap=False):
    x, y = attachment_origin(rect, destination, edge, target == "screen", gap=SNAP_GAP if gap else 0)
    link = dict(target=target, edge=edge, x=(rect[0] - x) / sx, y=(rect[1] - y) / sy)
    if gap:
        link["gap"] = True
    return link


def centered_position_origin(rect, screen):
    """Return the pixel position of the element's top left when centered."""
    x, y = attachment_origin(rect, screen, "center", True)
    return screen[0] + round(x - screen[0]), screen[1] + round(y - screen[1])


def active_anchor_role(placement, rects):
    primary = placement.get("primary")
    return "fallback" if primary and primary["target"] != "screen" and primary["target"] not in rects else "primary"


def active_anchor_link(placement, rects):
    link = placement.get(active_anchor_role(placement, rects))
    return link if link and (link["target"] == "screen" or link["target"] in rects) else None


def follows_selection(key, selected, rects, anchors, parents, *, axis):
    seen = {key}
    while True:
        if key in anchors:
            placement = anchors[key]
            link = placement.get(SNAP_ROLES[axis])
            if not link or link["target"] not in rects:
                link = active_anchor_link(placement, rects)
            key = link["target"] if link else None
        else:
            key = parents.get(key)
        if key in seen or key not in rects:
            return False
        if key in selected:
            return True
        seen.add(key)


def _group_rect(rects):
    boxes = tuple(rects)
    left = min(rx for rx, _, _, _ in boxes)
    top = min(ry for _, ry, _, _ in boxes)
    right = max(rx + rw for rx, _, rw, _ in boxes)
    bottom = max(ry + rh for _, ry, _, rh in boxes)
    return left, top, right - left, bottom - top


def _group_move_bounds(rect, screen):
    left, top, width, height = rect
    x, y, w, h = screen
    right, bottom = left + width, top + height
    return (min(0, x - left), max(0, x + w - right)), (min(0, y - top), max(0, y + h - bottom))


def limit_group_delta(rects, screen, dx, dy):
    bounds = _group_move_bounds(_group_rect(rects), screen)
    return tuple(max(lo, min(hi, delta)) for delta, (lo, hi) in zip((dx, dy), bounds))


def move_anchor_group(selected, rects, anchors, parents, screen, dx, dy, *, sx=1.0, sy=1.0,
                      snap_key=None, guides=(None, None)):
    """Translate the group's roots and let selected followers keep their links."""
    deltas = dx, dy

    def target_moves(target, axis):
        return target in selected or follows_selection(target, selected, rects, anchors, parents, axis=axis)

    moved = {}
    for key in selected:
        placement = anchors.get(key, {})
        x, y, w, h = rects[key]
        updated = placement.copy()
        link = active_anchor_link(placement, rects)
        target = link["target"] if link else (parents.get(key) if not placement else None)
        follows = tuple(bool(delta and target in rects and target_moves(target, axis))
                        for axis, delta in enumerate(deltas))
        needs_base = not placement and key == snap_key
        if needs_base or any(delta and not follows[axis] for axis, delta in enumerate(deltas)):
            if link and target in rects:
                tx, ty, tw, th = rects[target]
                destination = tx + dx * follows[0], ty + dy * follows[1], tw, th
            else:
                target, destination = "screen", screen
            role = active_anchor_role(placement, rects)
            updated[role] = anchor_link((x + dx, y + dy, w, h), destination, target,
                                        link["edge"] if link else "center", sx=sx, sy=sy,
                                        gap=bool(link and link.get("gap")))
        for axis, (role, delta, guide) in enumerate(zip(SNAP_ROLES, deltas, guides)):
            if key == snap_key and guide is not None and guide.edge is not None:
                updated[role] = dict(target=guide.element, edge=guide.edge)
            elif delta and role in placement:
                target = placement[role]["target"]
                if not target_moves(target, axis):
                    updated.pop(role)
        if updated != placement:
            moved[key] = updated
    return moved


def snap_edge_position(size, target, axis, edge):
    if edge == _AXIS_EDGES[axis][0]:
        return target[axis] - size - SNAP_GAP
    return target[axis] + target[axis + 2] + SNAP_GAP


def snap_targets(rects, selected, anchors, parents):
    return {key: rect for key, rect in rects.items()
            if not any(depends_on(key, moving, anchors, parents) for moving in selected)}


def snap_drag(rect, group, targets, screen, dx, dy, *, grid, snap, previous_guides, scale=(1, 1)):
    """Translate a selection using its enclosing rectangle for snapping."""
    group_rect = _group_rect(group)
    x, y, w, h = group_rect if snap else rect
    bounds = _group_move_bounds(group_rect, screen)
    limits = tuple((origin + lo, origin + hi) for origin, (lo, hi) in zip((x, y), bounds))
    (px, py), guides = snap_position((x + dx, y + dy, w, h), targets, screen, grid=grid, snap=snap,
                                     previous_guides=previous_guides, limits=limits, scale=scale)
    return (px - x, py - y), guides


def snap_position(rect, targets, screen, *, previous_guides=(None, None), grid=1, snap=True, limits=None, scale=(1, 1)):
    """Snap perpendicular edges independently and preserve a pixel of clearance."""
    def in_bounds(axis, position):
        return limits is None or limits[axis][0] <= position <= limits[axis][1]

    def distance(axis, position, guide):
        return abs(position - rect[axis]) / scale[axis] - (_SNAP_HOLD if guide == previous_guides[axis] else 0)

    def cross_gap(axis, position, target):
        return max(target[axis] - position - rect[axis + 2], position - target[axis] - target[axis + 2])

    def aligned(axis, target, name):
        choices = []
        origin = screen[axis]
        for fraction in (0, .5, 1):
            coordinate = target[axis] + fraction * target[axis + 2]
            position = origin + round(coordinate - fraction * rect[axis + 2] - origin)
            guide = SnapGuide(origin + round(coordinate - origin), name)
            score = distance(axis, position, guide)
            if score <= _SNAP_DISTANCE and in_bounds(axis, position):
                choices.append((score, position, guide))
        return min(choices)[1:] if choices else None

    steps = tuple(grid * factor if grid > 1 else 1 for factor in scale)
    positions = [screen[axis] + round(round((rect[axis] - screen[axis]) / step) * step)
                 for axis, step in enumerate(steps)]
    if limits is not None:
        positions = [max(lo, min(hi, pos)) for pos, (lo, hi) in zip(positions, limits)]
    guides = [None, None]
    if not snap:
        return tuple(positions), tuple(guides)

    candidates = [[], []]
    for axis, edges in enumerate(_AXIS_EDGES):
        if match := aligned(axis, screen, None):
            positions[axis], guides[axis] = match
        other = 1 - axis
        for name, target in targets.items():
            if cross_gap(other, rect[other], target) / scale[other] > _SNAP_DISTANCE + _SNAP_HOLD:
                continue
            for edge in edges:
                position = snap_edge_position(rect[axis + 2], target, axis, edge)
                boundary = position + rect[axis + 2] + SNAP_GAP if edge == edges[0] else position - SNAP_GAP
                guide = SnapGuide(boundary, name, edge)
                score = distance(axis, position, guide)
                if score <= _SNAP_DISTANCE and in_bounds(axis, position):
                    candidates[axis].append((score, position, guide))

    best = None
    for x in candidates[0]:
        for y in candidates[1]:
            if cross_gap(1, y[1], targets[x[2].element]) <= 0 and cross_gap(0, x[1], targets[y[2].element]) <= 0:
                pair = x[0] + y[0], x, y
                if best is None or pair < best:
                    best = pair
    if best is not None:
        _, x, y = best
        return (x[1], y[1]), (x[2], y[2])

    singles = []
    for axis, matches in enumerate(candidates):
        other = 1 - axis
        for score, position, guide in matches:
            target = targets[guide.element]
            across, cross_guide = aligned(other, target, guide.element) or (positions[other], guides[other])
            if cross_gap(other, across, target) > 0:
                across, cross_guide = screen[other] + round(rect[other] - screen[other]), None
            if cross_gap(other, across, target) <= 0 and in_bounds(other, across):
                singles.append((score, abs(across - rect[other]) / scale[other], axis, position, guide, across, cross_guide))
    if singles:
        _, _, axis, position, guide, across, cross_guide = min(singles)
        positions[axis], guides[axis] = position, guide
        positions[1 - axis], guides[1 - axis] = across, cross_guide
    return tuple(positions), tuple(guides)


def depends_on(name, ancestor, anchors, inherited):
    pending = [name]
    seen = set()
    while pending:
        item = pending.pop()
        if item == ancestor:
            return True
        if item in seen:
            continue
        seen.add(item)
        if item in anchors:
            pending.extend(link["target"] for link in anchors[item].values() if link["target"] != "screen")
        elif item in inherited:
            pending.append(inherited[item])
    return False


def resolve_positions(base, anchors, inherited, screen, sx, sy):
    resolved = {}
    visiting = set()

    def place(name):
        if name in resolved:
            return resolved[name]
        if name in visiting or name not in base:
            return None
        visiting.add(name)
        x, y, w, h = base[name]
        if name in anchors:
            for role in ("primary", "fallback"):
                link = anchors[name].get(role)
                if not link:
                    continue
                is_screen = link["target"] == "screen"
                target = screen if is_screen else place(link["target"])
                if target is not None:
                    ax, ay = attachment_origin(base[name], target, link["edge"], is_screen,
                                               gap=SNAP_GAP if link.get("gap") else 0)
                    # Round offsets in the target's space so half pixels track whole-pixel moves.
                    x = target[0] + round(ax - target[0] + link["x"] * sx)
                    y = target[1] + round(ay - target[1] + link["y"] * sy)
                    break
            position = [x, y]
            # Edge links use monitor pixels. The regular anchor supplies any unsnapped axis.
            for axis, role in enumerate(SNAP_ROLES):
                link = anchors[name].get(role)
                if link and (target := place(link["target"])) is not None:
                    position[axis] = snap_edge_position(base[name][axis + 2], target, axis, link["edge"])
            x, y = position
        elif name in inherited:
            parent = inherited[name]
            pos = place(parent)
            if pos is not None:
                x += pos[0] - base[parent][0]
                y += pos[1] - base[parent][1]
        visiting.remove(name)
        resolved[name] = x, y, w, h
        return resolved[name]

    return {name: place(name) for name in base}
