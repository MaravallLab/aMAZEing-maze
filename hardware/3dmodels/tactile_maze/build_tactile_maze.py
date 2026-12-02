#!/usr/bin/env python3
"""Assemble the tactile maze in FreeCAD, from its layout and the printed parts.

The tactile maze is a two-level decision tree: an entrance corridor, a first
junction, two second junctions and four reward arms (A to D). It is built from
the same kit as the eight-arm maze, acrylic panels between MakerBeam posts on a
baseplate, plus the parts that make it tactile: three pairs of rotating
gratings, each turned by its own servo, and a reward chute at the end of each
arm. Everything printed is placed from the STL files in hardware/3dmodels, so
the model shows the parts as they were printed. Outside each arm stands a
pellet dispenser, whose chute drops a pellet through the chute wall into the
arm.

Running it
----------
For the full model, with colours and preview images, run it in the FreeCAD
window (colours belong to the GUI, so a headless run cannot set them):

    "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_tactile_maze.py

or inside FreeCAD, Macro > Macros... > add this file > Execute. A headless run
builds the same geometry without colours or images:

    FreeCADCmd build_tactile_maze.py

Plain Python, without FreeCAD, prints what would be built:

    python build_tactile_maze.py

It writes, beside this file:

    tactile_maze.FCStd               the assembled model
    tactile_maze_covered.png         previews, from the FreeCAD window only
    tactile_maze_open.png
    tactile_maze_top.png

Where the numbers come from
---------------------------
Millimetres throughout. X runs right and Y runs away from you in plan view,
from the near left corner of the baseplate; Z is up from its underside. The
layout file counts rows down from the top of the plan, so rows are flipped.

The layout was read off the old render of the rig (docs/images/task_design.png)
and agrees with the printed covers: a straight piece over the entrance
corridor, a T over the first junction and a U, printed twice, over each pair of
arms. The covers are drawn on 58 mm squares, so the posts here are 58 mm apart
centre to centre: a 50 mm panel plus a 15 mm post, less the depth of the two
T-slots it sits in. The eight-arm model uses 50 mm; the covers say 58 mm.

The tactile maze uses the 50 mm panels on 50 mm posts. The table frame, home
cage, camera and illuminator are copied from the eight-arm model, since they
belong to the same rig. The servos are stand-ins the size of an SG90, because
there is no model of the servo in the repository.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent
LAYOUT = HERE / "maze_layout.json"
EIGHT_ARM = MODELS / "eight_arm_maze" / "eight_arm_maze_modified.FCStd"

# -- parts ------------------------------------------------------------------
CELL_MM = 58.0            # post pitch, centre to centre. Set by the covers.
POST_MM = 15.0            # MakerBeam XL, 15 x 15 mm
POST_LENGTH_MM = 50.0     # the tactile maze uses the 50 mm posts
PANEL_WIDTH_MM = 50.0     # acrylic panel, seated in the T-slot at each end
PANEL_HEIGHT_MM = 50.0    # the shorter panels, as the tactile maze used
PANEL_THICK_MM = 3.0

PLATE_MM = 700.0          # baseplate, 700 x 700 x 10 mm for the four-arm maze
PLATE_THICK_MM = 10.0
ENTRANCE_Y_MM = 50.0      # the entrance edge of the maze sits 50 mm in from
                          # the near edge of the plate, as in the eight-arm
                          # model, so the tunnel and cage line up the same way.
                          # Where the maze actually sat was not recorded.

# Printed parts, as STL files under hardware/3dmodels.
GRATING_WALL_STL = "moveable_wall/new_wall_maze_v10.stl"    # plate and disc
REWARD_CHUTE_STL = "reward delivery/reward_chute_Wall_v3.stl"
COVER_STL = {
    "A": "maze_parts/maze_cover/maze_cover_A_v3.stl",   # straight, 3 squares
    "B": "maze_parts/maze_cover/maze_cover_B_v3.stl",   # T, 4 squares
    "C": "maze_parts/maze_cover/maze_cover_C_v3.stl",   # U, 5 squares
}
TUNNEL_STL = "maze_parts/archive/transfer_tunnel.stl"

# The pellet dispenser, one outside each reward arm, standing on the baseplate
# with its chute outlet at the mouth of the chute wall, so the pellet drops
# into the arm. These are the open-neuroscience pellet_dispenser parts for
# mice, kept in reward delivery/pellet_dispenser. The STL files share the
# coordinates of the dispenser's own FreeCAD assembly, except where an offset
# is given here, which moves a part to where that assembly has it.
DISPENSER_DIR = "reward delivery/pellet_dispenser"
DISPENSER_STL = {                      # file: offset into the assembly
    "Motor_holder.stl": (0.0, 0.0, 0.0),
    "base.stl": (0.0, 0.0, 0.0),
    "Rotor.stl": (64.95, 50.7, 0.0),   # centred on the servo shaft
    "Feed_tank.stl": (0.0, 0.0, 0.0),
    "chute_with_mount.stl": (0.0, 0.0, 0.0),
}
DISPENSER_ASSEMBLY = "all_parts_chute_with_mount_v3.FCStd"
DISPENSER_SERVO = "Shape004"           # the servo, only in the assembly
DISPENSER_OUTLET = (11.0, 50.7)        # bottom of the chute outlet, its X Y
DISPENSER_FOOT_Z = -50.0               # underside of the motor holder

# Where things sit inside those files, measured from the meshes.
GRATING_PLATE_CENTRE = (25.0, 25.0)    # the 50 x 50 x 3 mm plate
GRATING_HOLE_CENTRE = (23.45, 23.4)    # the hole the servo horn goes through
GRATING_DISC_CENTRE = (25.9, 74.4)     # the 40 mm disc, ridges along its Y
GRATING_GAP_MM = 2.0                   # disc stands off the plate by the horn
CHUTE_PLATE_Y = 1.5                    # chute wall plate mid-plane, in its Y
CHUTE_MOUTH_Y = 11.8                   # outer end of its chute tube, in its Y
TUNNEL_AXIS = (38.0, -52.0)            # tube axis, in its X and Y
TUNNEL_FLANGE_Z = 16.9                 # its flanged end
TUNNEL_DIA_MM = 51.8

# Colours for the parts built here; the rest of the rig keeps the colours it
# has in the eight-arm model. The acrylic is opaque to visible light.
LOOKS = {
    "Baseplate": (0.13, 0.13, 0.13),
    "Panels": (0.06, 0.06, 0.06),
    "Posts": (0.24, 0.24, 0.26),
}

# SG90-sized stand-in for each grating servo.
SERVO_BODY = (22.8, 12.2, 22.7)        # along the wall, up, away from it
SERVO_STANDOFF_MM = 6.0                # plate face to servo top: horn, clips

# The pose of the gratings in the model: set for one trial. Following the
# vertical grating at each junction leads to this arm. The second junction
# the animal does not reach is left with both gratings horizontal.
TRIAL_ARM = "D"

COVER_PLACEMENT = [
    # cover, local X direction, local Y direction, post the local origin
    # lands on. The covers are printed tabs up and fitted tabs down, so each
    # is turned over: local Z points down.
    ("A", (0, 1), (1, 0), (3, 6)),      # entrance corridor
    ("B", (1, 0), (0, -1), (2, 1)),     # first junction, the T
    ("C", (0, -1), (-1, 0), (2, 0)),    # left pair of arms, A and B
    ("C", (0, 1), (1, 0), (5, 3)),      # right pair of arms, C and D
]


@dataclass(frozen=True)
class Box:
    """One rectangular solid, as its near-left-bottom corner and its size."""
    name: str
    group: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float


def norm(seg):
    """A wall segment in a fixed order, so one panel is only ever one key."""
    a, b = tuple(seg[0]), tuple(seg[1])
    return (a, b) if a <= b else (b, a)


def boundary_walls(cells):
    """Every edge with open ground on one side of it and not the other."""
    segs = set()
    for (c, r) in cells:
        if (c, r - 1) not in cells:
            segs.add(norm(((c, r), (c + 1, r))))
        if (c, r + 1) not in cells:
            segs.add(norm(((c, r + 1), (c + 1, r + 1))))
        if (c - 1, r) not in cells:
            segs.add(norm(((c, r), (c, r + 1))))
        if (c + 1, r) not in cells:
            segs.add(norm(((c + 1, r), (c + 1, r + 1))))
    return segs


@dataclass
class Layout:
    cells: set
    walls: list          # every wall position, panels and devices alike
    gratings: list       # dicts: junction, side, wall
    ports: list          # dicts: arm, route, wall
    rois: list
    openings: list       # walls left out, where the tunnel joins


def read_layout(path=LAYOUT):
    """The layout file, as floor squares and the walls they are made of."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if float(data.get("cell_mm", CELL_MM)) != CELL_MM:
        raise ValueError(
            f"{Path(path).name} was drawn on a {data['cell_mm']} mm grid but "
            f"this model is built for {CELL_MM:.0f} mm")
    cells = {tuple(c) for c in data["cells"]}
    added = {norm(s) for s in data.get("walls_added", [])}
    removed = {norm(s) for s in data.get("walls_removed", [])}
    walls = sorted((boundary_walls(cells) | added) - removed)
    gratings = [dict(g, wall=norm(g["wall"])) for g in data.get("gratings", [])]
    ports = [dict(p, wall=norm(p["wall"])) for p in data.get("reward_ports", [])]
    for item in gratings + ports:
        if item["wall"] not in walls:
            raise ValueError(f"{item} is not on a wall of the maze")
    return Layout(cells, walls, gratings, ports, data.get("rois", []),
                  sorted(removed))


class Grid:
    """Post positions in millimetres, and which way each wall faces."""

    def __init__(self, layout):
        cols = [c for seg in layout.walls for (c, _) in seg]
        rows = [r for seg in layout.walls for (_, r) in seg]
        self.c_lo, self.c_hi = min(cols), max(cols)
        self.r_lo, self.r_hi = min(rows), max(rows)
        self.width = (self.c_hi - self.c_lo) * CELL_MM
        self.depth = (self.r_hi - self.r_lo) * CELL_MM
        self.ox = (PLATE_MM - self.width) / 2       # centred left to right
        self.oy = ENTRANCE_Y_MM
        self.cells = layout.cells

    def X(self, c):
        return self.ox + (c - self.c_lo) * CELL_MM

    def Y(self, r):
        return self.oy + (self.r_hi - r) * CELL_MM  # row 0 is at the top

    def wall(self, seg):
        """Midpoint, unit direction along it, and unit normal into the maze."""
        (c0, r0), (c1, r1) = seg
        x0, y0, x1, y1 = self.X(c0), self.Y(r0), self.X(c1), self.Y(r1)
        mid = ((x0 + x1) / 2, (y0 + y1) / 2)
        length = math.hypot(x1 - x0, y1 - y0)
        along = ((x1 - x0) / length, (y1 - y0) / length)
        if r0 == r1:        # runs along X: floor above it (row r-1) or below
            inside_up = (c0, r0 - 1) in self.cells     # up in plan is +Y
            normal = (0.0, 1.0) if inside_up else (0.0, -1.0)
        else:               # runs along Y: floor to its left (column c-1)
            inside_left = (c0 - 1, min(r0, r1)) in self.cells
            normal = (-1.0, 0.0) if inside_left else (1.0, 0.0)
        return mid, along, normal


def solids(layout, grid):
    """Baseplate, panels and posts, as boxes, with no FreeCAD needed."""
    devices = {g["wall"] for g in layout.gratings} | {p["wall"]
                                                     for p in layout.ports}
    out = [Box("baseplate", "Baseplate", 0.0, 0.0, 0.0,
               PLATE_MM, PLATE_MM, PLATE_THICK_MM)]
    z0 = PLATE_THICK_MM
    inset = (CELL_MM - PANEL_WIDTH_MM) / 2
    n = 0
    for seg in layout.walls:
        if seg in devices:
            continue
        n += 1
        (c0, r0), (c1, r1) = seg
        if r0 == r1:
            out.append(Box(f"panel{n:03d}", "Panels",
                           grid.X(c0) + inset, grid.Y(r0) - PANEL_THICK_MM / 2,
                           z0, PANEL_WIDTH_MM, PANEL_THICK_MM, PANEL_HEIGHT_MM))
        else:
            out.append(Box(f"panel{n:03d}", "Panels",
                           grid.X(c0) - PANEL_THICK_MM / 2,
                           grid.Y(max(r0, r1)) + inset, z0,
                           PANEL_THICK_MM, PANEL_WIDTH_MM, PANEL_HEIGHT_MM))
    posts = sorted({node for seg in layout.walls for node in seg})
    for i, (c, r) in enumerate(posts, start=1):
        out.append(Box(f"post{i:03d}", "Posts",
                       grid.X(c) - POST_MM / 2, grid.Y(r) - POST_MM / 2, z0,
                       POST_MM, POST_MM, POST_LENGTH_MM))
    return out


def grating_poses(layout, arm=TRIAL_ARM):
    """Vertical or horizontal for each grating, for a trial rewarded at arm."""
    route = {p["arm"]: p["route"] for p in layout.ports}[arm]
    first = {"L": "left", "R": "right"}[route[0]]
    second = {"L": "left", "R": "right"}[route[1]]
    poses = []
    for g in layout.gratings:
        if g["junction"] == "first":
            vertical = g["side"] == first
        elif g["junction"] == first:
            vertical = g["side"] == second
        else:
            vertical = False
        poses.append("vertical" if vertical else "horizontal")
    return poses


def parts_list(layout, boxes):
    counts = {}
    for b in boxes:
        counts[b.group] = counts.get(b.group, 0) + 1
    counts["Gratings"] = len(layout.gratings)
    counts["Servos"] = len(layout.gratings)
    counts["Reward chutes"] = len(layout.ports)
    counts["Covers"] = len(COVER_PLACEMENT)
    counts["Pellet dispensers"] = len(layout.ports)
    return counts


def describe():
    """What would be built, for checking without opening FreeCAD."""
    layout = read_layout()
    grid = Grid(layout)
    boxes = solids(layout, grid)
    print(f"layout    {LAYOUT.name}: {len(layout.cells)} floor squares, "
          f"{len(layout.walls)} wall positions, {len(layout.rois)} reward arms")
    print(f"maze      {grid.width:.0f} x {grid.depth:.0f} mm on a "
          f"{PLATE_MM:.0f} x {PLATE_MM:.0f} mm plate, posts {CELL_MM:.0f} mm "
          f"apart")
    print(f"panels    {PANEL_HEIGHT_MM:.0f} x {PANEL_WIDTH_MM:.0f} x "
          f"{PANEL_THICK_MM:.0f} mm acrylic (height x width x thickness)")
    print(f"posts     {POST_MM:.0f} x {POST_MM:.0f} mm MakerBeam XL, "
          f"{POST_LENGTH_MM:.0f} mm long")
    poses = grating_poses(layout)
    print(f"gratings  set for a trial rewarded at arm {TRIAL_ARM}:")
    for g, pose in zip(layout.gratings, poses):
        print(f"            {g['junction']:>5} junction, {g['side']:>5} side: "
              f"{pose}")
    print("parts")
    for group, n in parts_list(layout, boxes).items():
        print(f"  {n:4d}  {group}")


# -- FreeCAD ----------------------------------------------------------------
def build(gui=False):
    import FreeCAD as App
    import Mesh
    import Part

    V = App.Vector
    layout = read_layout()
    grid = Grid(layout)
    z0 = PLATE_THICK_MM

    doc = App.newDocument("tactile_maze")
    groups = {}
    colours = {}

    def add(obj, group, colour=None):
        if group not in groups:
            groups[group] = doc.addObject("App::DocumentObjectGroup", group)
        groups[group].addObject(obj)
        if colour is not None:
            colours[obj.Name] = colour
        return obj

    def matrix(cols, world, local):
        """Columns a, b, c take local X, Y, Z; local point lands on world."""
        a, b, c = (V(*v) for v in cols)
        m = App.Matrix(a.x, b.x, c.x, 0, a.y, b.y, c.y, 0,
                       a.z, b.z, c.z, 0, 0, 0, 0, 1)
        t = V(*world) - m.multiply(V(*local))
        m.move(t)
        return m

    def right_handed(a, b, c):
        """Flip a if needed, so the frame turns rather than mirrors."""
        av, bv, cv = V(*a), V(*b), V(*c)
        return a if av.dot(bv.cross(cv)) > 0 else tuple(-x for x in a)

    def mesh_part(name, group, path, mat, colour):
        mesh = Mesh.Mesh(str(MODELS / path)) if isinstance(path, str) else path
        obj = doc.addObject("Mesh::Feature", name)
        obj.Mesh = mesh
        obj.Placement = App.Placement(mat)
        return add(obj, group, colour)

    # Plate, panels and posts.
    for b in solids(layout, grid):
        obj = doc.addObject("Part::Feature", b.name)
        obj.Shape = Part.makeBox(b.dx, b.dy, b.dz, V(b.x, b.y, b.z))
        add(obj, b.group, LOOKS[b.group])

    # Gratings: the plate stands in for a panel, the servo sits behind it on
    # the outside, and the disc turns in front of it, ridges to the corridor.
    wall_mesh = Mesh.Mesh(str(MODELS / GRATING_WALL_STL))
    pieces = wall_mesh.getSeparateComponents()
    disc_i = max(range(len(pieces)), key=lambda i: pieces[i].BoundBox.YMin)
    disc_mesh = pieces[disc_i]
    plate_mesh = Mesh.Mesh()
    for i, p in enumerate(pieces):
        if i != disc_i:
            plate_mesh.addMesh(p)

    up = (0.0, 0.0, 1.0)
    for i, (g, pose) in enumerate(zip(layout.gratings,
                                      grating_poses(layout)), start=1):
        (mx, my), (ux, uy), (nx, ny) = grid.wall(g["wall"])
        u, n = (ux, uy, 0.0), (nx, ny, 0.0)
        out = (-nx, -ny, 0.0)
        tag = f"{g['junction']}_{g['side']}"

        a = right_handed(u, up, out)
        plate_m = matrix((a, up, out), (mx, my, z0 + PANEL_HEIGHT_MM / 2),
                         (*GRATING_PLATE_CENTRE, PANEL_THICK_MM / 2))
        mesh_part(f"grating_wall_{tag}", "Gratings", plate_mesh, plate_m,
                  (0.82, 0.82, 0.80))

        hole = plate_m.multiply(V(*GRATING_HOLE_CENTRE, 0.0))
        centre = hole + V(*n) * GRATING_GAP_MM
        if pose == "vertical":          # ridges run up the wall
            b = right_handed(u, up, n)
            disc_m = matrix((b, up, n), tuple(centre),
                            (*GRATING_DISC_CENTRE, 0.0))
        else:                           # ridges run along the wall
            b = right_handed(up, u, n)
            disc_m = matrix((b, u, n), tuple(centre),
                            (*GRATING_DISC_CENTRE, 0.0))
        disc = mesh_part(f"grating_{tag}_{pose}", "Gratings", disc_mesh,
                         disc_m, (0.90, 0.42, 0.12))
        disc.Label2 = f"{pose} for a trial rewarded at arm {TRIAL_ARM}"

        # Servo stand-in, centred on the hole, behind the plate.
        back = hole + V(*out) * (PANEL_THICK_MM + SERVO_STANDOFF_MM)
        L, H, D = SERVO_BODY
        body = Part.makeBox(L, H, D)
        body.translate(V(-L / 2, -H / 2, 0))
        horn = Part.makeCylinder(3.0, PANEL_THICK_MM + SERVO_STANDOFF_MM,
                                 V(0, 0, -(PANEL_THICK_MM + SERVO_STANDOFF_MM)))
        flange = Part.makeBox(32.3, H, 2.5, V(-32.3 / 2, -H / 2, 4.0))
        servo = body.fuse([horn, flange]).removeSplitter()
        servo.transformShape(matrix((a, up, out), tuple(back), (0, 0, 0)))
        obj = doc.addObject("Part::Feature", f"servo_{tag}")
        obj.Shape = servo
        obj.Label2 = "SG90-sized stand-in"
        add(obj, "Servos", (0.62, 0.62, 0.88))

    # Reward chutes: the cup inside the arm, the chute mouth outside.
    for p in layout.ports:
        (mx, my), (ux, uy), (nx, ny) = grid.wall(p["wall"])
        out = (-nx, -ny, 0.0)
        a = right_handed((ux, uy, 0.0), out, up)
        m = matrix((a, out, up), (mx, my, z0),
                   (PANEL_WIDTH_MM / 2, CHUTE_PLATE_Y, -PANEL_HEIGHT_MM))
        obj = mesh_part(f"reward_chute_{p['arm']}", "Reward_chutes",
                        REWARD_CHUTE_STL, m, (0.70, 0.70, 0.72))
        obj.Label2 = f"arm {p['arm']}, route {p['route']}"

    # Pellet dispensers, outside the arms, facing the chute walls. The
    # dispenser's X runs away from the maze and its Z up; its outlet sits over
    # the chute mouth and its motor holder stands on the baseplate.
    assembly = App.openDocument(str(MODELS / DISPENSER_DIR /
                                    DISPENSER_ASSEMBLY), hidden=True)         if gui else App.openDocument(str(MODELS / DISPENSER_DIR /
                                         DISPENSER_ASSEMBLY))
    servo_shape = assembly.getObject(DISPENSER_SERVO).Shape.copy()
    App.closeDocument(assembly.Name)
    for p in layout.ports:
        (mx, my), (ux, uy), (nx, ny) = grid.wall(p["wall"])
        out = (-nx, -ny, 0.0)
        reach = CHUTE_MOUTH_Y - CHUTE_PLATE_Y
        mouth = (mx + out[0] * reach, my + out[1] * reach, z0)
        b = right_handed((ux, uy, 0.0), up, out)    # its Y, along the wall
        m = matrix((out, b, up), mouth, (*DISPENSER_OUTLET, DISPENSER_FOOT_Z))
        for f, (dx, dy, dz) in DISPENSER_STL.items():
            part = m.multiply(App.Matrix(1, 0, 0, dx, 0, 1, 0, dy,
                                         0, 0, 1, dz, 0, 0, 0, 1))
            colour = (0.80, 0.86, 0.92) if f == "Feed_tank.stl" else                 (0.92, 0.92, 0.88)
            obj = mesh_part(f"dispenser_{p['arm']}_{f[:-4].lower()}",
                            "Pellet_dispensers", f"{DISPENSER_DIR}/{f}", part,
                            colour)
        shape = servo_shape.copy()
        shape.transformShape(m)
        obj = doc.addObject("Part::Feature", f"dispenser_{p['arm']}_servo")
        obj.Shape = shape
        add(obj, "Pellet_dispensers", (0.20, 0.30, 0.65))

    # Covers, turned over so the locating tabs hang inside the walls.
    top = z0 + PANEL_HEIGHT_MM
    for k, (cover, lx, ly, (c, r)) in enumerate(COVER_PLACEMENT, start=1):
        m = matrix(((*lx, 0.0), (*ly, 0.0), (0.0, 0.0, -1.0)),
                   (grid.X(c), grid.Y(r), top + 2.0), (0.0, 0.0, 0.0))
        mesh_part(f"cover_{k}_{cover}", "Covers", COVER_STL[cover], m,
                  (0.93, 0.93, 0.90))

    # Tunnel, lying along the corridor axis, flange at the maze.
    (mx, my), _, _ = grid.wall(layout.openings[0])
    m = matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)),
               (mx, my, z0 + TUNNEL_DIA_MM / 2),
               (*TUNNEL_AXIS, TUNNEL_FLANGE_Z))
    mesh_part("transfer_tunnel", "Tunnel", TUNNEL_STL, m, (0.75, 0.75, 0.75))

    # The rest of the rig, from the eight-arm model.
    src = App.openDocument(str(EIGHT_ARM), hidden=True) if gui else \
        App.openDocument(str(EIGHT_ARM))
    try:
        for gname in ("Frame", "Home_cage", "Imaging"):
            for o in src.getObject(gname).Group:
                obj = doc.addObject("Part::Feature", o.Name)
                obj.Shape = o.Shape.copy()
                obj.Label = o.Label
                add(obj, gname, ("from", o.Name))
        if gui:
            borrowed = _view_looks(src)
    finally:
        if not gui:
            App.closeDocument(src.Name)

    doc.recompute()
    if gui:
        for name, colour in colours.items():
            vo = doc.getObject(name).ViewObject
            if isinstance(colour, tuple) and colour[0] == "from":
                _apply_look(vo, borrowed.get(colour[1]))
            else:
                _apply_look(vo, (colour, 0))
        App.closeDocument(src.Name)

    doc.saveAs(str(HERE / "tactile_maze.FCStd"))
    print(f"wrote {HERE / 'tactile_maze.FCStd'}")
    return doc


def _view_looks(src):
    """Colour and transparency of every part in the eight-arm model."""
    looks = {}
    for o in src.Objects:
        vo = getattr(o, "ViewObject", None)
        if vo is None or not hasattr(vo, "ShapeColor"):
            continue
        looks[o.Name] = (tuple(vo.ShapeColor[:3]), vo.Transparency)
    return looks


def _apply_look(vo, look):
    if vo is None or look is None:
        return
    colour, transparency = look
    vo.ShapeColor = tuple(colour)
    vo.Transparency = int(transparency)


def previews(doc):
    """Three views of the model, saved beside it."""
    import FreeCADGui as Gui

    view = Gui.getDocument(doc.Name).ActiveView
    view.setCameraType("Orthographic")
    view.setAnimationEnabled(False)     # or a view is caught mid-turn
    covers = doc.getObject("Covers").Group
    rig = [o for g in ("Frame", "Home_cage", "Imaging")
           for o in doc.getObject(g).Group]

    def shot(name, covers_on, rig_on, how):
        for o in covers:
            o.ViewObject.Visibility = covers_on
        for o in rig:
            o.ViewObject.Visibility = rig_on
        how()
        view.fitAll()
        Gui.updateGui()
        view.saveImage(str(HERE / name), 2400, 1800, "White")
        print(f"wrote {HERE / name}")

    shot("tactile_maze_covered.png", True, True, view.viewIsometric)
    shot("tactile_maze_open.png", False, False, view.viewIsometric)
    shot("tactile_maze_top.png", False, False, view.viewTop)
    for o in covers + rig:
        o.ViewObject.Visibility = True
    view.viewIsometric()
    view.fitAll()
    doc.save()


def invoked_directly():
    """Was this file asked for, rather than imported by something else?"""
    import sys
    here = Path(__file__).resolve()
    for arg in sys.argv:
        try:
            if Path(arg).resolve() == here:
                return True
        except (OSError, ValueError):
            continue
    return __name__ == "__main__"


if invoked_directly():
    try:
        import FreeCAD  # noqa: F401
    except ImportError:
        describe()
        print()
        print("FreeCAD is not on this interpreter, so nothing was built.")
    else:
        if FreeCAD.GuiUp:
            previews(build(gui=True))
            import os
            if os.environ.get("TACTILE_MAZE_QUIT"):
                # Only when asked: run from a terminal, close FreeCAD after.
                FreeCAD.closeDocument("tactile_maze")
                os._exit(0)
        else:
            build(gui=False)
