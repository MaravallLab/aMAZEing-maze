"""The tactile maze model.

hardware/3dmodels/tactile_maze assembles the decision-tree maze from a layout
file and the printed parts. Placing the parts needs FreeCAD and cannot run
here; reading the layout, counting the parts and setting the gratings for a
trial can, and those are what decide whether the model is the right maze.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

MODEL_DIR = (Path(__file__).resolve().parents[1]
             / "hardware" / "3dmodels" / "tactile_maze")


@pytest.fixture(scope="module")
def model():
    """The builder, imported by path: it is a FreeCAD macro, not a module."""
    spec = importlib.util.spec_from_file_location(
        "build_tactile_maze", MODEL_DIR / "build_tactile_maze.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def layout(model):
    return model.read_layout()


def test_the_maze_has_its_parts(model, layout):
    grid = model.Grid(layout)
    counts = model.parts_list(layout, model.solids(layout, grid))
    assert len(layout.cells) == 17
    assert counts == {"Baseplate": 1, "Panels": 25, "Posts": 36,
                      "Gratings": 6, "Servos": 6, "Reward chutes": 4,
                      "Covers": 4, "Pellet dispensers": 4}
    assert (grid.width, grid.depth) == (7 * 58.0, 6 * 58.0)


def test_entrance_is_centred_and_open_to_the_tunnel(model, layout):
    grid = model.Grid(layout)
    (mx, my), _, _ = grid.wall(layout.openings[0])
    assert (mx, my) == (350.0, model.ENTRANCE_Y_MM)


def test_gratings_and_chutes_face_into_the_maze(model, layout):
    grid = model.Grid(layout)
    for item in layout.gratings + layout.ports:
        (mx, my), _, (nx, ny) = grid.wall(item["wall"])
        # half a square in from the wall is floor the animal can stand on
        c = int((mx + nx * 29 - grid.ox) // 58) + grid.c_lo
        r = grid.r_hi - int((my + ny * 29 - grid.oy) // 58) - 1
        assert (c, r) in layout.cells, item


@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_following_vertical_gratings_reaches_the_arm(model, layout, arm):
    route = {p["arm"]: p["route"] for p in layout.ports}[arm]
    side = {"L": "left", "R": "right"}
    vertical = {(g["junction"], g["side"])
                for g, pose in zip(layout.gratings,
                                   model.grating_poses(layout, arm))
                if pose == "vertical"}
    first = side[route[0]]
    assert vertical == {("first", first), (first, side[route[1]])}
