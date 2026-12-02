# Tactile maze

The configuration used for the tactile experiments: a two-level decision tree.
The animal comes in from the home cage through the tunnel, walks up the entrance
corridor to the first junction, turns left or right, meets a second junction,
turns again, and ends in one of four reward arms, A to D. Three pairs of
gratings, one pair before each junction, tell it which way to go: the vertical
grating marks the correct side.

![The tactile maze with the covers off](tactile_maze_open.png)

## Files

| File | What it is |
|---|---|
| `tactile_maze.FCStd` | The assembled model of the rig. Open this one |
| `maze_layout.json` | The maze as squares on the post grid, plus where the gratings and reward chutes go |
| `build_tactile_maze.py` | Builds the model from the layout and the printed parts |
| `tactile_maze_covered.png`, `_open.png`, `_top.png` | Preview images, made by the script |

## What is in the model

Built by the script from the layout:

- the 700 x 700 x 10 mm baseplate
- 25 acrylic panels, 50 x 50 x 3 mm, and 36 MakerBeam XL posts, 50 mm long

Placed from the printed parts in `hardware/3dmodels`, as STL meshes:

- six grating walls (`moveable_wall/new_wall_maze_v10.stl`): the plate takes a
  panel's place, the striped disc turns in front of it on the corridor side
- four reward chutes (`reward delivery/reward_chute_Wall_v3.stl`), one at the
  end of each arm, with the cup inside the arm and the chute mouth outside
- the four covers (`maze_parts/maze_cover`): the straight piece A over the
  entrance corridor, the T piece B over the first junction, and the U piece C,
  printed twice, over each pair of arms. They are turned over, so their
  locating tabs hang down inside the walls
- the transfer tunnel (`maze_parts/archive/transfer_tunnel.stl`)
- four pellet dispensers (`reward delivery/pellet_dispenser`), one outside each
  reward arm, standing on the baseplate with their chute outlet at the mouth
  of the chute wall, so the pellet drops into the arm. Each is the motor
  holder, base, rotor, feed tank and chute from STL, and the servo from the
  dispenser's own FreeCAD assembly

Copied from the eight-arm model, because they belong to the same rig: the table
frame, the home cage, the camera and the infrared illuminator.

The six servos are plain boxes the size of an SG90, since there is no servo
model in the repository.

The gratings are set for one trial, rewarded at arm D (right, then right): the
right grating at the first junction and the right grating at the right-hand
second junction are vertical, and every other grating is horizontal. Change
`TRIAL_ARM` at the top of the script to show another arm.

## Where the layout comes from

It was read off the old render of the rig, `docs/images/task_design.png`, square
by square. The printed covers agree with it: each cover fits one part of the
maze exactly, and all four together cover the whole maze.

| Arm | Route | Square (column, row) |
|---|---|---|
| A | left, right | (0, 0) |
| B | left, left | (0, 2) |
| C | right, left | (6, 0) |
| D | right, right | (6, 2) |

## Post spacing: 58 mm, not 50 mm

The covers are drawn on 58 mm squares, and their tabs only sit inside the walls
if the posts are 58 mm apart centre to centre. That is what a 50 mm panel gives
once it is seated in the T-slots of two 15 mm posts. So this model uses 58 mm,
and the maze comes out 406 x 348 mm.

The docs and the eight-arm model use 50 mm, the spacing of the holes in the
baseplate. If the real tactile maze turns out to be different, change
`CELL_MM` in the script and `cell_mm` in the layout, and rebuild.

## Things nobody wrote down

- **Where the maze sat on the plate.** The model puts the entrance 50 mm in
  from the near edge, centred left to right, as the eight-arm model does, so the
  tunnel and home cage line up the same way.
- **The infrared beams and the dispenser lids.** The beam that stops each
  dispenser is not modelled, nor the laser-cut lid (`cap.svg`) and handle on
  top of the feed tank. The flexible tube in the dispenser's own assembly is
  left out too: standing on the baseplate, the dispenser's chute already
  reaches the chute wall at the right height.

## Rebuilding

Run it in the FreeCAD window, which is the only way to get the colours and the
preview images:

```
"C:\Program Files\FreeCAD 1.1\bin\freecad.exe" build_tactile_maze.py
```

or open FreeCAD and use `Macro > Macros...`, add this file, and Execute. With
the environment variable `TACTILE_MAZE_QUIT=1` set, FreeCAD closes itself when
it is done. `FreeCADCmd build_tactile_maze.py` builds the same model without
colours or images, and plain `python build_tactile_maze.py` only reports what
it would build.

The layout arithmetic is checked by `tests/test_tactile_maze_model.py`, which
needs no FreeCAD.
