# Pellet dispenser

The dispenser that delivers the food pellet in the tactile maze, one outside
each reward arm. A servo turns a rotor under a feed tank; a pellet drops into
the chute, and the chute feeds the chute wall in
`hardware/3dmodels/reward delivery/`, which lets the pellet fall into the arm.
An infrared beam across the chute stops the servo once a pellet has passed.

These are the mouse version of the open-neuroscience pellet dispenser, copied
unchanged from
[open-neuroscience/pellet_dispenser](https://github.com/open-neuroscience/pellet_dispenser/tree/6b97c8b6300757af42434e5806d06d715a1397ad/hardware/mouse),
commit `6b97c8b`. They are licensed under the GNU GPL version 3, in `LICENSE`.
The `archive` folder of that repository, with earlier versions, was not copied.

## Files

| File | What it is |
|---|---|
| `Motor_holder.stl` | Holds the servo; the dispenser stands on it |
| `base.stl` | Ring on top of the motor holder that the feed tank sits in |
| `Rotor.stl` | Disc with pellet holes, turned by the servo |
| `Feed_tank.stl` | Pellet reservoir |
| `chute_with_mount.stl` | Takes the pellet from the rotor down to the outlet |
| `Handle.stl`, `Handle.step` | Knob for the lid |
| `cap.svg` | Lid, laser cut from clear plastic sheet |
| `all_parts_chute_with_mount_v3.FCStd` | The whole dispenser assembled in FreeCAD, with the servo, the two infrared parts and a flexible tube |
| `pellet_dispenser_BOM.csv` | Bill of materials |

In the assembly, the rotor sits off to one side of the base. In the tactile
maze model it is placed centred on the servo shaft, where it turns.
