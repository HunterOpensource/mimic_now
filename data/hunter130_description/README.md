# Hunter130 assets

The MJCF, all 26 STL meshes, motor parameters and [BSD-3-Clause license](LICENSE) are copied from
[HunterOpensource/amp at 4c73f21](https://github.com/HunterOpensource/amp/tree/4c73f21baf5204579f02fbec7aa9687a642daa76/src/assets/robots/hunter130).
The original hardware description comes from [EncosTech](https://github.com/EncosTech/hunter130_hardware/tree/e97e7db4c9fcedb6fa9871b72896e7d866e643c2/URDF).
The original XML is kept verbatim. Its relative source comment refers to the source repository.

The simulator adds a ground plane and drives at load time. All 26 robot collision meshes and the
MJCF self-collision exclusions remain active. The two auxiliary networks in this directory estimate
clearances for the actor and the reset separator. They never replace the simulator's collision geometry.

The networks were fitted to 400,000 poses sampled from the 18 Hunter130 AMP clips and five Anny dance
trajectories with joint perturbations and 10% uniform joint-limit samples. MuJoCo supplies signed distances
for 278 allowed body pairs. The leg network predicts the minimum across 36 left/right leg pairs. The body
network predicts individual distances for the other pairs observed within 9.9 cm. The held-out 5% includes
random extreme poses. For target gaps below 6 cm, mean absolute error was 6.57 mm for legs and 3.53 mm
for other pairs. The corresponding 99th-percentile errors were 65.04 mm and 73.61 mm. These estimates
are training signals and cannot certify separation.

To refit with the active motion store, run this command from the repository root in the Hunter130 environment.

```bash
python tools/fit_hunter130_gaps.py --motion-dir data/hunter130_50hz --out-dir runs/hunter130_gaps
```

Inspect the errors before replacing the two weight files. Refit when changing the robot geometry or joint order.
