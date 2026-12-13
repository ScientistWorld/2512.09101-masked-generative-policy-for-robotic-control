# Problem Definition

## Research Question

Can a visuomotor imitation-learning policy generate robot action sequences that are both successful and fast enough for closed-loop control, while remaining robust when observations are missing, environments change during execution, or task progress is not fully observable from the current frame?

## Why It Matters

Robots executing manipulation tasks need low-latency decisions, high success rates, and enough temporal consistency to handle long-horizon behavior. A good solution would make learned policies more practical for real-time manipulation than slow iterative samplers or short-context controllers.

## Success Criteria

A successful solution should achieve high task success on standard simulated manipulation benchmarks, keep inference latency low per control step and per planned sequence, and maintain performance under partial observability, dynamic scene changes, and non-Markovian task structure.

## In This Gym

The gym asks the non-Markovian part of this question in a compact closed-loop simulator: a policy sees a coloured point cloud and the robot state each step and must press four buttons in a fixed colour order, although the scene does not show how far the sequence has progressed. A third experiment adds sliding buttons and blocks of missing observations. Latency is not scored (hardware differs between runs); success and the press-error constraints are.
