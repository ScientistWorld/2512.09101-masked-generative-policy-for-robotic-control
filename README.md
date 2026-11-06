# Masked Generative Policy for Robotic Control

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.09101"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.09101-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.09101](https://arxiv.org/abs/2512.09101) |
|:---|:---|
| **Domain** | Visuomotor imitation learning / robotic manipulation |
| **TL;DR** | The paper studies fast and robust generative policies for robot manipulation, aiming to improve task success while reducing inference latency and preserving long-horizon adaptability. |

## Summary

The paper addresses visuomotor imitation learning from expert demonstrations, where a robot must generate continuous control actions from sensory observations and robot state. Existing diffusion and autoregressive policies can be accurate, but diffusion sampling is slow and autoregressive decoding scales poorly with sequence length. The proposed method uses a discrete action representation and a conditional masked generative policy to generate and refine action sequences efficiently. Reported results cover 150 simulated tasks across Meta-World, LIBERO-90, and LIBERO-Long, plus challenging missing-observation, dynamic, non-Markovian, and real-world settings.

## Problem

Can a visuomotor imitation-learning policy generate robot action sequences that are both successful and fast enough for closed-loop control, while remaining robust when observations are missing, environments change during execution, or task progress is not fully observable from the current frame?

## The paper's method

The paper introduces Masked Generative Policy (MGP), a visuomotor imitation-learning framework that represents action sequences as discrete tokens and uses conditional masked generation to produce and refine robot actions efficiently.

## Key results of the paper

- On 50 single-task Meta-World tasks, the reported average success rate is 0.637 with 3 ms per-step inference and 135 ms per-sequence inference.
- On LIBERO-90 multi-task training, the reported average success rate is 0.889 with lower per-step latency than autoregressive baselines.
- On long-horizon and robustness settings, the paper reports improved success on LIBERO-Long, missing-observation Meta-World, dynamic Meta-World, and two non-Markovian button-press tasks.
- This reproduction implements a scaled MGP environment for the two non-Markovian button tasks. In the final run, MGP-Long achieved 1.0 success on both compact tasks, while MGP-Short and the memoryless baseline achieved 0.0.

## Run it

```bash
pip install sciworld
sw research 2512.09101 --mode innovate --agent claude-code
sw evaluate 2512.09101
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

