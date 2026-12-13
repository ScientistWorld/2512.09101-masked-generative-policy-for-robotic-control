# Overview

- **Paper ID:** 2512.09101
- **Title:** Masked Generative Policy for Robotic Control
- **Domain:** Visuomotor imitation learning / robotic manipulation
- **TL;DR:** The paper studies fast and robust generative policies for robot manipulation, aiming to improve task success while reducing inference latency and preserving long-horizon adaptability.

## Short Summary

The paper addresses visuomotor imitation learning from expert demonstrations, where a robot must generate continuous control actions from sensory observations and robot state. Existing diffusion and autoregressive policies can be accurate, but diffusion sampling is slow and autoregressive decoding scales poorly with sequence length. The proposed method uses a discrete action representation and a conditional masked generative policy to generate and refine action sequences efficiently. Reported results cover 150 simulated tasks across Meta-World, LIBERO-90, and LIBERO-Long, plus challenging missing-observation, dynamic, non-Markovian, and real-world settings.

## Key Results

- On 50 single-task Meta-World tasks, the reported average success rate is 0.637 with 3 ms per-step inference and 135 ms per-sequence inference.
- On LIBERO-90 multi-task training, the reported average success rate is 0.889 with lower per-step latency than autoregressive baselines.
- On long-horizon and robustness settings, the paper reports improved success on LIBERO-Long, missing-observation Meta-World, dynamic Meta-World, and two non-Markovian button-press tasks.
- This gym reproduces the paper's non-Markovian button-press claim (Table 5) in a closed-loop 2-D tabletop simulator with coloured point-cloud observations and random continuous layouts, plus a third experiment that transfers the paper's dynamic-object and missing-observation robustness setting (Table 4) to the same task. On the hidden test (600 episodes per experiment), the reproduced MGP-Long reaches about 0.84 success on On/Off and Color Change against 0.0 and about 0.41 for MGP-Short and 0.0 for a Markovian behaviour-cloning baseline; the dynamic experiment is far from solved (about 0.15). See HARDENING.md for seed noise and the shortcut checks.
