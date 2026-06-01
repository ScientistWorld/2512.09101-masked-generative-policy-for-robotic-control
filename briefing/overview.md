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
- This reproduction implements a scaled MGP environment for the two non-Markovian button tasks. In the final run, MGP-Long achieved 1.0 success on both compact tasks, while MGP-Short and the memoryless baseline achieved 0.0.
