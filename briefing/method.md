# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces Masked Generative Policy (MGP), a visuomotor imitation-learning framework that represents action sequences as discrete tokens and uses conditional masked generation to produce and refine robot actions efficiently.

## Approach

The method trains in two stages. First, a VQ-VAE action tokenizer maps continuous action sequences into discrete latent tokens and decodes them back into actions. Second, a conditional masked generative transformer learns to reconstruct corrupted action-token sequences from observations and robot state.

For short-horizon control, the policy predicts action tokens in parallel from the current conditioning context, estimates token confidence from the output probabilities, masks low-confidence tokens, and refines them in a small number of passes. For long-horizon control, the policy first predicts a full future token sequence, executes a prefix, then uses new observations to estimate confidence over unexecuted tokens and selectively refine uncertain future tokens while retaining executed history and high-confidence future segments.

## Main Claims

Primary claims:

- The masked generative formulation improves success while reducing inference latency relative to diffusion and autoregressive visuomotor policies on standard manipulation benchmarks.
- The long-horizon variant improves robustness in missing-observation, dynamic, and non-Markovian settings by maintaining a coherent future plan while allowing targeted online updates.

Secondary claims:

- The method is lightweight compared with DP3, with roughly 7M parameters reported versus roughly 262M for DP3.
- Two-stage tokenization introduces negligible action reconstruction error in the reported setting.
- The confidence scores used for refinement are meaningful: low-confidence tokens change more often when resampled and correspond to difficult or changing parts of the trajectory.
