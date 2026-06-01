# Experiment Overview

## nonmarkovian_button_sequence
This experiment tests whether a policy can complete a multi-step manipulation sequence when identical current observations can require different next actions depending on task progress. It is the compact reproduction target for the paper's non-Markovian control claim: a memoryless short-horizon controller should fail, while a successful long-horizon policy must preserve sequence-level intent across the whole episode. The experiment also checks that improvements do not come from changing the action horizon or merely getting close to the target buttons without reliably pressing them.
