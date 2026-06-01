# Experiment Overview

## nonmarkovian_button_onoff
This experiment tests whether a policy can complete a multi-step manipulation sequence when identical current observations can require different next actions depending on task progress. It is the compact reproduction target for the paper's Button Press On/Off claim: a memoryless short-horizon controller should fail, while a successful long-horizon policy must preserve sequence-level intent across the whole episode.

## nonmarkovian_button_color_change
This experiment covers the paper's second non-Markovian button-task family. Buttons start with distinct colors, each pressed button advances through a color cycle, and success requires pressing buttons according to their initial colors. It gives future agents a stateful setting where the current displayed colors are not enough to infer progress, so improvements must come from better long-horizon sequence handling rather than from overfitting one target order.

Both experiments also check that improvements do not come from changing the action horizon or merely getting close to the target buttons without reliably pressing them.
