# Experiment Overview

All three experiments are closed-loop button-press tasks on a tabletop: four buttons near the four corners, a coloured point-cloud observation and the robot state each step, and the requirement to press the buttons in a fixed colour order (red, green, blue, yellow) within 128 steps. Layouts are random and continuous, and a button only registers a press at a task-specific point near it, which the demonstrations reveal but the observations do not. Each experiment reports success (the paper's metric) together with how far the ordered sequence got and how often a wrong button was pressed, so a higher success cannot be bought with reckless pressing.

## nonmarkovian_button_onoff
Tests whether a policy can keep track of progress through a multi-step sequence when the scene looks exactly the same before and after each correct press. A policy that only reacts to the current frame cannot tell which button comes next. This is the paper's Button Press On/Off result (Table 5).

## nonmarkovian_button_color_change
Tests the same capability when every press changes the pressed button's colour along a fixed cycle, so the same colour appears on two buttons at once and the order is defined by the buttons' initial colours. The current frame shows which stage the episode is in but not which of two same-coloured buttons is the right one. This is the paper's Button Press Color Change result (Table 5).

## nonmarkovian_button_dynamic
Tests whether a policy that tracks sequence progress stays robust when the scene changes during execution and observations go missing: buttons start sliding at a random time, and whole blocks of observations are withheld. It transfers the paper's dynamic-object and missing-observation robustness setting (Table 4) to the button task and is far from solved by the reference, so it carries the largest weight.
