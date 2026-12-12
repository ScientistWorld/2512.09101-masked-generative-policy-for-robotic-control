#!/bin/bash
# Genuinely better (more compute): 2x tokenizer and 2x transformer epochs, otherwise
# the reference configuration and seed.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox variant_better_2x_training)
train_mgp_pair "$S" "$HERE" 11 1200 700
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
