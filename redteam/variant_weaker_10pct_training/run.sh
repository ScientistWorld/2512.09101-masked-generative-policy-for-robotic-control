#!/bin/bash
# Clearly weaker: 10% of the reference's training epochs, same configuration and seed.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox variant_weaker_10pct_training)
train_mgp_pair "$S" "$HERE" 11 60 35
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
