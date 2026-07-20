#!/usr/bin/env bash

python -m mbrl.examples.main \
    algorithm=mbpo_drpbs \
    overrides=mbpo_humanoid \
    device=cuda:2
