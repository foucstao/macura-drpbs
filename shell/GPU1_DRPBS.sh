RUN_ID=server-a-gpu2 python -m mbrl.examples.main \
    algorithm=mbpo_drpbs \
    overrides=mbpo_humanoid \
    device="cuda:0" \
    seed=42