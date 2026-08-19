
env -u PYOPENGL_PLATFORM MUJOCO_GL=disable \
RUN_ID=server-v100 python -m mbrl.examples.main --multirun\
    algorithm=m2ac \
    overrides=m2ac_ant \
    device="cuda:1" \
    overrides.exploration_type_env="pink" \
    seed=45,46