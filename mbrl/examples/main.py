import hydra
import numpy as np
import omegaconf
import torch
from hydra.core.hydra_config import HydraConfig

import mbrl.algorithms.mbpo as mbpo
import mbrl.algorithms.bmpo as bmpo
import mbrl.algorithms.mbpo_cari as mbpo_cari
import mbrl.algorithms.mbpo_drpbs as mbpo_drpbs
import mbrl.algorithms.macura as macura
import mbrl.algorithms.m2ac as m2ac
import mbrl.algorithms.pmer as pmer

import mbrl.util.env
from mbrl.util.wandb_support import wandb_session

@hydra.main(config_path="conf", config_name="main")
def run(cfg: omegaconf.DictConfig):
    # creates environment and the termination and reward function of environment
    # Therefore it uses cfg.overrides.env : gym___HalfCheetah-v2, where gym refers to the OpenAIGym and after ___ you
    # put the environment name

    output_dir = HydraConfig.get().runtime.output_dir
    with wandb_session(cfg, output_dir):
        print(f"Using the following algorithm: {cfg.algorithm.name}!")

        env, term_fn, reward_fn = mbrl.util.env.EnvHandler.make_env(cfg, test_env=False)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.algorithm.name == "mbpo":
            # test_env is used for evaluating the model after each training epoch but it is not clear why not env is used
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return mbpo.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "pmer":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return pmer.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "bmpo":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return bmpo.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "mbpo_drpbs":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return mbpo_drpbs.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "mbpo_cari":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return mbpo_cari.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "m2ac":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return m2ac.train(env, test_env, term_fn, cfg)
        if cfg.algorithm.name == "macura":
            test_env, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            test_env2, *_ = mbrl.util.env.EnvHandler.make_env(cfg, test_env=True)
            return macura.train(env, test_env,test_env2 ,term_fn, cfg)

if __name__ == "__main__":
        run()
