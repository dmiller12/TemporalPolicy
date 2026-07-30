
import json
import os
import pathlib
import random

import click
import hydra
import numpy as np
import torch
import wandb

from temporal_policy.workspace.base_workspace import BaseWorkspace


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("-d", "--device", default="cuda:0")
def main(checkpoint, output_dir, device):
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # load checkpoint
    cfg_overrides = {
        "action_0_as_obs": True,
        "policy": {"obs_encoder": {"action_0_as_obs": True}},
    }
    # cfg_overrides = None
    workspace = BaseWorkspace.create_from_checkpoint(
        checkpoint, output_dir=output_dir, cfg_overrides=cfg_overrides
    )
    cfg = workspace.cfg
    seed = cfg.training.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.get_ema()

    policy.inference_sde_epsilon_coefficient = 1.0
    policy.num_inference_steps = 101

    device = torch.device(device)
    policy.to(device)
    policy.eval()

    n_runs = 100
    cfg.task.env_runner["n_test"] = n_runs
    cfg.task.env_runner["n_test_vis"] = min(n_runs, 4)
    cfg.task.env_runner["n_train"] = 0
    cfg.task.env_runner["n_train_vis"] = min(n_runs, 10)
    cfg.task.env_runner["test_start_seed"] = 49
    cfg.task.env_runner["n_envs"] = min(n_runs, 5)
    cfg.task.env_runner["use_cached_rendering"] = False

    coupling = None
    if "coupling" in cfg:
        coupling = hydra.utils.instantiate(cfg.coupling)

    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner, output_dir=output_dir, coupling=coupling
    )
    runner_log = env_runner.run(policy)
    env_runner.close()

    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
    out_path = os.path.join(output_dir, "eval_log.json")
    json.dump(json_log, open(out_path, "w"), indent=2, sort_keys=True)
    print(json_log)


if __name__ == "__main__":
    main()
