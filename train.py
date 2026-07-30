"""
Usage:
Training:
python train.py --config-name=train_diffusion_lowdim_workspace
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import DictConfig, OmegaConf
import pathlib
from temporal_policy.workspace.base_workspace import BaseWorkspace
import click

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'temporal_policy','config'))
)
def main_hydra(cfg: DictConfig):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

def run_resume(checkpoint_path: str, overrides: list):
    print(f"Resuming from checkpoint: {checkpoint_path}")

    override_cfg = OmegaConf.from_cli(overrides)

    workspace = BaseWorkspace.create_from_checkpoint(
        path=checkpoint_path,
        cfg_overrides=override_cfg
    )
    
    workspace.run()


@click.command(context_settings=dict(ignore_unknown_options=True))
@click.option('--ckpt', '-c', default=None, type=str, help="Path to the checkpoint to resume from.")
@click.argument('overrides', nargs=-1, type=str)
def main(ckpt, overrides):
    if ckpt is not None:
        run_resume(checkpoint_path=ckpt, overrides=list(overrides))
    else:
        # Pass all arguments to the hydra main function
        # We need to manually reconstruct the argument list for hydra
        # The first argument is the script name, followed by the overrides
        sys.argv = [sys.argv[0]] + list(overrides)
        main_hydra()

if __name__ == "__main__":
    main()
