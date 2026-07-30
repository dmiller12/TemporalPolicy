import copy
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import dill
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf


def _save_worker(path, payload, create_symlink):
    with path.open("wb") as f:
        torch.save(payload, f)
    del payload
    if create_symlink:
        link_path = path.parent / "latest.ckpt"
        if link_path.is_symlink():
            link_path.unlink()
        os.symlink(path.name, link_path)


class BaseWorkspace:
    include_keys = tuple()
    exclude_keys = tuple()

    def __init__(self, cfg: DictConfig, output_dir: Optional[str] = None):
        self.cfg = cfg
        self._output_dir = output_dir

        self._save_future = None
        self._executor = ThreadPoolExecutor(max_workers=1)

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def run(self):
        """
        Create any resource shouldn't be serialized as local variables
        """
        pass

    def save_checkpoint(
        self,
        path=None,
        tag="latest",
        exclude_keys=None,
        include_keys=None,
        use_thread=False,
    ):
        # Check for exceptions and release resources
        if self._save_future is not None:
            try:
                self._save_future.result()
            except Exception as e:
                print(f"Error occurred while saving checkpoint: {e}")

        create_symlink = False
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")
        else:
            path = pathlib.Path(path)
            create_symlink = True
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ("_output_dir",)

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {
            "cfg": OmegaConf.to_container(self.cfg, resolve=True),
            "state_dicts": dict(),
            "pickles": dict(),
        }

        for key, value in self.__dict__.items():
            if hasattr(value, "state_dict") and hasattr(value, "load_state_dict"):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    if use_thread:
                        payload["state_dicts"][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload["state_dicts"][key] = value.state_dict()
            elif key in include_keys:
                payload["pickles"][key] = dill.dumps(value)

        if use_thread:
            self._save_future = self._executor.submit(
                _save_worker, path, payload, create_symlink
            )
        else:
            _save_worker(path, payload, create_symlink)
            self._save_future = None
        return str(path.absolute())

    def dump_config(self):
        config_path = pathlib.Path(self.output_dir) / "config.yaml"
        config_path.parent.mkdir(parents=False, exist_ok=True)
        OmegaConf.save(self.cfg, config_path)

    def get_checkpoint_path(self, tag="latest"):
        return pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = set(payload["pickles"].keys())
            include_keys -= set(exclude_keys)

        for key, value in payload["state_dicts"].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload["pickles"]:
                self.__dict__[key] = dill.loads(payload["pickles"][key])

    def load_checkpoint(
        self, path=None, tag="latest", exclude_keys=None, include_keys=None, **kwargs
    ):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open("rb"), weights_only=False, **kwargs)
        self.load_payload(payload, exclude_keys=exclude_keys, include_keys=include_keys)
        return payload

    @classmethod
    def create_from_checkpoint(
        cls,
        path,
        cfg_overrides: Optional[DictConfig] = None,
        exclude_keys=None,
        include_keys=None,
        output_dir=None,
        **kwargs,
    ):
        path = pathlib.Path(path)
        payload = torch.load(path.open("rb"), weights_only=False)
        cfg = OmegaConf.create(payload["cfg"])
        if cfg_overrides is not None:
            cfg = OmegaConf.merge(cfg, cfg_overrides)

        if output_dir is None:
            # Assumes checkpoint is in a subdirectory like 'checkpoints/'
            output_dir = str(path.parent.parent.absolute())
            print(f"Inferred output directory: {output_dir}")

        if "_target_" in cfg:
            new_cls = hydra.utils.get_class(cfg._target_)
            instance = new_cls(cfg, output_dir=output_dir)
        else:
            instance = cls(cfg, output_dir=output_dir)
        instance.load_payload(
            payload=payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs,
        )
        if instance._output_dir is None:
            instance._output_dir = output_dir
        return instance

    def save_snapshot(self, tag="latest"):
        """
        Quick loading and saving for research, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath("snapshots", f"{tag}.pkl")
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open("wb"), pickle_module=dill)
        return str(path.absolute())

    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, "rb"), pickle_module=dill)

    def __del__(self):
        print("Finishing saves")
        if self._save_future is not None:
            try:
                self._save_future.result()
            except Exception as e:
                print(f"Error occurred while saving checkpoint: {e}")

        self._executor.shutdown(wait=True)
        print("Done")


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu")
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)
