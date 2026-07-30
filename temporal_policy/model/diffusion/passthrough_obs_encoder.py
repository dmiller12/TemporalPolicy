from temporal_policy.model.common.module_attr_mixin import ModuleAttrMixin
from omegaconf import DictConfig
import torch

class PassThrough(ModuleAttrMixin):
    """Passes the input through unchanged."""
    def __init__(self, input_shape: DictConfig, has_coupling):
        self.has_coupling = has_coupling
        self.obs_dim = self.get_input_dim(input_shape)
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, dict):
            return torch.cat([x[key] for key in sorted(x)], dim=2)
        else:
            return x

    @torch.no_grad()
    def output_shape(self):
        return (self.obs_dim,)

    def get_input_dim(self, shape_meta):
        total = 0
        if isinstance(shape_meta, DictConfig):
            if "shape" in shape_meta:
                dtype = shape_meta.get("type", "low_dim")
                if not self.has_coupling or dtype != "action_0":
                    total += sum(shape_meta["shape"])
            else:
                for item in shape_meta.values():
                    total += self.get_input_dim(item)

        return total

