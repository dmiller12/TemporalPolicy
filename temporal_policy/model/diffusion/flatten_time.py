
from temporal_policy.model.common.module_attr_mixin import ModuleAttrMixin
import torch
from omegaconf import DictConfig

class FlattenTime(ModuleAttrMixin):
    """Flattens time dim into feature dim."""
    def __init__(self, input_shape: DictConfig, time_dim: int, has_coupling):
        super().__init__()
        self.has_coupling = has_coupling
        self.input_dim = self.get_input_dim(input_shape)
        self.time_dim = time_dim
        data_keys = []
        for key, val in input_shape.items():
            dtype = val.get("type", "low_dim")
            if not self.has_coupling or dtype != "action_0":
                data_keys.append(key)

        self.ordered_keys = sorted(data_keys)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[key].view(x[key].size(0), -1) for key in self.ordered_keys], dim=1)

    @torch.no_grad()
    def output_shape(self):
        return (self.input_dim * self.time_dim,)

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
