from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision
import copy

from temporal_policy.common.pytorch_util import dict_apply, replace_submodules
from temporal_policy.model.common.module_attr_mixin import ModuleAttrMixin
from temporal_policy.model.vision.crop_randomizer import CropRandomizer


class SpatialSoftmax(nn.Module):

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # we could use torch.linspace directly but that seems to behave slightly differently than numpy
        # and causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h)
        )
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # register as buffer so it's moved to the correct device.
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = F.softmax(features, dim=-1)
        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] for spatial coordinate mean in x and y dimensions
        expected_xy = attention @ self.pos_grid
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints


class RGBEncoder(nn.Module):
    def __init__(
        self,
        image_shape: Tuple[int, int, int],
        rgb_model: nn.Module,
        num_keypoints: int = 32,
        use_group_norm: bool = False,
    ):
        """
        Assumes rgb input: B,C,H,W
        Assumes low_dim input: B,T,D
        """
        super().__init__()

        # carry shape for dummy input to backbone
        dummy_shape = list(image_shape)

        assert isinstance(rgb_model, nn.Module)

        self.backbone = rgb_model
        if use_group_norm:
            self.backbone = replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16, num_channels=x.num_features
                ),
            )

        dummy_shape = (1, *dummy_shape)
        dummy_input = torch.zeros(dummy_shape)
        with torch.inference_mode():
            dummy_output = self.backbone(dummy_input)
        feature_map_shape = tuple(dummy_output.shape)[1:]

        self.pool = SpatialSoftmax(
            feature_map_shape, num_kp=num_keypoints
        )
        self.feature_dim = num_keypoints * 2
        self.out = nn.Linear(num_keypoints * 2, self.feature_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor):

        x = torch.flatten(self.pool(self.backbone(x)), start_dim = 1)

        x = self.relu(self.out(x))

        return x

# TODO: Could support settings per image_key. We'll leave that until needed
class MultiImageObsEncoder(ModuleAttrMixin):
    def __init__(
        self,
        shape_meta: dict,
        action_0_as_obs: bool,
        rgb_model: nn.Module,
        image_shape: Union[Tuple[int, int], None] = None,
        num_keypoints: int = 32,
        use_group_norm: bool = False,
        share_rgb_model: bool = False,
        has_coupling: bool = False,
    ):
        """
        Assumes rgb input: B,T,C,H,W
        Assumes low_dim input: B,T,D
        """
        super().__init__()

        rgb_keys = list()
        low_dim_keys = list()
        key_model_map = nn.ModuleDict()
        key_shape_map = dict()
        shape_meta_local = copy.deepcopy(shape_meta)

        for key, attr in shape_meta_local["obs"].items():
            obs_type = attr.get("type", "low_dim")
            if obs_type == "rgb":
                if image_shape is not None:
                    attr["shape"] = (3,) + image_shape

        obs_shape_meta = shape_meta_local["obs"]
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr["shape"])
            obs_type = attr.get("type", "low_dim")
            key_shape_map[key] = shape
            if obs_type == "rgb":
                rgb_keys.append(key)
                # configure model for this key
                if not share_rgb_model:
                    assert isinstance(rgb_model, nn.Module)
                    this_model = RGBEncoder(shape, rgb_model, num_keypoints, use_group_norm) 
                    key_model_map[key] = this_model

            elif obs_type == "low_dim":
                low_dim_keys.append(key)
            elif obs_type == "action_0":
                if not has_coupling or action_0_as_obs:
                    low_dim_keys.append(key)

            else:
                raise RuntimeError(f"Unsupported obs type: {obs_type}")
        rgb_keys = sorted(rgb_keys)
        low_dim_keys = sorted(low_dim_keys)

        # handle sharing vision backbone
        if share_rgb_model:
            # TODO: Not sure what happens when images are different starting sizes
            shape = shape_meta_local["obs"][rgb_keys[0]]["shape"]
            assert isinstance(rgb_model, nn.Module)
            this_model = RGBEncoder(shape, rgb_model, num_keypoints, use_group_norm)
            key_model_map["rgb"] = this_model

        self.shape_meta = shape_meta_local
        self.key_model_map = key_model_map
        self.share_rgb_model = share_rgb_model
        self.rgb_keys = rgb_keys
        self.low_dim_keys = low_dim_keys
        self.key_shape_map = key_shape_map

    def forward(self, obs_dict):
        batch_size = None
        features = list()
        B = obs_dict[self.rgb_keys[0]].shape[0]
        obs_dict = dict_apply(obs_dict, lambda x: x.reshape(-1, *x.shape[2:]))
        # process rgb input
        if self.share_rgb_model:
            # pass all rgb obs to rgb model
            imgs = list()
            for key in self.rgb_keys:
                img = obs_dict[key]
                if batch_size is None:
                    batch_size = img.shape[0]
                else:
                    assert batch_size == img.shape[0]
                assert img.shape[1:] == self.key_shape_map[key]
                imgs.append(img)
            # (N*B,C,H,W)
            imgs = torch.cat(imgs, dim=0)
            # (N*B,D)
            feature = self.key_model_map["rgb"](imgs)
            # (N,B,D)
            feature = feature.reshape(-1, batch_size, *feature.shape[1:])
            # (B,N,D)
            feature = torch.moveaxis(feature, 0, 1)
            # (B,N*D)
            feature = feature.reshape(batch_size, -1)
            features.append(feature)
        else:
            # run each rgb obs to independent models
            for key in self.rgb_keys:
                img = obs_dict[key]
                if batch_size is None:
                    batch_size = img.shape[0]
                else:
                    assert batch_size == img.shape[0]
                assert img.shape[1:] == self.key_shape_map[key]
                feature = self.key_model_map[key](img)
                features.append(feature)

        # process lowdim input
        for key in self.low_dim_keys:
            data = obs_dict[key]
            if batch_size is None:
                batch_size = data.shape[0]
            else:
                assert batch_size == data.shape[0]
            assert data.shape[1:] == self.key_shape_map[key], f"Expected: {self.key_shape_map[key]} but got: {data.shape[1:]} for key: {key} "
            features.append(data)

        # concatenate all features
        result = torch.cat(features, dim=-1)
        result = result.reshape(B, -1)
        return result

    @torch.no_grad()
    def output_shape(self):
        example_obs_dict = dict()
        obs_shape_meta = self.shape_meta["obs"]
        batch_size = 1
        for key, attr in obs_shape_meta.items():
            shape = list(attr["shape"])
            shape = [batch_size, 2] + shape
            this_obs = torch.zeros(shape, dtype=self.dtype, device=self.device)
            example_obs_dict[key] = this_obs
        example_output = self.forward(example_obs_dict)
        output_shape = example_output.shape[1:]
        return output_shape
