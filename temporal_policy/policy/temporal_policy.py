from typing import Dict

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from temporal_policy.common.pytorch_util import dict_apply
from temporal_policy.interpolants.interpolants import InterpolantBase
from temporal_policy.model.common.normalizer import LinearNormalizer
from temporal_policy.policy.base_policy import BasePolicy


class TemporalPolicy(BasePolicy):
    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: DictConfig,
        obs_encoder: DictConfig,
        inner_model: DictConfig,
        time_distribution: DictConfig,
        interpolant: DictConfig,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        inference_sde_epsilon_coefficient: float,
        num_inference_steps=None,
        has_coupling=False,
        # parameters passed to step
        **kwargs,
    ):
        super().__init__()

        # parse shapes
        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]

        self.noise_scheduler = hydra.utils.instantiate(noise_scheduler)
        self.time_distribution = hydra.utils.instantiate(time_distribution)
        # get feature dim
        self.obs_encoder = hydra.utils.instantiate(obs_encoder)
        self.interpolant: InterpolantBase = hydra.utils.instantiate(interpolant)
        obs_feature_dim = self.obs_encoder.output_shape()[0]

        # create diffusion model
        input_dim = action_dim
        global_cond_dim = obs_feature_dim

        if hasattr(inner_model, "input_dim"):
            inner_model.input_dim = input_dim

        if hasattr(inner_model, "global_cond_dim"):
            inner_model.global_cond_dim = global_cond_dim

        self.model = hydra.utils.instantiate(inner_model)
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.has_coupling = has_coupling
        self.kwargs = kwargs
        self.inference_sde_epsilon_coefficient = inference_sde_epsilon_coefficient
        self.eta_loss_weight = 1.0

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps + 1

    # ========= inference  ============
    def conditional_sample(
        self,
        x0,
        global_cond: torch.Tensor,
        generator=None,
        collector=None,
        infill_overlap=False,
        # keyword arguments to scheduler.step
        **kwargs,
    ):
        # get batch size
        B = global_cond.shape[0]

        trajectory = x0.clone()
        if infill_overlap:
            first = trajectory[:, :self.n_obs_steps, :]
            last = trajectory[:, -self.n_obs_steps:, :]

        if collector:
            collector.add(torch.zeros_like(trajectory), trajectory, torch.tensor(0))

        times = self.noise_scheduler.get_sigmas(self.num_inference_steps).flip(
            dims=[0]
        )  # reverse so time starts at 0.
        for t_idx in range(self.num_inference_steps - 1):
            t_curr = times[t_idx]
            t_batch = t_curr * torch.ones(B, device=self.device)

            b_t = self.model(trajectory, t_batch, x0, global_cond=global_cond)

            g_t = self.inference_sde_epsilon_coefficient * (1.0 - t_curr)
            score = self.interpolant.compute_score(b_t, trajectory, x0, t_curr)
            b_t = self.interpolant.compute_updated_drift(b_t, score, g_t, t_curr)

            dt = times[t_idx + 1] - t_curr
            mu = trajectory + b_t * dt
            trajectory = mu + g_t * torch.randn_like(mu) * dt.sqrt()
            t_next = times[t_idx + 1]

            # something to test on real robot
            if infill_overlap:
                trajectory[:, :2, :] = (1 - t_next) * first + t_next * last

            if collector:
                collector.add(b_t, trajectory, t_curr)

        return trajectory

    def predict_action(
        self, obs_dict: Dict[str, torch.Tensor], collector=None, infill_overlap=False,
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """

        # normalize input
        nbatch = self.normalizer.normalize(obs_dict)
        nobs = nbatch["obs"]
        if isinstance(nobs, dict):
            value = next(iter(nobs.values()))
        else:
            value = nobs
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device

        dtype = self.dtype
        if self.has_coupling:
            x0 = nbatch["action_0"]
        else:
            x0 = torch.randn(
                size=(B, T, Da),
                dtype=dtype,
                device=device,
            )

        # handle different ways of passing observation
        # condition through global feature
        this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...])
        global_cond = self.obs_encoder(this_nobs)

        # run sampling
        nsample = self.conditional_sample(
            global_cond=global_cond,
            x0=x0,
            collector=collector,
            infill_overlap=infill_overlap,
            **self.kwargs,
        )

        # unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        # get action
        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        result = {"action": action, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):

        nbatch = self.normalizer.normalize(batch)
        nobs = nbatch["obs"]
        nactions = nbatch["action"]
        batch_size = nactions.shape[0]

        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...])
        global_cond = self.obs_encoder(this_nobs)

        z_t = torch.randn_like(nactions)
        t = self.time_distribution.sample(batch_size)

        if self.has_coupling:
            x_0 = nbatch["action_0"]
        else:
            x_0 = torch.randn_like(nactions)

        t = t[:, None, None].expand(nactions.shape)

        gamma_t = self.interpolant.gamma(t)
        gamma_t_dot = self.interpolant.gamma_dot(t)

        x_1 = nactions

        x_t = self.interpolant.it(x_0, x_1, t)
        x_t = x_t + gamma_t * z_t

        b_t = self.model(
            x_t,
            t[:, 0, 0],
            x_0,
            global_cond=global_cond,
        )
        it_dot = self.interpolant.it_dot(x_0, x_1, t)

        loss_dict = {}
        loss_drift = F.mse_loss(b_t, it_dot + gamma_t_dot * z_t)

        predicted_accels = b_t[:, 1:] - b_t[:, :-1]
        loss_accel_reg = F.mse_loss(
            predicted_accels, torch.zeros_like(predicted_accels)
        )
        loss_vel_reg = F.mse_loss(b_t, torch.zeros_like(b_t))

        x1_hat = (1 - t) * b_t + x_t
        loss_x1 = F.mse_loss(x1_hat, x_1)

        nosie_hat = (x_t - x_0 - (b_t * t)) / self.interpolant.sde_epsilon_coefficient
        loss_noise = F.mse_loss(nosie_hat, torch.sqrt(t) * z_t)

        loss_vel = F.mse_loss(x1_hat - x_0, it_dot)

        loss_dict.update(
            {
                "loss": loss_drift,
                "x1_loss": loss_x1,
                "vel_loss": loss_vel,
                "noise_loss": loss_noise,
                "accel_penalty_loss": loss_accel_reg,
                "vel_penalty_loss": loss_vel_reg,
            }
        )

        return loss_dict
