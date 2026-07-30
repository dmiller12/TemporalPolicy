from abc import ABC, abstractmethod

import torch


class InterpolantBase(ABC):
    @abstractmethod
    def it(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor):
        pass

    @abstractmethod
    def it_dot(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor):
        pass

    @abstractmethod
    def gamma(self, t):
        pass

    @abstractmethod
    def gamma_dot(self, t):
        pass

    def compute_score(
        self, b_s: torch.Tensor, x: torch.Tensor, x0: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        numerical_stability_eps = 1e-8

        alpha_t = self._alpha(t)
        alpha_dot_t = self._alpha_dot(t)
        beta_t = self._beta(t)
        beta_dot_t = self._beta_dot(t)
        sigma_t = self.sigma(t)
        sigma_dot_t = self.sigma_dot(t)

        As_denominator = (
            t * sigma_t * (beta_dot_t * sigma_t - beta_t * sigma_dot_t)
            + numerical_stability_eps
        )
        As = 1 / As_denominator

        cs = beta_dot_t * x + (beta_t * alpha_dot_t - beta_dot_t * alpha_t) * x0

        score = As * (beta_t * b_s - cs)

        return score

    def compute_updated_drift(self, b_t, score, new_noise, t):
        sigma_t = self.sigma(t)
        drift_new = b_t + 0.5 * (new_noise**2 - sigma_t**2) * score
        return drift_new


class LinearForecastInterpolant(InterpolantBase):
    def __init__(self, sde_epsilon_coefficient):
        self.sde_epsilon_coefficient = sde_epsilon_coefficient

    def _alpha(self, t):
        return 1 - t

    def _alpha_dot(self, t):
        return -1

    def _beta(self, t):
        return t

    def _beta_dot(self, t):
        return 1

    def sigma(self, t):
        return self.sde_epsilon_coefficient * (1.0 - t)

    def sigma_dot(self, t):
        return -self.sde_epsilon_coefficient

    def it(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor):
        mu_t = self._alpha(t) * x_0 + self._beta(t) * x_1
        x_t = mu_t
        return x_t

    def it_dot(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor):
        return self._alpha_dot(t) * x_0 + self._beta_dot(t) * x_1

    def gamma(self, t):
        return torch.sqrt(t) * self.sigma(t)

    def gamma_dot(self, t):
        return self.sigma_dot(t) * torch.sqrt(t)
