from abc import ABC, abstractmethod

class BaseCoupling(ABC):
    @abstractmethod
    def __call__(self, obs):
        pass


class LastHorizon(BaseCoupling):
    def __init__(self, action_dim):
        self.action_dim = action_dim

    def __call__(self, obs):
        batch_added = False
        if obs.ndim == 2:
            obs = obs[None, ...]  # add batch dim
            batch_added = True

        batch, n_obs, features = obs.shape

        if batch_added:
            obs = obs.squeeze(0)

        return obs
