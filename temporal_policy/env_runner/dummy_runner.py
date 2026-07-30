from temporal_policy.env_runner.base_runner import BaseRunner
from temporal_policy.policy.base_policy import BasePolicy


class DummyRunner(BaseRunner):
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)

    def run(self, policy: BasePolicy):
        return dict()

    def close(self):
        pass
