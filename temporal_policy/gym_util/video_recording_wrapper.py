import gymnasium as gym
import numpy as np
from temporal_policy.real_world.video_recorder import VideoRecorder
import cv2

class  VideoRecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            video_recoder: VideoRecorder,
            mode='rgb_array',
            file_path=None,
            steps_per_render=1,
            render_args={},
            **kwargs
        ):
        """
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.steps_per_render = steps_per_render
        self.file_path = file_path
        self.video_recoder = video_recoder
        self.render_args = render_args

        self.step_count = 0

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed)
        self.step_count = 1
        self.video_recoder.stop()
        return obs, info
    
    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        if self.file_path is not None \
            and ((self.step_count % self.steps_per_render) == 0):
            if not self.video_recoder.is_ready():
                self.video_recoder.start(self.file_path)

            frame = self.env.render().copy()

            if self.mode != "human":
                assert frame.dtype == np.uint8
                self.video_recoder.write_frame(frame)
        return result
    
    def render(self):
        if self.video_recoder.is_ready():
            self.video_recoder.stop()
        return self.file_path

    def __getattr__(self, name):
        """
        Passes any attribute calls (for methods that don't exist on this wrapper)
        down to the wrapped environment.
        """
        return getattr(self.env, name)

