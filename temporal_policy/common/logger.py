import copy
import json
import numbers
import os
import queue
import threading
from abc import ABC, abstractmethod
from io import StringIO
from typing import Any, Callable, Optional, Sequence

import wandb


class BaseLogger(ABC):
    """Abstract base class for loggers."""

    @abstractmethod
    def log(self, metrics: dict, step: int):
        """Log the given metrics at the specified step."""
        pass

    def start(self):
        """Optional: Start the logger if needed."""
        pass

    def stop(self):
        """Optional: Stop the logger if needed."""
        pass


class WandbLogger(BaseLogger):
    def __init__(self, dir, cfg, **kwargs):
        self.wandb_run = wandb.init(
            dir=dir,
            config=cfg,
            **kwargs,
        )
        wandb.config.update(
            {
                "output_dir": dir,
            },
            allow_val_change=True,
        )

    def log(self, metrics, step):
        self.wandb_run.log(metrics, step=step)


class RayLogger(BaseLogger):
    def __init__(self, metric):
        self.metric = metric
        from ray import train

        self.train = train

    def log(self, metrics, step):
        if self.metric in metrics:
            self.train.report({self.metric: metrics[self.metric]})


class JsonLogger(BaseLogger):
    def __init__(
        self, path: str, filter_fn: Optional[Callable[[str, Any], bool]] = None
    ):
        if filter_fn is None:
            filter_fn = lambda k, v: isinstance(v, numbers.Number)

        # default to append mode
        self.path = path
        self.filter_fn = filter_fn
        self.file = None
        self.last_log = None

        self.read_chunk_size = 8192
        self._queue = queue.Queue()
        self._thread = None
        self._stop_signal = object()

    def _setup_and_recover(self):
        """
        Reads the last valid log and truncates any incomplete line.
        This is a one-time operation on startup.
        """
        try:
            # Open in r+b mode to allow both reading and writing/truncating
            with open(self.path, "r+b") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                if file_size == 0:
                    return  # File is new or empty

                buffer = bytearray()
                offset = 0
                last_full_line_end_pos = -1

                while True:
                    offset += self.read_chunk_size
                    seek_pos = max(0, file_size - offset)
                    f.seek(seek_pos)

                    # Prepend new chunk to buffer
                    buffer = (
                        f.read(min(self.read_chunk_size, file_size - seek_pos)) + buffer
                    )

                    # Find the last newline character in the buffer
                    end_idx = buffer.rfind(b"\n")
                    if end_idx != -1:
                        # Find the newline before that one
                        start_idx = buffer.rfind(b"\n", 0, end_idx)
                        if start_idx != -1:
                            # We found a full line
                            last_line_bytes = buffer[start_idx + 1 : end_idx]
                            self.last_log = json.loads(last_line_bytes.decode("utf-8"))

                            # Calculate the file position to truncate to
                            last_full_line_end_pos = seek_pos + end_idx + 1
                            break  # Success

                    if seek_pos == 0:
                        # Reached start of file, the whole buffer is one line
                        try:
                            self.last_log = json.loads(buffer.strip().decode("utf-8"))
                            last_full_line_end_pos = file_size
                        except json.JSONDecodeError:
                            # File contains a single corrupt line
                            last_full_line_end_pos = 0  # Truncate the whole file
                        break

                # Perform the truncation if a valid position was found
                if last_full_line_end_pos != -1:
                    f.seek(last_full_line_end_pos)
                    f.truncate()

        except FileNotFoundError:
            # File doesn't exist yet, which is fine.
            self.last_log = None

    def start(self):
        if self._thread is not None:
            return
        self._setup_and_recover()

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        with open(self.path, "a", buffering=1) as file:
            while True:
                message = self._queue.get()
                if message is self._stop_signal:
                    self._queue.task_done()
                    break
                file.write(message)
                self._queue.task_done()

    def stop(self):
        if self._thread is None:
            return
        self._queue.put(self._stop_signal)
        self._queue.join()
        self._thread.join()
        self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def log(self, data: dict, step):
        filtered_data = dict(filter(lambda x: self.filter_fn(*x), data.items()))
        # save current as last log
        self.last_log = filtered_data
        for k, v in filtered_data.items():
            if isinstance(v, numbers.Integral):
                filtered_data[k] = int(v)
            elif isinstance(v, numbers.Number):
                filtered_data[k] = float(v)
        buf = json.dumps(filtered_data)
        # ensure one line per json
        buf = buf.replace("\n", "") + "\n"
        self._queue.put(buf)

    def get_last_log(self):
        return copy.deepcopy(self.last_log)


def read_json_log(path: str, required_keys: Sequence[str] = tuple(), **kwargs):
    """
    Read json-per-line file, with potentially incomplete lines.
    kwargs passed to pd.read_json
    """
    import pandas as pd

    lines = list()
    with open(path, "r") as f:
        while True:
            # one json per line
            line = f.readline()
            if len(line) == 0:
                # EOF
                break
            elif not line.endswith("\n"):
                # incomplete line
                break
            is_relevant = False
            for k in required_keys:
                if k in line:
                    is_relevant = True
                    break
            if is_relevant:
                lines.append(line)
    if len(lines) < 1:
        return pd.DataFrame()
    json_buf = (
        f'[{",".join([line for line in (line.strip() for line in lines) if line])}]'
    )
    df = pd.read_json(StringIO(json_buf), **kwargs)
    return df


class LoggerManager:
    def __init__(self):
        self.loggers = []

    def register(self, logger: BaseLogger):
        if hasattr(logger, "start"):
            logger.start()
        self.loggers.append(logger)

    def log(self, metrics: dict, step):
        for logger in self.loggers:
            logger.log(metrics, step)

    def stop(self):
        for logger in self.loggers:
            if hasattr(logger, "stop"):
                logger.stop()

    def __del__(self):
        self.stop()
