"""Embedding a unit's text, as trajectory_embedder did for the reference (`FastText.embed`: normalised text, then
the sentence vector of a pretrained fastText model such as `cc.en.300.bin`).

The model takes about 7 GB of memory, so it is loaded once per process: a batch's workers are threads and share it.
"""

import threading
from pathlib import Path

import numpy as np

from minisweagent.modules.trajectory_embedder.src.embed import FastText


class FastTextEmbedder:
    _models: dict[str, FastText] = {}
    _lock = threading.Lock()

    def __init__(self, model_path: str):
        self.model_path = str(Path(model_path).expanduser())

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self.model_path not in self._models:
                self._models[self.model_path] = FastText(self.model_path)
            return np.stack([self._models[self.model_path].embed(text) for text in texts])
