import zlib

import numpy as np


class SeededEmbedder:
    """Embeds each text as a random vector seeded by the salt and the text.

    Two embedders with the same salt agree, with different salts they embed into
    unrelated spaces, and ``noise`` makes a slightly different copy.
    """

    def __init__(self, salt="", dimension=64, noise=0.0):
        self.salt = salt
        self.dimension = dimension
        self.noise = noise
        self.calls = []

    def encode(self, texts, show_progress_bar=None):
        self.calls.append((list(texts), show_progress_bar))
        vectors = np.array(
            [
                np.random.default_rng(zlib.crc32((self.salt + text).encode())).normal(
                    size=self.dimension
                )
                for text in texts
            ]
        )
        if self.noise:
            vectors += np.random.default_rng(0).normal(
                scale=self.noise, size=vectors.shape
            )
        return vectors
