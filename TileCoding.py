from Encoder import Encoder
import numpy as np

class TileCoding(Encoder):
    def __init__(self,num_tilings=8, tiles_per_dim=8):
        self.num_tilings = num_tilings
        self.tiles_per_dim = tiles_per_dim

        self.bounds = np.array([
            [-4.8, 4.8],  # cart position
            [-3.0, 3.0],  # cart velocity
            [-0.418, 0.418],  # pole angle
            [-3.0, 3.0]  # pole velocity
        ])

        self.num_features = num_tilings * (tiles_per_dim ** 4)

    def encode(self,state):
        features = np.zeros(self.num_features)

        normalized = (state - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])
        normalized = np.clip(normalized,0,1)

        for tiling_index in range(self.num_tilings):
            offset = tiling_index/self.num_tilings/self.tiles_per_dim

            tile_indices = np.floor((normalized + offset) * self.tiles_per_dim).astype(int)
            tile_indices = np.clip(tile_indices, 0, self.tiles_per_dim - 1)

            feature_idx = tiling_index * (self.tiles_per_dim ** 4)

            for dim in range(4):
                feature_idx += tile_indices[dim] * (self.tiles_per_dim ** dim)
            #     8 bit representation types

            features[feature_idx] = 1.0

        return features