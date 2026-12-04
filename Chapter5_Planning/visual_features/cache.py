"""Load frozen features in exactly the same group order as an existing split."""
import json

import numpy as np


class VisualFeatureCache:
    def __init__(self, directory):
        meta = json.loads((directory / 'feature_schema.json').read_text())
        if meta['format_version'] != 1:
            raise ValueError(f"Unsupported feature cache format: {meta['format_version']}")
        self.candidate_names = tuple(meta['candidate_names'])
        with np.load(directory / 'feature_cache.npz', allow_pickle=False) as cache:
            obs = cache['observation_ids']
            groups = cache['group_ids']
            index = cache['observation_index']
            self.features = {key: cache[key] for key in meta['tensors']}
        if len(set(groups)) != len(groups) or len(set(obs)) != len(obs):
            raise ValueError('Feature identifiers are not unique')
        if index.shape != groups.shape or index.dtype.kind not in 'iu' or (index < 0).any() or (index >= len(obs)).any():
            raise ValueError('Feature observation indices are invalid')
        if set(index) != set(range(len(obs))):
            raise ValueError('An observation has no corresponding group')
        for key, array in self.features.items():
            spec = meta['tensors'][key]
            if array.shape != (len(obs), *spec['shape']) or str(array.dtype) != spec['dtype']:
                raise ValueError(f'Feature shape or dtype mismatch: {key}')
        self.observation_ids = obs
        self.group_ids = tuple(groups)
        self.group_index = dict(zip(groups, index))

    def batch(self, groups, keys=('vision', 'world_candidates')):
        """Return float32 arrays for the requested groups. Outcomes are absent."""
        indices = [self.group_index[group] for group in groups]
        return {key: self.features[key][indices].astype(np.float32, copy=False) for key in keys}
