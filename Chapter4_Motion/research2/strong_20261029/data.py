"""Variable-size batches without dropping scored actors."""
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

FIELDS = ['hist', 'p0', 'v0', 'base', 'base_logits', 'road', 'road_valid', 'future', 'valid', 'label']


class CachedScenes(Dataset):
    def __init__(self, root, split, limit=0):
        self.root, self.split = Path(root), split
        self.ids = json.loads((self.root / 'data' / f'{split}_ids.json').read_text())
        if limit:
            self.ids = self.ids[:limit]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sid = self.ids[index]
        with np.load(self.root / 'cache' / self.split / f'{sid}.npz') as file:
            result = {k: torch.from_numpy(file[k].copy()) for k in FIELDS}
        result['id'] = sid
        return result


def collate_cached(rows):
    n = max(len(r['hist']) for r in rows)
    roads = max(r['road'].shape[1] for r in rows)
    out = {}
    for key in FIELDS:
        shape = [len(rows), n, *rows[0][key].shape[1:]]
        if key in ['road', 'road_valid']:
            shape[2] = roads
        out[key] = torch.full(shape, -1 if key == 'label' else 0, dtype=rows[0][key].dtype, device=rows[0][key].device)
        for i, row in enumerate(rows):
            slices = (i,) + tuple(slice(0, d) for d in row[key].shape)
            out[key][slices] = row[key]
    device = rows[0]['hist'].device
    out['agents'] = torch.arange(n, device=device)[None] < torch.tensor([len(r['hist']) for r in rows], device=device)[:, None]
    out['ids'] = [r['id'] for r in rows]
    return out


class RawScenes(CachedScenes):
    def __getitem__(self, index):
        from torch_geometric.data import HeteroData
        sid = self.ids[index]
        with (self.root / 'data/processed' / self.split / f'{sid}.pkl').open('rb') as f:
            return HeteroData(pickle.load(f))


def collate_raw(rows):
    from torch_geometric.data import Batch
    return Batch.from_data_list(rows)
