import os
import numpy as np
import torch
from torch.utils.data import Dataset

DATA_GEN_PATH = "D:\\sketch_project\\data_gen"
CATEGORIES = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
CAT2ID = {cat:i for i,cat in enumerate(CATEGORIES)}
MAX_STROKE_LEN = 200

class QuickDrawSeqDataset(Dataset):
    def __init__(self, data_dir, categories, max_len=MAX_STROKE_LEN):
        self.data_dir = data_dir
        self.categories = categories
        self.max_len = max_len
        self.data = []
        self._load_data()

    def _load_data(self):
        for cat in self.categories:
            cat_id = CAT2ID[cat]
            npz_path = os.path.join(self.data_dir, f"{cat}.npz")
            if not os.path.exists(npz_path):
                continue
            data = np.load(npz_path, allow_pickle=True, encoding='latin1')
            strokes_list = data["train"] if "train" in data.files else data["test"]
            for strokes in strokes_list[:200]:
                stroke_seq = self._process_strokes(strokes)
                self.data.append((stroke_seq, cat_id))

    def _process_strokes(self, strokes):
        strokes = np.array(strokes, dtype=np.float32)
        x = strokes[:,0]
        y = strokes[:,1]
        pen = strokes[:,2]
        x = (x - x.mean()) / (x.std() + 1e-6)
        y = (y - y.mean()) / (y.std() + 1e-6)
        x = np.clip(x, -1, 1)
        y = np.clip(y, -1, 1)
        seq = np.stack([x,y,pen], axis=1)
        if len(seq) > self.max_len:
            seq = seq[:self.max_len]
        else:
            pad = np.zeros((self.max_len - len(seq), 3), dtype=np.float32)
            seq = np.vstack([seq, pad])
        return seq.astype(np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        stroke_seq, cat_id = self.data[idx]
        return torch.from_numpy(stroke_seq), torch.tensor(cat_id, dtype=torch.long)

if __name__ == "__main__":
    dataset = QuickDrawSeqDataset(DATA_GEN_PATH, CATEGORIES)
    seq, cat_id = dataset[0]
    print(f"seq shape: {seq.shape} | cat id: {cat_id}")