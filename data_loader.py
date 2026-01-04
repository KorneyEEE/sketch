import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import random

# ===================== 核心配置【已改7类！】======================
DATA_GEN_PATH = "D:\\sketch_project\\data_gen"
# 选定7类：辨识度高、训练快、适配后续生成任务
CATEGORIES_GEN = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
MAX_STROKE_LEN = 200
IMG_SIZE = 64
MAX_SAMPLES_PER_CAT = 200  # 每类200条，总1400条，训练速度翻倍

# ===================== 类内增强升级 ======================
def sketch_augment_v2(img):
    dx = random.randint(-1, 1)
    dy = random.randint(-1, 1)
    img = np.roll(img, dx, axis=1)
    img = np.roll(img, dy, axis=0)
    if random.random() > 0.5:
        img = Image.fromarray(img).rotate(random.randint(-3, 3), fillcolor=0)
        img = np.array(img)
    img = img.astype(np.float32)
    img = (img - img.mean()) / (img.std() + 1e-5) * 10 + 127
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img

# ===================== 笔画转图像 ======================
def stroke2img(stroke_data, img_size=64, augment=False):
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    try:
        flat_data = stroke_data.flatten()[:img_size*img_size*3]
        if np.max(flat_data) != 0:
            flat_data = flat_data / np.max(flat_data)
        
        x_list = (flat_data[::3] * (img_size-1)).astype(np.int32)
        y_list = (flat_data[1::3] * (img_size-1)).astype(np.int32)
        pen_list = flat_data[2::3]
        
        for x, y, pen in zip(x_list, y_list, pen_list):
            if pen > 0.5:
                x = np.clip(x, 0, img_size-1)
                y = np.clip(y, 0, img_size-1)
                img[y, x] = 255
        if augment:
            img = sketch_augment_v2(img)
    except Exception as e:
        print(f"渲染异常：{e}")
        pass
    return Image.fromarray(img, mode="L")

# ===================== 7类专用Dataset ======================
class SketchRecDataset17(Dataset):
    def __init__(self, data_dir, categories, img_size=64, is_train=True, augment=True):
        self.data_dir = data_dir
        self.categories = categories
        self.img_size = img_size
        self.is_train = is_train
        self.augment = augment
        self.cat2idx = {cat: i for i, cat in enumerate(categories)}
        self.data = []
        self.labels = []
        self._load_npz_data()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])

    def _load_npz_data(self):
        for label, cat in enumerate(tqdm(self.categories, desc="加载7类数据")):
            npz_path = os.path.join(self.data_dir, f"{cat}.npz")
            if not os.path.exists(npz_path):
                print(f"跳过：{npz_path}")
                continue
            
            npz_data = np.load(npz_path, allow_pickle=True, encoding='latin1')
            sketches = npz_data["train"] if "train" in npz_data.files else npz_data["test"]
            sampled_sketches = sketches[:MAX_SAMPLES_PER_CAT]
            
            print(f"类别「{cat}」：采样{len(sampled_sketches)}条")
            for stroke_data in sampled_sketches:
                self.data.append(stroke_data)
                self.labels.append(label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        stroke_data = self.data[idx]
        img = stroke2img(stroke_data, self.img_size, augment=self.augment and self.is_train)
        img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label

# ===================== 纯PyTorch分层拆分 ======================
def stratified_split_pytorch(dataset, test_size=0.2, random_state=42):
    label_to_indices = {}
    for idx, label in enumerate(dataset.labels):
        if label not in label_to_indices:
            label_to_indices[label] = []
        label_to_indices[label].append(idx)
    
    random.seed(random_state)
    np.random.seed(random_state)
    
    train_indices = []
    test_indices = []
    for label, indices in label_to_indices.items():
        np.random.shuffle(indices)
        split_idx = int(len(indices) * (1 - test_size))
        train_indices.extend(indices[:split_idx])
        test_indices.extend(indices[split_idx:])
    
    np.random.shuffle(train_indices)
    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)
    return train_dataset, test_dataset

# ===================== 验证加载 ======================
if __name__ == "__main__":
    try:
        full_dataset = SketchRecDataset17(DATA_GEN_PATH, CATEGORIES_GEN, IMG_SIZE, is_train=False)
        print(f"7类数据加载成功，总样本数：{len(full_dataset)}")
        train_dataset, test_dataset = stratified_split_pytorch(full_dataset)
        print(f"分层拆分完成：训练集{len(train_dataset)}条 | 测试集{len(test_dataset)}条")
    except Exception as e:
        print(f"加载失败：{str(e)}")