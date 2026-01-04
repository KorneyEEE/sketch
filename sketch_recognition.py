import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

# ===================== 核心配置【已改7类！】======================
DATA_GEN_PATH = "D:\\sketch_project\\data_gen"
CATEGORIES = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
BATCH_SIZE = 16
EPOCHS = 30  # 7类训练更快，缩减为30轮足够收敛
LR = 0.0001 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" 使用设备：{DEVICE} | 类别数：{len(CATEGORIES)}")

from data_loader import SketchRecDataset17, stratified_split_pytorch, IMG_SIZE
full_dataset = SketchRecDataset17(DATA_GEN_PATH, CATEGORIES, IMG_SIZE, is_train=False, augment=False)
train_dataset, test_dataset = stratified_split_pytorch(full_dataset, test_size=0.2, random_state=42)

train_dataset.dataset.is_train = True
train_dataset.dataset.augment = True
test_dataset.dataset.is_train = False
test_dataset.dataset.augment = False

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f" 训练集：{len(train_dataset)}条 | 测试集：{len(test_dataset)}条")

class SketchRecModel(nn.Module):  
    def __init__(self, num_classes):
        super(SketchRecModel, self).__init__()
        self.backbone = models.efficientnet_b0(pretrained=True)
        self.backbone.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        for param in self.backbone.parameters():
            param.requires_grad = False
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

model = SketchRecModel(len(CATEGORIES)).to(DEVICE)

global_optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

class LabelSmoothLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    def forward(self, pred, target):
        n_class = pred.size(-1)
        one_hot = torch.zeros_like(pred).scatter(1, target.view(-1, 1), 1)
        one_hot = one_hot * (1 - self.smoothing) + self.smoothing / n_class
        log_prob = nn.functional.log_softmax(pred, dim=-1)
        loss = -(one_hot * log_prob).sum(dim=-1).mean()
        return loss

criterion = LabelSmoothLoss(smoothing=0.1)
scheduler = CosineAnnealingLR(global_optimizer, T_max=EPOCHS, eta_min=1e-6)

early_stop_patience = 8
early_stop_count = 0
best_test_acc = 0.0

def train_epoch(model, loader, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    global global_optimizer

    if epoch == 15:
        print("\n解冻骨干网络，开始微调...")
        for param in model.backbone.parameters():
            param.requires_grad = True
        global global_optimizer
        global_optimizer = optim.Adam(model.parameters(), lr=LR/10, weight_decay=1e-5)

    pbar = tqdm(loader, desc="训练")
    for batch_imgs, batch_labels in pbar:
        batch_imgs = batch_imgs.to(device)
        batch_labels = batch_labels.to(device)
        
        outputs = model(batch_imgs)
        loss = criterion(outputs, batch_labels)
        
        global_optimizer.zero_grad()
        loss.backward()
        global_optimizer.step()
        
        total_loss += loss.item() * batch_imgs.size(0)
        _, preds = torch.max(outputs, 1)
        total_correct += torch.sum(preds == batch_labels.data).item()
        total_samples += batch_imgs.size(0)
        
        pbar.set_postfix({
            "loss": round(loss.item(), 4),
            "acc": round(total_correct/total_samples, 4)
        })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc

def test_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="测试")
        for batch_imgs, batch_labels in pbar:
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.to(device)
            
            outputs = model(batch_imgs)
            loss = criterion(outputs, batch_labels)
            
            total_loss += loss.item() * batch_imgs.size(0)
            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == batch_labels.data).item()
            total_samples += batch_imgs.size(0)
            
            pbar.set_postfix({
                "loss": round(loss.item(), 4),
                "acc": round(total_correct/total_samples, 4)
            })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc

print("\n" + "="*60)
print(" 开始7类草图分类训练")
print("="*60)

for epoch in range(EPOCHS):
    print(f"\n 训练轮数：{epoch+1}/{EPOCHS}")
    train_loss, train_acc = train_epoch(model, train_loader, criterion, DEVICE, epoch)
    test_loss, test_acc = test_epoch(model, test_loader, criterion, DEVICE)
    scheduler.step()

    if test_acc > best_test_acc:
        best_test_acc = test_acc
        torch.save(model.state_dict(), "sketch_rec_best.pth")
        print(f" 保存最优模型！测试准确率：{best_test_acc:.4f}")
        early_stop_count = 0
    else:
        early_stop_count += 1
        print(f" 早停计数器：{early_stop_count}/{early_stop_patience}")
    
    print(f" 训练损失：{train_loss:.4f} | 训练准确率：{train_acc:.4f}")
    print(f" 测试损失：{test_loss:.4f} | 测试准确率：{test_acc:.4f}")

    if early_stop_count >= early_stop_patience:
        print(f"\n 早停触发！最佳测试准确率：{best_test_acc:.4f}")
        break

print("\n" + "="*60)
print("7类分类训练完成！")
print(f" 最高测试准确率：{best_test_acc:.4f}")
print(f" 最优模型：sketch_rec_best.pth")
print("="*60)