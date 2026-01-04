import torch
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader
from sketch_recognition import SketchRecModel
from data_loader import SketchRecDataset17, stratified_split_pytorch, IMG_SIZE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_GEN_PATH = "D:\\sketch_project\\data_gen"
CATEGORIES = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
MODEL_PATH = "sketch_rec_best.pth"

# 加载测试集
full_dataset = SketchRecDataset17(DATA_GEN_PATH, CATEGORIES, IMG_SIZE, is_train=False, augment=False)
_, test_dataset = stratified_split_pytorch(full_dataset, test_size=0.2)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 加载模型
model = SketchRecModel(len(CATEGORIES)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# 全量评估
all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        outputs = model(imgs.to(DEVICE))
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

acc = accuracy_score(all_labels, all_preds)
report = classification_report(all_labels, all_preds, target_names=CATEGORIES, digits=4)

# 保存报告
with open("7class_recognition_report.txt", "w", encoding="utf-8") as f:
    f.write(f"7类草图识别评估报告\n整体准确率：{acc:.4f}\n\n{report}")

print("7类评估完成！")
print(f"整体准确率：{acc:.4f}")
print("已生成：7class_recognition_report.txt（交付物）")