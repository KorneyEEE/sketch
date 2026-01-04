import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from B_dataset import QuickDrawSeqDataset, DATA_GEN_PATH, CATEGORIES
from B_model import CondVAE

DEVICE = torch.device("cpu")
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
SAVE_PATH = "sketch_gen_best.pth"

dataset = QuickDrawSeqDataset(DATA_GEN_PATH, CATEGORIES)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = CondVAE().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)

def loss_fn(recon_x, x):
    coord_loss = F.mse_loss(recon_x[:, :, :2], x[:, :, :2], reduction='sum')
    pen_loss = F.binary_cross_entropy(recon_x[:, :, 2], x[:, :, 2], reduction='sum')
    return coord_loss + pen_loss

min_loss = float('inf')
print(f"start training | device: {DEVICE} | epochs: {EPOCHS}")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader)
    for seq, cat_id in pbar:
        seq, cat_id = seq.to(DEVICE), cat_id.to(DEVICE)
        recon_seq, _, _ = model(seq, cat_id)
        loss = loss_fn(recon_seq, seq)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({"loss": round(loss.item()/BATCH_SIZE,4)})
    
    avg_loss = total_loss / len(dataset)
    print(f"epoch {epoch+1}/{EPOCHS} | avg loss: {avg_loss:.4f}")
    if avg_loss < min_loss:
        min_loss = avg_loss
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"save best model | loss: {min_loss:.4f}")

print(f"training done | best model saved to {SAVE_PATH}")