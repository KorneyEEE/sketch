import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEVICE = torch.device("cpu")
GEN_MODEL_PATH = "sketch_gen_best.pth"
CATEGORIES = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
CAT2ID = {cat:i for i,cat in enumerate(CATEGORIES)}
LATENT_DIM=64
MAX_STROKE_LEN=200
IMG_SIZE=224

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat_emb = nn.Embedding(7,32)
        self.fc = nn.Linear(64+32,128)
        self.lstm = nn.LSTM(128,128,1,batch_first=True)
        self.out_coord = nn.Linear(128,2)
        self.out_pen = nn.Linear(128,1)
    def forward(self,z,cat_id):
        cat_emb = self.cat_emb(cat_id)
        z = torch.cat([z,cat_emb],dim=-1)
        z = self.fc(z).unsqueeze(1).repeat(1,MAX_STROKE_LEN,1)
        out,_ = self.lstm(z)
        coord = torch.tanh(self.out_coord(out))
        pen = torch.sigmoid(self.out_pen(out))
        return torch.cat([coord,pen],dim=-1)

class CondVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Decoder()
    def forward(self,z,cat_id):
        return self.decoder(z,cat_id)

gen_model = CondVAE().to(DEVICE)
gen_model.load_state_dict(torch.load(GEN_MODEL_PATH,map_location=DEVICE),strict=False)
gen_model.eval()

def seq2img(stroke_seq):
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    x = (stroke_seq[:,0] + 1) * (IMG_SIZE - 1) / 2
    y = (stroke_seq[:,1] + 1) * (IMG_SIZE - 1) / 2
    pen = stroke_seq[:,2] >= 0.2
    prev_x, prev_y = None, None
    for xi, yi, pi in zip(x, y, pen):
        xi = np.clip(int(round(xi)), 0, IMG_SIZE-1)
        yi = np.clip(int(round(yi)), 0, IMG_SIZE-1)
        if pi:
            img[yi, xi] = 255
            if prev_x is not None and prev_y is not None:
                dx = abs(xi - prev_x)
                dy = abs(yi - prev_y)
                step = max(dx, dy)
                for s in range(step + 1):
                    nx = prev_x + (xi - prev_x) * s // step
                    ny = prev_y + (yi - prev_y) * s // step
                    img[ny, nx] = 255
            prev_x, prev_y = xi, yi
        else:
            prev_x, prev_y = None, None
    return Image.fromarray(img, mode='L')

def generate_sketch(target_cat):
    cat_id = torch.tensor([CAT2ID[target_cat]]).to(DEVICE)
    z = torch.randn(1, LATENT_DIM).to(DEVICE)
    with torch.no_grad():
        gen_seq = gen_model(z, cat_id).squeeze(0).cpu().numpy()
    img = seq2img(gen_seq)
    return img

if __name__ == "__main__":
    for cat in CATEGORIES:
        sketch_img = generate_sketch(cat)
        sketch_img.save(f"gen_{cat}.png")
        print(f"generated: gen_{cat}.png (黑底白线条)")
    print("\nall sketch generated done!")