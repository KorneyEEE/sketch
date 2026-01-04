import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 64
CAT_NUM = 7
STROKE_DIM = 3
MAX_STROKE_LEN = 200

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat_emb = nn.Embedding(CAT_NUM, 32)
        self.lstm = nn.LSTM(STROKE_DIM + 32, 128, 1, batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(256, LATENT_DIM)
        self.fc_logvar = nn.Linear(256, LATENT_DIM)

    def forward(self, x, cat_id):
        cat_emb = self.cat_emb(cat_id).unsqueeze(1).repeat(1, MAX_STROKE_LEN, 1)
        x = torch.cat([x, cat_emb], dim=-1)
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat_emb = nn.Embedding(CAT_NUM, 32)
        self.fc = nn.Linear(LATENT_DIM + 32, 128)
        self.lstm = nn.LSTM(128, 128, 1, batch_first=True)
        self.out_coord = nn.Linear(128, 2)
        self.out_pen = nn.Linear(128, 1)

    def forward(self, z, cat_id):
        cat_emb = self.cat_emb(cat_id)
        z = torch.cat([z, cat_emb], dim=-1)
        z = self.fc(z).unsqueeze(1).repeat(1, MAX_STROKE_LEN, 1)
        out, _ = self.lstm(z)
        coord = torch.tanh(self.out_coord(out))
        pen = torch.sigmoid(self.out_pen(out))
        return torch.cat([coord, pen], dim=-1)

class CondVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, cat_id):
        mu, logvar = self.encoder(x, cat_id)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z, cat_id)
        return recon_x, mu, logvar