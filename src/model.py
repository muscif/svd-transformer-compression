import torch
from torch import nn
import torch.nn.functional as F

from embed import Embedder


class Model(nn.Module):
    def __init__(self, embedder: Embedder, n_classes: int, emb_size: int, hidden_dim: int):
        super().__init__()
        self.embedder = embedder

        self.attn = nn.MultiheadAttention(
            embed_dim=emb_size, num_heads=1, batch_first=True, dropout=0.2
        )
        self.seq = nn.Sequential(
            nn.Linear(emb_size, hidden_dim),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(0.2),
            nn.ReLU(),
        )
        self.layer_norm = nn.LayerNorm(emb_size)
        self.classify = nn.Linear(hidden_dim, n_classes)

    def forward(self, batch: tuple[str]):
        embeds, mask = self.embedder.embed_batch(batch)
        key_padding_mask = ~mask

        embeds = self.layer_norm(embeds)

        attended, _ = self.attn(embeds, embeds, embeds, key_padding_mask=key_padding_mask)
        attended = attended + embeds

        mask_f = mask.unsqueeze(-1).float()
        pooled = (attended * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)

        out = self.seq(pooled)
        out = self.classify(out)

        return F.log_softmax(out, dim=1)
    

class ModelSimple(nn.Module):
    def __init__(self, embedder: Embedder, n_classes: int, emb_size: int, hiddem_dim: int):
        super().__init__()
        self.embedder = embedder

        self.classify = nn.Linear(emb_size, n_classes)

    def forward(self, batch: tuple[str]):
        embeds = self.embedder.embed_batch(batch)
        
        out = self.classify(embeds)
        
        return F.log_softmax(out, dim=1)
    

class ModelDeep(nn.Module):
    def __init__(self, embedder: Embedder, n_classes: int, emb_size: int, hiddem_dim: int):
        super().__init__()
        self.embedder = embedder

        self.classify = nn.Sequential(
            nn.Linear(emb_size, 256),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, batch: tuple[str]):
        embeds = self.embedder.embed_batch(batch)
        
        out = self.classify(embeds)
        
        return F.log_softmax(out, dim=1)


class ModelTransformer(nn.Module):
    def __init__(self, embedder: Embedder, n_classes: int, emb_size: int, hiddem_dim: int):
        super().__init__()
        self.embedder = embedder
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=emb_size,
            nhead=4,
            dim_feedforward=hiddem_dim,
            batch_first=True,
            norm_first=True,
            dropout=0.5
        )
        self.transformer = nn.TransformerEncoder(
            transformer_layer,
            1,
            nn.LayerNorm(emb_size),
        )
        self.score = nn.Linear(emb_size, 1)
        self.dropout = nn.Dropout(0.5)
        self.classify = nn.Linear(emb_size, n_classes)

    def forward(self, batch: tuple[str]):
        embeds, mask = self.embedder.embed_batch(batch)

        out = self.transformer(embeds, src_key_padding_mask=~mask)

        mask_f = mask.unsqueeze(-1).float()
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)

        drop = self.dropout(pooled)
        res = self.classify(drop)
        return F.log_softmax(res, dim=1)
