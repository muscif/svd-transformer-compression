from compress import compress_sbert_ffn
from config import PATH_PROCESSED
from dataset import DatasetInfo
from embed import EmbedderSBERTCache
from training import data_loader

import torch
from tqdm import tqdm


def build_embeds(dataset, threshold=None):
    embedder = EmbedderSBERTCache("cuda")
    dataset_info = DatasetInfo(dataset)

    if threshold and threshold < 1:
        compress_sbert_ffn(embedder.model, threshold)

    for split in ["train", "val", "test"]:
        loader = data_loader(dataset_info, split, 512)
        with torch.no_grad():
            for batch_texts, _ in tqdm(loader, leave=False):
                embedder.embed_batch(batch_texts)

    embedder.save_cache(PATH_PROCESSED / f"{dataset}_{threshold:.2f}.pt")


if __name__=="__main__":
    torch.set_float32_matmul_precision('high')
    for dataset in ["tweval"]:
        for threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1]:
            build_embeds(dataset, threshold)