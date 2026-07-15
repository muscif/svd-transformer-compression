import torch
import numpy as np
import random

from config import PATH_PROCESSED
from model import Model, ModelTransformer, ModelSimple, ModelDeep
from training import loop
from embed import EmbedderCustom, EmbedderGPT2, EmbedderGloVe, EmbedderGPT2Full, EmbedderSentence, EmbedderSBERTCache
from dataset import DatasetInfo
from compress import compress_sbert_ffn

if __name__ == "__main__":
    device = "cuda"

    dataset_info = DatasetInfo("tweval")
    vocab = dataset_info.get_vocab()

    #embedder = EmbedderGPT2Full(device)
    #embedder = EmbedderSentence(device)
    #embedder = EmbedderGloVe(300)