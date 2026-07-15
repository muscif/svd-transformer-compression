import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
from tqdm import tqdm

from config import PATH_PROCESSED
from compress import compress_sbert_ffn
from dataset import DatasetInfo
from embed import EmbedderSBERTCache
from training import data_loader


def prepare_sklearn_data(extractor, dataloader):
    X_list = []
    y_list = []
    
    with torch.no_grad(): # No need to track gradients for sklearn
        for batch_texts, batch_labels in tqdm(dataloader, leave=False):
            # Get tensor embeddings
            embeds = extractor.embed_batch(batch_texts)
            
            # Move to CPU (if on GPU) and convert to NumPy
            X_list.append(embeds.cpu().numpy())
            y_list.append(batch_labels.cpu().numpy())
            
    # Stack lists into single numpy arrays
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    
    return X, y


def main(dataset, threshold, model):
    embedder = EmbedderSBERTCache("cuda")
    #compress_sbert_ffn(embedder.model, energy_threshold=)

    dataset_info = DatasetInfo(dataset)

    print("Processing train...")
    embedder.load_cache(PATH_PROCESSED / f"{dataset}_{threshold:.2f}.pt")
    train_loader = data_loader(dataset_info, "train", 128)
    X_train, y_train = prepare_sklearn_data(embedder, train_loader)

    print("Processing test...")
    embedder.cache = {}
    test_loader = data_loader(dataset_info, "val", 128)
    X_test, y_test = prepare_sklearn_data(embedder, test_loader)

    print("Fitting...")
    model.fit(X_train, y_train)

    print("Training accuracy: ", model.score(X_train, y_train))

    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")

    return accuracy, macro_f1