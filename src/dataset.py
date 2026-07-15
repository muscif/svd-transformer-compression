import pandas as pd
import tiktoken
from torch.utils.data import Dataset


def process_tweval_emotion():
    print("tweval")
    BASE_URL = "hf://datasets/cardiffnlp/tweet_eval/"

    df_train = pd.read_parquet(BASE_URL + "emotion/train-00000-of-00001.parquet")
    df_val = pd.read_parquet(BASE_URL + "emotion/validation-00000-of-00001.parquet")
    df_test = pd.read_parquet(BASE_URL + "emotion/test-00000-of-00001.parquet")

    tot = len(df_train) + len(df_val) + len(df_test)
    print("train: ", len(df_train) / tot)
    print("val: ", len(df_val) / tot)
    print("test: ", len(df_test) / tot)
    print("tot: ", tot)

    print(pd.concat([df_train, df_val, df_test])["label"].value_counts(normalize=True))

    return {"train": df_train, "val": df_val, "test": df_test}


def process_sst2():
    print("sst2")
    BASE_URL = "hf://datasets/SetFit/sst2/"

    df_train = pd.read_json(BASE_URL + "train.jsonl", lines=True)[["text", "label"]]
    df_val = pd.read_json(BASE_URL + "dev.jsonl", lines=True)[["text", "label"]]
    df_test = pd.read_json(BASE_URL + "test.jsonl", lines=True)[["text", "label"]]

    return {"train": df_train, "val": df_val, "test": df_test} 


def process_sst5():
    print("sst5")
    BASE_URL = "hf://datasets/SetFit/sst5/"

    df_train = pd.read_json(BASE_URL + "train.jsonl", lines=True)[["text", "label"]]
    df_val = pd.read_json(BASE_URL + "dev.jsonl", lines=True)[["text", "label"]]
    df_test = pd.read_json(BASE_URL + "test.jsonl", lines=True)[["text", "label"]]

    tot = len(df_train) + len(df_val) + len(df_test)
    print("train: ", len(df_train) / tot)
    print("val: ", len(df_val) / tot)
    print("test: ", len(df_test) / tot)
    print("tot: ", tot)

    print(pd.concat([df_train, df_val, df_test])["label"].value_counts(normalize=True))

    return {"train": df_train, "val": df_val, "test": df_test}


def process_emotion():
    print("emotion")

    splits = {'train': 'split/train-00000-of-00001.parquet', 'validation': 'split/validation-00000-of-00001.parquet', 'test': 'split/test-00000-of-00001.parquet'}
    df_train = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["train"])
    df_val = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["validation"])
    df_test = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["test"])

    return {"train": df_train, "val": df_val, "test": df_test}


class DatasetInfo:
    def __init__(self, dataset_name):
        match dataset_name:
            case "tweval":
                process_dataset = process_tweval_emotion
            case "sst5":
                process_dataset = process_sst5
            case "sst2":
                process_dataset = process_sst2
            case "emotion":
                process_dataset = process_emotion

        self.splits = process_dataset()
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.n_classes = len(self.splits["train"]["label"].unique())

    def get_vocab(self):
        tokens = set()

        for split in self.splits.values():
            for text in split["text"]:
                tk = self.tokenizer.encode(text)
                tokens.update(tk)

        self.vocab_size = len(tokens)
            
        return tokens
    
    def get_vocab_size(self):
        if not self.vocab_size:
            self.vocab_size = len(self.get_vocab())

        return self.vocab_size
    
    def get_split(self, split):
        return self.splits[split]


class MyDataset(Dataset):
    def __init__(self, data: pd.DataFrame):
        dataset = data
        self.length = len(dataset)
        self.data = dataset["text"]
        self.target = dataset["label"]

    def __getitem__(self, index):
        return (self.data.iloc[index], self.target.iloc[index])

    def __len__(self):
        return self.length
    