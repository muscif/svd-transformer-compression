from abc import ABC, abstractmethod

import math
from sentence_transformers import SentenceTransformer
import tiktoken
from transformers import GPT2Model, GPT2Tokenizer
from tokenizers import Tokenizer
import torch
from torch import nn
from torchtext.data.utils import get_tokenizer


class Embedder:
    pass


class EmbedderGPT2(Embedder):
    def __init__(self, keep_tokens, freeze, device):
        keep_tokens = torch.as_tensor(list(keep_tokens), dtype=torch.long)

        self.tok = Tokenizer.from_pretrained("gpt2")
        self.tok.enable_padding(pad_id=50256, pad_token="<|endoftext|>")

        gpt2 = GPT2Model.from_pretrained("gpt2").to(device)

        self.token_embs = nn.Embedding.from_pretrained(gpt2.wte.weight[keep_tokens], freeze=freeze).to(device)
        self.position_embs = nn.Embedding.from_pretrained(gpt2.wpe.weight, freeze=freeze).to(device)

        vocab_size = gpt2.wte.weight.size(0)
        self.id_lut = torch.zeros(vocab_size, dtype=torch.long, device=device)
        self.id_lut[keep_tokens] = torch.arange(len(keep_tokens), device=device)

        self.device = device
        self.emb_size = 768

    def embed_batch(self, texts: list[str]):
        encodings = self.tok.encode_batch(texts)

        input_ids = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=self.device)
        mask = torch.tensor([e.attention_mask for e in encodings], dtype=torch.bool, device=self.device)

        remapped = self.id_lut[input_ids]
        remapped[~mask] = 0

        positions = torch.arange(remapped.size(1), device=self.device).unsqueeze(0).expand_as(remapped)
        embeddings = self.token_embs(remapped) + self.position_embs(positions)
        return embeddings, mask
    

class EmbedderGPT2Full(Embedder):
    def __init__(self, device):
        self.device = device

        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.gpt2 = GPT2Model.from_pretrained("gpt2").to(device)

        self.emb_size = 768

    @torch.no_grad()
    def embed_batch(self, texts: list[str]):
        encoded_inputs = self.tokenizer(
            texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(self.device)
        
        outputs = self.gpt2(**encoded_inputs)
        
        last_hidden_state = outputs.h[-1]
        
        attention_mask = encoded_inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(last_hidden_state * attention_mask, dim=1)
        num_tokens = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        
        return sum_embeddings / num_tokens
    

class EmbedderSentence(Embedder):
    def __init__(self, device):
        self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
        self.emb_size = self.model.get_embedding_dimension()
        self.device = device

    def embed_batch(self, texts: list[str]):
        embeddings = self.model.encode(texts, convert_to_tensor=True)

        return embeddings.clone()
    

class EmbedderSBERT(Embedder):
    def __init__(self, device, model_name="sentence-transformers/all-mpnet-base-v2"):
        from transformers import AutoTokenizer, AutoModel

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.emb_size = self.model.config.hidden_size

    @torch.no_grad()
    def embed_batch(self, texts: list[str]):
        enc = self.tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.model(**enc)

        attention_mask = enc["attention_mask"]

        token_embeddings = out[0] #First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

        res = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        return res
    
import os
class EmbedderSBERTCache:
    def __init__(self, device, model_name="sentence-transformers/all-mpnet-base-v2"):
        from transformers import AutoTokenizer, AutoModel

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        self.device = device

        self.emb_size = self.model.config.hidden_size

        # Initialize the cache dictionary

        self.cache = {}


    @torch.no_grad()
    def embed_batch(self, texts: list[str]) -> torch.Tensor:
        # 1. Identify which texts need to be computed

        uncached_texts = [text for text in texts if text not in self.cache]
        # 2. Compute embeddings for unseen texts

        if uncached_texts:
            enc = self.tok(uncached_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            out = self.model(**enc)

            attention_mask = enc["attention_mask"]
            token_embeddings = out[0]
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

            res = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


            # 3. Store new embeddings in the cache on the CPU to prevent GPU OOM

            for i, text in enumerate(uncached_texts):
                self.cache[text] = res[i].cpu()


        # 4. Reconstruct the batch in the original order and move back to the target device

        batch_embeddings = [self.cache[text].to(self.device) for text in texts]

        return torch.stack(batch_embeddings)


    def save_cache(self, filepath: str):
        """Saves the embedding cache to disk using PyTorch."""
        torch.save(self.cache, filepath)


    def load_cache(self, filepath: str):
        """Loads the embedding cache from disk if it exists."""
        if os.path.exists(filepath):
            # Load directly to CPU to avoid accidental GPU RAM spikes
            self.cache.update(torch.load(filepath, map_location='cpu'))
        else:
            print(f"Cache file {filepath} not found. Starting with an empty cache.")


class EmbedderCustom(Embedder):
    def __init__(self, keep_tokens, emb_size: int, device):
        keep_tokens = torch.as_tensor(sorted(keep_tokens), dtype=torch.long)
        self.tok = Tokenizer.from_pretrained("gpt2")
        self.tok.enable_padding(pad_id=50256, pad_token="<|endoftext|>")

        self.emb_size = emb_size

        vocab_size = len(keep_tokens)
        pad_idx = vocab_size  # dedicated slot, guaranteed unused by real tokens

        full_vocab = 50257
        self.id_lut = torch.full((full_vocab,), pad_idx, dtype=torch.long, device=device)
        self.id_lut[keep_tokens] = torch.arange(vocab_size, device=device)

        #self.token_embs = nn.Embedding(vocab_size + 1, emb_size, padding_idx=pad_idx, device=device)
        self.token_embs = nn.Embedding.from_pretrained(
            torch.empty(vocab_size + 1, emb_size).normal_(0, 0.02), freeze=True
        ).to(device)
        self.pos_embs = nn.Embedding(1024, emb_size, device=device)
        nn.init.normal_(self.token_embs.weight, mean=0, std=1)
        with torch.no_grad():
            self.token_embs.weight[pad_idx].zero_()

        self.device = device

    def embed_batch(self, texts: list[str]):
        encodings = self.tok.encode_batch(texts)
        input_ids = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=self.device)
        mask = torch.tensor([e.attention_mask for e in encodings], dtype=torch.bool, device=self.device)

        remapped = self.id_lut[input_ids]
        positions = torch.arange(input_ids.size(1), device=self.device).unsqueeze(0)
        embeddings = self.token_embs(remapped) + self.pos_embs(positions)

        return embeddings, mask
    

class EmbedderGloVe(Embedder):
    def __init__(self, emb_size: int):
        import torchtext
        self.glove = torchtext.vocab.GloVe(name="6B")
        self.tokenizer = get_tokenizer("basic_english")
        self.emb_size = emb_size
    
    def embed_batch(self, texts: list[str]):
        # Tokenize inputs
        tokenized_texts = [self.tokenizer(text) for text in texts]
        
        # Determine batch dimensions
        max_len = max((len(tokens) for tokens in tokenized_texts), default=0)
        
        # Handle edge case for entirely empty text batches
        if max_len == 0:
            max_len = 1
            
        batch_embs = []
        batch_masks = []
        
        for tokens in tokenized_texts:
            seq_len = len(tokens)
            
            # Fetch vectors. get_vecs_by_tokens handles OOV by returning zero vectors.
            if seq_len > 0:
                embs = self.glove.get_vecs_by_tokens(tokens)
            else:
                embs = torch.empty((0, self.glove.dim))
            
            # Pad sequences to max_len
            pad_len = max_len - seq_len
            if pad_len > 0:
                pad_embs = torch.zeros((pad_len, self.glove.dim))
                embs = torch.cat((embs, pad_embs), dim=0)
                
            # Create boolean mask (True for real tokens, False for padding)
            mask = torch.tensor([True] * seq_len + [False] * pad_len, dtype=torch.bool)
            
            batch_embs.append(embs)
            batch_masks.append(mask)
            
        embeddings = torch.stack(batch_embs)
        mask = torch.stack(batch_masks)
        
        return embeddings.cuda(), mask.cuda()


if __name__ == "__main__":
    emb = EmbedderGPT2()
    #res = emb.embed_batch(["ciao, come va", "yo, perché mai"])
    print(emb.token_embs.weight[[3, 40]])
