import torch
from torch import nn


def svd_compress(W_out_in: torch.Tensor, bias: torch.Tensor, rank: int) -> nn.Sequential:
    U, S, Vh = torch.linalg.svd(W_out_in, full_matrices=False)
    out_f, in_f = W_out_in.shape

    down = nn.Linear(in_f, rank, bias=False)
    up = nn.Linear(rank, out_f, bias=bias is not None)
    down.weight.data = Vh[:rank, :].clone()
    up.weight.data = (U[:, :rank] * S[:rank]).clone()

    if bias is not None:
        up.bias.data = bias.clone()

    
    return torch.compile(nn.Sequential(down, up))


def choose_rank(W_out_in: torch.Tensor, threshold: float = 0.95) -> int:
    S = torch.linalg.svdvals(W_out_in)
    energy = torch.cumsum(S, dim=0) / S.sum()

    return int((energy >= threshold).nonzero()[0].item()) + 1


def compress_sbert_ffn(sbert_model, energy_threshold: float = 0.95):
    stats = []
    for i, block in enumerate(sbert_model.encoder.layer):
        for name, layer_attr in [("intermediate.dense", "intermediate"), ("output.dense", "output")]:
            module = getattr(block, layer_attr).dense
            W = module.weight.data
            b = module.bias.data
            out_f, in_f = W.shape

            rank = choose_rank(W, energy_threshold)
            breakeven = (out_f * in_f) / (out_f + in_f)

            dense_params = out_f * in_f + out_f          # + bias
            factored_params = rank * (in_f + out_f) + out_f  # + bias

            print(f"layer {i} {name}: {in_f} -> {out_f} (full rank {min(in_f, out_f)}) "
                  f"energy-rank {rank} "
                  f"params {dense_params} -> {factored_params} "
                  f"({factored_params/dense_params:.2%})")

            setattr(getattr(block, layer_attr), "dense", svd_compress(W, b, rank))

            stats.append({
                "layer": i, "name": name,
                "energy_rank": rank,
                "breakeven_rank": breakeven,
                "dense_params": dense_params, "factored_params": factored_params,
            })

    return stats


def compress_gpt2_ffn(gpt2_model, energy_threshold: float = 0.95):
    ranks = []
    for i, block in enumerate(gpt2_model.h):
        W_fc = block.mlp.c_fc.weight.data.t()  # Conv1D stores (in, out) -> transpose to (out, in)
        b_fc = block.mlp.c_fc.bias.data
        out_f, in_f = W_fc.shape
        rank_fc = choose_rank(W_fc, energy_threshold)
        print(f"layer {i} c_fc: {in_f} -> {out_f} (full rank {min(in_f, out_f)}) reduced to rank {rank_fc}")
        block.mlp.c_fc = svd_compress(W_fc, b_fc, rank_fc)

        W_proj = block.mlp.c_proj.weight.data.t()
        b_proj = block.mlp.c_proj.bias.data
        out_f, in_f = W_proj.shape
        rank_proj = choose_rank(W_proj, energy_threshold)
        print(f"layer {i} c_proj: {in_f} -> {out_f} (full rank {min(in_f, out_f)}) reduced to rank {rank_proj}")
        block.mlp.c_proj = svd_compress(W_proj, b_proj, rank_proj)

        ranks.append((rank_fc, rank_proj))
    
    return ranks
