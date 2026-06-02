import torch

def ranking_metrics(sim: torch.Tensor, ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Compute retrieval ranking metrics from an image-text similarity matrix.

    Args:
        sim: square (N, N) tensor. sim[i, j] is the similarity between image i
            and text j. The diagonal holds the correct image-text pairs.
        ks:  which R@k values to compute (default: 1, 5, 10)

    Returns:
        dict with r@1, r@5, r@10 (or whichever ks were requested),
        mean_rank (1-indexed average rank of the correct match), and n.
    """
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {tuple(sim.shape)}")

    correct_scores = sim.diagonal().unsqueeze(1)  # (N, 1)

    # Rank = how many texts beat the correct one, + 1. Strict ">" so exact ties
    # never demote the correct match (optimistic, documented tie policy).
    higher = (sim > correct_scores).sum(dim=1)
    ranks = higher + 1  # 1-indexed

    result = {
        f"r@{k}": (ranks <= k).float().mean().item()
        for k in ks
    }
    result["mean_rank"] = ranks.float().mean().item()
    result["n"] = sim.shape[0]
    return result

