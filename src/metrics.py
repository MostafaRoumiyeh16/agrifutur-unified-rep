import torch

def ranking_metrics(sim: torch.Tensor):
    """Compute retrieval ranking metrics from an image-Modality similarity matrix.
    Args:
        sim: square (N, N) tensor. sim[i, j] is the similarity between image i
            and modality j. The diagonal holds the correct image-modality pairs.

    Returns:
        dict with r@1 (fraction ranked first), mean_rank (1-indexed average
        rank of the correct match), and n (number of pairs).
    """
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {tuple(sim.shape)}")
    
    correct_scores = sim.diagonal().unsqueeze(1) 

    higher = (sim > correct_scores).sum(dim = 1)
    ranks = higher + 1

    return {
        "r@1": (ranks == 1).float().mean().item(),
        "mean_rank": ranks.float().mean().item(),
        "n": sim.shape[0],
    }

