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

def zero_shot_accuracy(
    sim: torch.Tensor,
    true_indices: torch.Tensor,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """Zero-shot classification metrics from an image-to-class similarity matrix.

    Unlike ranking_metrics (which assumes one unique text per image), this
    compares each image against a fixed set of K class captions and checks
    whether the correct class is in the top-k predictions.

    Args:
        sim:           (N, K) tensor. sim[i, j] = similarity(image i, class j).
        true_indices:  (N,) tensor with the correct class index for each image.
        ks:            which top-k accuracies to compute (default: 1, 5).

    Returns:
        dict with acc@k for each k, n (images), and n_classes (K).
    """
    if sim.ndim != 2:
        raise ValueError(f"Expected a 2D (N, K) matrix, got shape {tuple(sim.shape)}")
    if sim.shape[0] != true_indices.shape[0]:
        raise ValueError("sim rows and true_indices length must match")

    ranked = sim.argsort(dim=1, descending=True)  # (N, K) class indices best-first

    result = {}
    for k in ks:
        topk = ranked[:, :k]
        correct = (topk == true_indices.unsqueeze(1)).any(dim=1)
        result[f"acc@{k}"] = correct.float().mean().item()
    result["n"] = sim.shape[0]
    result["n_classes"] = sim.shape[1]
    return result

