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

def knn_metrics(emb, labels, ks=(1, 5, 10)):
    """k-NN class agreement in the embedding space (clustering quality).

    For each image, find its k nearest neighbors by cosine similarity
    (excluding itself) and check whether they share its class.

    Args:
        emb:     (N, D) L2-normalized embedding tensor
        labels:  list of N class labels (strings)
        ks:      neighborhood sizes to report

    Returns:
        dict with, for each k:
          knn_acc@k  - majority-vote neighbor label matches the true label
          purity@k   - mean fraction of the k neighbors in the same class
        plus n and n_classes.
    """
    uniq = sorted(set(labels))
    lab2i = {l: i for i, l in enumerate(uniq)}
    y = torch.tensor([lab2i[l] for l in labels])

    sim = emb @ emb.T
    sim.fill_diagonal_(float("-inf"))      # never count an image as its own neighbor
    ranked = sim.argsort(dim=1, descending=True)

    out = {}
    for k in ks:
        nb = y[ranked[:, :k]]               # (N, k) neighbor labels
        preds = torch.mode(nb, dim=1).values
        out[f"knn_acc@{k}"] = (preds == y).float().mean().item()
        out[f"purity@{k}"] = (nb == y.unsqueeze(1)).float().mean().item()
    out["n"] = emb.shape[0]
    out["n_classes"] = len(uniq)
    return out
