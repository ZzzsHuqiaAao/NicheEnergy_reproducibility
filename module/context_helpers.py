import torch
def incoming_nonself_mean(x, edge_index):
    """Mean over incoming non-self edges; return detached (N,G) and bool (N,).

    Row 0 is sender and row 1 receiver, exactly as consumed by the base DACA.
    Tuple edge inputs preserve their distances for DACA; this target uses only
    topology. Duplicate graph edges, if supplied, count with multiplicity.
    """
    edges = edge_index[0] if isinstance(edge_index, tuple) else edge_index
    if x.ndim != 2 or not torch.is_floating_point(x):
        raise ValueError("context targets require a floating cell-by-feature tensor")
    if not torch.is_tensor(edges) or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2,E)")
    if edges.dtype not in (torch.int32, torch.int64):
        raise ValueError("edge_index must contain integer indices")
    edges = edges.to(device=x.device, dtype=torch.long)
    if edges.numel() and (torch.any(edges < 0) or torch.any(edges >= x.shape[0])):
        raise ValueError("context edge endpoint is outside the input cell range")
    with torch.no_grad():
        sender, receiver = edges
        keep = sender != receiver
        sender, receiver = sender[keep], receiver[keep]
        total = torch.zeros_like(x)
        total.index_add_(0, receiver, x.detach()[sender])
        degree = x.new_zeros(x.shape[0])
        degree.index_add_(0, receiver, x.new_ones(receiver.shape[0]))
        valid = degree > 0
        target = total / degree.clamp_min(1).unsqueeze(-1)
    return target, valid
