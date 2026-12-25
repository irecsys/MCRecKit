"""Select recommendations by descending score and then ascending item ID."""

import torch
from recbole.evaluator.collector import Collector


def final_item_order(scores, item_ids, k, eligible=None):
    """Order eligible items by descending score and ascending ID for ties.

    Args:
        scores (torch.Tensor): Finite eligible scores of shape (users, candidates).
        item_ids (torch.Tensor): Integer global IDs with the same two-dimensional shape as the
            scores.
        k (int): Positive number of recommendations requested per user.
        eligible (torch.Tensor or None): Optional boolean matrix selecting eligible entries.
            Default is None.

    Returns:
        torch.Tensor: Integer IDs of shape (users, k) with -1 for empty slots.

    Raises:
        ValueError: Shapes, ID type, cutoff or eligible scores are invalid.
    """
    if scores.ndim != 2 or item_ids.shape != scores.shape:
        raise ValueError('ranking scores and global item IDs must be equal 2-D shapes')
    if item_ids.dtype not in (torch.int64, torch.int32) or type(k) is not int or k <= 0:
        raise ValueError('final ranking requires integer item IDs and a positive integer k')
    valid = (item_ids > 0) if eligible is None else eligible & (item_ids > 0)
    if not torch.isfinite(scores[valid]).all():
        raise ValueError('effective final ranking candidate scores must be finite')
    result = torch.full((len(scores), k), -1, dtype=torch.long, device=scores.device)
    for row in range(len(scores)):
        keep = torch.nonzero(valid[row], as_tuple=False).flatten()
        if not len(keep):
            continue
        # Preorder by ID, then stable sort actual scores, without perturbation.
        by_id = torch.argsort(item_ids[row, keep], stable=True)
        keep = keep[by_id]
        by_score = torch.argsort(scores[row, keep], descending=True, stable=True)
        chosen = keep[by_score[:k]]
        result[row, :len(chosen)] = item_ids[row, chosen]
    return result


class ProtocolCollector(Collector):
    """Collect predictions with deterministic item ordering and empty slots.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def eval_batch_collect(self, scores_tensor, interaction, positive_u, positive_i):
        """Update metric inputs for one batch using the final candidate order.

        Args:
            scores_tensor (torch.Tensor): Predictions in the layout required by the active metrics.
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            positive_u (torch.Tensor): Batch row indices for positive interactions.
            positive_i (torch.Tensor): Item indices aligned with the positive user rows.

        Returns:
            None.

        Raises:
            ValueError: Effective candidates contain nonfinite scores.
        """
        items = self.register.need('rec.items')
        topk = self.register.need('rec.topk')
        if not (items or topk):
            return super().eval_batch_collect(scores_tensor, interaction, positive_u, positive_i)
        ids = torch.arange(scores_tensor.shape[1], device=scores_tensor.device).expand_as(scores_tensor)
        # Evaluator placeholders are -inf. NaN/+inf remain errors in valid IDs.
        eligible = (ids > 0) & (scores_tensor != -float('inf'))
        order = final_item_order(scores_tensor, ids, max(self.topk), eligible)
        if items:
            self.data_struct.update_tensor('rec.items', order)
        if topk:
            positives = torch.zeros_like(scores_tensor, dtype=torch.int)
            positives[positive_u, positive_i] = 1
            hits = torch.gather(positives, 1, order.clamp(min=0))
            hits[order < 0] = 0
            self.data_struct.update_tensor('rec.topk', torch.cat((hits, positives.sum(dim=1, keepdim=True)), dim=1))
        # Preserve rec.meanrank/AUC/score collection, never replace their math.
        previous = {name: getattr(self.register, name) for name in ('rec.items', 'rec.topk') if hasattr(self.register, name)}
        try:
            for name in previous:
                setattr(self.register, name, False)
            super().eval_batch_collect(scores_tensor, interaction, positive_u, positive_i)
        finally:
            for name, value in previous.items():
                setattr(self.register, name, value)
