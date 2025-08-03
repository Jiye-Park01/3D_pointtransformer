import torch
import torch.nn as nn


class ChamferDistance(nn.Module):
    """
    Chamfer Distance loss for point cloud reconstruction
    """
    def __init__(self, reduction='mean'):
        super(ChamferDistance, self).__init__()
        self.reduction = reduction
        
    def forward(self, pred, target):
        """
        Args:
            pred: [B, N, 3] - predicted point cloud
            target: [B, M, 3] - target point cloud
        Returns:
            chamfer_dist: scalar - chamfer distance
        """
        # Compute pairwise distances
        # pred: [B, N, 3], target: [B, M, 3]
        # dist: [B, N, M]
        dist = torch.cdist(pred, target, p=2)
        
        # Find minimum distance from pred to target
        min_dist_pred_to_target = torch.min(dist, dim=2)[0]  # [B, N]
        
        # Find minimum distance from target to pred
        min_dist_target_to_pred = torch.min(dist, dim=1)[0]  # [B, M]
        
        # Chamfer distance
        chamfer_dist = torch.mean(min_dist_pred_to_target, dim=1) + torch.mean(min_dist_target_to_pred, dim=1)  # [B]
        
        if self.reduction == 'mean':
            return torch.mean(chamfer_dist)
        elif self.reduction == 'sum':
            return torch.sum(chamfer_dist)
        else:
            return chamfer_dist


class ChamferDistanceWithHausdorff(nn.Module):
    """
    Chamfer Distance with Hausdorff distance for more robust training
    """
    def __init__(self, reduction='mean', alpha=0.1):
        super(ChamferDistanceWithHausdorff, self).__init__()
        self.reduction = reduction
        self.alpha = alpha  # Weight for Hausdorff distance
        
    def forward(self, pred, target):
        """
        Args:
            pred: [B, N, 3] - predicted point cloud
            target: [B, M, 3] - target point cloud
        Returns:
            total_loss: scalar - combined loss
        """
        # Compute pairwise distances
        dist = torch.cdist(pred, target, p=2)
        
        # Chamfer distance components
        min_dist_pred_to_target = torch.min(dist, dim=2)[0]  # [B, N]
        min_dist_target_to_pred = torch.min(dist, dim=1)[0]  # [B, M]
        
        # Chamfer distance
        chamfer_dist = torch.mean(min_dist_pred_to_target, dim=1) + torch.mean(min_dist_target_to_pred, dim=1)  # [B]
        
        # Hausdorff distance (maximum of minimum distances)
        hausdorff_dist = torch.max(min_dist_pred_to_target, dim=1)[0] + torch.max(min_dist_target_to_pred, dim=1)[0]  # [B]
        
        # Combined loss
        total_loss = chamfer_dist + self.alpha * hausdorff_dist
        
        if self.reduction == 'mean':
            return torch.mean(total_loss)
        elif self.reduction == 'sum':
            return torch.sum(total_loss)
        else:
            return total_loss


class EMDLoss(nn.Module):
    """
    Earth Mover's Distance (EMD) loss for point cloud reconstruction
    Note: This is a simplified version. Full EMD requires optimal transport.
    """
    def __init__(self, reduction='mean'):
        super(EMDLoss, self).__init__()
        self.reduction = reduction
        
    def forward(self, pred, target):
        """
        Args:
            pred: [B, N, 3] - predicted point cloud
            target: [B, M, 3] - target point cloud
        Returns:
            emd_loss: scalar - EMD loss
        """
        # Simplified EMD using Hungarian algorithm approximation
        # For simplicity, we'll use a greedy approach
        dist = torch.cdist(pred, target, p=2)
        
        # Find optimal matching using greedy approach
        matched_dist = []
        for b in range(pred.shape[0]):
            # Sort distances and take minimum for each point
            sorted_dist, _ = torch.sort(dist[b], dim=1)
            matched_dist.append(torch.mean(sorted_dist[:, 0]))
        
        emd_loss = torch.stack(matched_dist)
        
        if self.reduction == 'mean':
            return torch.mean(emd_loss)
        elif self.reduction == 'sum':
            return torch.sum(emd_loss)
        else:
            return emd_loss 