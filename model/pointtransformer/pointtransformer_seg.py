import torch
import torch.nn as nn
import math

from lib.pointops.functions import pointops


class PointTransformerLayer(nn.Module):
    def __init__(self, in_planes, out_planes, share_planes=8, nsample=16):
        super().__init__()
        self.mid_planes = mid_planes = out_planes // 1
        self.out_planes = out_planes
        self.share_planes = share_planes
        self.nsample = nsample
        self.linear_q = nn.Linear(in_planes, mid_planes)
        self.linear_k = nn.Linear(in_planes, mid_planes)
        self.linear_v = nn.Linear(in_planes, out_planes)
        self.linear_p = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.ReLU(inplace=True), nn.Linear(3, out_planes))
        self.linear_w = nn.Sequential(nn.BatchNorm1d(mid_planes), nn.ReLU(inplace=True),
                                    nn.Linear(mid_planes, mid_planes // share_planes),
                                    nn.BatchNorm1d(mid_planes // share_planes), nn.ReLU(inplace=True),
                                    nn.Linear(out_planes // share_planes, out_planes // share_planes))
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, pxo) -> torch.Tensor:
        p, x, o = pxo  # (n, 3), (n, c), (b)
        x_q, x_k, x_v = self.linear_q(x), self.linear_k(x), self.linear_v(x)  # (n, c)
        x_k = pointops.queryandgroup(self.nsample, p, p, x_k, None, o, o, use_xyz=True)  # (n, nsample, 3+c)
        x_v = pointops.queryandgroup(self.nsample, p, p, x_v, None, o, o, use_xyz=False)  # (n, nsample, c)
        p_r, x_k = x_k[:, :, 0:3], x_k[:, :, 3:]
        for i, layer in enumerate(self.linear_p): p_r = layer(p_r.transpose(1, 2).contiguous()).transpose(1, 2).contiguous() if i == 1 else layer(p_r)    # (n, nsample, c)
        w = x_k - x_q.unsqueeze(1) + p_r.view(p_r.shape[0], p_r.shape[1], self.out_planes // self.mid_planes, self.mid_planes).sum(2)  # (n, nsample, c)
        for i, layer in enumerate(self.linear_w): w = layer(w.transpose(1, 2).contiguous()).transpose(1, 2).contiguous() if i % 3 == 0 else layer(w)
        w = self.softmax(w)  # (n, nsample, c)
        n, nsample, c = x_v.shape; s = self.share_planes
        x = ((x_v + p_r).view(n, nsample, s, c // s) * w.unsqueeze(2)).sum(1).view(n, c)
        return x


class TransitionDown(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, nsample=16):
        super().__init__()
        self.stride, self.nsample = stride, nsample
        if stride != 1:
            self.linear = nn.Linear(3+in_planes, out_planes, bias=False)
            self.pool = nn.MaxPool1d(nsample)
        else:
            self.linear = nn.Linear(in_planes, out_planes, bias=False)
        self.bn = nn.BatchNorm1d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, pxo):
        p, x, o = pxo  # (n, 3), (n, c), (b)
        if self.stride != 1:
            n_o, count = [o[0].item() // self.stride], o[0].item() // self.stride
            for i in range(1, o.shape[0]):
                count += (o[i].item() - o[i-1].item()) // self.stride
                n_o.append(count)
            n_o = torch.cuda.IntTensor(n_o)
            idx = pointops.furthestsampling(p, o, n_o)  # (m)
            n_p = p[idx.long(), :]  # (m, 3)
            x = pointops.queryandgroup(self.nsample, p, n_p, x, None, o, n_o, use_xyz=True)  # (m, 3+c, nsample)
            x = self.relu(self.bn(self.linear(x).transpose(1, 2).contiguous()))  # (m, c, nsample)
            x = self.pool(x).squeeze(-1)  # (m, c)
            p, o = n_p, n_o
        else:
            x = self.relu(self.bn(self.linear(x)))  # (n, c)
        return [p, x, o]


class TransitionUp(nn.Module):
    def __init__(self, in_planes, out_planes=None):
        super().__init__()
        if out_planes is None:
            self.linear1 = nn.Sequential(nn.Linear(2*in_planes, in_planes), nn.BatchNorm1d(in_planes), nn.ReLU(inplace=True))
            self.linear2 = nn.Sequential(nn.Linear(in_planes, in_planes), nn.ReLU(inplace=True))
        else:
            self.linear1 = nn.Sequential(nn.Linear(out_planes, out_planes), nn.BatchNorm1d(out_planes), nn.ReLU(inplace=True))
            self.linear2 = nn.Sequential(nn.Linear(in_planes, out_planes), nn.BatchNorm1d(out_planes), nn.ReLU(inplace=True))
        
    def forward(self, pxo1, pxo2=None):
        if pxo2 is None:
            _, x, o = pxo1  # (n, 3), (n, c), (b)
            x_tmp = []
            for i in range(o.shape[0]):
                if i == 0:
                    s_i, e_i, cnt = 0, o[0], o[0]
                else:
                    s_i, e_i, cnt = o[i-1], o[i], o[i] - o[i-1]
                x_b = x[s_i:e_i, :]
                x_b = torch.cat((x_b, self.linear2(x_b.sum(0, True) / cnt).repeat(cnt, 1)), 1)
                x_tmp.append(x_b)
            x = torch.cat(x_tmp, 0)
            x = self.linear1(x)
        else:
            p1, x1, o1 = pxo1; p2, x2, o2 = pxo2
            x = self.linear1(x1) + pointops.interpolation(p2, p1, self.linear2(x2), o2, o1)
        return x


def generate_2d_grid(num_points, device='cuda'):
    """
    Generate 2D grid for FoldingNet decoder
    Args:
        num_points: number of points to generate
        device: device to create tensor on
    Returns:
        grid: [num_points, 2] 2D grid coordinates
    """
    # Create a square grid and sample points from it
    grid_size = int(math.sqrt(num_points))
    actual_points = grid_size * grid_size
    
    # Create 2D grid coordinates in range [-1, 1]
    x = torch.linspace(-1, 1, grid_size, device=device)
    y = torch.linspace(-1, 1, grid_size, device=device)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    grid = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)  # [grid_size^2, 2]
    
    # If we need more points, randomly sample additional points
    if actual_points < num_points:
        extra_points = num_points - actual_points
        extra_grid = torch.rand(extra_points, 2, device=device) * 2 - 1  # Random points in [-1, 1]
        grid = torch.cat([grid, extra_grid], dim=0)
    
    return grid


class FoldingLayer(nn.Module):
    """
    Folding layer for point cloud reconstruction
    """
    def __init__(self, input_dim, hidden_dim, output_dim=3):
        super(FoldingLayer, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class FoldingNetDecoder(nn.Module):
    """
    FoldingNet style decoder for point cloud reconstruction
    """
    def __init__(self, latent_dim, num_points=2048, hidden_dim=512):
        super(FoldingNetDecoder, self).__init__()
        self.num_points = num_points
        self.latent_dim = latent_dim
        
        # First folding layer: 2D grid + latent -> 3D points
        self.folding1 = FoldingLayer(2 + latent_dim, hidden_dim, 3)
        
        # Second folding layer: 3D points + latent -> refined 3D points
        self.folding2 = FoldingLayer(3 + latent_dim, hidden_dim, 3)
        
    def forward(self, latent):
        """
        Args:
            latent: [B, latent_dim] global latent features
        Returns:
            reconstructed_points: [B, num_points, 3] reconstructed point cloud
        """
        batch_size = latent.shape[0]
        device = latent.device
        
        # Generate 2D grid
        grid = generate_2d_grid(self.num_points, device)  # [num_points, 2]
        grid = grid.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, num_points, 2]
        
        # Expand latent to match grid size
        latent_expanded = latent.unsqueeze(1).repeat(1, self.num_points, 1)  # [B, num_points, latent_dim]
        
        # First folding: grid + latent -> 3D points
        fold_input1 = torch.cat([grid, latent_expanded], dim=-1)  # [B, num_points, 2+latent_dim]
        points1 = self.folding1(fold_input1)  # [B, num_points, 3]
        
        # Second folding: 3D points + latent -> refined 3D points
        fold_input2 = torch.cat([points1, latent_expanded], dim=-1)  # [B, num_points, 3+latent_dim]
        reconstructed_points = self.folding2(fold_input2)  # [B, num_points, 3]
        
        return reconstructed_points


class PointTransformerBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, share_planes=8, nsample=16):
        super(PointTransformerBlock, self).__init__()
        self.linear1 = nn.Linear(in_planes, planes, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.transformer2 = PointTransformerLayer(planes, planes, share_planes, nsample)
        self.bn2 = nn.BatchNorm1d(planes)
        self.linear3 = nn.Linear(planes, planes * self.expansion, bias=False)
        self.bn3 = nn.BatchNorm1d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, pxo):
        p, x, o = pxo  # (n, 3), (n, c), (b)
        identity = x
        x = self.relu(self.bn1(self.linear1(x)))
        x = self.relu(self.bn2(self.transformer2([p, x, o])))
        x = self.bn3(self.linear3(x))
        x += identity
        x = self.relu(x)
        return [p, x, o]


    
    # point cloud 점 개수 동일할 때 forward
    # def forward(self, pxo):
    #     p, x, o = pxo  # (n, 3), (n, c), (b)
    #     identity = x
    #     x = self.relu(self.bn1(self.linear1(x)))
    #     x = self.relu(self.bn2(self.transformer2([p, x, o])))
    #     x = self.bn3(self.linear3(x))
    #     x += identity
    #     x = self.relu(x)
    #     return [p, x, o]


class PointTransformerSeg(nn.Module):
    def __init__(self, block, blocks, c=6, k=13, num_points=2048, use_decoder=True):
        super().__init__()
        self.c = c
        self.in_planes, planes = c, [32, 64, 128, 256, 512]
        fpn_planes, fpnhead_planes, share_planes = 128, 64, 8
        stride, nsample = [1, 4, 4, 4, 4], [8, 16, 16, 16, 16]
        self.enc1 = self._make_enc(block, planes[0], blocks[0], share_planes, stride=stride[0], nsample=nsample[0])  # N/1
        self.enc2 = self._make_enc(block, planes[1], blocks[1], share_planes, stride=stride[1], nsample=nsample[1])  # N/4
        self.enc3 = self._make_enc(block, planes[2], blocks[2], share_planes, stride=stride[2], nsample=nsample[2])  # N/16
        self.enc4 = self._make_enc(block, planes[3], blocks[3], share_planes, stride=stride[3], nsample=nsample[3])  # N/64
        self.enc5 = self._make_enc(block, planes[4], blocks[4], share_planes, stride=stride[4], nsample=nsample[4])  # N/256
        self.dec5 = self._make_dec(block, planes[4], 2, share_planes, nsample=nsample[4], is_head=True)  # transform p5
        self.dec4 = self._make_dec(block, planes[3], 2, share_planes, nsample=nsample[3])  # fusion p5 and p4
        self.dec3 = self._make_dec(block, planes[2], 2, share_planes, nsample=nsample[2])  # fusion p4 and p3
        self.dec2 = self._make_dec(block, planes[1], 2, share_planes, nsample=nsample[1])  # fusion p3 and p2
        self.dec1 = self._make_dec(block, planes[0], 2, share_planes, nsample=nsample[0])  # fusion p2 and p1
        # self.cls = nn.Sequential(nn.Linear(planes[0], planes[0]), nn.BatchNorm1d(planes[0]), nn.ReLU(inplace=True), nn.Linear(planes[0], k))  # Removed classification head
        
        # FoldingNet decoder for point cloud reconstruction
        self.use_decoder = use_decoder
        if use_decoder:
            # Global feature extraction from encoder output
            self.global_pool = nn.AdaptiveMaxPool1d(1)
            self.latent_proj = nn.Linear(planes[0], 512)  # Project to latent space
            
            # FoldingNet decoder
            self.folding_decoder = FoldingNetDecoder(
                latent_dim=512, 
                num_points=num_points, 
                hidden_dim=512
            )

    def _make_enc(self, block, planes, blocks, share_planes=8, stride=1, nsample=16):
        layers = []
        layers.append(TransitionDown(self.in_planes, planes * block.expansion, stride, nsample))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, self.in_planes, share_planes, nsample=nsample))
        return nn.Sequential(*layers)

    def _make_dec(self, block, planes, blocks, share_planes=8, nsample=16, is_head=False):
        layers = []
        layers.append(TransitionUp(self.in_planes, None if is_head else planes * block.expansion))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, self.in_planes, share_planes, nsample=nsample))
        return nn.Sequential(*layers)

    def forward(self, pxo):
        p0, x0, o0 = pxo  # (n, 3), (n, c), (b)
        x0 = p0 if self.c == 3 else torch.cat((p0, x0), 1)
        p1, x1, o1 = self.enc1([p0, x0, o0])
        p2, x2, o2 = self.enc2([p1, x1, o1])
        p3, x3, o3 = self.enc3([p2, x2, o2])
        p4, x4, o4 = self.enc4([p3, x3, o3])
        p5, x5, o5 = self.enc5([p4, x4, o4])
        x5 = self.dec5[1:]([p5, self.dec5[0]([p5, x5, o5]), o5])[1]
        x4 = self.dec4[1:]([p4, self.dec4[0]([p4, x4, o4], [p5, x5, o5]), o4])[1]
        x3 = self.dec3[1:]([p3, self.dec3[0]([p3, x3, o3], [p4, x4, o4]), o3])[1]
        x2 = self.dec2[1:]([p2, self.dec2[0]([p2, x2, o2], [p3, x3, o3]), o2])[1]
        x1 = self.dec1[1:]([p1, self.dec1[0]([p1, x1, o1], [p2, x2, o2]), o1])[1]
        
        if self.use_decoder:
            # Extract global features from encoder output
            # x1 shape: [N, planes[0]] where N is total number of points across all batches
            # We need to handle batch dimension properly
            batch_size = o0.shape[0]  # Number of batches
            device = x1.device
            
            # Calculate points per batch using offset information
            points_per_batch = []
            for i in range(batch_size):
                if i == 0:
                    points_per_batch.append(o0[i].item())
                else:
                    points_per_batch.append(o0[i].item() - o0[i-1].item())
            
            # Use the maximum number of points for padding
            max_points = max(points_per_batch)
            
            # Create batched tensor with proper padding
            x1_batched = torch.zeros(batch_size, max_points, x1.shape[1], device=device)
            
            start_idx = 0
            for i in range(batch_size):
                end_idx = start_idx + points_per_batch[i]
                x1_batched[i, :points_per_batch[i]] = x1[start_idx:end_idx]
                start_idx = end_idx
            
            # Global pooling across points dimension
            global_features = self.global_pool(x1_batched.transpose(1, 2)).squeeze(-1)  # [B, planes[0]]
            
            # Project to latent space
            latent = self.latent_proj(global_features)  # [B, 512]
            
            # Decode to point cloud
            reconstructed_points = self.folding_decoder(latent)  # [B, num_points, 3]
            
            return {
                'encoder_features': x1,  # [N, planes[0]] - per-point features
                'global_features': global_features,  # [B, planes[0]] - global features
                'latent': latent,  # [B, 512] - latent representation
                'reconstructed_points': reconstructed_points  # [B, num_points, 3] - reconstructed point cloud
            }
        else:
            # Return only encoder features (original behavior)
            return x1  # Return encoder features (shape: [N, planes[0]])


def pointtransformer_seg_repro(**kwargs):
    model = PointTransformerSeg(PointTransformerBlock, [2, 3, 4, 6, 3], **kwargs)
    return model


def pointtransformer_seg_repro_with_decoder(**kwargs):
    """
    Point Transformer with FoldingNet decoder for point cloud reconstruction
    """
    # Remove use_decoder from kwargs if it exists to avoid duplicate argument
    kwargs.pop('use_decoder', None)
    model = PointTransformerSeg(PointTransformerBlock, [2, 3, 4, 6, 3], use_decoder=True, **kwargs)
    return model
