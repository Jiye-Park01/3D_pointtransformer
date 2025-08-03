import numpy as np
import random
# import SharedArray as SA  # 주석 처리

import torch

from util.voxelize import voxelize


# def sa_create(name, var):  # 주석 처리
#     x = SA.create(name, var.shape, dtype=var.dtype)
#     x[...] = var[...]
#     x.flags.writeable = False
#     return x


def collate_fn(batch):
    coord, feat, label = list(zip(*batch))
    offset, count = [], 0
    for item in coord:
        count += item.shape[0]
        offset.append(count)
    return torch.cat(coord), torch.cat(feat), torch.cat(label), torch.IntTensor(offset)


def data_prepare(coord, feat, label, split='train', voxel_size=0.04, voxel_max=None, transform=None, shuffle_index=False):
    if transform:
        coord, feat, label = transform(coord, feat, label)
    if voxel_size:
        # coord가 numpy 배열인지 PyTorch 텐서인지 확인
        if isinstance(coord, torch.Tensor):
            coord_min = coord.min(0)[0]  # PyTorch 텐서용
            coord_np = coord.cpu().numpy()  # numpy 배열로 변환
            coord_min_np = coord_min.cpu().numpy()
        else:
            coord_min = np.min(coord, 0)  # numpy 배열용
            coord_np = coord
            coord_min_np = coord_min
        
        coord -= coord_min
        coord_np -= coord_min_np
        
        uniq_idx = voxelize(coord_np, voxel_size)
        coord, feat, label = coord[uniq_idx], feat[uniq_idx], label[uniq_idx]
    if voxel_max and label.shape[0] > voxel_max:
        init_idx = np.random.randint(label.shape[0]) if 'train' in split else label.shape[0] // 2
        crop_idx = np.argsort(np.sum(np.square(coord - coord[init_idx]), 1))[:voxel_max]
        coord, feat, label = coord[crop_idx], feat[crop_idx], label[crop_idx]
    if shuffle_index:
        shuf_idx = np.arange(coord.shape[0])
        np.random.shuffle(shuf_idx)
        coord, feat, label = coord[shuf_idx], feat[shuf_idx], label[shuf_idx]

    # coord가 numpy 배열인지 PyTorch 텐서인지 확인
    if isinstance(coord, torch.Tensor):
        coord_min = coord.min(0)[0]  # PyTorch 텐서용
    else:
        coord_min = np.min(coord, 0)  # numpy 배열용
    
    coord -= coord_min
    
    # numpy 배열을 PyTorch 텐서로 변환
    if not isinstance(coord, torch.Tensor):
        coord = torch.FloatTensor(coord)
    if not isinstance(feat, torch.Tensor):
        feat = torch.FloatTensor(feat) / 255.
    if not isinstance(label, torch.Tensor):
        label = torch.LongTensor(label)
    
    return coord, feat, label
