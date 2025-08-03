import os
import numpy as np
from torch.utils.data import Dataset

from util.data_util import data_prepare


class AutoencoderDataset(Dataset):
    def __init__(self, split='train', data_root='data/pointcloud_sampling', voxel_size=0.04, voxel_max=None, transform=None, shuffle_index=False, loop=1):
        super().__init__()
        self.split, self.voxel_size, self.transform, self.voxel_max, self.shuffle_index, self.loop = split, voxel_size, transform, voxel_max, shuffle_index, loop
        
        # 데이터 파일 리스트 생성
        self.data_list = []
        if split == 'train':
            # 학습 데이터: 80% 사용
            folders = sorted([f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))])
            train_folders = folders[:int(0.8 * len(folders))]
        else:
            # 검증 데이터: 20% 사용
            folders = sorted([f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))])
            train_folders = folders[int(0.8 * len(folders)):]
        
        # 각 폴더의 npy 파일들 수집
        for folder in train_folders:
            folder_path = os.path.join(data_root, folder)
            npy_files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
            for npy_file in npy_files:
                self.data_list.append(os.path.join(folder_path, npy_file))
        
        print("Totally {} samples in {} set.".format(len(self.data_list), split))

    def __getitem__(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        
        try:
            data = np.load(data_path)  # [N, 3] - xyz 좌표만
        except Exception as e:
            print(f"Error loading {data_path}: {e}")
            # 에러가 발생한 경우 더미 데이터 반환
            data = np.random.rand(1000, 3)
        
        # Autoencoder는 xyz 좌표만 사용
        coord = data[:, 0:3]  # [N, 3]
        
        # 더미 특징과 라벨 생성 (기존 코드와 호환성)
        feat = np.zeros((coord.shape[0], 3))  # [N, 3] - 더미 RGB
        label = np.zeros(coord.shape[0])      # [N] - 더미 라벨
        
        coord, feat, label = data_prepare(coord, feat, label, self.split, self.voxel_size, self.voxel_max, self.transform, self.shuffle_index)
        return coord, feat, label

    def __len__(self):
        return len(self.data_list) * self.loop 