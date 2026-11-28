import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacyCNN(nn.Module):
    """
    PyTorch implementation of the 6-layer CNN from NormalizedModelWithBootstrapping.ipynb

    downsample (ablation 3.2-3, Springenberg et al. 2015):
      'avgpool'  original: conv k3 s1 -> ReLU -> BN -> AvgPool(3, 3)
      'strided'  Strided-CNN: conv k3 s3 (no padding) -> ReLU -> BN, pool removed;
                 same parameters, receptive field 971 -> 729
      'allconv'  All-CNN: AvgPool(3, 3) replaced by a learned conv k3 s3 -> ReLU -> BN;
                 receptive field stays 971, 11 convolutions
    All three give the same feature lengths 1000 -> 333 -> 111 -> 37 -> 12 -> 4.
    """
    def __init__(self, num_classes=30, downsample='avgpool'):
        super(LegacyCNN, self).__init__()
        if downsample not in ('avgpool', 'strided', 'allconv'):
            raise ValueError(f"Unknown downsample: {downsample}")
        strided = downsample == 'strided'

        def conv(cin, cout):
            # Keras Conv1D(..., padding='same') with kernel_size=3 is equivalent to padding=1 in PyTorch
            return nn.Conv1d(cin, cout, kernel_size=3, stride=3 if strided else 1, padding=0 if strided else 1)

        def pool(c):
            if downsample == 'avgpool':
                return nn.AvgPool1d(3, stride=3)  # Keras AveragePooling1D(3) default stride is pool_size
            if downsample == 'allconv':
                return nn.Sequential(nn.Conv1d(c, c, kernel_size=3, stride=3), nn.ReLU(), nn.BatchNorm1d(c))
            return nn.Identity()

        self.conv1 = conv(1, 8)
        self.bn1 = nn.BatchNorm1d(8)
        self.pool1 = pool(8)

        self.conv2 = conv(8, 16)
        self.bn2 = nn.BatchNorm1d(16)
        self.pool2 = pool(16)

        self.conv3 = conv(16, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.pool3 = pool(32)

        self.conv4 = conv(32, 32)
        self.bn4 = nn.BatchNorm1d(32)
        self.pool4 = pool(32)

        self.conv5 = conv(32, 64)
        self.bn5 = nn.BatchNorm1d(64)
        self.pool5 = pool(64)

        self.conv6 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm1d(128)
        self.global_pool = nn.AdaptiveAvgPool1d(1) # Keras GlobalAveragePooling1D

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # Note: Keras layers were applied as Conv -> ReLU -> BatchNorm -> AvgPool
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn3(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn4(x)
        x = self.pool4(x)

        x = self.conv5(x)
        x = F.relu(x)
        x = self.bn5(x)
        x = self.pool5(x)

        x = self.conv6(x)
        x = F.relu(x)
        x = self.bn6(x)
        x = self.global_pool(x)

        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        # Softmax is omitted here because we use nn.CrossEntropyLoss in PyTorch
        return x
