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
                return nn.AvgPool1d(3, stride=3) # Keras AveragePooling1D(3) default stride is pool_size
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


class LegacyCNNWithShortcuts(nn.Module):
    """
    Ablation control 2 (§3.2): Plain 6-layer CNN with residual shortcuts added
    around each of its 6 convolutional blocks, holding depth, channel widths
    (8, 16, 32, 32, 64, 128), kernel size (3), post-ReLU BatchNorm placement,
    AvgPool1d(3, stride=3) downsampling, and classifier head fixed.
    Where channel width changes (blocks 1, 2, 3, 5, 6), a 1x1 projection
    convolution + BatchNorm matches channel dimensions before the residual
    addition (and before pooling); where channel width is unchanged (block 4:
    32 -> 32), an identity shortcut is used.
    """
    def __init__(self, num_classes=30):
        super(LegacyCNNWithShortcuts, self).__init__()

        self.conv1 = nn.Conv1d(1, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(8)
        self.proj1 = nn.Sequential(nn.Conv1d(1, 8, kernel_size=1, bias=False), nn.BatchNorm1d(8))
        self.pool1 = nn.AvgPool1d(3, stride=3)

        self.conv2 = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(16)
        self.proj2 = nn.Sequential(nn.Conv1d(8, 16, kernel_size=1, bias=False), nn.BatchNorm1d(16))
        self.pool2 = nn.AvgPool1d(3, stride=3)

        self.conv3 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(32)
        self.proj3 = nn.Sequential(nn.Conv1d(16, 32, kernel_size=1, bias=False), nn.BatchNorm1d(32))
        self.pool3 = nn.AvgPool1d(3, stride=3)

        # Block 4 keeps 32 -> 32 channels: identity shortcut
        self.conv4 = nn.Conv1d(32, 32, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(32)
        self.pool4 = nn.AvgPool1d(3, stride=3)

        self.conv5 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm1d(64)
        self.proj5 = nn.Sequential(nn.Conv1d(32, 64, kernel_size=1, bias=False), nn.BatchNorm1d(64))
        self.pool5 = nn.AvgPool1d(3, stride=3)

        self.conv6 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm1d(128)
        self.proj6 = nn.Sequential(nn.Conv1d(64, 128, kernel_size=1, bias=False), nn.BatchNorm1d(128))
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(self.bn1(F.relu(self.conv1(x))) + self.proj1(x))
        x = self.pool2(self.bn2(F.relu(self.conv2(x))) + self.proj2(x))
        x = self.pool3(self.bn3(F.relu(self.conv3(x))) + self.proj3(x))
        x = self.pool4(self.bn4(F.relu(self.conv4(x))) + x)
        x = self.pool5(self.bn5(F.relu(self.conv5(x))) + self.proj5(x))
        x = self.global_pool(self.bn6(F.relu(self.conv6(x))) + self.proj6(x))

        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x



