class SingleCameraSequenceEncoder(nn.Module):
    """
    单相机历史帧序列编码器
    优化点：
    1. 简化设计，针对单相机优化
    2. 更轻量的时序处理模块
    3. 直接使用3D卷积处理时空特征
    
    输入格式: (B, C, H, W) 当前帧图像 + (B, D_state) 当前状态
    输出: (B, total_feature_dim)
    """
    def __init__(self,
                 input_shape: tuple,          # (C, H, W)
                 state_dim: int,
                 rgb_model: nn.Module,
                 history_len: int = 64,       # 历史帧长度
                 temporal_dim: int = 128,      # 时序特征维度
                 resize_shape: tuple = (224, 224),
                 crop_shape: tuple = (192, 192),
                 use_3d_conv: bool = True):   # 使用3D卷积替代1D+2D
        super().__init__()
        
        # ========== 配置核心参数 ==========
        self.history_len = history_len
        self.temporal_dim = temporal_dim
        self.resize_shape = resize_shape
        self.crop_shape = crop_shape
        
        # ========== 图像预处理 ==========
        self.transform = nn.Sequential(
            torchvision.transforms.Resize(resize_shape),
            CropRandomizer(input_shape=(3, *resize_shape), 
                          crop_height=crop_shape[0], 
                          crop_width=crop_shape[1]),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                           std=[0.229, 0.224, 0.225])
        )
        
        # ========== 特征提取骨干 ==========
        self.rgb_model = rgb_model
        
        # ========== 时序处理模块 ==========
        if use_3d_conv:
            # 使用3D卷积联合提取时空特征
            self.temporal_processor = nn.Sequential(
                nn.Conv3d(input_shape[0], 16, kernel_size=(3, 3, 3), padding=1),
                nn.ReLU(),
                nn.MaxPool3d((1, 2, 2)),
                nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool3d((None, 1, 1)),  # 保留时间维度
                nn.Flatten()
            )
            # 动态计算输出维度
            with torch.no_grad():
                dummy = torch.randn(1, history_len, *input_shape)
                dummy = dummy.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
                dummy = self.transform(dummy.flatten(0, 1)).view(1, input_shape[0], history_len, *resize_shape)
                out_dim = self.temporal_processor(dummy).shape[-1]
            
            self.temporal_fc = nn.Linear(out_dim, temporal_dim)
        else:
            # 空间特征+时序处理
            self.temporal_convs = nn.Sequential(
                nn.Conv1d(self._get_spatial_dim(), temporal_dim, 
                         kernel_size=3, stride=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten()
            )
        
        # 状态特征处理
        self.state_fc = nn.Linear(state_dim, temporal_dim // 2) if state_dim > 0 else None
        
        # 特征融合
        self.feature_dim = temporal_dim + (temporal_dim // 2 if state_dim > 0 else 0)
        
        # 缓冲区
        self.register_buffer('buffer', None)
    
    def _get_spatial_dim(self):
        """获取空间特征维度"""
        dummy = torch.randn(1, *self.input_shape)
        with torch.no_grad():
            return self.rgb_model(self.transform(dummy)).flatten().shape[0]
    
    def _init_buffer(self, image):
        """初始化图像循环缓冲区"""
        B, C, H, W = image.shape
        return torch.zeros(
            (B, self.history_len, C, H, W),
            dtype=image.dtype, device=image.device
        )
    
    def _update_buffer(self, image):
        """更新图像循环缓冲区"""
        if self.buffer is None:
            self.buffer = self._init_buffer(image)
        
        # 移出最旧帧，移入最新帧
        self.buffer = torch.roll(self.buffer, shifts=-1, dims=1)
        self.buffer[:, -1] = image
        return self.buffer
    
    def forward(self, image, state=None):
        """
        image: (B, C, H, W) 当前帧
        state: (B, D) 当前状态(可选)
        """
        # 更新缓冲区
        buffer = self._update_buffer(image)  # (B, T, C, H, W)
        
        # 应用预处理
        B, T, C, H, W = buffer.shape
        images = buffer.reshape(B * T, C, H, W)
        images = self.transform(images)
        
        if hasattr(self, 'temporal_processor'):
            # 3D卷积处理路径
            images = images.view(B, T, C, *self.resize_shape).permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
            spatiotemporal_feats = self.temporal_processor(images)
            rgb_feats = F.relu(self.temporal_fc(spatiotemporal_feats))
        else:
            # 空间特征+时序处理路径
            spatial_feats = self.rgb_model(images).view(B, T, -1)  # (B, T, D)
            spatial_feats = spatial_feats.permute(0, 2, 1)  # (B, D, T)
            rgb_feats = self.temporal_convs(spatial_feats)  # (B, temporal_dim)
        
        # 添加状态特征
        if state is not None and self.state_fc is not None:
            state_feats = self.state_fc(state)
            return torch.cat([rgb_feats, state_feats], dim=-1)
        return rgb_feats
    
    @property
    def output_dim(self):
        return self.feature_dim