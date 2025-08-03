#===============================================
#=========== rgb+（rgb+mask融合）================
#================================================

from typing import Dict, Tuple, Union
import copy
import torch
import torch.nn as nn
import torchvision
from diffusion_policy.model.vision.crop_randomizer import CropRandomizer
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules

import logging
import torch
import torch.nn as nn
import torchvision.transforms as T
from einops.layers.torch import Rearrange


class MaskProcessor(nn.Module):
    """Mask特征提取模块（独立输入版本）"""
    def __init__(self, in_channels=1, patch_size=14, embed_dim=64, num_layers=2):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c')
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim*4,
                batch_first=True
            ),
            num_layers=num_layers
        )
    
    def forward(self, x):
        x = self.patch_embed(x)
        return self.transformer(x)


class MultiImageObsEncoder(ModuleAttrMixin):
    def __init__(self,
            shape_meta: dict,
            rgb_model: Union[nn.Module, Dict[str,nn.Module]],
            resize_shape: Union[Tuple[int,int], Dict[str,tuple], None]=None,   # [240, 320]
            crop_shape: Union[Tuple[int,int], Dict[str,tuple], None]=None,     # [240, 320]
            random_crop: bool=True,
            # replace BatchNorm with GroupNorm
            use_group_norm: bool=False,
            # use single rgb model for all rgb inputs
            share_rgb_model: bool=False,
            # renormalize rgb input with imagenet normalization
            # assuming input in [0,1]
            imagenet_norm: bool=False,
            # 新增参数
            use_mask: bool = False,         # 是否启用mask处理
            mask_channels: int = 1,         # mask通道数
            fusion_dim: int = 512           # RGB与Mask融合后的维度
        ):
        """
        Assumes rgb input: B,C,H,W
        Assumes low_dim input: B,D
        """
        super().__init__()

        rgb_keys = list()
        mask_keys = list()
        low_dim_keys = list()
        key_model_map = nn.ModuleDict()
        key_transform_map = nn.ModuleDict()
        key_shape_map = dict()

        # handle sharing vision backbone
        if share_rgb_model:
            assert isinstance(rgb_model, nn.Module)
            key_model_map['rgb'] = rgb_model

        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            type = attr.get('type', 'low_dim')
            key_shape_map[key] = shape

            if type == 'rgb':
                rgb_keys.append(key)
                # configure model for this key
                this_model = None
                if not share_rgb_model:
                    if isinstance(rgb_model, dict):
                        # have provided model for each key
                        this_model = rgb_model[key]
                    else:
                        assert isinstance(rgb_model, nn.Module)
                        # have a copy of the rgb model
                        this_model = copy.deepcopy(rgb_model)
                
                if this_model is not None:
                    if use_group_norm:
                        this_model = replace_submodules(
                            root_module=this_model,
                            predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                            func=lambda x: nn.GroupNorm(
                                num_groups=x.num_features//16, 
                                num_channels=x.num_features)
                        )
                    key_model_map[key] = this_model
                
                # configure resize
                input_shape = shape
                this_resizer = nn.Identity()
                if resize_shape is not None:
                    if isinstance(resize_shape, dict):
                        h, w = resize_shape[key]
                    else:
                        h, w = resize_shape
                    this_resizer = torchvision.transforms.Resize(
                        size=(h,w)
                    )
                    input_shape = (shape[0],h,w)

                # configure randomizer
                this_randomizer = nn.Identity()
                if crop_shape is not None:
                    if isinstance(crop_shape, dict):
                        h, w = crop_shape[key]
                    else:
                        h, w = crop_shape
                    if random_crop:
                        this_randomizer = CropRandomizer(
                            input_shape=input_shape,
                            crop_height=h,
                            crop_width=w,
                            num_crops=1,
                            pos_enc=False
                        )
                    else:
                        this_normalizer = torchvision.transforms.CenterCrop(
                            size=(h,w)
                        )
                # configure normalizer
                this_normalizer = nn.Identity()
                if imagenet_norm:
                    this_normalizer = torchvision.transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                
                this_transform = nn.Sequential(this_resizer, this_randomizer, this_normalizer)
                key_transform_map[key] = this_transform

            elif type == 'mask':
                mask_keys.append(key)
                # Mask预处理（无颜色增强）
                this_model = MaskProcessor(in_channels=mask_channels)
                key_model_map[key] = this_model

                # configure resize
                input_shape = shape
                this_resizer = nn.Identity()
                if resize_shape is not None:
                    if isinstance(resize_shape, dict):
                        h, w = resize_shape[key]
                    else:
                        h, w = resize_shape
                    this_resizer = torchvision.transforms.Resize(
                        size=(h,w)
                    )
                    input_shape = (shape[0],h,w)

                # configure randomizer
                this_randomizer = nn.Identity()
                if crop_shape is not None:
                    if isinstance(crop_shape, dict):
                        h, w = crop_shape[key]
                    else:
                        h, w = crop_shape
                    if random_crop:
                        this_randomizer = CropRandomizer(
                            input_shape=input_shape,
                            crop_height=h,
                            crop_width=w,
                            num_crops=1,
                            pos_enc=False
                        )
                    else:
                        this_normalizer = torchvision.transforms.CenterCrop(
                            size=(h,w)
                        )
                # configure normalizer
                this_normalizer = nn.Identity()
                if imagenet_norm:
                    this_normalizer = torchvision.transforms.Normalize(
                        mean=[0.5], std=[0.5])
                
                this_transform = nn.Sequential(this_resizer, this_randomizer, this_normalizer)
                key_transform_map[key] = this_transform

            elif type == 'low_dim':
                low_dim_keys.append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type}")
        
        # ========== 4. 特征融合层 ==================================================
        fusion_layers = nn.ModuleDict()
        for mask_key in mask_keys:
            # 查找对应RGB摄像头（命名约定：mask_key = rgb_key + '_mask'）
            rgb_key = mask_key.replace('_mask', '')
            # assert rgb_key in self.rgb_keys, f"Mask {mask_key} 无对应的RGB摄像头 {rgb_key}"
            
            # 动态获取特征维度
            with torch.no_grad():
                # 生成原始尺寸输入
                dummy_rgb = torch.randn(1, *key_shape_map[rgb_key])
                # 应用预处理链
                dummy_rgb = key_transform_map[rgb_key](dummy_rgb)
                # 获取特征并展平
                rgb_feat_dim = key_model_map[rgb_key](dummy_rgb).flatten().shape[0]
                
                # 处理Mask
                dummy_mask = torch.randn(1, *key_shape_map[mask_key])
                dummy_mask = key_transform_map[mask_key](dummy_mask)
                mask_feat_dim = key_model_map[mask_key](dummy_mask).flatten().shape[0]
            
            # 融合层
            fusion_layers[mask_key] = nn.Sequential(
                nn.Linear(rgb_feat_dim + mask_feat_dim, fusion_dim),
                nn.ReLU(),
                nn.LayerNorm(fusion_dim)
            )
        
        rgb_keys = sorted(rgb_keys)
        mask_keys = sorted(mask_keys)
        low_dim_keys = sorted(low_dim_keys)

        self.shape_meta = shape_meta
        self.key_model_map = key_model_map
        self.key_transform_map = key_transform_map
        self.share_rgb_model = share_rgb_model
        self.rgb_keys = rgb_keys
        self.mask_keys = mask_keys
        self.fusion_layers = fusion_layers  
        self.use_mask = use_mask
        self.low_dim_keys = low_dim_keys
        self.key_shape_map = key_shape_map

    def forward(self, obs_dict):
        batch_size = None
        features = {}  # 改用字典存储特征

        # process rgb input
        if self.share_rgb_model:
            # pass all rgb obs to rgb model
            imgs = list()
            for key in self.rgb_keys:
                img = obs_dict[key]
                if batch_size is None:
                    batch_size = img.shape[0]
                else:
                    assert batch_size == img.shape[0]

                assert img.shape[1:] == self.key_shape_map[key]
                img = self.key_transform_map[key](img)
                imgs.append(img)
            # (N*B,C,H,W)
            imgs = torch.cat(imgs, dim=0)
            # (N*B,D)
            feature = self.key_model_map['rgb'](imgs)
            # (N,B,D)
            feature = feature.reshape(-1,batch_size,*feature.shape[1:])
            # (B,N,D)
            feature = torch.moveaxis(feature,0,1)
            # (B,N*D)
            feature = feature.reshape(batch_size,-1)
            features['rgb'] = feature
        else:
            # run each rgb obs to independent models
            for key in self.rgb_keys:
                img = obs_dict[key]
                if batch_size is None:
                    batch_size = img.shape[0]
                else:
                    assert batch_size == img.shape[0]

                img = self.key_transform_map[key](img)
                # print(f"key: {key}, img.shape: {img.shape[1:]}, key_shape_map[key]: {self.key_shape_map[key]}") 
                # assert img.shape[1:] == self.key_shape_map[key]
                feature = self.key_model_map[key](img)
                features[key] = feature

        # ========== 处理带Mask的摄像头 ==================================
        for mask_key in self.mask_keys:
            rgb_key = mask_key.replace('_mask', '')
            rgb_feat = features[rgb_key]  # 直接通过键获取
            
            # 处理Mask (已经是B,1,H,W格式)
            mask = self.key_transform_map[mask_key](obs_dict[mask_key])
            mask_feat = self.key_model_map[mask_key](mask).flatten(start_dim=1)
            
            # 特征融合
            fused = self.fusion_layers[mask_key](torch.cat([rgb_feat, mask_feat], dim=-1))
            features[mask_key] = fused
            # features[mask_key] = mask_feat

        # process lowdim input
        for key in self.low_dim_keys:
            data = obs_dict[key]
            if batch_size is None:
                batch_size = data.shape[0]
            else:
                assert batch_size == data.shape[0]
            assert data.shape[1:] == self.key_shape_map[key]
            features[key] = data
        
        # ========== 沿特征维度拼接 (B, total_dim) ============================
        result = torch.cat(list(features.values()), dim=-1)   # (B, 1518)
        return result
    
    @torch.no_grad()
    def output_shape(self):
        example_obs_dict = dict()
        obs_shape_meta = self.shape_meta['obs']
        batch_size = 1
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            this_obs = torch.zeros(
                (batch_size,) + shape, 
                dtype=self.dtype,
                device=self.device)
            example_obs_dict[key] = this_obs
        example_output = self.forward(example_obs_dict)
        output_shape = example_output.shape[1:]
        return output_shape
