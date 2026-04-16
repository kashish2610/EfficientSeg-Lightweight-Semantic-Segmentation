"""
model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class DepthwiseSeparableConv(nn.Module):
    
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride,
                            padding=1, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return F.relu6(self.bn(self.pw(self.dw(x))), inplace=True)


class EfficientSeg(nn.Module):
    
    def __init__(self, num_classes=21):
        super().__init__()
        backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        feats = backbone.features

        
        self.stage1 = feats[:2]                     # 16ch
        self.stage2 = nn.Sequential(*feats[2:4])    # 24ch
        self.stage3 = nn.Sequential(*feats[4:9])    # 48ch

        c2, c3 = 24, 48

        
        self.bottleneck = nn.Conv2d(c3, 32, 1, bias=False)

        
        cat_ch = 32 + c2  
        self.classifier = nn.Sequential(
            nn.Conv2d(cat_ch, cat_ch, 3, padding=1,
                      groups=cat_ch, bias=False),         
            nn.Conv2d(cat_ch, 32, 1, bias=False),         
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, x):
        s1 = self.stage1(x)                         # 16ch
        s2 = self.stage2(s1)                         # 24ch
        s3 = self.stage3(s2)                         # 48ch

        x = self.bottleneck(s3)                      # 32ch

        
        x = F.interpolate(x, size=s2.shape[2:],
                          mode='bilinear', align_corners=False)
        x = torch.cat([x, s2], dim=1)               # 56ch

        x = self.classifier(x)                      # 21ch
        x = F.interpolate(x, size=(300, 300),
                          mode='bilinear', align_corners=False)
        return x
