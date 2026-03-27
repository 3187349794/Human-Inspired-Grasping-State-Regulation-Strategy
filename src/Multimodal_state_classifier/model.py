"""
Multimodal State Classifier (Section IV of the paper).

Three-branch architecture:
  - Vision branch:  ResNet50 on the global visual image -> 2048-dim
  - Tactile branch: Weight-sharing ResNet50 on left/right fingertip
                    difference images (post - pre) -> 2 x 2048-dim
  - Prior branch:   Two-layer MLP on physical priors (mass, friction) -> 256-dim

Features are concatenated into a 6400-dim joint vector and passed through
a classification head with dropout, outputting 3-class probabilities:
  {Loosen (0), Hold (1), Tighten (2)}
"""

import torch
import torch.nn as nn
import torchvision.models as models


class MultimodalStateClassifier(nn.Module):
    def __init__(self, use_vision=True, use_tactile=True, use_prior=True,
                 prior_dim=2, weights='IMAGENET1K_V1'):
        super().__init__()
        self.use_vision = use_vision
        self.use_tactile = use_tactile
        self.use_prior = use_prior

        fusion_dim = 0

        # Vision branch: ResNet50 backbone (remove avgpool + fc)
        if self.use_vision:
            backbone_v = models.resnet50(weights=weights)
            self.vision_backbone = nn.Sequential(*list(backbone_v.children())[:-2])
            fusion_dim += 2048

        # Tactile branch: weight-sharing ResNet50 for left and right fingertips
        if self.use_tactile:
            backbone_t = models.resnet50(weights=weights)
            self.tactile_backbone = nn.Sequential(*list(backbone_t.children())[:-2])
            fusion_dim += 2048 * 2  # left + right

        # Prior branch: MLP mapping (mass, friction) to embedding
        if self.use_prior:
            self.prior_mlp = nn.Sequential(
                nn.Linear(prior_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 256),
                nn.ReLU(),
            )
            fusion_dim += 256

        if fusion_dim == 0:
            raise ValueError("At least one modality must be enabled.")

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 3),
        )

    def forward(self, vision_img, left_pre, left_post, right_pre, right_post,
                prior_info):
        features = []

        if self.use_vision:
            v = self.vision_backbone(vision_img)
            v = self.flatten(self.avgpool(v))
            features.append(v)

        if self.use_tactile:
            # Tactile difference images capture deformation
            left_diff = left_post - left_pre
            right_diff = right_post - right_pre

            l = self.tactile_backbone(left_diff)
            l = self.flatten(self.avgpool(l))

            r = self.tactile_backbone(right_diff)  # shared weights
            r = self.flatten(self.avgpool(r))

            features.append(l)
            features.append(r)

        if self.use_prior:
            p = self.prior_mlp(prior_info)
            features.append(p)

        combined = torch.cat(features, dim=1)
        return self.classifier(combined)
