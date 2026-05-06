import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List, Optional
import timm

class TongueCNN(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.backbone_name = config.get("backbone", "resnet50")

        if self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if config.get("pretrained", True) else None
            backbone = models.resnet50(weights=weights)
            self.features = nn.Sequential(*list(backbone.children())[:-2])
            self.feat_dim = 2048
            self.needs_pool = True
        elif self.backbone_name == "efficientnet":
            backbone = timm.create_model(
                'tf_efficientnet_b0',
                pretrained=config.get("pretrained", True),
                num_classes=0  
            )
            self.features = backbone
            self.feat_dim = backbone.num_features  
            self.needs_pool = False  
        else:
            self.features = self._build_custom_cnn()
            self.feat_dim = 512
            self.needs_pool = True
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(config.get("dropout_rate", 0.3)),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.get("dropout_rate", 0.3)),
            nn.Linear(256, config["num_classes"])
        )
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.coating_classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 5)
        )
        self.crack_detector = nn.Sequential(
            nn.Linear(self.feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)
        )
    def _build_custom_cnn(self) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x: torch.Tensor, extract_features: bool = False):
        x = self.features(x)
        if x.dim() == 4 and self.needs_pool:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
        elif x.dim() == 4 and not self.needs_pool:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
        elif x.dim() == 2:
            pass
        else:
            raise ValueError(f"Unexpected feature dimension: {x.dim()}")

        if extract_features:
            return self.feature_extractor(x)

        main_output = self.classifier(x)
        coating_output = self.coating_classifier(x)
        crack_output = self.crack_detector(x)
        features = self.feature_extractor(x)

        return {
            "main": main_output,
            "coating": coating_output,
            "crack": crack_output,
            "features": features
        }

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            activations = []
            def hook_fn(module, input, output):
                activations.append(output)
            hooks = []
            for name, module in self.features.named_children():
                if isinstance(module, nn.Conv2d):
                    hook = module.register_forward_hook(hook_fn)
                    hooks.append(hook)
            _ = self.forward(x, extract_features=True)
            for hook in hooks:
                hook.remove()
            return activations


class MultiTaskLoss(nn.Module):
    def __init__(self, weights: Dict = None, class_weights: torch.Tensor = None):
        super().__init__()
        self.weights = weights or {
            "main": 1.0,
            "coating": 0.3,
            "crack": 0.2
        }
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, outputs: Dict, targets: Dict) -> torch.Tensor:
        total_loss = 0

        if "main" in outputs and "main_target" in targets:
            main_loss = self.ce_loss(outputs["main"], targets["main_target"])
            total_loss += self.weights["main"] * main_loss

        if "coating" in outputs and "coating_target" in targets:
            coating_loss = nn.CrossEntropyLoss()(outputs["coating"], targets["coating_target"])
            total_loss += self.weights["coating"] * coating_loss

        if "crack" in outputs and "crack_target" in targets:
            crack_target = targets["crack_target"].long()
            crack_loss = nn.CrossEntropyLoss()(outputs["crack"], crack_target)
            total_loss += self.weights["crack"] * crack_loss

        return total_loss