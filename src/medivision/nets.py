"""The networks. Module names follow torchvision, so plain ResNet weights fit torchvision's models too."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018): one weight per channel, from the average of every channel."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, max(4, channels // reduction), 1)
        self.fc2 = nn.Conv2d(max(4, channels // reduction), channels, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True)))))


class Block(nn.Module):
    """Basic (2 convolutions) or bottleneck (3) residual unit, with the stride in the 3x3 convolution."""

    def __init__(self, cin, planes, cout, stride, bottleneck, se):
        super().__init__()
        shape = [(cin, planes, 1, 1), (planes, planes, 3, stride), (planes, cout, 1, 1)] if bottleneck else \
            [(cin, planes, 3, stride), (planes, cout, 3, 1)]
        self.depth = len(shape)
        for i, (a, b, k, s) in enumerate(shape, 1):
            setattr(self, f"conv{i}", nn.Conv2d(a, b, k, s, k // 2, bias=False))
            setattr(self, f"bn{i}", nn.BatchNorm2d(b))
        self.se = SE(cout) if se else nn.Identity()
        self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)) \
            if stride != 1 or cin != cout else nn.Identity()

    def forward(self, x):
        y = x
        for i in range(1, self.depth + 1):
            y = getattr(self, f"bn{i}")(getattr(self, f"conv{i}")(y))
            if i < self.depth:
                y = F.relu(y)
        return F.relu(self.se(y) + self.downsample(x))


class ResNet(nn.Module):
    def __init__(self, layers, num_classes, bottleneck, se=False):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        c = 64
        for stage, n in enumerate(layers, 1):
            planes = 32 * 2 ** stage
            out, blocks = planes * (4 if bottleneck else 1), []
            for i in range(n):
                blocks.append(Block(c, planes, out, 2 if i == 0 and stage > 1 else 1, bottleneck, se))
                c = out
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
        self.fc = nn.Linear(c, num_classes)

    def features(self, x):
        """(B, 3, H, W) -> (B, C): the input of the classifier."""
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x)))).mean((2, 3))

    def forward(self, x):
        return self.fc(self.features(x))


class DenseNet121(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        from torchvision.models import densenet121
        self.net = densenet121(weights=None, num_classes=num_classes)

    def features(self, x):
        return F.relu(self.net.features(x)).mean((2, 3))

    def forward(self, x):
        return self.net.classifier(self.features(x))


class TimmNet(nn.Module):
    """A timm backbone with a linear classifier, or with the three-layer head of the transfer-learning runs (mlp)."""

    def __init__(self, name, num_classes, mlp=False):
        super().__init__()
        import timm
        self.backbone = timm.create_model(name, pretrained=False, num_classes=0)
        d = self.backbone.num_features
        self.fc = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, num_classes)) if mlp else nn.Linear(d, num_classes)

    def features(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


ARCHITECTURES = {
    "resnet18_se": lambda n: ResNet((2, 2, 2, 2), n, bottleneck=False, se=True),
    "resnet50": lambda n: ResNet((3, 4, 6, 3), n, bottleneck=True),
    "resnet50_se": lambda n: ResNet((3, 4, 6, 3), n, bottleneck=True, se=True),
    "densenet121": DenseNet121,
    "swin_tiny": lambda n: TimmNet("swin_tiny_patch4_window7_224", n),
    "swin_base": lambda n: TimmNet("swin_base_patch4_window7_224", n),
    "swinv2_tiny_mlp": lambda n: TimmNet("swinv2_tiny_window8_256", n, mlp=True),
}


def build(architecture, num_classes):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture!r}; available: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](num_classes)
