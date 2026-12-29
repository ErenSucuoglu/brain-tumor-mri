import timm
from torch import nn

from btmri.config import load_config


class BaselineCNN(nn.Module):
    """4-block CNN trained from scratch: the lower bound without pretraining."""

    def __init__(self, num_classes: int = 4, widths=(32, 64, 128, 256)):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in widths:
            blocks += [
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_ch, num_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_classifier(name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Build one of the classifiers listed in configs/models.yaml."""
    models = load_config("models")
    if name not in models:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(models)}")
    timm_name = models[name]["timm"]
    if timm_name is None:
        return BaselineCNN(num_classes)
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)
