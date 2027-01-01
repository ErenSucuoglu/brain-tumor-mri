import segmentation_models_pytorch as smp
import timm
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.base.initialization import initialize_decoder, initialize_head
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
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


# E5. The U-Net encoder starts from the same ResNet-50 weights as the classifier in E3.
SEGMENTERS = {
    "unet": (smp.Unet, "tu-resnet50.a1_in1k"),
    "segformer": (smp.Segformer, "mit_b2"),
}


def build_segmenter(name: str, pretrained: bool = True) -> nn.Module:
    """One output channel: the logit of "tumor" for every pixel, in the size of the input."""
    if name not in SEGMENTERS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(SEGMENTERS)}")
    build, encoder = SEGMENTERS[name]
    weights = True if encoder.startswith("tu-") else "imagenet"  # the name already says which
    return build(encoder, encoder_weights=weights if pretrained else None, classes=1)


class MultiTaskNet(nn.Module):
    """E6: a classifier from E3 whose encoder also feeds the U-Net decoder from E5.

    `classifier` is exactly the single-task model, so both have the same size and the same start
    weights, and the decoder can be dropped after training.
    """

    def __init__(self, name: str, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        self.classifier = build_classifier(name, num_classes, pretrained)
        channels = [f["num_chs"] for f in self.classifier.feature_info]
        # Swin starts at a quarter of the input size; the missing half-size level has no channels.
        self.missing = 5 - len(channels)
        self.decoder = UnetDecoder([3] + [0] * self.missing + channels, (256, 128, 64, 32, 16))
        self.mask_head = SegmentationHead(16, 1, kernel_size=3)
        initialize_decoder(self.decoder)
        initialize_head(self.mask_head)

    def forward(self, x):
        """Class logits (B x classes) and tumor logits (B x H x W)."""
        last, features = self.classifier.forward_intermediates(x)
        size = [s // 2 for s in x.shape[2:]]
        empty = [x.new_zeros(len(x), 0, *size)] * self.missing
        mask = self.mask_head(self.decoder([x, *empty, *features]))
        return self.classifier.forward_head(last), mask[:, 0]
