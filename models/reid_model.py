# models/reid_model.py
# OSNet-x1.0 — architecture verified key-by-key against osnet_x1_0_msmt17.pth

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import cv2
import logging
import os

from utils.config import REID_WEIGHTS

log = logging.getLogger(__name__)


# ── Primitives ────────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    """conv + bn + relu  — keys: .conv .bn"""
    def __init__(self, in_ch, out_ch, k, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ConvBn(nn.Module):
    """conv + bn (no relu) — keys: .conv .bn"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """
    Depthwise separable conv.
    Keys: .conv1 (pointwise) .conv2 (depthwise 3x3) .bn
    """
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 1, bias=False)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.bn    = nn.BatchNorm2d(ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))), inplace=True)


class ChannelGate(nn.Module):
    """
    Squeeze-excitation gate using Conv2d (not Linear).
    Keys: .fc1 (squeeze Conv2d) .fc2 (excite Conv2d)
    Reduction per stage:
      mid_ch=64  → fc1=(4,64,1,1)   fc2=(64,4,1,1)
      mid_ch=96  → fc1=(6,96,1,1)   fc2=(96,6,1,1)
      mid_ch=128 → fc1=(8,128,1,1)  fc2=(128,8,1,1)
    """
    def __init__(self, ch):
        super().__init__()
        mid = ch // 16
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x):
        w = self.gap(x)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class OSBlock(nn.Module):
    """
    OSNet block. Checkpoint attribute structure:
      conv1       ConvBnRelu  (bottleneck in)
      conv2a      LightConv3x3 (scale 1)
      conv2b      nn.Sequential of 2 LightConv3x3 (scale 2)
      conv2c      nn.Sequential of 3 LightConv3x3 (scale 3)
      conv2d      nn.Sequential of 4 LightConv3x3 (scale 4)
      gate        ChannelGate — ONE instance shared across all 4 streams.
                  Checkpoint stores exactly one 'gate' key per block.
      conv3       ConvBn (bottleneck out, no relu)
      downsample  ConvBn (skip, only when in_ch != out_ch)
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4   # 64, 96, or 128 depending on stage

        self.conv1  = ConvBnRelu(in_ch, mid, 1)

        self.conv2a = LightConv3x3(mid)
        self.conv2b = nn.Sequential(LightConv3x3(mid), LightConv3x3(mid))
        self.conv2c = nn.Sequential(LightConv3x3(mid), LightConv3x3(mid),
                                    LightConv3x3(mid))
        self.conv2d = nn.Sequential(LightConv3x3(mid), LightConv3x3(mid),
                                    LightConv3x3(mid), LightConv3x3(mid))

        # Single gate — checkpoint key is conv*.*.gate.* (not gate1/gate2/...)
        self.gate  = ChannelGate(mid)

        self.conv3 = ConvBn(mid, out_ch)

        self.downsample = ConvBn(in_ch, out_ch) if in_ch != out_ch else None

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = (self.gate(self.conv2a(x1)) +
               self.gate(self.conv2b(x1)) +
               self.gate(self.conv2c(x1)) +
               self.gate(self.conv2d(x1)))
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity, inplace=True)


class OSNet(nn.Module):
    """
    OSNet-x1.0 matching all 567 keys in osnet_x1_0_msmt17.pth.

    Stage channels (mid = out//4):
      conv2: in=64,  mid=64,  out=256
      conv3: in=256, mid=96,  out=384
      conv4: in=384, mid=128, out=512

    Transition after conv2 and conv3:
      conv2.2 = nn.Sequential( ConvBnRelu(256,256,1), AvgPool2d )
      conv3.2 = nn.Sequential( ConvBnRelu(384,384,1), AvgPool2d )
      Checkpoint key: conv2.2.0.conv / conv2.2.0.bn  (index 0 = ConvBnRelu)

    conv4 has NO transition pool — only 2 OSBlocks.

    Head:
      conv5: ConvBnRelu(512,512,1)
      gap:   AdaptiveAvgPool2d(1)
      fc:    Sequential( Linear(512,512), BN1d(512), ReLU )
             keys: fc.0 = Linear, fc.1 = BN1d
      classifier: Linear(512, 751)
    """
    def __init__(self, num_classes=751):
        super().__init__()

        self.conv1   = ConvBnRelu(3, 64, 7, s=2, p=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.conv2 = nn.Sequential(
            OSBlock(64, 256),
            OSBlock(256, 256),
            nn.Sequential(ConvBnRelu(256, 256, 1), nn.AvgPool2d(2, stride=2))
        )

        self.conv3 = nn.Sequential(
            OSBlock(256, 384),
            OSBlock(384, 384),
            nn.Sequential(ConvBnRelu(384, 384, 1), nn.AvgPool2d(2, stride=2))
        )

        self.conv4 = nn.Sequential(
            OSBlock(384, 512),
            OSBlock(512, 512),
        )

        self.conv5 = ConvBnRelu(512, 512, 1)
        self.gap   = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x   # 512-d embedding (before classifier)


# ── ReIDModel wrapper ─────────────────────────────────────────────────────────

class ReIDModel:
    """Body embeddings. Without the OSNet weights, `available` is False and every
    embedding is None: a general image model is not a usable substitute."""

    def __init__(self, weights_path=REID_WEIGHTS):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        if not os.path.exists(weights_path):
            log.warning("Body matching is OFF: %s not found. "
                        "Run: python -m scripts.download_weights", weights_path)
            return
        self.model = self._load(weights_path)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        log.info("Body model running on %s", self.device)

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        # The classifier is only used for training, and its size varies by dataset.
        state = {k.removeprefix("module."): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        model = OSNet()
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("classifier.")]
        if missing or unexpected:
            raise RuntimeError(f"{path} does not match OSNet x1.0: "
                               f"missing={missing[:3]} unexpected={unexpected[:3]}")
        # The published weights hold about 290,000 values too small to affect the
        # result, but CPUs handle such "denormal" numbers several times slower.
        with torch.no_grad():
            for p in model.parameters():
                p[p.abs() < 1e-20] = 0
        return model.to(self.device).eval()

    def get_embedding(self, image):
        if self.model is None or image is None or image.size == 0:
            return None
        h, w = image.shape[:2]
        if w < 40 or h < 80:
            return None
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            feat = self.model(self.transform(rgb).unsqueeze(0).to(self.device))
        emb = feat.squeeze().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None
