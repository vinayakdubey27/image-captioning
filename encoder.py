"""The encoder: a pre-trained ResNet50 that turns an image into 2048 numbers.
We never train it. We only use it to read images."""

import torch
from torch import nn
from torchvision import models


def get_device():
    """Use the GPU if PyTorch can see one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder(device):
    """Load ResNet50 trained on ImageNet and remove its final classification layer."""
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()   # keep the 2048-number feature vector, drop the 1000-class layer
    model.eval()               # evaluation mode (no training behaviour)
    for param in model.parameters():
        param.requires_grad = False   # frozen: these weights are never updated
    # weights.transforms() resizes and normalises images exactly how ResNet expects
    return model.to(device), weights.transforms()


@torch.no_grad()
def encode_images(encoder, transform, images, device):
    """Take a list of PIL images, return a tensor of shape (number_of_images, 2048)."""
    batch = torch.stack([transform(image) for image in images]).to(device)
    return encoder(batch).cpu()