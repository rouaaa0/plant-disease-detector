"""The neural network and the image transforms it expects."""

import timm
import torch
from torchvision import transforms

from plantdx.config import IMAGE_SIZE, MODEL_NAME

# ImageNet colour statistics: the pre-trained network was trained on images
# normalised with these numbers, so we must normalise ours the same way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """Transfer learning: take a network that already "knows how to see"
    (trained on 1.2M ImageNet photos) and replace its last layer with one that
    outputs our plant-disease classes."""
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=num_classes)


def train_transforms(strong: bool = False) -> transforms.Compose:
    """Random changes applied to every training image (data augmentation).

    They make the model see a slightly different picture every epoch, so it
    learns the disease and not the exact pixels. `strong=True` adds the
    heavier changes (colour shifts, blur, random crops) that imitate photos
    taken outdoors with a phone, instead of in a lab on a plain background.
    """
    if not strong:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.3),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25),  # hide a random patch, like a finger or shadow
    ])


def eval_transforms() -> transforms.Compose:
    """No randomness at test time: just resize, centre-crop and normalise."""
    return transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
