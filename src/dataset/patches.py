"""Histology patches for UNI feature extraction and spot-level prediction."""
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PatchDataset(Dataset):

    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as exc:
            raise RuntimeError(f'Cannot read required patch: {path}') from exc


class AlignedPatches(Dataset):
    def __init__(self, sections, names):
        self.sections = sections
        self.rows = [(name, row) for name in names for row in range(len(sections[name]["patches"]))]
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, row = self.rows[index]
        section = self.sections[name]
        with Image.open(section["patches"][row]) as image:
            if image.size != (224, 224):
                raise ValueError(f"Expected a 224x224 patch: {section['patches'][row]}")
            patch = self.transform(image.convert("RGB"))
        return patch, name + "+STimage-1K4M", torch.tensor(row)
