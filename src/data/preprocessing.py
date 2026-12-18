from torchvision import transforms
from torch.utils.data import DataLoader
from src.data.dataset import FlowerDataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transforms(image_size=224, pretrained=True, augmentation=True):
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if pretrained else ((.5,.5,.5),(.5,.5,.5))
    train_ops = [transforms.Resize((image_size, image_size))]
    if augmentation:
        train_ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
                      transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.15)]
    train_ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    eval_ops = [transforms.Resize((image_size, image_size)), transforms.ToTensor(),
                transforms.Normalize(mean, std)]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)

def make_loaders(train_records, val_records, test_records, batch_size=32, num_workers=2,
                 image_size=224, pretrained=True, augmentation=True):
    train_tf, eval_tf = build_transforms(image_size, pretrained, augmentation)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(FlowerDataset(train_records, train_tf), shuffle=True, **common),
        DataLoader(FlowerDataset(val_records, eval_tf), shuffle=False, **common),
        DataLoader(FlowerDataset(test_records, eval_tf), shuffle=False, **common)
    )
