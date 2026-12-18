import torch
import torch.nn as nn
from torchvision import models


def _replace_resnet_fc(model, num_classes, dropout=0.0):
    in_features = model.fc.in_features
    if dropout and dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    else:
        model.fc = nn.Linear(in_features, num_classes)


def build_pretrained(
    name,
    num_classes=104,
    weights="DEFAULT",
    freeze_backbone=True,
    dropout=0.4,
    aux_logits=False,
    transform_input=True,
):
    """Build VGG16, ResNet50, or GoogLeNet with consistent preprocessing and classifier dropout.

    For GoogLeNet, torchvision forces transform_input=True and aux_logits=False when
    weights="DEFAULT", whereas weights=None defaults to transform_input=False and
    aux_logits=True. We explicitly pass transform_input and aux_logits when weights=None
    so checkpoints always match their training architecture.
    """
    name = name.lower()
    if name not in {"vgg16", "resnet50", "googlenet"}:
        raise ValueError(f"Unsupported architecture: {name}")

    try:
        if name == "vgg16":
            model = models.vgg16(weights=weights)
        elif name == "resnet50":
            model = models.resnet50(weights=weights)
        else:
            if weights is None:
                model = models.googlenet(
                    weights=None,
                    aux_logits=aux_logits,
                    transform_input=transform_input,
                    init_weights=False,
                )
            else:
                model = models.googlenet(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load pretrained {name} weights. Check internet/cache and torchvision compatibility: {exc}"
        ) from exc

    if name == "vgg16":
        # Apply dropout hyperparameter to classifier Dropout layers
        if dropout is not None:
            for m in model.classifier.modules():
                if isinstance(m, nn.Dropout):
                    m.p = float(dropout)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False

    elif name == "resnet50":
        _replace_resnet_fc(model, num_classes, dropout=float(dropout or 0.0))
        if freeze_backbone:
            for n, p in model.named_parameters():
                if not n.startswith("fc."):
                    p.requires_grad = False

    else:  # googlenet
        if dropout is not None and hasattr(model, "dropout") and isinstance(model.dropout, nn.Dropout):
            model.dropout.p = float(dropout)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if getattr(model, "aux1", None) is not None:
            model.aux1.fc2 = nn.Linear(model.aux1.fc2.in_features, num_classes)
        if getattr(model, "aux2", None) is not None:
            model.aux2.fc2 = nn.Linear(model.aux2.fc2.in_features, num_classes)
        if freeze_backbone:
            for n, p in model.named_parameters():
                if not (n.startswith("fc.") or n.startswith("aux1.") or n.startswith("aux2.")):
                    p.requires_grad = False

    return model


def set_finetune_layers(model, name):
    """Unfreeze only the top semantic block(s) and classifier head for selective fine-tuning."""
    name = name.lower()
    for p in model.parameters():
        p.requires_grad = False

    if name == "vgg16":
        for p in model.features[24:].parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif name == "resnet50":
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
    elif name == "googlenet":
        for module_name in ["inception5a", "inception5b", "fc", "aux1", "aux2"]:
            module = getattr(model, module_name, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True

    return [n for n, p in model.named_parameters() if p.requires_grad]


def load_model_from_checkpoint(model_name, config, checkpoint_path, device, num_classes=104):
    """Load any saved CustomCNN or pretrained model checkpoint safely, automatically
    matching GoogLeNet aux_logits/transform_input and ResNet fc dropout structure."""
    from src.models.custom_cnn import CustomCNN

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = state["model"]
    name = model_name.lower()

    if name == "custom_cnn":
        model = CustomCNN(num_classes=num_classes, dropout=float(config.get("dropout", 0.35)))
    elif name == "googlenet":
        has_aux = any(k.startswith("aux1.") or k.startswith("aux2.") for k in sd.keys())
        transform_input = bool(config.get("transform_input", True))
        model = build_pretrained(
            "googlenet",
            num_classes=num_classes,
            weights=None,
            freeze_backbone=False,
            dropout=float(config.get("dropout", 0.4)),
            aux_logits=has_aux,
            transform_input=transform_input,
        )
    elif name == "resnet50":
        # Detect whether fc was wrapped in Sequential(Dropout, Linear)
        use_seq_fc = any(k.startswith("fc.1.") for k in sd.keys())
        drop = float(config.get("dropout", 0.0)) if use_seq_fc else 0.0
        model = build_pretrained(
            "resnet50",
            num_classes=num_classes,
            weights=None,
            freeze_backbone=False,
            dropout=drop,
        )
    else:
        model = build_pretrained(
            name,
            num_classes=num_classes,
            weights=None,
            freeze_backbone=False,
            dropout=float(config.get("dropout", 0.4)),
        )

    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def count_trainable_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}
