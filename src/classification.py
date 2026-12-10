"""Re-run the notebook image-classification experiments from the terminal."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ("resnet18", "vgg19", "vit_b_16")


class SpinalHead(nn.Module):
    def __init__(self, inputs, width, classes):
        super().__init__()
        half = inputs // 2
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(half + (width if index else 0), width), nn.ReLU())
            for index in range(4)
        )
        self.out = nn.Linear(4 * width, classes)

    def forward(self, x):
        halves = x.chunk(2, dim=1)
        stages = [self.layers[0](halves[0])]
        # Alternate input halves and carry the preceding stage into the next.
        for index, layer in enumerate(self.layers[1:], 1):
            stages.append(layer(torch.cat((halves[index % 2], stages[-1]), dim=1)))
        return self.out(torch.cat(stages, dim=1))


def build_model(backbone, head, classes):
    if backbone == "resnet18":
        model = models.resnet18(weights=None)
        if head == "spinal":
            model.fc = SpinalHead(model.fc.in_features, 128, classes)
        else:
            model.fc = nn.Linear(model.fc.in_features, classes)
    elif backbone == "vgg19":
        model = models.vgg19(weights=None)
        if head == "spinal":
            model.classifier = SpinalHead(model.classifier[0].in_features, 512, classes)
        else:
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    else:
        model = models.vit_b_16(weights=None, num_classes=classes)
        if head == "spinal":
            model.heads = SpinalHead(model.hidden_dim, 128, classes)
    return model


class NotebookClassOrder:
    """Map CIFAR labels to the notebook's lexically sorted numeric folders."""

    class_ids = sorted(range(100), key=str)
    target_index = {class_id: index for index, class_id in enumerate(class_ids)}

    def __call__(self, target):
        return self.target_index[target]


def load_split(args, split):
    training = split == "train"
    notebook = args.protocol == "notebook"
    if notebook and training:
        steps = [transforms.Resize((240, 240)), transforms.RandomRotation(15),
                 transforms.RandomCrop(224), transforms.RandomHorizontalFlip()]
    else:
        steps = [transforms.Resize((224, 224))]
        if training:
            steps += [transforms.RandomRotation(15), transforms.RandomHorizontalFlip()]
    if args.dataset == "smoke":
        steps += [transforms.Grayscale(3), transforms.ToTensor(),
                  transforms.Normalize([0.437743] * 3, [0.236011] * 3)]
        data = datasets.ImageFolder(args.data / split, transform=transforms.Compose(steps))
    elif args.dataset == "synthetic":
        # Independent deterministic splits for checking the complete CLI offline.
        data = datasets.FakeData(
            size=16, image_size=(3, 32, 32), num_classes=2,
            random_offset={"train": 0, "valid": 16, "test": 32}[split],
            transform=transforms.Compose([*steps, transforms.ToTensor()]),
        )
        data.classes = ["synthetic-0", "synthetic-1"]
    else:
        std = [0.267, 0.224 if notebook and training else 0.256, 0.276]
        steps += [transforms.ToTensor(), transforms.Normalize([0.507, 0.487, 0.441], std)]
        data = datasets.CIFAR100(args.data, train=split != "test",
                                 transform=transforms.Compose(steps), download=args.download)
    classes = data.classes
    if notebook:
        data.target_transform = NotebookClassOrder()
        classes = [classes[i] for i in NotebookClassOrder.class_ids]
    if args.dataset == "cifar100" and (split != "test" or notebook):
        indices = [i for i in range(len(data))
                   if split == "test" or (i % 10 == 4) == (split == "valid")]
        if notebook:
            # The notebook saved PNGs and read them in ImageFolder's path order.
            indices.sort(key=lambda i: (str(data.targets[i]), str(i) + ".png"))
        data = Subset(data, indices)
    if args.limit:
        ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(2023))
        data = Subset(data, ids[:args.limit].tolist())
    return DataLoader(data, batch_size=args.batch_size, shuffle=training or notebook,
                      num_workers=args.workers), classes


def run_split(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            loss_sum += loss.item() * len(labels)
    return {"images": total, "loss": loss_sum / total, "accuracy": correct / total}


def save_atomic(path, writer, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer(file)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def wait_for_cifar100(root, seconds):
    deadline = time.monotonic() + seconds
    print(f"Waiting for CIFAR-100 dataset at {root}", flush=True)
    while True:
        try:
            datasets.CIFAR100(root, download=False)
            return
        except (RuntimeError, EOFError):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CIFAR-100 dataset did not become ready at {root}") from None
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--dataset", choices=("synthetic", "smoke", "cifar100"), default="smoke")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-100 when requested")
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    parser.add_argument("--head", choices=("spinal", "original"), default="spinal")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Limit each split for an execution check")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--protocol", choices=("runtime", "notebook"), default="runtime")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--results", type=Path, help="Save epoch metrics and the best checkpoint's final test metrics")
    parser.add_argument("--wait-for-data", type=int, default=0, metavar="SECONDS",
                        help="Wait for a separate CIFAR-100 download")
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Epochs, batch size, threads and limit must be positive")
    if args.workers < 0 or (args.protocol == "notebook" and args.dataset != "cifar100"):
        parser.error("Use nonnegative workers and select CIFAR-100 for the notebook protocol.")
    args.data = args.data or ROOT / "data" / ("smoke_dataset" if args.dataset == "smoke" else "cifar100")
    torch.manual_seed(2023)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.command == "evaluate":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        args.protocol = checkpoint.get("protocol", args.protocol)
        if args.dataset != checkpoint["dataset"]:
            parser.error("Dataset does not match the checkpoint")
        test, classes = load_split(args, "test")
        if classes != checkpoint["classes"]:
            parser.error("Class labels do not match the checkpoint")
        model = build_model(checkpoint["backbone"], checkpoint["head"], len(classes)).to(device)
        model.load_state_dict(checkpoint["weights"])
        print(json.dumps({"test": run_split(model, test, device)}))
        return
    if args.checkpoint.exists():
        parser.error("Checkpoint already exists. Choose a new path.")
    if args.results and (args.results.exists() or args.results.resolve() == args.checkpoint.resolve()):
        parser.error("Choose a new results path separate from the checkpoint.")
    if args.wait_for_data:
        if args.dataset != "cifar100" or args.download or args.wait_for_data < 0:
            parser.error("--wait-for-data requires CIFAR-100 and a separate download")
        wait_for_cifar100(args.data, args.wait_for_data)
    train, classes = load_split(args, "train")
    valid, valid_classes = load_split(args, "valid")
    if classes != valid_classes:
        parser.error("Training and validation classes differ")
    model = build_model(args.backbone, args.head, len(classes)).to(device)
    learning_rate = 0.001 if args.protocol == "notebook" else 0.0001
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    best_accuracy = -1.0
    results = {"status": "training", "dataset": args.dataset, "backbone": args.backbone,
               "head": args.head, "device": args.device, "requested_epochs": args.epochs,
               "protocol": args.protocol, "learning_rate": learning_rate,
               "batch_size": args.batch_size, "workers": args.workers, "seed": 2023,
               "checkpoint": str(args.checkpoint), "epochs": []}
    if args.protocol == "notebook":
        notebook_test, test_classes = load_split(args, "test")
        if classes != test_classes:
            parser.error("Training and test classes differ")
    if args.results:
        save_atomic(args.results, lambda file: json.dump(results, file, indent=2), "w")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_split(model, train, device, optimizer)
        valid_metrics = run_split(model, valid, device)
        scheduler.step()
        record = {"epoch": epoch, "train": train_metrics, "validation": valid_metrics}
        results["epochs"].append(record)
        if valid_metrics["accuracy"] > best_accuracy:
            best_accuracy = valid_metrics["accuracy"]
            results["best_epoch"] = epoch
            save_atomic(args.checkpoint, lambda file: torch.save(
                {"weights": model.state_dict(), "dataset": args.dataset,
                 "backbone": args.backbone, "head": args.head, "classes": classes,
                 "protocol": args.protocol}, file
            ), "wb")
            if args.protocol == "notebook":
                record["test"] = run_split(model, notebook_test, device)
        print(json.dumps(record), flush=True)
        if args.results:
            save_atomic(args.results, lambda file: json.dump(results, file, indent=2), "w")
    if args.results:
        test, test_classes = load_split(args, "test")
        if classes != test_classes:
            parser.error("Training and test classes differ")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["weights"])
        results.update(status="complete", test=run_split(model, test, device))
        save_atomic(args.results, lambda file: json.dump(results, file, indent=2), "w")
        print(json.dumps({"test": results["test"], "best_epoch": results["best_epoch"]}), flush=True)
