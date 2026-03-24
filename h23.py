import os
import random
import time
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18

from sklearn.metrics import confusion_matrix, classification_report


# =========================
# 1. Config
# =========================
SEED       = 42
BATCH_SIZE = 256        # GPU 够用可以开更大，加速训练
EPOCHS     = 15
LR         = 1e-3
NUM_WORKERS = 4         # 服务器一般可以开到 4~8

GPU_ID = 0              # ← 改这里指定用哪块卡，0/1/2/3...
DEVICE = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")

SAVE_DIR = "./hw3_outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

# 打印一下确认用的是哪块卡
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU name: {torch.cuda.get_device_name(GPU_ID)}")
    torch.backends.cudnn.benchmark = True  # 卷积自动寻找最优算法，ResNet 有明显加速


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================
# 2. Data
# =========================
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

train_set = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=False, transform=train_transform
)
test_set = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=False, transform=test_transform
)

# pin_memory=True：数据提前锁页内存，传 GPU 更快
train_loader = DataLoader(
    train_set, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=True
)
test_loader = DataLoader(
    test_set, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True
)

classes = train_set.classes
num_classes = len(classes)


def show_samples(dataset, save_path, n=8):
    fig, axes = plt.subplots(1, n, figsize=(16, 3))
    for i in range(n):
        img, label = dataset[i]
        img = img.numpy().transpose(1, 2, 0)
        mean = np.array([0.4914, 0.4822, 0.4465])
        std  = np.array([0.2023, 0.1994, 0.2010])
        img  = std * img + mean
        img  = np.clip(img, 0, 1)
        axes[i].imshow(img)
        axes[i].set_title(classes[label])
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


show_samples(train_set, os.path.join(SAVE_DIR, "cifar10_samples.png"))


# =========================
# 3. Models
# =========================
class MLPClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CIFARResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.model = resnet18(weights=None, num_classes=num_classes)
        self.model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()

    def forward(self, x):
        return self.model(x)


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=256):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class TinyViT(nn.Module):
    def __init__(
        self,
        img_size=32, patch_size=4, in_chans=3, num_classes=10,
        embed_dim=256, depth=6, num_heads=8, mlp_ratio=4.0, dropout=0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed  = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout    = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        B = x.size(0)
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embed
        x = self.dropout(x)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


def get_model(name):
    if name == "mlp":
        return MLPClassifier(num_classes=num_classes)
    elif name == "resnet":
        return CIFARResNet18(num_classes=num_classes)
    elif name == "vit":
        return TinyViT(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")


# =========================
# 4. Train / Eval（含 AMP 混合精度）
# =========================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total   = 0

    for images, labels in loader:
        # non_blocking=True：和 pin_memory 配合，异步传输，减少等待
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # autocast：自动把部分运算降成 fp16，速度更快，显存更省
        with autocast():
            outputs = model(images)
            loss    = criterion(outputs, labels)

        # scaler：防止 fp16 数值下溢
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        preds    = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total   = 0
    all_preds  = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, np.array(all_labels), np.array(all_preds)


def compute_per_class_accuracy(y_true, y_pred, class_names):
    per_class_acc = {}
    for i, cls_name in enumerate(class_names):
        idx = (y_true == i)
        if idx.sum() == 0:
            per_class_acc[cls_name] = 0.0
        else:
            per_class_acc[cls_name] = float((y_pred[idx] == y_true[idx]).mean())
    return per_class_acc


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_per_class_accuracy(per_class_acc, save_path, title="Per-Class Accuracy"):
    names  = list(per_class_acc.keys())
    values = list(per_class_acc.values())
    order  = np.argsort(values)
    names  = [names[i]  for i in order]
    values = [values[i] for i in order]
    plt.figure(figsize=(10, 5))
    plt.bar(names, values)
    plt.ylim(0, 1.0)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_experiment(model_name):
    print(f"\n========== Training {model_name.upper()} ==========")
    model     = get_model(model_name).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler    = GradScaler()   # AMP 专用 scaler

    best_acc = 0.0
    history  = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    for epoch in range(1, EPOCHS + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, DEVICE
        )
        test_loss, test_acc, y_true, y_pred = evaluate(
            model, test_loader, criterion, DEVICE
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                model.state_dict(),
                os.path.join(SAVE_DIR, f"{model_name}_best.pth")
            )

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}]  "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
            f"Time: {time.time() - start:.1f}s"
        )

    # 用最优 checkpoint 做最终评估
    model.load_state_dict(
        torch.load(
            os.path.join(SAVE_DIR, f"{model_name}_best.pth"),
            map_location=DEVICE,
            weights_only=True   # 消除 PyTorch 2.x 的 warning
        )
    )
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, DEVICE)
    per_class_acc = compute_per_class_accuracy(y_true, y_pred, classes)

    plot_confusion_matrix(
        y_true, y_pred, classes,
        os.path.join(SAVE_DIR, f"{model_name}_confusion_matrix.png")
    )
    plot_per_class_accuracy(
        per_class_acc,
        os.path.join(SAVE_DIR, f"{model_name}_per_class_accuracy.png"),
        title=f"{model_name.upper()} Per-Class Accuracy"
    )

    plt.figure(figsize=(10, 4))
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["test_acc"],  label="Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name.upper()} Accuracy Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"{model_name}_acc_curve.png"), dpi=200)
    plt.close()

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    return {
        "model":         model_name,
        "test_acc":      float(test_acc),
        "per_class_acc": per_class_acc,
    }


# =========================
# 5. Main
# =========================
if __name__ == "__main__":
    results = []
    for model_name in ["mlp", "resnet", "vit"]:
        result = run_experiment(model_name)
        results.append(result)

    model_names = [r["model"].upper() for r in results]
    accs        = [r["test_acc"]      for r in results]

    plt.figure(figsize=(6, 4))
    plt.bar(model_names, accs)
    plt.ylim(0, 1.0)
    plt.ylabel("Test Accuracy")
    plt.title("Model Comparison on CIFAR-10")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "model_comparison.png"), dpi=200)
    plt.close()

    print("\n========== Final Summary ==========")
    for r in results:
        print(f"{r['model'].upper():>8s}: Test Accuracy = {r['test_acc']:.4f}")
