# -*- coding: utf-8 -*-

!pip install segmentation_models_pytorch timm -q

import kagglehub
kagglehub.login()

# Google Drive
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

import os
import copy
import random
import math
from pathlib import Path
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torch.cuda.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from tqdm.auto import tqdm
import gc

# Download Dataset
competition_path = kagglehub.competition_download("dl-lab-3-product-segmentation")
DATA_ROOT        = Path(competition_path) / "train"
TEST_IMAGES_DIR  = Path(competition_path) / "test_images"
print(f"✅ Датасет: {competition_path}\n")

# Config
IMG_SIZE        = 640
BATCH_SIZE      = 4
ACCUM_STEPS     = 3
NUM_EPOCHS      = 60
WARMUP_EPOCHS   = 5
LR              = 3e-4
MIN_LR          = 1e-6
WEIGHT_DECAY    = 1e-4
VAL_RATIO       = 0.15
NUM_WORKERS     = 4
SEED            = 42

ENCODER_NAME    = "tu-tf_efficientnetv2_m"
ENCODER_WEIGHTS = "imagenet"

SWA_START       = 48
SWA_LR          = 5e-6
EMA_DECAY       = 0.999

COPY_PASTE_P    = 0.4

DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS          = torch.cuda.device_count()
print(f"Device: {DEVICE} | GPUs available: {N_GPUS}")

DRIVE_CHECKPOINTS = Path("/content/drive/MyDrive/dl_lab3_product_seg_checkpoints_v3")
DRIVE_CHECKPOINTS.mkdir(parents=True, exist_ok=True)

def get_encoder_preprocessing_params():
    params = smp.encoders.get_preprocessing_params(ENCODER_NAME, ENCODER_WEIGHTS)
    mean = params.get("mean", [0.485, 0.456, 0.406])
    std  = params.get("std",  [0.229, 0.224, 0.225])
    print(f"Encoder normalization  mean={mean}  std={std}")
    return mean, std

ENCODER_MEAN, ENCODER_STD = get_encoder_preprocessing_params()


# Utils
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def dice_score(logits: torch.Tensor, targets: torch.Tensor,
               threshold: float = 0.5, eps: float = 1e-7) -> float:
    probs   = torch.sigmoid(logits)
    preds   = (probs > threshold).float().view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter   = (preds * targets).sum(dim=1)
    return ((2 * inter + eps) / (preds.sum(1) + targets.sum(1) + eps)).mean().item()


def iou_score(logits: torch.Tensor, targets: torch.Tensor,
              threshold: float = 0.5, eps: float = 1e-7) -> float:
    probs   = torch.sigmoid(logits)
    preds   = (probs > threshold).float().view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter   = (preds * targets).sum(dim=1)
    union   = preds.sum(1) + targets.sum(1) - inter
    return ((inter + eps) / (union + eps)).mean().item()


@torch.no_grad()
def find_optimal_threshold(model: nn.Module, loader: DataLoader,
                            device: str,
                            thresholds: np.ndarray | None = None) -> float:
    """
    Перебирает threshold на валидационной выборке и возвращает
    значение, максимизирующее среднее Dice.
    """
    if thresholds is None:
        thresholds = np.arange(0.25, 0.80, 0.025)

    all_probs, all_targets = [], []
    model.eval()
    for images, masks in tqdm(loader, desc="Threshold sweep", leave=False):
        images = images.to(device)
        with autocast():
            logits = model(images)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(masks.cpu().numpy())

    P = np.concatenate(all_probs,   axis=0).reshape(sum(p.shape[0] for p in all_probs),   -1)
    T = np.concatenate(all_targets, axis=0).reshape(sum(t.shape[0] for t in all_targets), -1)

    best_thr, best_dice = 0.5, 0.0
    for thr in thresholds:
        preds = (P > thr).astype(np.float32)
        inter = (preds * T).sum(axis=1)
        d     = np.mean((2 * inter + 1e-7) / (preds.sum(1) + T.sum(1) + 1e-7))
        if d > best_dice:
            best_dice, best_thr = d, float(thr)

    print(f"Оптимальный threshold: {best_thr:.3f}  ->  val Dice = {best_dice:.5f}")
    return best_thr


# Augmentations
train_transform = A.Compose([
    A.OneOf([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE),
                            scale=(0.5, 1.0), ratio=(0.75, 1.33)),
    ], p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.15,
                       rotate_limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.8),
                       
    # Геометрические деформации — важны для объектов произвольной формы
    A.OneOf([
        A.ElasticTransform(p=1.0),
        A.GridDistortion(num_steps=5, p=1.0),
        A.OpticalDistortion(p=1.0),
    ], p=0.35),

    # Фотометрические искажения
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=25,
                         val_shift_limit=15, p=0.5),
    A.OneOf([
        A.GaussNoise(p=1.0),
        A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
    ], p=0.3),
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        A.MedianBlur(blur_limit=5, p=1.0),
        A.Sharpen(alpha=(0.2, 0.5), p=1.0),
    ], p=0.3),
    A.RandomShadow(shadow_roi=(0, 0.0, 1, 1.0), p=0.2),
    
    A.CoarseDropout(
        max_holes=8, max_height=64, max_width=64,
        min_holes=1, min_height=16, min_width=16,
        fill_value=0, mask_fill_value=0, p=0.3,
    ),
    A.Normalize(mean=ENCODER_MEAN, std=ENCODER_STD),
    ToTensorV2(),
], p=1.0)

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=ENCODER_MEAN, std=ENCODER_STD),
    ToTensorV2(),
])


# Dataset
def _collect_samples(images_dir: Path, masks_dir: Path):
    """Собирает пары (img_path, mask_path), поддерживает разные расширения."""
    samples = []
    for mask_path in sorted(masks_dir.glob("*.png")):
        stem = mask_path.stem
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            img_path = images_dir / f"{stem}{ext}"
            if img_path.exists():
                samples.append((img_path, mask_path))
                break
    return samples


class BinarySegDataset(Dataset):
    """
    Простой датасет без общего состояния трансформов.
    """
    def __init__(self, samples: list, transform: A.Compose):
        self.samples   = samples
        self.transform = transform

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask  = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        aug   = self.transform(image=image, mask=mask)
        image = aug["image"].float()                     # [C, H, W]
        mask  = (aug["mask"] > 0).float().unsqueeze(0)   # [1, H, W]
        return image, mask


class CopyPasteDataset(Dataset):
    """
    Обёртка над датасетом, реализующая Copy-Paste аугментацию.
    Алгоритм: с вероятностью p берём случайное изображение из датасета
    и вставляем его объект (маска=1) поверх текущего изображения.
    Объединяем маски через OR. Это добавляет инвариантность к фону
    и случайному совместному появлению объектов.
    """
    def __init__(self, base_dataset: Dataset, p: float = 0.4):
        self.base = base_dataset
        self.p    = p

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        image, mask = self.base[idx]

        if random.random() < self.p:
            idx2         = random.randint(0, len(self.base) - 1)
            image2, mask2 = self.base[idx2]

            # Вставляем пиксели image2 туда, где mask2=1
            image = image * (1.0 - mask2) + image2 * mask2
            mask  = (mask + mask2).clamp(0.0, 1.0)

        return image, mask


def build_datasets(data_root: Path):
    """Строит независимые train/val датасеты (исправляет баг baseline)."""
    all_samples = _collect_samples(data_root / "images", data_root / "masks")
    print(f"Найдено {len(all_samples)} пар изображений")

    # Фиксированный shuffle для воспроизводимости
    rng = random.Random(SEED)
    rng.shuffle(all_samples)

    val_n          = int(len(all_samples) * VAL_RATIO)
    train_samples  = all_samples[val_n:]
    val_samples    = all_samples[:val_n]

    train_ds = BinarySegDataset(train_samples, train_transform)
    train_ds = CopyPasteDataset(train_ds, p=COPY_PASTE_P)
    val_ds   = BinarySegDataset(val_samples,   val_transform)

    print(f"   Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_ds, val_ds


# ====================== LOSS ======================
class FocalLoss(nn.Module):
    """Focal loss - автоматически усиливает градиент на сложных пикселях (граница)."""
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce    = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt     = torch.exp(-bce)
        focal  = self.alpha * (1.0 - pt) ** self.gamma * bce
        return focal.mean()


class CombinedLoss(nn.Module):
    """
    Dice (0.4) + Focal (0.3) + Lovász (0.2) + Boundary (0.1)
    Focal вместо BCE лучше работает с дисбалансом фон/объект на границах.
    """
    def __init__(self,
                 dice_w: float     = 0.4,
                 focal_w: float    = 0.3,
                 lovasz_w: float   = 0.2,
                 boundary_w: float = 0.1):
        super().__init__()
        self.dice       = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.focal      = FocalLoss(gamma=2.0, alpha=0.25)
        self.lovasz     = smp.losses.LovaszLoss(mode="binary", from_logits=True)
        self.dice_w     = dice_w
        self.focal_w    = focal_w
        self.lovasz_w   = lovasz_w
        self.boundary_w = boundary_w

        # Sobel ядра - регистрируем как буфер, чтобы они оставались на нужном устройстве
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _boundary_loss(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        edge_gt   = torch.sqrt(
            F.conv2d(masks,                  self.sobel_x, padding=1) ** 2 +
            F.conv2d(masks,                  self.sobel_y, padding=1) ** 2 + 1e-8
        )
        edge_pred = torch.sqrt(
            F.conv2d(torch.sigmoid(logits),  self.sobel_x, padding=1) ** 2 +
            F.conv2d(torch.sigmoid(logits),  self.sobel_y, padding=1) ** 2 + 1e-8
        )
        return F.mse_loss(edge_pred, edge_gt)

    def forward(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        loss = (self.dice_w   * self.dice(logits, masks)   +
                self.focal_w  * self.focal(logits, masks)  +
                self.lovasz_w * self.lovasz(logits, masks))
        if self.boundary_w > 0.0:
            loss = loss + self.boundary_w * self._boundary_loss(logits, masks)
        return loss


# EMA
class EMA:
    """
    Exponential Moving Average весов модели.
    EMA-модель используется для валидации и финального инференса
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = copy.deepcopy(model)
        self.model.eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        src = model.module if isinstance(model, nn.DataParallel) else model
        for ema_p, src_p in zip(self.model.parameters(), src.parameters()):
            ema_p.data.mul_(self.decay).add_(src_p.data, alpha=1.0 - self.decay)
        for ema_b, src_b in zip(self.model.buffers(), src.buffers()):
            ema_b.data.copy_(src_b.data)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)


# Model
def build_model() -> nn.Module:
    """
    UnetPlusPlus + tu-tf_efficientnetv2_s encoder + scSE decoder attention.
    """
    model = smp.UnetPlusPlus(
        encoder_name           = ENCODER_NAME,
        encoder_weights        = ENCODER_WEIGHTS,
        in_channels            = 3,
        classes                = 1,
        activation             = None,
        decoder_attention_type = "scse",
    )
    return model


# Scheduler
def build_scheduler(optimizer: torch.optim.Optimizer,
                    warmup_epochs: int,
                    total_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Linear warmup -> cosine annealing.
    Warmup стабилизирует начало обучения для больших энкодеров.
    """
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(MIN_LR / LR, cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# Training
def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module,
                    scaler: GradScaler,
                    ema: EMA,
                    device: str,
                    epoch: int,
                    accum_steps: int = ACCUM_STEPS) -> dict:

    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    model.train()
    running_loss = running_dice = running_iou = 0.0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(loader), total=len(loader),
                desc=f"Epoch {epoch} [Train]", leave=False)

    for step, (images, masks) in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        with autocast():
            logits = model(images)
            loss   = loss_fn(logits, masks) / accum_steps

        scaler.scale(loss).backward()

        # Шаг оптимизатора только после накопления нужного числа градиентов
        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)    # обновляем EMA после каждого шага оптимизатора

        with torch.no_grad():
            running_loss += loss.item() * accum_steps
            running_dice += dice_score(logits.detach(), masks)
            running_iou  += iou_score(logits.detach(), masks)
        pbar.set_postfix({"loss": f"{loss.item() * accum_steps:.4f}"})

    n = len(loader)
    return {"loss": running_loss / n, "dice": running_dice / n, "iou": running_iou / n}


@torch.no_grad()
def validate_one_epoch(model: nn.Module,
                       loader: DataLoader,
                       loss_fn: nn.Module,
                       device: str,
                       epoch: int,
                       threshold: float = 0.5) -> dict:
    model.eval()
    running_loss = running_dice = running_iou = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        with autocast():
            logits = model(images)
            loss   = loss_fn(logits, masks)
        running_loss += loss.item()
        running_dice += dice_score(logits, masks, threshold=threshold)
        running_iou  += iou_score(logits, masks, threshold=threshold)

    n = len(loader)
    return {"loss": running_loss / n, "dice": running_dice / n, "iou": running_iou / n}


# Main
def main():
    seed_everything(SEED)
    torch.cuda.empty_cache(); gc.collect()
    print("Память очищена\n")

    # Данные
    train_ds, val_ds = build_datasets(DATA_ROOT)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              drop_last=True, persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=True)

    # Модель
    model = build_model().to(DEVICE)
    if N_GPUS > 1:
        print(f"⚡ DataParallel: используем {N_GPUS} GPU")
        model = nn.DataParallel(model)

    # EMA
    ema = EMA(model.module if isinstance(model, nn.DataParallel) else model,
              decay=EMA_DECAY)

    # SWA
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    swa_model = AveragedModel(raw_model)

    # Оптимизатор и scheduler
    loss_fn   = CombinedLoss().to(DEVICE)
    optimizer = torch.optim.AdamW(raw_model.parameters(),
                                  lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler     = build_scheduler(optimizer, WARMUP_EPOCHS, NUM_EPOCHS)
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR, anneal_epochs=5)
    scaler        = GradScaler()

    # Восстановление из чекпоинта
    last_ckpt = DRIVE_CHECKPOINTS / "last.pth"
    start_epoch, best_val_dice, best_threshold = 1, -1.0, 0.5

    if last_ckpt.exists():
        print(f"Восстанавливаем из {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=DEVICE)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch    = ckpt.get("epoch", 0) + 1
        best_val_dice  = ckpt.get("best_val_dice", -1.0)
        best_threshold = ckpt.get("best_threshold", 0.5)

    # Обучение
    print("Начинаем обучение\n")
    for epoch in range(start_epoch, NUM_EPOCHS + 1):

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, ema, DEVICE, epoch
        )

        # Валидация всегда по сырой модели - стабильно на всех эпохах.
        # EMA используем только для сохранения чекпоинта и инференса.
        val_metrics = validate_one_epoch(
            raw_model, val_loader, loss_fn, DEVICE, epoch,
            threshold=best_threshold
        )
        val_model = raw_model

        # SWA или обычный scheduler
        if epoch >= SWA_START:
            swa_model.update_parameters(raw_model)
            swa_scheduler.step()
        else:
            scheduler.step()

        torch.cuda.empty_cache(); gc.collect()

        print(f"\nEpoch {epoch:03d}/{NUM_EPOCHS} | "
              f"Train Dice: {train_metrics['dice']:.4f} | "
              f"Val Dice: {val_metrics['dice']:.4f} | "
              f"Val IoU: {val_metrics['iou']:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}\n")

        # Сохранение last
        torch.save({
            "epoch":               epoch,
            "model_state_dict":    raw_model.state_dict(),
            "ema_state_dict":      ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict":   scaler.state_dict(),
            "best_val_dice":       best_val_dice,
            "best_threshold":      best_threshold,
        }, DRIVE_CHECKPOINTS / "last.pth")

        # Сохранение best (по EMA)
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            # Обновляем threshold раз в несколько эпох на val
            if epoch % 5 == 0 or epoch == NUM_EPOCHS:
                best_threshold = find_optimal_threshold(
                    val_model, val_loader, DEVICE
                )
            # До эпохи 10 сохраняем сырую модель, после - EMA
            ckpt_weights = ema.state_dict() if epoch >= 10 else raw_model.state_dict()
            torch.save({
                "epoch":            epoch,
                "model_state_dict": ckpt_weights,
                "val_dice":         best_val_dice,
                "best_threshold":   best_threshold,
            }, DRIVE_CHECKPOINTS / "best.pth")
            print(f"Новый лучший результат! val_dice = {best_val_dice:.5f} "
                  f"(threshold={best_threshold:.3f})\n")

    # Финальный шаг SWA: обновить BatchNorm-статистики
    if NUM_EPOCHS >= SWA_START:
        print("Обновляем BN-статистики SWA-модели")
        # Отдельный loader без drop_last для корректного обновления BN
        bn_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS)
        update_bn(bn_loader, swa_model, device=DEVICE)
        torch.save({"model_state_dict": swa_model.module.state_dict()},
                   DRIVE_CHECKPOINTS / "swa_final.pth")
        print("SWA чекпоинт сохранён: swa_final.pth")

    print(f"\nОбучение завершено! Лучший val_dice = {best_val_dice:.5f}")


# ====================== POST-PROCESSING ======================
def postprocess_mask(mask: np.ndarray, min_area: int = 500) -> np.ndarray:
    """
    Connected Component Analysis: убираем компоненты меньше min_area пикселей.
    Также закрываем дыры (MORPH_CLOSE) и убираем шум (MORPH_OPEN).
    """
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((3, 3), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            result[labels == lbl] = 1

    return result


# ====================== INFERENCE + TTA ======================
def inference_tta(use_swa: bool = False):
    """
    Улучшенный TTA: 4 флипа x 3 масштаба = 12 предсказаний.
    Опционально использует SWA-модель вместо EMA-best.
    """
    if use_swa and (DRIVE_CHECKPOINTS / "swa_final.pth").exists():
        ckpt_path = DRIVE_CHECKPOINTS / "swa_final.pth"
        print("Используем SWA-модель для инференса")
    else:
        ckpt_path = DRIVE_CHECKPOINTS / "best.pth"
        print("Используем EMA-best модель для инференса")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = build_model()
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE).eval()

    best_threshold = ckpt.get("best_threshold", 0.5)
    print(f"   Threshold: {best_threshold:.3f}")

    # Transforms для инференса
    infer_norm = A.Compose([A.Normalize(mean=ENCODER_MEAN, std=ENCODER_STD)])

    def preprocess(img: np.ndarray, size: int) -> torch.Tensor:
        img = cv2.resize(img, (size, size))
        img = infer_norm(image=img)["image"]
        return torch.from_numpy(img.transpose(2, 0, 1)).float()

    image_paths = sorted(
        p for p in TEST_IMAGES_DIR.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    # 4 флипа x 3 масштаба = 12 TTA-вариантов
    flip_fns = [
        (lambda x: x,           lambda x: x),            # original
        (lambda x: cv2.flip(x, 1), lambda x: cv2.flip(x, 1)),   # H-flip
        (lambda x: cv2.flip(x, 0), lambda x: cv2.flip(x, 0)),   # V-flip
        (lambda x: cv2.flip(x, -1), lambda x: cv2.flip(x, -1)), # HV-flip
    ]
    scales = [512, 640, 768]

    rows = []
    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="🔮 Inference + TTA"):
            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            preds = []

            for (fwd, inv), scale in [(f, s) for f in flip_fns for s in scales]:
                inp = fwd(img)
                t   = preprocess(inp, scale).unsqueeze(0).to(DEVICE)
                with autocast():
                    prob = torch.sigmoid(model(t)[0, 0]).float().cpu().numpy()
                prob = cv2.resize(prob.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                prob = inv(prob)
                preds.append(prob)

            avg_prob = np.mean(preds, axis=0)
            mask     = (avg_prob > best_threshold).astype(np.uint8)
            mask     = postprocess_mask(mask, min_area=300)

            rows.append({
                "ImageId": img_path.name,
                "mask":    json.dumps(mask.tolist(), separators=(",", ":")),
            })

    import pandas as pd
    output_csv = "submission_v3.csv"
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Submission сохранён: {output_csv}")

    # Для надёжности - ещё раз запускаем с SWA если доступен, усредняем
    if not use_swa and (DRIVE_CHECKPOINTS / "swa_final.pth").exists():
        print("\nЗапускаем ансамбль EMA + SWA")
        inference_tta_ensemble()


def inference_tta_ensemble():
    """Ансамблирует EMA-best и SWA-модель"""
    models = []
    thresholds = []

    for fname in ("best.pth", "swa_final.pth"):
        ckpt_path = DRIVE_CHECKPOINTS / fname
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        m    = build_model()
        m.load_state_dict(ckpt["model_state_dict"])
        m    = m.to(DEVICE).eval()
        models.append(m)
        thresholds.append(ckpt.get("best_threshold", 0.5))

    if len(models) < 2:
        return

    best_threshold = float(np.mean(thresholds))
    infer_norm = A.Compose([A.Normalize(mean=ENCODER_MEAN, std=ENCODER_STD)])

    def preprocess(img, size):
        img = cv2.resize(img, (size, size))
        img = infer_norm(image=img)["image"]
        return torch.from_numpy(img.transpose(2, 0, 1)).float()

    flip_fns = [
        (lambda x: x,             lambda x: x),
        (lambda x: cv2.flip(x, 1),lambda x: cv2.flip(x, 1)),
        (lambda x: cv2.flip(x, 0),lambda x: cv2.flip(x, 0)),
        (lambda x: cv2.flip(x,-1),lambda x: cv2.flip(x,-1)),
    ]
    scales = [512, 640, 768]
    image_paths = sorted(
        p for p in TEST_IMAGES_DIR.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    rows = []
    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="Ensemble inference"):
            img  = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            all_preds = []

            for model in models:
                for (fwd, inv), scale in [(f, s) for f in flip_fns for s in scales]:
                    inp  = fwd(img)
                    t    = preprocess(inp, scale).unsqueeze(0).to(DEVICE)
                    with autocast():
                        prob = torch.sigmoid(model(t)[0, 0]).float().cpu().numpy()
                    prob = cv2.resize(prob.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                    all_preds.append(inv(prob))

            avg_prob = np.mean(all_preds, axis=0)
            mask     = (avg_prob > best_threshold).astype(np.uint8)
            mask     = postprocess_mask(mask, min_area=300)

            rows.append({
                "ImageId": img_path.name,
                "mask":    json.dumps(mask.tolist(), separators=(",", ":")),
            })

    import pandas as pd
    output_csv = "submission_v3_ensemble.csv"
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Ensemble submission сохранён: {output_csv}")


# Run
if __name__ == "__main__":
    main()
    inference_tta()
    inference_tta_ensemble()
