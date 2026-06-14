import os
# Tối ưu bộ nhớ cho GPU NVIDIA
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Import từ file của bạn
from dataset import VinFastDataset 
from model import get_vinfast_model

def collate_fn(batch):
    return tuple(zip(*batch))

# ... (Các phần import giữ nguyên như bản trước) ...

def get_train_transforms():
    return A.Compose([
        A.RandomSizedBBoxSafeCrop(width=800, height=800, erosion_rate=0.2, p=0.5), # Scale đa dạng
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], p=0.6),
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.ImageCompression(quality_lower=60, p=1.0), # Giả lập ảnh nén thấp
        ], p=0.3),
        A.Resize(800, 800),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], min_visibility=0.2))

# Trong main(), hãy tăng epoch lên 50 và giảm LR xuống 0.004 để hội tụ mịn hơn.
def main():
    # --- CẤU HÌNH ---
    IMG_DIR = r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\public\train\images'
    LBL_DIR = r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\public\train\labels'
    CSV_PATH = r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\public\train_labels.csv'
    SAVE_PATH = r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\weights\resnet50_best.pth'
    
    # Tạo folder weights nếu chưa có
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

    # Device: Ưu tiên dùng CUDA
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"🚀 Đang train trên: {device}")

    # Dataset & DataLoader (num_workers=0 để tránh lỗi trên Windows)
    train_dataset = VinFastDataset(IMG_DIR, LBL_DIR, CSV_PATH, transforms=get_train_transforms())
    train_loader = DataLoader(
        train_dataset, 
        batch_size=4, # ResNet-50 nhẹ nên có thể tăng lên 4 cho ổn định
        shuffle=True, 
        num_workers=0, 
        collate_fn=collate_fn,
        pin_memory=True
    )

    # Khởi tạo model ResNet-50 (num_classes = số class + 1 background)
    # Ví dụ: nếu chỉ phát hiện 'xe', num_classes=2
    model = get_vinfast_model(num_classes=2).to(device)
    
    # Optimizer & Scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    num_epochs = 30
    total_steps = len(train_loader) * num_epochs
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, total_steps=total_steps)
    
    # Scaler cho Mixed Precision (train nhanh & đỡ nóng máy)
    scaler = GradScaler()
    best_loss = float('inf')

    # --- VÒNG LẶP TRAIN ---
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with autocast():
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += losses.item()
            curr_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix(loss=f"{losses.item():.4f}", lr=f"{curr_lr:.5f}")

        # Lưu model tốt nhất
        avg_loss = epoch_loss / len(train_loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"✅ Đã lưu model (Loss: {avg_loss:.4f})")

if __name__ == '__main__':
    main()