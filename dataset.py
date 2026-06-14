import os
import cv2
import torch
import random
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class VinFastDataset(Dataset):
    def __init__(self, img_dir, label_dir, manifest_path, transforms=None, mosaic_prob=0.0):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = transforms
        self.mosaic_prob = mosaic_prob
        self.manifest = pd.read_csv(manifest_path)
        self.img_size = 800  
        self.img_names = self.manifest['image_id'].tolist()

    def __len__(self):
        return len(self.img_names)

    def load_image_and_boxes(self, index):
        img_name = self.img_names[index]
        img = cv2.imread(os.path.join(self.img_dir, img_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        label_path = os.path.join(self.label_dir, img_name.replace('.jpg', '.txt'))
        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    _, xc, yc, nw, nh = map(float, line.split())
                    xmin = max(0, (xc - nw/2) * w)
                    ymin = max(0, (yc - nh/2) * h)
                    xmax = min(w, (xc + nw/2) * w)
                    ymax = min(h, (yc + nh/2) * h)
                    if xmax > xmin and ymax > ymin:
                        boxes.append([xmin, ymin, xmax, ymax])
        return img, np.array(boxes, dtype=np.float32)

    def __getitem__(self, idx):
        # Đơn giản hóa load ảnh để tránh lỗi logic, ưu tiên augmentation ở ngoài
        image, boxes = self.load_image_and_boxes(idx)
        labels = np.ones(len(boxes), dtype=np.int64)

        if self.transforms:
            transformed = self.transforms(image=image, bboxes=boxes, class_labels=labels)
            image = transformed['image']
            boxes = torch.as_tensor(transformed['bboxes'], dtype=torch.float32)
            labels = torch.as_tensor(transformed['class_labels'], dtype=torch.int64)
        
        # Nếu ảnh không có box, tạo tensor rỗng đúng format
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([idx])}
        return image, target