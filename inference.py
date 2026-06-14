import torch
import cv2
import matplotlib.pyplot as plt
import torchvision.transforms as T
from model import get_vinfast_model # Gọi lại bộ khung model của mình

def main():
    # 1. Setup thiết bị
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # 2. Khởi tạo lại model và "bơm" não (weights) đã train vào
    model = get_vinfast_model(num_classes=2)
    # Load file weights vừa train xong lúc nãy
    model.load_state_dict(torch.load(r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\weights\vinfast_fasterrcnn.pth', map_location=device))
    model.to(device)
    
    # Bật chế độ Đánh giá (Evaluation). Cực kỳ quan trọng để model không tự học bậy bạ lúc đang test!
    model.eval() 

    # 3. Chọn 1 ảnh bất kỳ trong tập Test để xem thử
    # (Bảo Tâm nhớ đổi tên file ảnh dưới đây cho khớp với 1 file thật trong thư mục test nhé)
    img_path = r'D:\Club_AI\Vinfast competition\faic-kaggle-competitions\public\test\images\20251022_151319_jpg.rf.a4cddaa3ad1c373fa123795a0a833406.jpg'
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Biến đổi ảnh thành Tensor để đút vào model
    transform = T.Compose([T.ToTensor()])
    img_tensor = transform(image_rgb).to(device)

    # 4. Cho model dự đoán
    with torch.no_grad(): # Tắt tính toán đạo hàm để tiết kiệm RAM và chạy nhanh hơn
        prediction = model([img_tensor])[0]
    
    # 5. Lọc kết quả (Thresholding)
    # Model sẽ đoán ra rất nhiều box trùng nhau, mình chỉ lấy những box nó "tự tin" trên 50%
    confidence_threshold = 0.5 
    
    # Lấy ra các box và độ tự tin (score) thỏa mãn điều kiện
    boxes = prediction['boxes'][prediction['scores'] > confidence_threshold]
    scores = prediction['scores'][prediction['scores'] > confidence_threshold]

    # 6. Vẽ Box lên ảnh để "thẩm du" kết quả
    for i, box in enumerate(boxes):
        # Ép kiểu tọa độ về số nguyên để OpenCV vẽ được
        xmin, ymin, xmax, ymax = box.int().cpu().numpy()
        score = scores[i].item()
        
        # Vẽ hình chữ nhật màu đỏ, độ dày = 2
        cv2.rectangle(image_rgb, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
        # Viết thêm dòng text hiển thị độ tự tin
        cv2.putText(image_rgb, f"VinFast: {score:.2f}", (xmin, ymin - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # 7. Show ảnh lên màn hình
    plt.figure(figsize=(10, 10))
    plt.imshow(image_rgb)
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    main()