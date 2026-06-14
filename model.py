import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead

def get_vinfast_model(num_classes=2):
    # Dùng V1 để tránh lỗi ImportError phiên bản cũ
    # Nếu bạn đã nâng cấp torchvision lên 0.14+, có thể đổi lại thành v2
    model = fasterrcnn_resnet50_fpn(pretrained=True, trainable_backbone_layers=5)

    # 1. Thay đổi ROI Pool size lên (9, 9) để bắt chi tiết tốt hơn
    new_pool_size = 9
    model.roi_heads.box_roi_pool.output_size = (new_pool_size, new_pool_size)

    # 2. Định nghĩa lại Box Head để phù hợp với input mới (256 * 9 * 9)
    # 256 là số channels mặc định của FPN
    in_channels = 256 
    input_size = in_channels * new_pool_size * new_pool_size # = 20736
    
    # Hai lớp ẩn (representation size) mặc định thường là 1024
    representation_size = 1024
    model.roi_heads.box_head = TwoMLPHead(input_size, representation_size)

    # 3. Thay đổi Predictor (đầu ra cho số class của bạn)
    model.roi_heads.box_predictor = FastRCNNPredictor(representation_size, num_classes)
    
    return model