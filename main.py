    
import torch
from ultralytics import YOLO
import cv2
from models.refinement_net import RefinementNet
from pipeline import DetectionPipeline

YOLO_PATH = 'C:/Users/Tarek Hisham/Desktop/Detection/models/best.pt'
REFINE_PATH = 'C:/Users/Tarek Hisham/Desktop/Detection/models/refinement weights.pth'
refinement_model = RefinementNet(5)
yolo_model = YOLO(YOLO_PATH)
refinement_model.load_state_dict(torch.load(REFINE_PATH, map_location="cpu"))

def main():

    pipeline = DetectionPipeline(yolo_model, refinement_model, device=None)

    # read the image 
    image = cv2.imread('C:/Users/Tarek Hisham/Desktop/Detection/benign (1).png')

    # Predicted box in format x_topleft, y_topleft, width, height, conf
    boxes = pipeline.predict(image)

    print(boxes)

if __name__ == "__main__":
    main()