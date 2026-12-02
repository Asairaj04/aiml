from ultralytics import YOLO
import cv2
model = YOLO("yolov8n.pt")
img = cv2.imread("object.jpg")
if img is None:
    print("Image not found!")
else:
    results = model(img, verbose=False)
output = results[0].plot()
cv2.imshow("Object Detection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()