from roboflow import Roboflow
import supervision as sv
import cv2

rf = Roboflow(api_key="2XmcF9naZvTej6ZCgnko")
project = rf.workspace().project("palm-ripeness-detection")
model = project.version(3).model

result = model.predict("3.jpeg", confidence=40, overlap=30).json()

labels = [item["class"] for item in result["predictions"]]

detections = sv.Detections.from_inference(result)

blur_annotator = sv.BlurAnnotator()

image = cv2.imread("3.jpeg")

annotated_image = blur_annotator.annotate(
    scene=image, detections=detections)

sv.plot_image(image=annotated_image, size=(16, 16))