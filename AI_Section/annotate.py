from roboflow import Roboflow
import supervision as sv
import cv2

rf = Roboflow(api_key="2XmcF9naZvTej6ZCgnko")
project = rf.workspace().project("palm-ripeness-detection")
model = project.version(3).model

result = model.predict("12.jpg", confidence=40, overlap=30).json()
print(result)

detections = sv.Detections.from_inference(result)
labels = [
    f"{class_name} {confidence:.2f}"
    for class_name, confidence
    in zip(detections['class_name'], detections.confidence)
]

label_annotator = sv.LabelAnnotator()
bounding_box_annotator = sv.BoxAnnotator()

image = cv2.imread("12.jpg")

annotated_image = bounding_box_annotator.annotate(
    scene=image, detections=detections)
annotated_image = label_annotator.annotate(
    scene=annotated_image, detections=detections, labels=labels)

sv.plot_image(image=annotated_image, size=(6, 6))