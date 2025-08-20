from roboflow import Roboflow
import supervision as sv

rf = Roboflow(api_key="2XmcF9naZvTej6ZCgnko")
project = rf.workspace().project("palm-ripeness-detection")
model = project.version(3).model

result = model.predict(".../picture/3.jpeg", confidence=40, overlap=30).json()

detections = sv.Detections.from_inference(result)

print(len(detections))

# filter by class
detections = detections[detections.class_id == 0]
print(len(detections))
