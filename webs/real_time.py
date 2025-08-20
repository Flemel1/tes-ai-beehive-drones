from roboflow import Roboflow
import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO
# import streamlit as st

rf = Roboflow(api_key="2XmcF9naZvTej6ZCgnko")
project = rf.workspace().project("palm-ripeness-detection")
model = project.version(3).model

# open webcam
def main():
    webcam = cv2.VideoCapture(0)
    webcam.set(cv2.CAP_PROP_FPS, 10)
    fps = int(webcam.get(5))
    print("fps:", fps)

    if not webcam.isOpened():
        print("Could not open webcam")
        exit()
        

    # loop through frames
    while webcam.isOpened():

        # read frame from webcam 
        status, frame = webcam.read()
        # print(status, frame)
        if not status:
            break

        
        result = model.predict(frame, confidence=40, overlap=30).json()

        labels = [item["class"] for item in result["predictions"]]


        detections = sv.Detections.from_inference(result)

        label_annotator = sv.LabelAnnotator()
        bounding_box_annotator = sv.BoxAnnotator()

        annotated_image = bounding_box_annotator.annotate(scene=frame, detections=detections)
        annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)
        # image = cv2.imread("4.jpeg")
        # display output
        cv2.imshow("Real-time object detection", annotated_image)
        # cv2.imshow("Real-time object detection", frame)

        # press "Q" to stop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    # release resources
    webcam.release()
    cv2.destroyAllWindows()

# Streamlit UI
# st.title("Real-Time Face Detection")
# if st.button("Open Camera"):
#     main()

main()
