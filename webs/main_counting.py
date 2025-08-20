import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO

# model = YOLO('best.pt')
model = YOLO('./models/best_2.pt')
# model = YOLO('yolov8n.pt')
LINE_START = sv.Point(0, 300)
LINE_END = sv.Point(800, 300)

tracker = sv.ByteTrack()

bounding_box_annotator = sv.BoundingBoxAnnotator()
label_annotator = sv.LabelAnnotator()

# open webcam
def main():
    webcam = cv2.VideoCapture(1)
    frame_width = 1920
    frame_height = 1080
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    # webcam.set(cv2.CAP_PROP_BUFFERSIZE, 60)
    webcam.set(cv2.CAP_PROP_FPS, 30)
    webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    print(cv2.CAP_PROP_BUFFERSIZE)

    fps = webcam.get(cv2.CAP_PROP_FPS)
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

        # Get the current frame size
        height, width, _ = frame.shape

        # Resize the frame
        scale_percent = 50
        new_width = int(width * scale_percent / 100)
        new_height = int(height * scale_percent / 100)
        dim = (new_width, new_height)
            
        result = model(frame, agnostic_nms=True)[0]
        # labels = [item["class"] for item in result["predictions"]]

        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)

        print(detections)
        
        labels = [
            f"#{tracker_id} {result.names[class_id]} {confidence:.2f}"
            for class_id, tracker_id, confidence
            in zip(detections.class_id, detections.tracker_id, detections.confidence)
        ]

        annotated_frame = bounding_box_annotator.annotate(scene=frame.copy(), detections=detections)
        print(annotated_frame)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        resized = cv2.resize(annotated_frame, dim, interpolation = cv2.INTER_AREA)
        
        # display output
        cv2.imshow("Real-time object detection", resized)
        # cv2.imshow("Real-time object detection", frame)
        # time.sleep(1) 
        # press "Q" to stop
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
        
    # release resources
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
