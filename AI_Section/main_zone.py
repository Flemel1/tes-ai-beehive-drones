import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO

# model = YOLO('best.pt')
# model = YOLO('best_2.pt')
model = YOLO('yolov8n.pt')

polygon = np.array([
	[10, 613],[1910, 621],[1906, 1045],[18, 1057]
])

zone = sv.PolygonZone(polygon=polygon, frame_resolution_wh=(1980, 1080))

box_annotator = sv.BoxAnnotator(thickness=4)
label_annotator = sv.LabelAnnotator()
zone_annotator = sv.PolygonZoneAnnotator(zone=zone, color=sv.Color.WHITE, thickness=6, text_thickness=6, text_scale=4)
# open webcam
def main():
    webcam = cv2.VideoCapture(0)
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
            
        result = model(frame, verbose=False)[0]
        # labels = [item["class"] for item in result["predictions"]]

        detections = sv.Detections.from_ultralytics(result)
        detections = detections[detections.class_id == 2]
        zone.trigger(detections=detections)
        labels = [f"{model.names[class_id]} {confidence:0.2f}" for _, _, confidence, class_id, _, _ in detections]

        annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        annotated_frame = zone_annotator.annotate(scene=annotated_frame)
        # return frame with box and line annotated result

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
