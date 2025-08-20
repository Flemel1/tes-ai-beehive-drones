from typing import Dict, Iterable, Optional, Tuple
import warnings
import supervision as sv
import cv2
import numpy as np

from supervision.detection.core import Detections
from supervision.detection.utils import cross_product
from supervision.draw.color import Color
from supervision.draw.utils import draw_text
from supervision.geometry.core import Point, Position, Vector
from supervision.utils.internal import SupervisionWarnings

from save_counting import SaveCounting

class LineZone:
    def __init__(
        self,
        start: Point,
        end: Point,
        triggering_anchors: Iterable[Position] = (
            Position.TOP_LEFT,
            Position.TOP_RIGHT,
            Position.BOTTOM_LEFT,
            Position.BOTTOM_RIGHT,
        ),
    ):
        self.vector = Vector(start=start, end=end)
        self.limits = self.calculate_region_of_interest_limits(vector=self.vector)
        self.tracker_state: Dict[str, bool] = {}
        self.in_count: int = 0
        self.out_count: int = 0
        self.out1: int = 0
        self.out2: int = 0
        self.out3: int = 0
        self.triggering_anchors = triggering_anchors
        if not list(self.triggering_anchors):
            raise ValueError("Triggering anchors cannot be empty.")

    @staticmethod
    def calculate_region_of_interest_limits(vector: Vector) -> Tuple[Vector, Vector]:
        magnitude = vector.magnitude

        if magnitude == 0:
            raise ValueError("The magnitude of the vector cannot be zero.")

        delta_x = vector.end.x - vector.start.x
        delta_y = vector.end.y - vector.start.y

        unit_vector_x = delta_x / magnitude
        unit_vector_y = delta_y / magnitude

        perpendicular_vector_x = -unit_vector_y
        perpendicular_vector_y = unit_vector_x

        start_region_limit = Vector(
            start=vector.start,
            end=Point(
                x=vector.start.x + perpendicular_vector_x,
                y=vector.start.y + perpendicular_vector_y,
            ),
        )
        end_region_limit = Vector(
            start=vector.end,
            end=Point(
                x=vector.end.x - perpendicular_vector_x,
                y=vector.end.y - perpendicular_vector_y,
            ),
        )
        return start_region_limit, end_region_limit

    @staticmethod
    def is_point_in_limits(point: Point, limits: Tuple[Vector, Vector]) -> bool:
        cross_product_1 = limits[0].cross_product(point)
        cross_product_2 = limits[1].cross_product(point)
        return (cross_product_1 > 0) == (cross_product_2 > 0)

    def trigger(self, detections: Detections) -> Tuple[np.ndarray, np.ndarray]:
        crossed_in = np.full(len(detections), False)
        crossed_out = np.full(len(detections), False)


        if len(detections) == 0:
            return crossed_in, crossed_out

        if detections.tracker_id is None:
            warnings.warn(
                "Line zone counting skipped. LineZone requires tracker_id. Refer to "
                "https://supervision.roboflow.com/latest/trackers for more "
                "information.",
                category=SupervisionWarnings,
            )
            return crossed_in, crossed_out

        all_anchors = np.array(
            [
                detections.get_anchors_coordinates(anchor)
                for anchor in self.triggering_anchors
            ]
        )

        cross_products_1 = cross_product(all_anchors, self.limits[0])
        cross_products_2 = cross_product(all_anchors, self.limits[1])
        in_limits = (cross_products_1 > 0) == (cross_products_2 > 0)
        in_limits = np.all(in_limits, axis=0)

        triggers = cross_product(all_anchors, self.vector) < 0
        has_any_left_trigger = np.any(triggers, axis=0)
        has_any_right_trigger = np.any(~triggers, axis=0)
        is_uniformly_triggered = ~(has_any_left_trigger & has_any_right_trigger)
        for i, tracker_id in enumerate(detections.tracker_id):
            if not in_limits[i]:
                continue

            if not is_uniformly_triggered[i]:
                continue

            tracker_state = has_any_left_trigger[i]
            if tracker_id not in self.tracker_state:
                self.tracker_state[tracker_id] = tracker_state
                continue

            if self.tracker_state.get(tracker_id) == tracker_state:
                continue

            self.tracker_state[tracker_id] = tracker_state
            if tracker_state:
                self.in_count += 1
                crossed_in[i] = True
            else:
                for class_name in detections['class_name']:
                    print('check class name')
                    print(class_name)
                    if class_name == 'car':
                        self.out1 += 1
                        SaveCounting('car', 1)
                    elif class_name ==  'truck':
                        self.out2 += 1
                        SaveCounting('truck', 1)
                    elif class_name ==  'person':
                        self.out3 += 1
                        SaveCounting('person', 1)
                    # if class_name == 'masak':
                    #     self.out1 += 1
                    #     SaveCounting('masak', 1)

                    # elif class_name == 'abnormal':
                    #     self.out2 += 1
                    #     SaveCounting('abnormal', 1)

                    # elif class_name == 'kurang masak':
                    #     self.out3 += 1
                    #     SaveCounting('kurang masak', 1)

                crossed_out[i] = True

        return crossed_in, crossed_out
    
class LineZoneAnnotator:
    def __init__(
        self,
        thickness: float = 2,
        color: Color = Color.WHITE,
        text_thickness: float = 2,
        text_color: Color = Color.BLACK,
        text_scale: float = 0.5,
        text_offset: float = 1.5,
        text_padding: int = 10,
        custom_in_text: Optional[str] = None,
        custom_out_text: Optional[str] = None,
        display_in_count: bool = True,
        display_out_count: bool = True,
    ):
        self.thickness: float = thickness
        self.color: Color = color
        self.text_thickness: float = text_thickness
        self.text_color: Color = text_color
        self.text_scale: float = text_scale
        self.text_offset: float = text_offset
        self.text_padding: int = text_padding
        self.custom_in_text: str = custom_in_text
        self.custom_out_text: str = custom_out_text
        self.display_in_count: bool = display_in_count
        self.display_out_count: bool = display_out_count

    def _annotate_count(
        self,
        frame: np.ndarray,
        text: str,
        cat: str,
    ) -> None:
        _, text_height = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
        )[0]


        print('check annotate')
        print(cat, text)

        if cat == 'truck':
            cv2.putText(frame, f'{text}', (20,40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
        if cat == 'car':
            cv2.putText(frame, f'{text}', (20,70), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
        if cat == 'person':
            cv2.putText(frame, f'{text}', (20,100), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)

        # if cat == 'masak':
        #     cv2.putText(frame, f'{text}', (20,40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
        # if cat == 'abnormal':
        #     cv2.putText(frame, f'{text}', (20,70), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
        # if cat == 'kurang masak':
        #     cv2.putText(frame, f'{text}', (20,100), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
            

    def annotate(self, frame: np.ndarray, line_counter: LineZone) -> np.ndarray:
        cv2.line(
            frame,
            line_counter.vector.start.as_xy_int_tuple(),
            line_counter.vector.end.as_xy_int_tuple(),
            self.color.as_bgr(),
            self.thickness,
            lineType=cv2.LINE_AA,
            shift=0,
        )
        cv2.circle(
            frame,
            line_counter.vector.start.as_xy_int_tuple(),
            radius=5,
            color=self.text_color.as_bgr(),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            frame,
            line_counter.vector.end.as_xy_int_tuple(),
            radius=5,
            color=self.text_color.as_bgr(),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        if self.display_out_count:
            print('check out')
            print(line_counter.out1)
            print(line_counter.out2)
            print(line_counter.out3)

            if line_counter.out1:
                out_text = (f"Car: {line_counter.out1}")
                self._annotate_count(frame=frame, text=out_text, cat='car')

            if line_counter.out2:
                out_text = (f"Truck: {line_counter.out2}")
                self._annotate_count(frame=frame, text=out_text, cat='truck')
            
            if line_counter.out3:
                out_text = (f"Person: {line_counter.out3}")
                self._annotate_count(frame=frame, text=out_text, cat='person')

            # if line_counter.out1:
            #     out_text = (f"Jumlah Masak: {line_counter.out1}")
            #     self._annotate_count(frame=frame, text=out_text, cat='masak')

            # if line_counter.out2:
            #     out_text = (f"Jumlah Abnormal: {line_counter.out2}")
            #     self._annotate_count(frame=frame, text=out_text, cat='abnormal')
            
            # if line_counter.out3:
            #     out_text = (f"Jumlah Kurang Masak: {line_counter.out3}")
            #     self._annotate_count(frame=frame, text=out_text, cat='kurang masak')

        return frame