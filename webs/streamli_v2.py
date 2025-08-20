import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import time
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import threading
import queue
from PIL import Image
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Configure Streamlit page
st.set_page_config(
    page_title="🎯 Object Detection Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for smoother animations and better performance
st.markdown("""
<style>
    /* Global styles for smoother experience */
    .main {
        padding: 0.5rem;
    }
    
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    
    .main-header:hover {
        transform: translateY(-2px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.3);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 25px rgba(79, 172, 254, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0.0, 0.2, 1);
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    
    .metric-card:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 0 15px 35px rgba(79, 172, 254, 0.4);
    }
    
    .metric-card h3 {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }
    
    .detection-item {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 12px 16px;
        border-radius: 12px;
        border-left: 4px solid #007bff;
        margin-bottom: 10px;
        transition: all 0.2s ease;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    .detection-item:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 15px rgba(0,123,255,0.15);
        border-left-color: #0056b3;
    }
    
    .status-indicator {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        margin-right: 10px;
        transition: all 0.3s ease;
    }
    
    .status-active {
        background: radial-gradient(circle, #28a745, #20c997);
        animation: pulse-smooth 2s infinite;
        box-shadow: 0 0 20px rgba(40, 167, 69, 0.4);
    }
    
    .status-inactive {
        background: radial-gradient(circle, #dc3545, #fd7e14);
        animation: fade 3s infinite;
    }
    
    @keyframes pulse-smooth {
        0%, 100% { 
            opacity: 1; 
            transform: scale(1);
        }
        50% { 
            opacity: 0.6; 
            transform: scale(1.1);
        }
    }
    
    @keyframes fade {
        0%, 100% { opacity: 0.7; }
        50% { opacity: 1; }
    }
    
    /* Smooth button styles */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.3s cubic-bezier(0.4, 0.0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    .stButton > button:active {
        transform: translateY(0px);
    }
    
    /* Smooth slider */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Loading animation */
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Video container styling */
    .video-container {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    
    .video-container:hover {
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
    }
    
    /* Chart styling */
    .js-plotly-plot {
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Smooth transitions for all elements */
    * {
        transition: all 0.2s ease;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state with performance optimizations
def init_session_state():
    defaults = {
        'detection_running': False,
        'detection_data': [],
        'line_in_count': 0,
        'line_out_count': 0,
        'frame_count': 0,
        'current_detections': [],
        'fps': 0,
        'processing_time': 0,
        'last_frame_time': time.time(),
        'frame_skip': 1,  # Skip frames for better performance
        'detection_cache': {},
        'auto_refresh': True
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# Optimized line zone classes with better performance
try:
    from custom_line_zone import LineZone, LineZoneAnnotator
except ImportError:
    class LineZone:
        def __init__(self, start, end, buffer_size=10):
            self.start = start
            self.end = end
            self.in_count = 0
            self.out_count = 0
            self.track_history = {}
            self.buffer_size = buffer_size
            
        def trigger(self, detections):
            if len(detections.xyxy) == 0:
                return
                
            current_time = time.time()
            line_y = 350
            
            for i, (bbox, track_id) in enumerate(zip(detections.xyxy, detections.tracker_id)):
                if track_id is None:
                    continue
                    
                x1, y1, x2, y2 = bbox
                center_y = (y1 + y2) / 2
                
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                
                self.track_history[track_id].append((center_y, current_time))
                
                # Keep only recent history
                self.track_history[track_id] = [
                    (y, t) for y, t in self.track_history[track_id] 
                    if current_time - t < 2  # 2 second history
                ]
                
                # Check for line crossing
                if len(self.track_history[track_id]) >= 2:
                    prev_y = self.track_history[track_id][-2][0]
                    curr_y = self.track_history[track_id][-1][0]
                    
                    # Crossing from top to bottom (in)
                    if prev_y < line_y < curr_y:
                        self.in_count += 1
                    # Crossing from bottom to top (out)
                    elif prev_y > line_y > curr_y:
                        self.out_count += 1
    
    class LineZoneAnnotator:
        def __init__(self, thickness=4, text_thickness=4, text_scale=2, color=None):
            self.thickness = thickness
            self.text_thickness = text_thickness
            self.text_scale = text_scale
            self.color = color or (0, 255, 0)
            
        def annotate(self, frame, line_counter):
            height, width = frame.shape[:2]
            line_y = 350
            
            # Draw line with gradient effect
            cv2.line(frame, (0, line_y), (width, line_y), 
                    self.color, self.thickness)
            
            # Add semi-transparent background for text
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (400, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Draw counter text with better styling
            text = f"IN: {line_counter.in_count} | OUT: {line_counter.out_count}"
            cv2.putText(frame, text, (20, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, text, (20, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            
            return frame

class OptimizedObjectDetectionApp:
    def __init__(self):
        self.model = None
        self.webcam = None
        self.byte_tracker = sv.ByteTrack()
        self.line_zone = None
        self.frame_buffer = queue.Queue(maxsize=5)
        self.processing_thread = None
        self.setup_model()
        self.setup_annotators()
        
    def setup_model(self):
        """Initialize YOLO model with optimization"""
        try:
            model_options = ['yolov8n.pt', 'best.pt', 'best_2.pt']
            
            with st.spinner("🔄 Loading AI model..."):
                for model_path in model_options:
                    try:
                        self.model = YOLO(model_path)
                        # Optimize model for inference
                        self.model.fuse()  # Fuse layers for faster inference
                        st.success(f"✅ Model loaded: {model_path}")
                        return True
                    except:
                        continue
                
                if self.model is None:
                    st.error("❌ Could not load any YOLO model")
                    return False
                    
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            return False
        
        return True
    
    def setup_annotators(self):
        """Initialize annotation tools with optimized settings"""
        LINE_START = sv.Point(0, 350)
        LINE_END = sv.Point(640, 350)
        
        self.line_zone = LineZone(start=LINE_START, end=LINE_END)
        self.line_zone_annotator = LineZoneAnnotator(
            thickness=4, text_thickness=4, text_scale=2, color=(0, 255, 0)
        )
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.TOP_CENTER, 
            text_thickness=2, 
            text_scale=0.8
        )
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=20)
    
    def process_frame_optimized(self, frame):
        """Optimized frame processing with caching and performance improvements"""
        if self.model is None:
            return frame, []
        
        start_time = time.time()
        
        try:
            # Resize frame for faster processing
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                frame_resized = cv2.resize(frame, (new_width, new_height))
            else:
                frame_resized = frame
                scale = 1.0
            
            # Run YOLO detection with optimized settings
            results = self.model(
                frame_resized, 
                agnostic_nms=True,
                half=True,  # Use half precision for speed
                verbose=False
            )
            
            detections = sv.Detections.from_ultralytics(results[0])
            detections = self.byte_tracker.update_with_detections(detections)
            
            # Scale detections back to original size if needed
            if scale != 1.0:
                detections.xyxy = detections.xyxy / scale
            
            # Create optimized labels
            labels = []
            if len(detections.xyxy) > 0:
                labels = [
                    f"#{tracker_id} {self.model.model.names[class_id]} {confidence:.1f}"
                    for class_id, tracker_id, confidence
                    in zip(detections.class_id, detections.tracker_id, detections.confidence)
                ]
            
            # Annotate frame efficiently
            annotated_frame = frame.copy()
            if len(detections.xyxy) > 0:
                annotated_frame = self.box_annotator.annotate(
                    scene=annotated_frame, detections=detections
                )
                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame, detections=detections, labels=labels
                )
            
            # Update line counter
            if self.line_zone:
                self.line_zone.trigger(detections)
                annotated_frame = self.line_zone_annotator.annotate(
                    annotated_frame, line_counter=self.line_zone
                )
            
            # Prepare optimized detection data
            detection_list = []
            if len(detections.xyxy) > 0:
                for i, (class_id, tracker_id, confidence, bbox) in enumerate(
                    zip(detections.class_id, detections.tracker_id, detections.confidence, detections.xyxy)
                ):
                    if confidence > 0.3:  # Filter low confidence detections
                        class_name = self.model.model.names[class_id]
                        x1, y1, x2, y2 = bbox
                        detection_list.append({
                            'id': int(tracker_id) if tracker_id is not None else i,
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)]
                        })
            
            # Calculate processing time
            processing_time = time.time() - start_time
            st.session_state.processing_time = processing_time
            
            return annotated_frame, detection_list
            
        except Exception as e:
            st.error(f"Error processing frame: {str(e)}")
            return frame, []

def calculate_fps():
    """Calculate smooth FPS"""
    current_time = time.time()
    if hasattr(st.session_state, 'last_frame_time'):
        fps = 1.0 / (current_time - st.session_state.last_frame_time)
        # Smooth FPS calculation
        if hasattr(st.session_state, 'fps'):
            st.session_state.fps = 0.8 * st.session_state.fps + 0.2 * fps
        else:
            st.session_state.fps = fps
    st.session_state.last_frame_time = current_time

def main():
    # Enhanced Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Real-Time Object Detection Dashboard</h1>
        <p>AI-Powered Object Detection with Advanced Line Crossing Analysis</p>
        <div style="font-size: 0.9rem; margin-top: 0.5rem; opacity: 0.9;">
            ⚡ Optimized Performance | 🎨 Smooth Animations | 📊 Real-time Analytics
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize the detection app with caching
    @st.cache_resource
    def get_detection_app():
        return OptimizedObjectDetectionApp()
    
    app = get_detection_app()
    
    # Enhanced Sidebar
    with st.sidebar:
        st.markdown("### 🎛️ Control Center")
        
        # Performance settings
        with st.expander("⚡ Performance Settings", expanded=False):
            frame_skip = st.slider("Frame Skip (Higher = Faster)", 1, 5, 1)
            confidence_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
            enable_tracking = st.checkbox("Enable Object Tracking", True)
            st.session_state.frame_skip = frame_skip
        
        # Camera settings
        st.markdown("#### 📹 Camera Settings")
        camera_source = st.selectbox("Camera Source", [0, 1, 2], index=0)
        resolution = st.selectbox("Resolution", ["640x480", "1280x720", "1920x1080"], index=0)
        
        # Control buttons with better styling
        st.markdown("#### ▶️ Control Panel")
        
        col1, col2 = st.columns(2)
        with col1:
            start_btn = st.button("🚀 Start", use_container_width=True, type="primary")
        with col2:
            stop_btn = st.button("⏹️ Stop", use_container_width=True)
        
        if start_btn:
            st.session_state.detection_running = True
            st.success("🎯 Detection activated!")
            
        if stop_btn:
            st.session_state.detection_running = False
            st.success("⏸️ Detection paused!")
        
        # Reset and settings
        col3, col4 = st.columns(2)
        with col3:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state.update({
                    'line_in_count': 0,
                    'line_out_count': 0,
                    'frame_count': 0,
                    'detection_data': []
                })
                if app.line_zone:
                    app.line_zone.in_count = 0
                    app.line_zone.out_count = 0
                st.success("🆕 Reset complete!")
        
        with col4:
            auto_refresh = st.checkbox("🔄 Auto", st.session_state.auto_refresh)
            st.session_state.auto_refresh = auto_refresh
        
        # Performance metrics
        st.markdown("#### 📈 Performance")
        fps_display = f"{st.session_state.fps:.1f}" if st.session_state.fps > 0 else "0.0"
        processing_time = f"{st.session_state.processing_time*1000:.1f}ms" if st.session_state.processing_time > 0 else "0ms"
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #28a745, #20c997); 
                    padding: 10px; border-radius: 8px; color: white; margin: 10px 0;">
            <div style="display: flex; justify-content: space-between;">
                <span><strong>FPS:</strong> {fps_display}</span>
                <span><strong>Latency:</strong> {processing_time}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content with improved layout
    col1, col2 = st.columns([2.2, 1])
    
    with col1:
        st.markdown("### 📹 Live Video Feed")
        
        # Enhanced status display
        status_color = "status-active" if st.session_state.detection_running else "status-inactive"
        status_text = "🟢 ACTIVE" if st.session_state.detection_running else "🔴 INACTIVE"
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f8f9fa, #e9ecef); 
                    padding: 15px; border-radius: 12px; margin-bottom: 15px;
                    border-left: 4px solid {'#28a745' if st.session_state.detection_running else '#dc3545'};">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <span class="status-indicator {status_color}"></span>
                    <strong>Status:</strong> {status_text}
                </div>
                <div style="text-align: right; font-size: 0.9rem;">
                    <strong>Frame:</strong> {st.session_state.frame_count:,} | 
                    <strong>FPS:</strong> {fps_display}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Video container with better styling
        video_container = st.container()
        with video_container:
            video_placeholder = st.empty()
        
        # Optimized real-time detection
        if st.session_state.detection_running:
            try:
                # Initialize webcam with optimized settings
                if app.webcam is None or not app.webcam.isOpened():
                    app.webcam = cv2.VideoCapture(camera_source)
                    w, h = map(int, resolution.split('x'))
                    app.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                    app.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                    app.webcam.set(cv2.CAP_PROP_FPS, 30)
                    app.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
                
                ret, frame = app.webcam.read()
                if ret and st.session_state.frame_count % st.session_state.frame_skip == 0:
                    # Process frame with optimization
                    processed_frame, detections = app.process_frame_optimized(frame)
                    
                    # Update session state efficiently
                    st.session_state.frame_count += 1
                    st.session_state.current_detections = detections
                    calculate_fps()
                    
                    if app.line_zone:
                        st.session_state.line_in_count = app.line_zone.in_count
                        st.session_state.line_out_count = app.line_zone.out_count
                    
                    # Optimized data storage
                    current_time = datetime.now()
                    st.session_state.detection_data.append({
                        'timestamp': current_time,
                        'count': len(detections),
                        'in_count': st.session_state.line_in_count,
                        'out_count': st.session_state.line_out_count,
                        'fps': st.session_state.fps
                    })
                    
                    # Keep only last 100 data points for better performance
                    if len(st.session_state.detection_data) > 100:
                        st.session_state.detection_data = st.session_state.detection_data[-100:]
                    
                    # Display frame with smooth updates
                    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(
                        processed_frame_rgb, 
                        channels="RGB", 
                        use_column_width=True,
                        caption=f"Live Feed - {len(detections)} objects detected"
                    )
                elif ret:
                    st.session_state.frame_count += 1
                
            except Exception as e:
                st.error(f"📹 Camera error: {str(e)}")
                st.session_state.detection_running = False
                if app.webcam:
                    app.webcam.release()
                    app.webcam = None
        else:
            # Enhanced placeholder
            placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Create gradient background
            for i in range(480):
                color_val = int(50 + (i / 480) * 50)
                placeholder_img[i, :] = [color_val, color_val, color_val]
            
            # Add stylized text
            cv2.putText(placeholder_img, "Object Detection Ready", 
                       (160, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(placeholder_img, "Click 'Start' to begin detection", 
                       (130, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.putText(placeholder_img, "Powered by YOLO & Streamlit", 
                       (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
            
            video_placeholder.image(placeholder_img, channels="RGB", use_column_width=True)
    
    with col2:
        st.markdown("### 📊 Live Statistics")
        
        # Enhanced metrics with animations
        metrics_data = [
            (len(st.session_state.current_detections), "Objects", "🎯"),
            (st.session_state.line_in_count, "Line In", "➡️"),
            (st.session_state.line_out_count, "Line Out", "⬅️"),
            (f"{(sum(d['confidence'] for d in st.session_state.current_detections) / len(st.session_state.current_detections) * 100):.0f}%" if st.session_state.current_detections else "0%", "Avg Confidence", "🎲")
        ]
        
        for i, (value, label, icon) in enumerate(metrics_data):
            st.markdown(f"""
            <div class="metric-card" style="animation-delay: {i*0.1}s;">
                <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 0.5rem;">
                    <span style="font-size: 1.5rem; margin-right: 0.5rem;">{icon}</span>
                    <h3>{value}</h3>
                </div>
                <p style="margin: 0; font-weight: 500;">{label}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Enhanced current detections
        st.markdown("#### 🎯 Active Detections")
        
        detection_container = st.container()
        with detection_container:
            if st.session_state.current_detections:
                for i, detection in enumerate(st.session_state.current_detections[:8]):  # Limit to 8 for performance
                    confidence_color = "#28a745" if detection['confidence'] > 0.7 else "#ffc107" if detection['confidence'] > 0.5 else "#dc3545"
                    
                    st.markdown(f"""
                    <div class="detection-item" style="animation-delay: {i*0.05}s;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <strong>#{detection['id']} {detection['class']}</strong>
                                <div style="font-size: 0.85rem; color: #666; margin-top: 2px;">
                                    Position: ({detection['bbox'][0]}, {detection['bbox'][1]})
                                </div>
                            </div>
                            <div style="text-align: right;">
                                <span style="background: {confidence_color}; color: white; 
                                           padding: 2px 8px; border-radius: 12px; font-size: 0.8rem;">
                                    {detection['confidence']:.1%}
                                </span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                if len(st.session_state.current_detections) > 8:
                    st.markdown(f"""
                    <div style="text-align: center; padding: 10px; color: #666; font-size: 0.9rem;">
                        ... and {len(st.session_state.current_detections) - 8} more objects
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align: center; padding: 2rem; color: #666;">
                    <div style="font-size: 3rem; margin-bottom: 1rem;">🔍</div>
                    <div>No objects detected</div>
                    <div style="font-size: 0.8rem; margin-top: 0.5rem;">Start detection to see live results</div>
                </div>
                """, unsafe_allow_html=True)
    
    # Enhanced Charts section
    if st.session_state.detection_data and len(st.session_state.detection_data) > 5:
        st.markdown("---")
        st.markdown("### 📈 Real-time Analytics Dashboard")
        
        # Create DataFrame for plotting
        df = pd.DataFrame(st.session_state.detection_data)
        
        # Three column layout for charts
        col1_chart, col2_chart, col3_chart = st.columns(3)
        
        with col1_chart:
            # Objects detected over time with enhanced styling
            fig_objects = px.line(
                df, x='timestamp', y='count', 
                title='📊 Object Detection Timeline',
                labels={'count': 'Objects', 'timestamp': 'Time'},
                template='plotly_white'
            )
            fig_objects.update_traces(
                line=dict(color='#667eea', width=3),
                fill='tonexty',
                fillcolor='rgba(102, 126, 234, 0.1)'
            )
            fig_objects.update_layout(
                height=300,
                title_font_size=14,
                showlegend=False,
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_objects, use_container_width=True)
        
        with col2_chart:
            # Line crossing with dual axis
            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=df['timestamp'], y=df['in_count'], 
                mode='lines+markers', 
                name='Line In',
                line=dict(color='#28a745', width=3),
                marker=dict(size=6)
            ))
            fig_line.add_trace(go.Scatter(
                x=df['timestamp'], y=df['out_count'], 
                mode='lines+markers', 
                name='Line Out',
                line=dict(color='#dc3545', width=3),
                marker=dict(size=6)
            ))
            fig_line.update_layout(
                title='🚦 Line Crossing Analysis',
                height=300,
                xaxis_title='Time',
                yaxis_title='Count',
                template='plotly_white',
                title_font_size=14,
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_line, use_container_width=True)
        
        with col3_chart:
            # FPS performance chart
            if 'fps' in df.columns:
                fig_fps = px.area(
                    df, x='timestamp', y='fps',
                    title='⚡ Performance Monitor',
                    labels={'fps': 'FPS', 'timestamp': 'Time'},
                    template='plotly_white'
                )
                fig_fps.update_traces(
                    fill='tonexty',
                    fillcolor='rgba(255, 193, 7, 0.3)',
                    line=dict(color='#ffc107', width=2)
                )
                fig_fps.update_layout(
                    height=300,
                    title_font_size=14,
                    showlegend=False,
                    margin=dict(l=10, r=10, t=40, b=10)
                )
                st.plotly_chart(fig_fps, use_container_width=True)
            else:
                # Fallback chart for detection distribution
                if st.session_state.current_detections:
                    class_counts = {}
                    for det in st.session_state.current_detections:
                        class_name = det['class']
                        class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    
                    fig_pie = px.pie(
                        values=list(class_counts.values()),
                        names=list(class_counts.keys()),
                        title='🎯 Object Distribution',
                        template='plotly_white'
                    )
                    fig_pie.update_layout(
                        height=300,
                        title_font_size=14,
                        margin=dict(l=10, r=10, t=40, b=10)
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
        
        # Summary statistics
        if len(df) > 0:
            col1_stat, col2_stat, col3_stat, col4_stat = st.columns(4)
            
            with col1_stat:
                avg_objects = df['count'].mean()
                st.metric("📊 Avg Objects", f"{avg_objects:.1f}")
            
            with col2_stat:
                total_crossings = df['in_count'].iloc[-1] + df['out_count'].iloc[-1]
                st.metric("🚦 Total Crossings", f"{total_crossings}")
            
            with col3_stat:
                if 'fps' in df.columns:
                    avg_fps = df['fps'].mean()
                    st.metric("⚡ Avg FPS", f"{avg_fps:.1f}")
                else:
                    st.metric("⚡ Frame Rate", "~30 FPS")
            
            with col4_stat:
                detection_time = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]).total_seconds()
                st.metric("⏱️ Runtime", f"{detection_time:.0f}s")
    
    # Footer with additional info
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 1rem; color: #666; font-size: 0.9rem;">
        <div style="margin-bottom: 0.5rem;">
            🎯 <strong>Object Detection Dashboard</strong> - Powered by YOLO & Streamlit
        </div>
        <div>
            ⚡ Optimized for performance | 🎨 Smooth animations | 📊 Real-time analytics
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Auto-refresh logic with performance optimization
    if st.session_state.detection_running and st.session_state.auto_refresh:
        # Dynamic refresh rate based on performance
        if st.session_state.fps > 20:
            time.sleep(0.03)  # Fast refresh for good performance
        elif st.session_state.fps > 10:
            time.sleep(0.05)  # Medium refresh
        else:
            time.sleep(0.1)   # Slower refresh for poor performance
        
        st.rerun()
    elif st.session_state.detection_running:
        # Manual refresh button when auto-refresh is off
        if st.button("🔄 Refresh Frame", key="manual_refresh"):
            st.rerun()

# Cleanup function
def cleanup():
    """Clean up resources"""
    if hasattr(st.session_state, 'detection_app'):
        app = st.session_state.detection_app
        if hasattr(app, 'webcam') and app.webcam is not None:
            app.webcam.release()

# Register cleanup
import atexit
atexit.register(cleanup)

if __name__ == "__main__":
    main()