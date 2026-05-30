#!/usr/bin/env python3
"""
Futuristic AI Air Mouse System
================================
Hand gesture-controlled cursor with Apple trackpad-like smoothness.
Supports multi-display extended screens with seamless movement.

Gestures:
- Index finger: Move cursor
- Index + Middle pinch (quick): Left click
- Index + Middle pinch (hold): Drag & drop
- Index + Ring pinch: Right click
- 3 fingers extended: Scroll up
- Pinky gesture (pinky extended, others curled): Scroll down
"""

import cv2
import pyautogui
import mediapipe as mp
import numpy as np
from screeninfo import get_monitors
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import threading
import sys

# Configure PyAutoGUI for safety
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# Suppress PyAutoGUI warnings on macOS
import warnings
warnings.filterwarnings('ignore')


@dataclass
class GestureConfig:
    """Configuration for gesture detection and cursor behavior"""
    # Movement smoothing
    SMOOTH_FACTOR: float = 0.15  # Lower = smoother, higher = more responsive
    PREDICTION_FACTOR: float = 0.3  # Predictive movement strength
    HISTORY_SIZE: int = 5  # For velocity calculation

    # Dead zone (micro-movements filter)
    DEAD_ZONE_PIXELS: int = 3  # Ignore movements smaller than this
    STABILIZATION_THRESHOLD: int = 2  # Consecutive movements needed

    # Pinch detection
    PINCH_THRESHOLD: float = 0.08  # Distance for pinch detection (adjusted for new API)
    PINCH_COOLDOWN: float = 0.15  # Seconds between clicks
    HOLD_THRESHOLD: float = 0.4  # Seconds to trigger hold/drag

    # Scroll
    SCROLL_COOLDOWN: float = 0.1  # Seconds between scrolls
    SCROLL_AMOUNT: int = 3  # Lines to scroll

    # Performance
    TARGET_FPS: int = 60
    FRAME_SKIP: int = 1  # Process every Nth frame (1 = all frames)

    # Camera
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    FLIP_CAMERA: bool = True  # Mirror image like a selfie camera


@dataclass
class ScreenBounds:
    """Represents a display's virtual bounds in the extended desktop"""
    x: int
    y: int
    width: int
    height: int
    is_primary: bool

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


class MultiDisplayManager:
    """Manages multiple displays as a unified virtual desktop"""

    def __init__(self):
        self.screens: List[ScreenBounds] = []
        self.virtual_bounds = {'min_x': 0, 'min_y': 0, 'max_x': 0, 'max_y': 0}
        self.total_width = 0
        self.total_height = 0
        self._refresh_displays()

    def _refresh_displays(self):
        """Detect all connected displays"""
        try:
            monitors = get_monitors()
            self.screens = []

            for monitor in monitors:
                screen = ScreenBounds(
                    x=monitor.x,
                    y=monitor.y,
                    width=monitor.width,
                    height=monitor.height,
                    is_primary=monitor.is_primary
                )
                self.screens.append(screen)

            if not self.screens:
                # Fallback for systems where screeninfo doesn't work
                screen_width, screen_height = pyautogui.size()
                self.screens = [ScreenBounds(0, 0, screen_width, screen_height, True)]

            # Calculate virtual desktop bounds
            self.virtual_bounds['min_x'] = min(s.x for s in self.screens)
            self.virtual_bounds['min_y'] = min(s.y for s in self.screens)
            self.virtual_bounds['max_x'] = max(s.right for s in self.screens)
            self.virtual_bounds['max_y'] = max(s.bottom for s in self.screens)

            self.total_width = self.virtual_bounds['max_x'] - self.virtual_bounds['min_x']
            self.total_height = self.virtual_bounds['max_y'] - self.virtual_bounds['min_y']

        except Exception as e:
            print(f"Error detecting displays: {e}")
            # Fallback
            screen_width, screen_height = pyautogui.size()
            self.screens = [ScreenBounds(0, 0, screen_width, screen_height, True)]
            self.virtual_bounds = {'min_x': 0, 'min_y': 0, 'max_x': screen_width, 'max_y': screen_height}
            self.total_width = screen_width
            self.total_height = screen_height

    def normalize_coordinates(self, x: float, y: float, hand_box: Tuple[float, float, float, float]) -> Tuple[int, int]:
        """
        Convert hand coordinates to virtual desktop coordinates
        Maps hand position relative to camera frame to multi-display virtual space
        """
        # x, y are normalized 0-1 within hand detection box
        box_x, box_y, box_w, box_h = hand_box

        # Calculate absolute position within camera frame
        abs_x = box_x + x * box_w
        abs_y = box_y + y * box_h

        # Map to virtual desktop with padding for comfort
        padding = 0.1  # 10% padding on each side
        effective_width = 1.0 - 2 * padding
        effective_height = 1.0 - 2 * padding

        # Clamp and normalize
        norm_x = max(0, min(1, (abs_x - padding) / effective_width))
        norm_y = max(0, min(1, (abs_y - padding) / effective_height))

        # Map to virtual desktop coordinates
        screen_x = int(norm_x * self.total_width + self.virtual_bounds['min_x'])
        screen_y = int(norm_y * self.total_height + self.virtual_bounds['min_y'])

        return screen_x, screen_y

    def get_screen_at_position(self, x: int, y: int) -> Optional[ScreenBounds]:
        """Find which screen contains the given coordinates"""
        for screen in self.screens:
            if screen.x <= x < screen.right and screen.y <= y < screen.bottom:
                return screen
        return None


class PredictiveSmoother:
    """
    Apple trackpad-like smooth cursor movement with predictive tracking
    Uses exponential smoothing + velocity prediction + dead-zone stabilization
    """

    def __init__(self, config: GestureConfig):
        self.config = config
        self.target_x: Optional[float] = None
        self.target_y: Optional[float] = None
        self.current_x: Optional[float] = None
        self.current_y: Optional[float] = None
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.position_history: deque = deque(maxlen=config.HISTORY_SIZE)
        self.stable_count = 0
        self.last_movement_time = time.time()

    def update(self, new_x: int, new_y: int) -> Tuple[int, int]:
        """
        Update with new target position and return smoothed position
        Implements predictive motion with dead-zone anti-shake
        """
        self.target_x = float(new_x)
        self.target_y = float(new_y)

        # Initialize on first call
        if self.current_x is None:
            self.current_x = self.target_x
            self.current_y = self.target_y
            self.position_history.append((new_x, new_y, time.time()))
            return new_x, new_y

        # Calculate velocity from history
        if len(self.position_history) >= 2:
            oldest = self.position_history[0]
            newest = self.position_history[-1]
            dt = newest[2] - oldest[2]
            if dt > 0.001:  # Avoid division by zero
                self.velocity_x = (newest[0] - oldest[0]) / dt
                self.velocity_y = (newest[1] - oldest[1]) / dt

        # Exponential smoothing
        alpha = self.config.SMOOTH_FACTOR
        self.current_x = alpha * self.target_x + (1 - alpha) * self.current_x
        self.current_y = alpha * self.target_y + (1 - alpha) * self.current_y

        # Add predictive component
        prediction_x = self.current_x + self.velocity_x * self.config.PREDICTION_FACTOR * 0.016  # ~60fps frame time
        prediction_y = self.current_y + self.velocity_y * self.config.PREDICTION_FACTOR * 0.016

        # Dead zone / anti-shake stabilization
        dx = abs(prediction_x - self.current_x)
        dy = abs(prediction_y - self.current_y)

        if dx < self.config.DEAD_ZONE_PIXELS and dy < self.config.DEAD_ZONE_PIXELS:
            self.stable_count += 1
            if self.stable_count < self.config.STABILIZATION_THRESHOLD:
                # Stay at previous position (dead zone)
                return int(self.current_x), int(self.current_y)
        else:
            self.stable_count = 0

        self.position_history.append((new_x, new_y, time.time()))
        self.last_movement_time = time.time()

        return int(prediction_x), int(prediction_y)

    def reset(self):
        """Reset the smoother state"""
        self.target_x = None
        self.target_y = None
        self.current_x = None
        self.current_y = None
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.position_history.clear()
        self.stable_count = 0


class GestureRecognizer:
    """Recognizes hand gestures from MediaPipe landmarks"""

    def __init__(self, config: GestureConfig):
        self.config = config
        self.last_pinch_time = 0
        self.pinch_start_time = 0
        self.is_pinching = False
        self.is_holding = False
        self.last_scroll_time = 0
        self.previous_pinch_type = None

    def get_finger_tip(self, landmarks, finger_idx: int) -> np.ndarray:
        """Get tip position for a finger (0=thumb, 1=index, etc.)"""
        return np.array([landmarks[finger_idx * 4 + 4].x,
                        landmarks[finger_idx * 4 + 4].y,
                        landmarks[finger_idx * 4 + 4].z])

    def get_finger_pip(self, landmarks, finger_idx: int) -> np.ndarray:
        """Get PIP joint position (knuckle)"""
        return np.array([landmarks[finger_idx * 4 + 2].x,
                        landmarks[finger_idx * 4 + 2].y,
                        landmarks[finger_idx * 4 + 2].z])

    def is_finger_extended(self, landmarks, finger_idx: int) -> bool:
        """Check if a finger is extended (tip is higher than PIP)"""
        tip = self.get_finger_tip(landmarks, finger_idx)
        pip = self.get_finger_pip(landmarks, finger_idx)
        # For MediaPipe, lower y is higher (top of image)
        return tip[1] < pip[1]

    def get_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Euclidean distance between two 3D points"""
        return np.linalg.norm(p1 - p2)

    def detect_pinch(self, landmarks, finger1: int, finger2: int) -> bool:
        """Detect if two fingers are pinching"""
        tip1 = self.get_finger_tip(landmarks, finger1)
        tip2 = self.get_finger_tip(landmarks, finger2)
        distance = self.get_distance(tip1, tip2)
        return distance < self.config.PINCH_THRESHOLD

    def recognize(self, landmarks) -> Dict[str, any]:
        """
        Recognize gestures from hand landmarks
        Returns dict with gesture information
        """
        current_time = time.time()
        gesture = {
            'cursor_x': None,
            'cursor_y': None,
            'left_click': False,
            'right_click': False,
            'drag': False,
            'scroll_up': False,
            'scroll_down': False,
            'is_pinching': False,
            'pinch_type': None  # 'left' or 'right'
        }

        # Get extended fingers
        index_extended = self.is_finger_extended(landmarks, 1)
        middle_extended = self.is_finger_extended(landmarks, 2)
        ring_extended = self.is_finger_extended(landmarks, 3)
        pinky_extended = self.is_finger_extended(landmarks, 4)
        thumb_extended = self.is_finger_extended(landmarks, 0) if len(landmarks) > 4 else False

        extended_count = sum([index_extended, middle_extended, ring_extended, pinky_extended])

        # Cursor position from index finger tip (always track even if pinching)
        index_tip = self.get_finger_tip(landmarks, 1)
        gesture['cursor_x'] = index_tip[0]
        gesture['cursor_y'] = index_tip[1]

        # Check for pinch gestures
        index_thumb_pinch = self.detect_pinch(landmarks, 1, 0)  # Index + Thumb for left click
        index_ring_pinch = self.detect_pinch(landmarks, 1, 3)

        # Index + Thumb pinch (Left click / Drag)
        if index_thumb_pinch:
            gesture['is_pinching'] = True
            gesture['pinch_type'] = 'left_thumb'

            if not self.is_pinching:
                # Pinch just started
                self.is_pinching = True
                self.pinch_start_time = current_time
                self.is_holding = False
            else:
                # Check if holding for drag
                if current_time - self.pinch_start_time > self.config.HOLD_THRESHOLD:
                    self.is_holding = True
                    gesture['drag'] = True

            if self.is_holding:
                gesture['drag'] = True
            elif current_time - self.last_pinch_time > self.config.PINCH_COOLDOWN:
                # Quick pinch = click
                if not self.is_holding:
                    gesture['left_click'] = True
                    self.last_pinch_time = current_time

        # Index + Ring pinch (Right click)
        elif index_ring_pinch:
            gesture['is_pinching'] = True
            gesture['pinch_type'] = 'right'

            if current_time - self.last_pinch_time > self.config.PINCH_COOLDOWN:
                gesture['right_click'] = True
                self.last_pinch_time = current_time
                self.is_pinching = True

        else:
            # No pinch detected
            self.is_pinching = False
            self.is_holding = False
            self.pinch_start_time = 0

        # Scroll gestures
        if current_time - self.last_scroll_time > self.config.SCROLL_COOLDOWN:
            # Three fingers for scroll up
            if extended_count >= 3 and index_extended and middle_extended and ring_extended:
                gesture['scroll_up'] = True
                self.last_scroll_time = current_time

            # Pinky gesture for scroll down (pinky extended, others curled)
            elif pinky_extended and not index_extended and not middle_extended and not ring_extended:
                gesture['scroll_down'] = True
                self.last_scroll_time = current_time

        return gesture


class AIAirMouse:
    """Main AI Air Mouse application"""

    def __init__(self):
        self.config = GestureConfig()
        self.display_manager = MultiDisplayManager()
        self.smoother = PredictiveSmoother(self.config)
        self.gesture_recognizer = GestureRecognizer(self.config)

        # MediaPipe setup - Use new Tasks API
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
        from mediapipe.tasks.python.vision import HandLandmarksConnections
        from mediapipe.tasks.python import BaseOptions
        import os
        
        self.hand_connections = HandLandmarksConnections.HAND_CONNECTIONS
        self.latest_detection_result = None
        
        # Result callback for live stream mode
        def result_callback(result, image, timestamp):
            self.latest_detection_result = result
        
        # Get model path
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'hand_landmarker.task')
        if not os.path.exists(model_path):
            model_path = self._get_model_path()
        
        # Configure base options with model
        base_options = BaseOptions(model_asset_path=model_path)
        
        # Configure hand landmarker options
        options = HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
            running_mode=RunningMode.LIVE_STREAM,  # Use LIVE_STREAM for real-time detection
            result_callback=result_callback
        )
        
        # Create hand landmarker
        self.hand_landmarker = HandLandmarker.create_from_options(options)

        # Camera setup
        self.cap = None
        self.camera_width = self.config.CAMERA_WIDTH
        self.camera_height = self.config.CAMERA_HEIGHT

        # State
        self.running = False
        self.frame_count = 0
        self.last_time = time.time()
        self.fps = 0
        self.current_hand_box = (0, 0, 1, 1)  # Normalized bbox

        # Drag state
        self.is_dragging = False
        self.latest_results = None

        # Debug info
        self.debug_info = {
            'fps': 0,
            'gesture': 'None',
            'pinch_distance': 0.0,
            'screen': 'Unknown'
        }

    def _get_model_path(self):
        """Get the path to the hand landmark model"""
        import mediapipe as mp
        import os
        
        # Try to find the model file
        mp_path = os.path.dirname(mp.__file__)
        model_path = os.path.join(mp_path, 'modules', 'hand_landmark', 'hand_landmarker.task')
        
        if os.path.exists(model_path):
            return model_path
        
        # Alternative locations
        alt_paths = [
            os.path.join(mp_path, 'tasks', 'python', 'vision', 'hand_landmarker.task'),
            os.path.join(mp_path, 'modules', 'hand_landmarker', 'hand_landmarker.task'),
        ]
        
        for path in alt_paths:
            if os.path.exists(path):
                return path
        
        # If no model file found, return None (will use default)
        return None

    def initialize_camera(self) -> bool:
        """Initialize the webcam"""
        print("Initializing camera...")

        # Try different camera indices
        for camera_idx in [0, 1, 2]:
            self.cap = cv2.VideoCapture(camera_idx)
            if self.cap.isOpened():
                # Set camera properties for better performance
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
                self.cap.set(cv2.CAP_PROP_FPS, 60)

                # Give camera time to initialize
                time.sleep(0.5)

                # Test capture
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f"Camera {camera_idx} initialized: {actual_width}x{actual_height}")
                    self.camera_width = actual_width
                    self.camera_height = actual_height
                    return True
                else:
                    self.cap.release()

        print("Failed to initialize camera")
        return False

    def calculate_hand_box(self, landmarks, frame_shape) -> Tuple[float, float, float, float]:
        """Calculate bounding box around hand for coordinate mapping"""
        h, w = frame_shape[:2]
        x_coords = [lm.x for lm in landmarks]
        y_coords = [lm.y for lm in landmarks]

        margin = 0.2
        x_min = max(0, min(x_coords) - margin)
        y_min = max(0, min(y_coords) - margin)
        x_max = min(1, max(x_coords) + margin)
        y_max = min(1, max(y_coords) + margin)

        return (x_min, y_min, x_max - x_min, y_max - y_min)

    def process_frame(self, frame) -> np.ndarray:
        """Process a single video frame"""
        # Flip frame horizontally if configured (like a mirror)
        if self.config.FLIP_CAMERA:
            frame = cv2.flip(frame, 1)

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to MediaPipe Image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hands using async method for live stream mode
        timestamp = int(time.time() * 1000)
        self.hand_landmarker.detect_async(mp_image, timestamp)
        
        # Get results from callback
        detection_result = self.latest_detection_result
        self.latest_detection_result = None  # Clear for next frame

        # Create annotated frame
        annotated_frame = frame.copy()

        if detection_result and detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                # Draw hand landmarks
                self.draw_landmarks(annotated_frame, hand_landmarks)

                # Calculate hand bounding box
                self.current_hand_box = self.calculate_hand_box(
                    hand_landmarks,
                    frame.shape
                )

                # Recognize gestures
                gesture = self.gesture_recognizer.recognize(hand_landmarks)

                # Handle cursor movement
                if gesture['cursor_x'] is not None and gesture['cursor_y'] is not None:
                    # Map to screen coordinates
                    screen_x, screen_y = self.display_manager.normalize_coordinates(
                        gesture['cursor_x'],
                        gesture['cursor_y'],
                        self.current_hand_box
                    )

                    # Apply smoothing
                    smooth_x, smooth_y = self.smoother.update(screen_x, screen_y)

                    # Move cursor
                    try:
                        pyautogui.moveTo(smooth_x, smooth_y, duration=0)
                    except Exception as e:
                        pass  # Ignore cursor move errors

                    # Handle clicks and gestures
                    self.handle_gestures(gesture)

                # Update debug info
                self.update_debug_info(gesture, hand_landmarks)
        else:
            # No hand detected
            self.smoother.reset()
            self.debug_info['gesture'] = 'No hand'

        # Draw debug overlay
        self.draw_overlay(annotated_frame)

        return annotated_frame

    def draw_landmarks(self, frame, landmarks):
        """Draw hand landmarks on frame"""
        h, w = frame.shape[:2]
        
        # Draw connections - Connection objects have 'start' and 'end' attributes
        for connection in self.hand_connections:
            start_idx = connection.start
            end_idx = connection.end
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start_point = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
                end_point = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
                cv2.line(frame, start_point, end_point, (0, 0, 255), 2)
        
        # Draw landmarks
        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    def handle_gestures(self, gesture: Dict):
        """Execute mouse actions based on gestures"""
        try:
            # Left click
            if gesture['left_click']:
                pyautogui.mouseDown()
                pyautogui.mouseUp()
                print("Left click")

            # Right click
            if gesture['right_click']:
                pyautogui.rightClick()
                print("Right click")

            # Drag handling
            if gesture['drag'] and not self.is_dragging:
                pyautogui.mouseDown()
                self.is_dragging = True
                print("Drag start")
            elif not gesture['drag'] and self.is_dragging:
                pyautogui.mouseUp()
                self.is_dragging = False
                print("Drag end")

            # Scroll up
            if gesture['scroll_up']:
                pyautogui.scroll(self.config.SCROLL_AMOUNT)
                print("Scroll up")

            # Scroll down
            if gesture['scroll_down']:
                pyautogui.scroll(-self.config.SCROLL_AMOUNT)
                print("Scroll down")

        except Exception as e:
            print(f"Gesture handling error: {e}")

    def update_debug_info(self, gesture: Dict, landmarks):
        """Update debug information display"""
        # Calculate pinch distance
        tip1 = np.array([landmarks[8].x, landmarks[8].y, landmarks[8].z])  # Index
        tip2 = np.array([landmarks[12].x, landmarks[12].y, landmarks[12].z])  # Middle
        self.debug_info['pinch_distance'] = np.linalg.norm(tip1 - tip2)

        # Current gesture
        if gesture['left_click']:
            self.debug_info['gesture'] = 'LEFT CLICK'
        elif gesture['right_click']:
            self.debug_info['gesture'] = 'RIGHT CLICK'
        elif gesture['drag']:
            self.debug_info['gesture'] = 'DRAG'
        elif gesture['scroll_up']:
            self.debug_info['gesture'] = 'SCROLL UP'
        elif gesture['scroll_down']:
            self.debug_info['gesture'] = 'SCROLL DOWN'
        elif gesture['is_pinching']:
            self.debug_info['gesture'] = f"PINCH ({gesture['pinch_type']})"
        else:
            self.debug_info['gesture'] = 'MOVE'

        # Current screen
        try:
            x, y = pyautogui.position()
            screen = self.display_manager.get_screen_at_position(x, y)
            if screen:
                self.debug_info['screen'] = f"Screen {self.display_manager.screens.index(screen) + 1} ({'Primary' if screen.is_primary else 'Extended'})"
            else:
                self.debug_info['screen'] = 'Unknown'
        except:
            self.debug_info['screen'] = 'Error'

    def draw_overlay(self, frame):
        """Draw debug overlay on frame"""
        # FPS
        cv2.putText(frame, f"FPS: {self.fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Gesture info
        cv2.putText(frame, f"Gesture: {self.debug_info['gesture']}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Pinch distance
        cv2.putText(frame, f"Pinch: {self.debug_info['pinch_distance']:.3f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Screen info
        cv2.putText(frame, f"Screen: {self.debug_info['screen']}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # Draw displays info
        y_offset = 150
        cv2.putText(frame, "Displays:", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        for i, screen in enumerate(self.display_manager.screens):
            y_offset += 25
            text = f"  {i+1}: {screen.width}x{screen.height} @ ({screen.x},{screen.y})"
            color = (0, 255, 0) if screen.is_primary else (0, 200, 200)
            cv2.putText(frame, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Instructions
        y_start = frame.shape[0] - 180
        instructions = [
            "CONTROLS:",
            "Index finger: Move cursor",
            "Index+Middle pinch (quick): Left click",
            "Index+Middle pinch (hold): Drag & drop",
            "Index+Ring pinch: Right click",
            "3 fingers: Scroll up",
            "Pinky only: Scroll down",
            "Press 'Q' to quit"
        ]
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (10, y_start + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self):
        """Main application loop"""
        print("=" * 60)
        print("AI AIR MOUSE - Futuristic Hand Gesture Control")
        print("=" * 60)
        print(f"Detected {len(self.display_manager.screens)} display(s)")
        print(f"Virtual desktop: {self.display_manager.total_width}x{self.display_manager.total_height}")
        print("\nStarting camera...")

        if not self.initialize_camera():
            print("Failed to initialize camera. Exiting.")
            return

        print("\nControls:")
        print("  - Index finger: Move cursor")
        print("  - Index+Middle pinch (quick): Left click")
        print("  - Index+Middle pinch (hold): Drag & drop")
        print("  - Index+Ring pinch: Right click")
        print("  - 3 fingers: Scroll up")
        print("  - Pinky only: Scroll down")
        print("  - Press 'Q' or ESC to quit\n")

        self.running = True

        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    time.sleep(0.01)
                    continue

                # Process frame
                processed_frame = self.process_frame(frame)

                # Calculate FPS
                self.frame_count += 1
                current_time = time.time()
                if current_time - self.last_time >= 1.0:
                    self.fps = self.frame_count
                    self.frame_count = 0
                    self.last_time = current_time

                # Show frame
                cv2.imshow('AI Air Mouse', processed_frame)

                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    self.running = False

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.shutdown()

    def shutdown(self):
        """Clean up resources"""
        print("\nShutting down...")
        self.running = False

        # Release drag if active
        if self.is_dragging:
            try:
                pyautogui.mouseUp()
            except:
                pass
            self.is_dragging = False

        # Release camera
        if self.cap:
            self.cap.release()

        # Close windows
        cv2.destroyAllWindows()

        print("Goodbye!")


def main():
    """Entry point"""
    # Disable PyAutoGUI failsafe for smoother operation
    # User can still quit with Q key
    pyautogui.FAILSAFE = False

    # Create and run AI Air Mouse
    app = AIAirMouse()
    app.run()


if __name__ == "__main__":
    main()
