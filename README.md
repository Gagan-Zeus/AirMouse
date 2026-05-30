# AI Air Mouse

A futuristic AI-powered hand gesture-controlled mouse system with Apple trackpad-like smoothness and multi-display support.

![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)

## Features

- **Hand Gesture Control**: Control your cursor using natural hand movements
- **Multi-Display Support**: Seamless cursor movement across MacBook + Monitor + iPad or any extended screen setup
- **Apple Trackpad-like Smoothness**: Predictive cursor motion with velocity-based smoothing
- **Dead Zone Stabilization**: Anti-shake filtering for micro-movements
- **60 FPS Optimization**: High-performance real-time processing
- **Premium Responsiveness**: Low-latency gesture recognition

## Gesture Controls

| Gesture | Action |
|---------|--------|
| Index Finger | Move cursor |
| Index + Middle (quick pinch) | Left click |
| Index + Middle (hold pinch) | Drag & drop tabs between screens |
| Index + Ring pinch | Right click |
| 3 fingers extended | Scroll up |
| Pinky extended (others curled) | Scroll down |

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam
- Multiple displays (optional, for multi-display features)

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install opencv-python mediapipe pyautogui numpy screeninfo
```

### macOS Users

If you encounter permission issues:
```bash
# Grant terminal/camera permissions in System Preferences
# Security & Privacy > Privacy > Camera > Terminal

# Run with Python from command line
python3 air_mouse.py
```

### Linux Users

You may need additional dependencies for OpenCV:
```bash
# Ubuntu/Debian
sudo apt-get install python3-opencv

# Fedora
sudo dnf install opencv-python3
```

## Usage

### Run the Application

```bash
python air_mouse.py
```

### Controls

Once the application starts:
1. **Show your hand** to the camera
2. **Point with index finger** to move the cursor
3. **Pinch index + middle fingers** for left click (quick) or drag (hold)
4. **Pinch index + ring fingers** for right click
5. **Show 3 fingers** to scroll up
6. **Show only pinky** to scroll down
7. **Press 'Q' or ESC** to quit

### Configuration

You can adjust settings in the `GestureConfig` class:

```python
@dataclass
class GestureConfig:
    SMOOTH_FACTOR: float = 0.15      # Cursor smoothing (lower = smoother)
    PREDICTION_FACTOR: float = 0.3    # Predictive motion strength
    DEAD_ZONE_PIXELS: int = 3        # Ignore small movements
    PINCH_THRESHOLD: float = 0.045   # Pinch detection sensitivity
    PINCH_COOLDOWN: float = 0.15     # Time between clicks
    HOLD_THRESHOLD: float = 0.4      # Time to trigger drag
```

## System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Webcam    │────▶│  MediaPipe   │────▶│ Gesture         │
│   (Input)   │     │  Hand Track  │     │ Recognition     │
└─────────────┘     └──────────────┘     └─────────────────┘
                                                │
                                                ▼
                                       ┌─────────────────┐
                                       │ Multi-Display   │
                                       │ Manager         │
                                       └─────────────────┘
                                                │
                                                ▼
                                       ┌─────────────────┐
                                       │ Predictive      │
                                       │ Smoother        │
                                       └─────────────────┘
                                                │
                                                ▼
                                       ┌─────────────────┐
                                       │ PyAutoGUI       │
                                       │ (Cursor/Click)  │
                                       └─────────────────┘
```

## Features Deep Dive

### Multi-Display Support

The system automatically detects all connected displays using `screeninfo` and creates a unified virtual desktop. Your hand movements are mapped proportionally across all screens:

- MacBook Pro display
- External monitor
- iPad (via Sidecar)
- Any other extended displays

### Predictive Cursor Motion

Uses exponential smoothing combined with velocity prediction:
- Tracks position history
- Calculates instantaneous velocity
- Adds predictive component to cursor movement
- Creates that "Apple trackpad" feel

### Dead Zone Stabilization

Filters out micro-tremors and small hand movements:
- Configurable dead zone size
- Requires consecutive movements to activate
- Prevents cursor drift when hand is still
- Smooth cursor stops

### 60 FPS Optimization

- Target 60 FPS processing
- Frame skipping if needed
- Efficient NumPy operations
- Optimized MediaPipe configuration

## Troubleshooting

### Camera not detected
- Check webcam permissions in system settings
- Try different camera indices (0, 1, 2)
- Close other applications using the camera

### Cursor too sensitive / not sensitive enough
- Adjust `SMOOTH_FACTOR` in configuration
- Adjust `DEAD_ZONE_PIXELS` for filtering
- Modify `PREDICTION_FACTOR` for responsiveness

### Pinch not working
- Ensure good lighting on your hands
- Adjust `PINCH_THRESHOLD` value
- Make sure fingers are clearly visible

### Multi-display issues
- Ensure all displays are connected before starting
- Check `screeninfo` returns correct monitor info
- Verify display arrangement in system settings

## Performance Tips

1. **Good Lighting**: Ensure your hand is well-lit for best tracking
2. **Camera Quality**: Higher resolution camera = better tracking
3. **Background**: Clean background helps hand detection
4. **Distance**: Keep hand 1-2 feet from camera

## Safety

- Press 'Q' or ESC to quit at any time
- The cursor follows your hand, so you can always reach the quit button
- System runs locally - no data is sent to any server

## Contributing

Feel free to submit issues and enhancement requests!

## License

MIT License - Free for personal and commercial use.

## Acknowledgments

- MediaPipe for hand tracking
- OpenCV for computer vision
- PyAutoGUI for mouse control
- ScreenInfo for display management
