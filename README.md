# Gesture-Controlled Windows Computer

A real-time hand-gesture recognition and computer-control system built with Python, OpenCV, MediaPipe, and PyAutoGUI.

The application tracks one or two hands through a webcam, classifies static hand poses and temporal motions, stabilizes predictions, and maps recognized gestures to configurable Windows mouse, keyboard, window-management, media, editing, and system actions.

The current version assumes:

- **Windows**
- **Right-hand dominance**
- The **right hand** performs pointer and action gestures
- The **left hand** acts as an optional mode modifier
- Existing one-handed controls remain active unless the left hand enters a defined modifier pose
- Destructive actions require hold-to-confirm gestures
- The Windows on-screen keyboard is used for text entry

See [`CONTROLS.md`](CONTROLS.md) for the complete gesture-to-action reference.

---

## Purpose and Use Cases

The project is an experimental human-computer interaction platform for controlling Windows through visible hand poses and motion. It is intended for:

- Hands-free navigation when conventional mouse or keyboard input is inconvenient
- Accessibility-oriented prototyping and research
- Touchless interaction in presentations, demonstrations, kiosks, workshops, and shared environments
- Computer-vision, gesture-recognition, and HCI experimentation
- Custom gesture-command workflows for browser, media, editing, and window-management tasks

The system is not a replacement for certified accessibility hardware or safety-critical input devices. Recognition quality depends on camera placement, lighting, hand visibility, motion speed, and user-specific gesture execution.

## Project Status

This version provides broad Windows control through one-handed gestures, left-hand modifier modes, stateful pointer interaction, and coordinated two-hand gestures. The implementation remains an experimental rule-based system. Before relying on it for daily use, calibrate thresholds, review every binding in [`CONTROLS.md`](CONTROLS.md), and test with non-destructive actions while computer control is disarmed.

---

## Features

### Hand tracking and recognition

- Real-time webcam capture with OpenCV
- MediaPipe Hands landmark tracking
- Tracking of up to two hands
- Stable dominant-hand and modifier-hand identity assignment
- Palm-relative landmark normalization
- Rule-based static gesture recognition
- Temporal motion recognition
- Gesture smoothing and debounce
- Motion cooldowns and pose gating
- Per-hand labels, confidence values, FPS, control state, active mode, recent motion, recent two-hand gesture, and last action overlays

### Computer control

- Mouse pointer movement
- Left click
- Right click
- Middle click
- Click-and-drag
- Browser navigation
- Scrolling
- Browser tab switching
- Volume and media controls
- Window snapping, maximizing, minimizing, switching, and closing
- Editing shortcuts such as copy, paste, undo, redo, cut, and select all
- Virtual desktop navigation
- Task View
- Screenshot tool
- Windows on-screen keyboard
- Computer locking
- Emergency disarm

### One-handed and two-handed interaction

- Default one-handed command mappings
- Left-hand modifier modes:
  - Window mode
  - Media mode
  - Editing mode
  - System mode
- Symmetric two-hand gestures:
  - Spread and compress
  - Synchronized vertical movement
  - Two-fist window control
  - Two-hand rotation
  - Emergency two-palm hold
  - Two-hand screenshot frame gesture

---

## Control Model

The system uses a mode-based gesture grammar instead of assigning every computer action to a unique unrelated gesture.

### Dominant hand

The **right hand** is the primary action hand. It controls:

- Pointer movement
- Clicking
- Dragging
- Swipes
- Rotations
- Confirmation gestures
- Mode-specific actions

### Modifier hand

The **left hand** activates a mode only after holding one of the defined poses stably.

| Left-hand pose | Mode |
|---|---|
| No defined modifier pose | Pointer/default mode |
| Open palm | Window mode |
| Fist | Media mode |
| Peace sign | Editing mode |
| Three fingers | System mode |

A second hand does not automatically disable one-handed controls. Mode switching begins only when the left hand forms one of the recognized modifier poses.

### Symmetric two-hand gestures

Some actions use both hands as equal participants rather than treating the left hand as a modifier. Examples include two-hand zooming, two-fist window control, synchronized scrolling, and emergency disarm.

---

## Current Gesture Vocabulary

### Static gestures

| Internal name | Description |
|---|---|
| `open_palm` | Open hand |
| `fist` | Closed fist |
| `thumbs_up` | Thumb extended upward |
| `thumbs_down` | Thumb extended downward |
| `peace` | Index and middle fingers extended |
| `three_fingers` | Index, middle, and ring fingers extended |
| `pointing_index` | Index finger extended |
| `pinch` | Thumb and index finger touching or nearly touching |
| `middle_pinch` | Thumb and middle finger touching or nearly touching |
| `l_shape` | Thumb and index finger form an L shape |
| `horns` | Index and pinky extended |
| `unknown` | No supported gesture matched |

### One-handed motions

The motion recognizer supports directional swipes for several hand poses.

| Pose | Supported directions |
|---|---|
| Open palm | Left, right, up, down |
| Fist | Left, right, up, down |
| Two fingers | Left, right, up, down |
| Three fingers | Left, right, up, down |

It also supports:

- `open_palm_rotate_clockwise`
- `open_palm_rotate_counterclockwise`

### Two-handed motions

- `two_hand_spread`
- `two_hand_pinch`
- `two_hand_swipe_up`
- `two_hand_swipe_down`
- `two_fist_spread`
- `two_fist_compress`
- `two_hand_rotate_clockwise`
- `two_hand_rotate_counterclockwise`
- `two_open_palms_hold`
- `frame_gesture`

For the complete action mapping, see [`CONTROLS.md`](CONTROLS.md).

---

## Runtime Pipeline

```text
Webcam frame
    ↓
OpenCV camera capture
    ↓
MediaPipe hand landmark detection
    ↓
Stable right/left hand identity assignment
    ↓
Palm-relative landmark normalization
    ↓
Static gesture classification
    ↓
One-hand motion classification
    ↓
Gesture smoothing and debounce
    ↓
Left-hand control-mode selection
    ↓
Two-hand gesture classification
    ↓
Stateful click / drag / hold interpretation
    ↓
Gesture-to-action routing
    ↓
PyAutoGUI or Windows command execution
    ↓
Overlay rendering, event emission, and logging
```

Recognition and computer control are intentionally separated:

```text
recognition → semantic gesture event → action router → operating-system action
```

The classifier does not directly press keys or move the mouse.

---

## Project Architecture

```text
gesture-recognition/
├── main.py
├── README.md
├── CONTROLS.md
├── requirements.txt
├── default_config.json
├── run_tests.py
│
├── configs/
│   └── computer_control.json
│
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── camera.py
│   ├── config.py
│   ├── hand_tracker.py
│   ├── hand_identity_tracker.py
│   ├── gesture_classifier.py
│   ├── gesture_smoother.py
│   ├── gesture_state_machine.py
│   ├── bimanual_gesture_classifier.py
│   ├── control_modes.py
│   ├── computer_control.py
│   ├── events.py
│   ├── overlay.py
│   └── logging_utils.py
│
└── tests/
    ├── __init__.py
    ├── test_geometry_utils.py
    ├── test_gesture_classifier.py
    ├── test_smoother.py
    ├── test_computer_control.py
    ├── test_control_modes.py
    ├── test_gesture_state_machine.py
    ├── test_hand_identity_tracker.py
    └── test_bimanual_gesture_classifier.py
```

The test modules shown above correspond to the expanded architecture. Repositories that have not yet incorporated every new module should add the matching tests as those modules are integrated.

---

## File Reference

### Root files

#### `main.py`

Command-line entry point.

Responsibilities:

- Parse command-line arguments
- Load default or custom configuration
- Generate a default configuration file
- Create `GestureApp`
- Start the application loop

#### `README.md`

Project documentation, setup instructions, architecture, development notes, and troubleshooting.

#### `CONTROLS.md`

Complete table of gestures, modes, keyboard controls, and corresponding Windows actions.

#### `requirements.txt`

Runtime Python dependencies.

Expected core packages:

```text
mediapipe
opencv-python
numpy
pyautogui
```

#### `default_config.json`

Main recognition and overlay configuration.

Contains settings for:

- Camera
- MediaPipe hand tracking
- Static gesture thresholds
- Motion thresholds
- Bimanual gesture thresholds
- Smoothing
- Overlay rendering
- Logging

#### `run_tests.py`

Standalone test runner for environments where the repository uses plain assertion-based tests in addition to `pytest`.

---

### `configs/`

#### `configs/computer_control.json`

Windows action and control-grammar configuration.

Contains:

- Global control enablement
- Arming requirement
- Pointer settings
- Pointer action definitions
- One-handed action bindings
- Mode-specific action bindings
- Two-handed action bindings
- Cooldowns
- Minimum confidence values
- Hold durations
- Mode-stability settings

This file controls what a recognized gesture does without changing classifier code.

---

### `src/`

#### `src/app.py`

Main application orchestrator.

Responsibilities:

- Open the camera
- Read frames
- Detect hands
- Assign stable hand identities
- Classify gestures and motions
- Smooth static predictions
- Select the active mode
- Interpret stateful pointer gestures
- Detect bimanual gestures
- Route recognized actions
- Draw the overlay
- Process keyboard controls
- Cleanly release resources on shutdown

#### `src/camera.py`

OpenCV camera abstraction.

Responsibilities:

- Open the selected camera device
- Configure resolution and requested FPS
- Read frames
- Mirror frames when configured
- Track measured FPS
- Release the camera

#### `src/config.py`

Typed configuration definitions.

Contains dataclasses such as:

- `CameraConfig`
- `HandTrackerConfig`
- `GestureConfig`
- `BimanualConfig`
- `SmootherConfig`
- `OverlayConfig`
- `LoggingConfig`
- `AppConfig`

Also supports JSON serialization and deserialization.

#### `src/hand_tracker.py`

MediaPipe Hands integration.

Responsibilities:

- Initialize MediaPipe Hands
- Convert OpenCV frames to the expected color format
- Detect hand landmarks
- Return raw and normalized landmarks
- Estimate palm size
- Expose landmark indices
- Return handedness metadata

#### `src/hand_identity_tracker.py`

Maintains stable semantic hand roles across frames.

Roles:

- Track `0`: right/dominant hand
- Track `1`: left/modifier hand

Assignment considers:

- Detected handedness
- Wrist position continuity
- Track freshness
- Expected screen-side position

This prevents action and modifier roles from randomly swapping when MediaPipe handedness fluctuates.

#### `src/gesture_classifier.py`

Static and one-handed motion classification.

Responsibilities:

- Compute finger-extension states
- Detect pinches
- Recognize supported static poses
- Track recent motion history
- Detect pose-gated swipes
- Detect open-palm rotation
- Return confidence and motion metadata

The classifier outputs semantic gesture names only. It does not control Windows.

#### `src/gesture_smoother.py`

Stabilizes frame-by-frame static gesture predictions.

Responsibilities:

- Maintain per-hand prediction history
- Apply agreement thresholds
- Debounce gesture changes
- Reduce label flicker

Transient motion events bypass majority-vote smoothing so they are not suppressed.

#### `src/gesture_state_machine.py`

Interprets gestures that depend on time and lifecycle.

Responsibilities:

- Distinguish a quick pinch click from a held pinch drag
- Emit drag start and drag end events
- Track hold-to-confirm actions
- Reset held state safely when tracking is interrupted

#### `src/bimanual_gesture_classifier.py`

Recognizes coordinated two-hand gestures.

Computed features include:

- Palm-to-palm distance
- Distance change
- Average hand translation
- Relative hand angle
- Accumulated rotation
- Pose agreement
- Synchronized motion direction

#### `src/control_modes.py`

Left-hand modifier mode selection and mode normalization.

Defines:

- `pointer`
- `window`
- `media`
- `editing`
- `system`

It requires the modifier pose to remain stable before changing modes and uses a short release grace period to prevent flickering.

#### `src/computer_control.py`

Windows input and action execution layer.

Responsibilities:

- Load action bindings
- Enforce enable and arm state
- Apply global and per-binding cooldowns
- Enforce minimum confidence
- Execute keyboard shortcuts
- Execute key presses
- Scroll vertically and horizontally
- Move the mouse
- Click or hold mouse buttons
- Launch Windows commands such as `osk.exe`
- Cache screen dimensions
- Throttle pointer updates
- Keep PyAutoGUI's fail-safe enabled
- Release held mouse buttons during shutdown

#### `src/events.py`

Gesture event definitions and event bus.

Use this layer to integrate gestures with other applications without coupling them directly to the classifier.

#### `src/overlay.py`

OpenCV overlay renderer.

Displays:

- Hand landmarks
- Hand role
- Gesture label
- Confidence
- FPS
- Recent motion
- Recent two-hand gesture
- Computer-control state
- Armed/disarmed state
- Active mode
- Pointer state
- Last executed action

#### `src/logging_utils.py`

Console and JSONL logging utilities.

Can record recognized gesture events for debugging and later analysis.

---

### `tests/`

#### `tests/test_geometry_utils.py`

Tests low-level geometric calculations.

#### `tests/test_gesture_classifier.py`

Tests static gestures and one-handed motions using synthetic landmarks.

#### `tests/test_smoother.py`

Tests agreement, debounce, and reset behavior.

#### `tests/test_computer_control.py`

Tests gesture-to-action routing with a fake PyAutoGUI-compatible input driver.

The tests should not move the real mouse or press real keys.

#### `tests/test_control_modes.py`

Tests left-hand mode selection, stability requirements, and release grace periods.

#### `tests/test_gesture_state_machine.py`

Tests click, drag, release, and hold-to-confirm behavior.

#### `tests/test_hand_identity_tracker.py`

Tests stable dominant/modifier role assignment.

#### `tests/test_bimanual_gesture_classifier.py`

Tests spread, compress, synchronized movement, rotation, and hold gestures.

---

## Requirements

- Windows 10 or Windows 11
- Python 3.10, 3.11, or 3.12 recommended
- Webcam
- Desktop graphical environment
- Permission for Python to control mouse and keyboard input

MediaPipe wheel availability can lag behind the newest Python releases. Python 3.10 or 3.11 is the safest choice if installation fails.

---

## Installation

Clone the repository:

```powershell
git clone https://github.com/kgarjani/gesture-recognition.git
cd gesture-recognition
```

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade `pip`:

```powershell
python -m pip install --upgrade pip
```

Install runtime dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install development dependencies if they are not already listed:

```powershell
python -m pip install pytest
```

---

## MediaPipe Compatibility

The project uses the legacy MediaPipe Solutions API:

```python
mp.solutions.hands
```

Use a compatible MediaPipe version in `requirements.txt`:

```text
mediapipe==0.10.21
opencv-python>=4.8.0
numpy>=1.24,<2.0
pyautogui>=0.9.54
```

Verify the installed package:

```powershell
python -c "import mediapipe as mp; print(mp.__file__); print(getattr(mp, '__version__', 'unknown')); print(hasattr(mp, 'solutions'))"
```

The final line should be:

```text
True
```

If it prints `False`, reinstall the pinned version:

```powershell
python -m pip uninstall -y mediapipe
python -m pip install --force-reinstall mediapipe==0.10.21
```

Also verify that no local file or directory is shadowing the package:

```text
mediapipe.py
mediapipe/
```

Neither should exist in the project root.

---

## Running the Application

Run with the default configuration:

```powershell
python main.py
```

Run with a custom recognition configuration:

```powershell
python main.py --config default_config.json
```

Select another camera:

```powershell
python main.py --camera 1
```

Disable mirroring:

```powershell
python main.py --no-mirror
```

Generate a new default configuration:

```powershell
python main.py --generate-config
```

---

## Camera-Window Keyboard Controls

| Key | Action |
|---|---|
| `C` | Enable or disable computer control |
| `A` | Arm or disarm computer control |
| `P` | Enable or disable pointer movement |
| `Q` or `Esc` | Quit the application |

Computer actions are executed only when the necessary control state is active.

Typical startup sequence:

1. Run `python main.py`.
2. Confirm that hands and gesture labels are detected correctly.
3. Press `C` to enable computer control.
4. Press `A` to arm computer control.
5. Press `P` if pointer movement is currently disabled.
6. Use the right hand for actions and the left hand for optional modifier modes.

---

## Safety Model

Gesture-based OS control can produce unintended actions. The project includes several safeguards.

### Enable and arm state

Control can be:

- Disabled
- Enabled but disarmed
- Enabled and armed

Recognition continues even while control is disarmed.

### Destructive-action holds

Actions such as closing a window or locking the computer require the relevant gesture to be held for a configured duration.

### Emergency disarm

Either of these can disarm control:

- Hold one open palm for the configured emergency duration
- Hold two open palms for the configured two-hand emergency duration

### PyAutoGUI fail-safe

The PyAutoGUI corner fail-safe remains enabled.

Move the mouse to a screen corner if PyAutoGUI behaves unexpectedly.

Do not set:

```python
pyautogui.FAILSAFE = False
```

### Input release on shutdown

The controller releases held mouse buttons and resets pointer state when:

- Computer control is disabled
- The system is disarmed
- Pointer mode is disabled
- The app exits
- Tracking is interrupted

---

## Configuration

There are two main configuration files.

### `default_config.json`

Controls recognition and presentation.

Important sections:

```json
{
  "camera": {},
  "hand_tracker": {},
  "gesture": {},
  "bimanual": {},
  "smoother": {},
  "overlay": {},
  "logging": {}
}
```

### `configs/computer_control.json`

Controls OS behavior.

Important sections:

```json
{
  "enabled": false,
  "require_armed": true,
  "armed": false,
  "modes": {},
  "gesture_state": {},
  "pointer": {},
  "pointer_actions": {},
  "bindings": {},
  "mode_bindings": {},
  "bimanual_bindings": {}
}
```

---

## Pointer Configuration

Example:

```json
{
  "pointer": {
    "enabled": true,
    "movement_gesture": "pointing_index",
    "min_confidence": 0.65,
    "smoothing_alpha": 0.25,
    "dead_zone_pixels": 3.0,
    "camera_margin_x": 0.05,
    "camera_margin_y": 0.05,
    "invert_x": false,
    "invert_y": false,
    "max_updates_per_second": 20.0,
    "screen_size_cache_seconds": 2.0
  }
}
```

### Tuning

| Symptom | Adjustment |
|---|---|
| Cursor is jittery | Lower `smoothing_alpha` or increase `dead_zone_pixels` |
| Cursor feels delayed | Increase `smoothing_alpha` |
| Camera FPS drops while moving mouse | Lower `max_updates_per_second` |
| Pointer does not reach screen edges | Increase camera margins carefully or reduce them depending on mapping |
| Pointer direction is reversed | Change `invert_x` or `invert_y` |
| Pointer activates too easily | Increase `min_confidence` |

The pointer output is intentionally rate-limited independently from camera processing.

---

## Gesture and Motion Configuration

Important settings include:

```json
{
  "gesture": {
    "finger_extended_angle_threshold": 160.0,
    "finger_curled_angle_threshold": 100.0,
    "thumb_extended_ratio": 0.6,
    "pinch_distance_ratio": 0.18,
    "middle_pinch_distance_ratio": 0.18,
    "motion_window_frames": 12,
    "motion_min_frames": 5,
    "motion_pose_agreement": 0.65,
    "motion_cooldown_frames": 10,
    "motion_max_orthogonal_ratio": 0.55,
    "side_swipe_min_displacement_ratio": 0.9,
    "vertical_swipe_min_displacement_ratio": 0.9,
    "rotation_min_degrees": 55.0
  }
}
```

### Tuning

| Symptom | Adjustment |
|---|---|
| Swipes trigger too easily | Increase swipe displacement thresholds |
| Swipes are difficult to trigger | Decrease swipe displacement thresholds |
| Diagonal motion is misclassified | Decrease `motion_max_orthogonal_ratio` |
| Motion fires multiple times | Increase `motion_cooldown_frames` |
| Rotation triggers too easily | Increase `rotation_min_degrees` |
| Gesture pose changes during motion | Increase `motion_pose_agreement` |

---

## Bimanual Configuration

Example:

```json
{
  "bimanual": {
    "history_frames": 12,
    "min_frames": 5,
    "pose_agreement": 0.7,
    "cooldown_frames": 15,
    "spread_min_ratio": 0.8,
    "fist_spread_min_ratio": 0.75,
    "vertical_swipe_min_ratio": 0.8,
    "max_orthogonal_ratio": 0.55,
    "rotation_min_degrees": 35.0,
    "rotation_max_spread_ratio": 0.5,
    "emergency_hold_seconds": 1.5,
    "frame_hold_seconds": 0.8
  }
}
```

Two-hand measurements are normalized by average palm size so thresholds are less dependent on camera distance.

---

## Action Bindings

A default one-handed binding:

```json
{
  "open_palm_swipe_left": {
    "type": "hotkey",
    "keys": ["alt", "left"],
    "description": "Browser back",
    "min_confidence": 0.65,
    "cooldown_seconds": 0.6
  }
}
```

A mode-specific binding:

```json
{
  "mode_bindings": {
    "editing": {
      "swipe_left": {
        "type": "hotkey",
        "keys": ["ctrl", "z"],
        "description": "Undo",
        "cooldown_seconds": 0.5
      }
    }
  }
}
```

A two-handed binding:

```json
{
  "bimanual_bindings": {
    "two_hand_spread": {
      "type": "hotkey",
      "keys": ["ctrl", "+"],
      "description": "Two-hand zoom in",
      "cooldown_seconds": 0.5
    }
  }
}
```

Supported action types include:

| Type | Purpose |
|---|---|
| `hotkey` | Press a key combination |
| `key` | Press one key |
| `scroll` | Vertical scrolling |
| `hscroll` | Horizontal scrolling |
| `click` | Mouse click |
| `mouse_down` | Hold a mouse button |
| `mouse_up` | Release a mouse button |
| `move_relative` | Move the pointer by an offset |
| `command` | Launch a Windows command or executable |

---

## Event Integration

The app exposes an event bus for integrating gesture recognition with other systems.

Example:

```python
from src.app import GestureApp
from src.config import AppConfig

app = GestureApp(AppConfig())


def on_gesture(event):
    print(event.to_dict())


app.event_bus.register(on_gesture)
app.run()
```

A gesture event contains:

```python
{
    "timestamp": 1710000000.0,
    "gesture": "open_palm_swipe_left",
    "hand_index": 0,
    "handedness": "Right",
    "confidence": 0.91
}
```

Use the event layer for external integrations rather than modifying the classifier to perform side effects.

---

## Logging

When enabled, gesture events are written as newline-delimited JSON.

Example:

```json
{"timestamp":1710000000.0,"gesture":"peace","hand_index":0,"handedness":"Right","confidence":0.9}
```

JSONL is useful for:

- Debugging
- Measuring false positives
- Recording gesture frequency
- Building regression datasets
- Future machine-learning work

---

## Testing

Run the complete pytest suite:

```powershell
pytest
```

Run a specific test module:

```powershell
pytest tests\test_computer_control.py
```

Run with verbose output:

```powershell
pytest -v
```

Run the standalone test runner if present:

```powershell
python run_tests.py
```

Compile-check the main modules:

```powershell
python -m py_compile `
  src\app.py `
  src\computer_control.py `
  src\control_modes.py `
  src\gesture_state_machine.py `
  src\hand_identity_tracker.py `
  src\bimanual_gesture_classifier.py `
  src\config.py `
  src\gesture_classifier.py `
  src\overlay.py
```

Computer-control tests should use a fake input driver so they never operate the real keyboard or mouse.

---

## Development Guide

### Add a static gesture

1. Add the geometric rule to `GestureClassifier._classify_pose()`.
2. Return a stable internal gesture name.
3. Add a display label in `src/overlay.py`.
4. Add synthetic landmark tests.
5. Add an action binding only if the gesture should control Windows.

### Add a one-handed motion

1. Define the required static pose.
2. Add the pose to the motion recognizer's allowed mapping.
3. Reuse the directional displacement logic where possible.
4. Add cooldown and confidence handling.
5. Add motion-sequence tests.
6. Add the binding to `configs/computer_control.json`.

### Add a left-hand mode

1. Add the mode to `ControlMode`.
2. Add its modifier pose to the mode mapping.
3. Add a mode-specific binding section.
4. Update overlay display labels.
5. Add mode transition tests.

### Add a two-handed gesture

1. Define the required pose pair.
2. Identify the geometric feature:
   - palm distance
   - average translation
   - opposing translation
   - relative angle
   - hold duration
3. Add detection logic to `BimanualGestureClassifier`.
4. Add a binding.
5. Add synthetic sequence tests.

### Add a computer action

Prefer changing `configs/computer_control.json`.

Add Python code only when introducing a new action type that the executor does not support.

---

## Recommended Development Practices

Install optional development tools:

```powershell
python -m pip install pytest ruff black mypy
```

Run:

```powershell
ruff check .
black .
mypy src
pytest
```

Recommended repository additions:

```text
pyproject.toml
requirements-dev.txt
.gitignore
.pre-commit-config.yaml
```

Suggested `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
gesture_log.jsonl
```

---

## Troubleshooting

### `AttributeError: module 'mediapipe' has no attribute 'solutions'`

Cause:

- Incompatible MediaPipe release
- Wrong Python interpreter
- Local module shadowing the package

Fix:

```powershell
python -m pip uninstall -y mediapipe
python -m pip install mediapipe==0.10.21
```

Verify:

```powershell
python -c "import mediapipe as mp; print(mp.__file__); print(hasattr(mp, 'solutions'))"
```

### Camera does not open

Try another camera index:

```powershell
python main.py --camera 1
```

Also close applications that may already be using the webcam.

### Gesture labels flicker

- Increase smoothing window size
- Increase minimum agreement
- Improve lighting
- Keep the full hand visible
- Avoid motion blur

### Swipes do not trigger

- Move over a larger distance
- Maintain the required pose throughout the movement
- Lower the relevant displacement threshold
- Reduce the required pose agreement slightly

### Wrong mode activates

- Keep the left hand farther from the right hand
- Hold the modifier pose more clearly
- Increase mode `stable_frames`
- Improve stable hand identity tracking
- Confirm that camera mirroring matches handedness assumptions

### Mouse movement causes FPS loss

Confirm:

```python
pyautogui.PAUSE = 0.0
pyautogui.MINIMUM_DURATION = 0.0
```

Also lower:

```json
"max_updates_per_second": 15.0
```

The camera loop and pointer-output loop should operate at different effective rates.

### Pointer jumps after changing modes

The app should reset pointer smoothing whenever:

- The mode changes
- Pointer control is disabled
- Computer control is disarmed
- The right hand disappears
- Drag state is cancelled

### Click happens when trying to drag

Clicks should occur on pinch release. Dragging should begin only after the pinch is held beyond `drag_hold_seconds`.

Increase:

```json
"drag_hold_seconds": 0.5
```

if accidental dragging occurs.

### Windows command does not launch

For the on-screen keyboard, verify:

```powershell
osk.exe
```

runs directly from PowerShell.

---

## Known Limitations

- Gesture recognition is rule-based rather than learned from a dataset.
- Confidence values are heuristic, not calibrated probabilities.
- MediaPipe handedness can still be unstable under occlusion.
- Two-hand gestures require both hands to remain visible.
- Webcam depth estimation is limited.
- Open-palm rotation is primarily in-plane rotation.
- Complex finger configurations can be confused under poor viewing angles.
- Application-specific shortcut behavior depends on the focused program.
- PyAutoGUI does not provide every low-level Windows input capability.
- Continuous text entry relies on the Windows on-screen keyboard.
- The system has not yet been evaluated on a large multi-user dataset.

---

## Recommended Next Steps

1. Add an optional debug panel showing raw geometric and motion features.
2. Add dataset-recording mode.
3. Add offline evaluation with precision, recall, F1 score, false-positive rate, and confusion matrices.
4. Add per-application control profiles.
5. Add automatic foreground-application detection.
6. Add pointer calibration.
7. Add configurable dominant hand.
8. Add double-click recognition.
9. Add velocity- and acceleration-based flick gestures.
10. Add learned static and temporal classifiers after collecting labeled data.
11. Add continuous integration for tests and static analysis.
12. Package the project with `pyproject.toml`.

---

## Design Principles

- Recognition and OS execution remain separate.
- Computer control is disabled or disarmed by default.
- Destructive actions require explicit confirmation.
- Pointer updates are throttled independently from camera processing.
- Gesture names represent semantic intent, not platform-specific key sequences.
- Bindings remain configurable.
- Every new gesture should include regression tests.
- Safety takes priority over gesture count.
