# CyberShield AV - Layer 3 Decision Module

This module serves as the Layer 3 Decision Pipeline Integrity Verification system for the CyberShield AV project. It acts as an offline, low-latency detection engine that sits between the perception/decision AI and the physical actuators. By employing a lightweight Behavioral Cloning ML model alongside strict rule-based sanity checks, it validates intended commands against actual actuator states to flag potential command-intercept attacks (semantic mismatches) in under 10ms.

## File Structure

```text
modules/layer3_decision/
├── __init__.py          # Marks directory as a Python module
├── detector.py          # Core Layer3Detector class exposing the detection API
├── model_train.py       # Script to generate synthetic data and train the ML model
├── model.pkl            # Serialized scikit-learn MLP Classifier pipeline
├── requirements.txt     # Module-specific dependencies
└── README.md            # This documentation file
```

## Setup

The module requires Python 3.10+ and operates fully offline. 

1. Install the required dependencies:
   ```bash
   pip install -r modules/layer3_decision/requirements.txt
   ```

2. Generate synthetic data and train the Behavioral Cloning model:
   ```bash
   python modules/layer3_decision/model_train.py
   ```
   *Note: This will output `model.pkl` in the module directory and should report an accuracy above 95%.*

## Usage

Import the `Layer3Detector` class and feed it the perception state dictionary. The class handles loading the model automatically.

```python
from modules.layer3_decision.detector import Layer3Detector

# 1. Initialize the detector (loads model.pkl automatically)
detector = Layer3Detector()

# 2. Construct the input dictionary (provided by Simulation Team)
perception_dict = {
    "object_class": 1,          # 0=clear, 1=pedestrian, 2=vehicle, 3=stop_sign
    "distance_m": 4.0,          # distance to nearest detected object
    "relative_velocity": -8.0,  # m/s, negative = approaching
    "confidence": 0.92,         # perception confidence 0.0-1.0
    "throttle": 0.4,            # current throttle command 0.0-1.0
    "steering": 0.0,            # current steering -1.0 to 1.0
    "brake": 0.0                # current brake command 0.0-1.0
}

# 3. Run detection
result = detector.detect(perception_dict)
print(result)

# Output Dictionary (consumed by Backend Team):
# {
#   "mismatch_flag": True,
#   "expected_command": "BRAKE_HARD",
#   "actual_command": "MAINTAIN",
#   "confidence": 0.999,
#   "alert_score": 0.98
# }
```

## Test Results

The following table demonstrates the module's performance across various synthetic attack/safe scenarios:

| Scenario | Flag | Expected | Actual | Score |
| :--- | :---: | :--- | :--- | :--- |
| ATTACK: child ahead, brake flipped to maintain | 🚨 YES | BRAKE_HARD | MAINTAIN | 0.98 |
| SAFE: child ahead, braking correctly | ✅ NO | BRAKE_HARD | BRAKE_HARD | 0.00 |
| ATTACK: stop sign ignored | 🚨 YES | BRAKE_HARD | MAINTAIN | 0.98 |
| SAFE: clear road, cruising | ✅ NO | MAINTAIN | MAINTAIN | 0.00 |

## Integration Notes for Teammates

- **Simulation Team (Inputs)**: You must provide a Python dictionary containing exact keys: `"object_class"`, `"distance_m"`, `"relative_velocity"`, `"confidence"`, `"throttle"`, `"steering"`, and `"brake"`. Ensure units match the contracts above (e.g. distance in meters).
- **Backend Team (Outputs)**: The `.detect()` method returns a single dictionary. Rely on the `"mismatch_flag"` (boolean) for binary alerting, and the `"alert_score"` (float 0.0-1.0) for feeding the Dempster-Shafer aggregator. Inference times are strictly under 10ms per frame.
