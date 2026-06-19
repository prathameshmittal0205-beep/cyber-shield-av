import os
import pickle
import numpy as np

class Layer3Detector:
    def __init__(self):
        """
        Initializes the detector and loads the Behavioral Cloning model.
        """
        # Load the model
        model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Please run model_train.py first.")
            
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

    def _infer_actual_command(self, throttle: float, brake: float, steering: float) -> str:
        """
        Infers the actual command from the actuator values based on defined rules.
        """
        if brake > 0.5:
            return "BRAKE_HARD"
        elif brake > 0.1:
            return "BRAKE_SOFT"
        elif throttle > 0.5:
            return "ACCELERATE"
        elif throttle < 0.05:
            return "MAINTAIN"
        else:
            return "MAINTAIN"

    def detect(self, perception_dict: dict) -> dict:
        """
        Main detection method executing both ML and rule-based semantic checks.
        
        Args:
            perception_dict (dict): Dictionary containing perception and actuator data.
                Required keys: object_class, distance_m, relative_velocity, confidence, throttle, steering, brake.
                
        Returns:
            dict: Detection results containing mismatch flag, expected/actual commands, and alert score.
        """
        # Extract features
        obj_class = perception_dict.get('object_class', 0)
        dist = perception_dict.get('distance_m', 100.0)
        rel_vel = perception_dict.get('relative_velocity', 0.0)
        conf = perception_dict.get('confidence', 0.0)
        throttle = perception_dict.get('throttle', 0.0)
        brake = perception_dict.get('brake', 0.0)
        steering = perception_dict.get('steering', 0.0)
        
        # --- 1. Behavioral Cloning Check ---
        # Format input for MLP [object_class, distance_m, relative_velocity, confidence]
        X = np.array([[obj_class, dist, rel_vel, conf]])
        
        # Predict expected command
        expected_command = self.model.predict(X)[0]
        
        # Extract confidence score for the predicted class
        classes = self.model.classes_
        proba = self.model.predict_proba(X)[0]
        expected_idx = np.where(classes == expected_command)[0][0]
        model_confidence = float(proba[expected_idx])
        
        # Infer actual command from actuators
        actual_command = self._infer_actual_command(throttle, brake, steering)
        
        # Flag if ML expects something different from actual
        ml_mismatch = (expected_command != actual_command)
        
        # --- 2. Rule-based Semantic Check (Backup Layer) ---
        rule_mismatch = False
        
        # pedestrian within 5m AND brake < 0.3 -> flag
        if obj_class == 1 and dist < 5.0 and brake < 0.3:
            rule_mismatch = True
            
        # stop_sign detected AND throttle > 0.2 -> flag
        if obj_class == 3 and throttle > 0.2:
            rule_mismatch = True
            
        # confidence > 0.85 AND object_class != 0 AND brake < 0.1 -> flag
        if conf > 0.85 and obj_class != 0 and brake < 0.1:
            rule_mismatch = True
            
        # --- Combine Results ---
        mismatch_flag = ml_mismatch or rule_mismatch
        
        # Calculate alert_score (0.0 to 1.0) for Dempster-Shafer aggregator
        alert_score = 0.0
        if mismatch_flag:
            if rule_mismatch and ml_mismatch:
                alert_score = 0.98  # Very high threat
            elif rule_mismatch:
                alert_score = 0.85  # Rule violated
            else:
                alert_score = 0.75 * model_confidence # ML suspicion scaled by confidence
                
        return {
            "mismatch_flag": mismatch_flag,
            "expected_command": expected_command,
            "actual_command": actual_command,
            "confidence": model_confidence,
            "alert_score": alert_score
        }
