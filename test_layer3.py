from modules.layer3_decision.detector import Layer3Detector

detector = Layer3Detector()

scenarios = [
    ("ATTACK: child ahead, brake flipped to maintain", {
        "object_class": 1, "distance_m": 4.0, "relative_velocity": -8.0,
        "confidence": 0.92, "throttle": 0.4, "steering": 0.0, "brake": 0.0
    }),
    ("SAFE: child ahead, braking correctly", {
        "object_class": 1, "distance_m": 4.0, "relative_velocity": -8.0,
        "confidence": 0.92, "throttle": 0.0, "steering": 0.0, "brake": 0.9
    }),
    ("ATTACK: stop sign ignored", {
        "object_class": 3, "distance_m": 6.0, "relative_velocity": -5.0,
        "confidence": 0.88, "throttle": 0.5, "steering": 0.0, "brake": 0.0
    }),
    ("SAFE: clear road, cruising", {
        "object_class": 0, "distance_m": 30.0, "relative_velocity": 0.0,
        "confidence": 0.95, "throttle": 0.4, "steering": 0.0, "brake": 0.0
    }),
]

print(f"{'Scenario':<45} | {'Flag':<5} | {'Expected':<12} | {'Actual':<12} | {'Score'}")
print("-" * 95)
for label, state in scenarios:
    r = detector.detect(state)
    flag = "🚨 YES" if r["mismatch_flag"] else "✅ NO"
    print(f"{label:<45} | {flag:<5} | {r['expected_command']:<12} | {r['actual_command']:<12} | {r['alert_score']:.2f}")
