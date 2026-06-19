import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os

def generate_synthetic_data(num_samples=800):
    """
    Generates synthetic perception and decision data for training the Behavioral Cloning model.
    """
    np.random.seed(42)
    data = []
    
    # 0=clear, 1=pedestrian, 2=vehicle, 3=stop_sign
    for _ in range(num_samples):
        obj_class = np.random.randint(0, 4)
        dist = np.random.uniform(1.0, 100.0)
        rel_vel = np.random.uniform(-30.0, 10.0) # negative means approaching
        conf = np.random.uniform(0.5, 1.0)
        
        command = 'MAINTAIN'
        
        if obj_class == 1: # pedestrian
            if dist < 20:
                command = 'BRAKE_HARD'
            elif dist < 40:
                command = 'BRAKE_SOFT'
            else:
                command = 'MAINTAIN'
        elif obj_class == 2: # vehicle
            if dist < 30 and rel_vel < 0:
                command = 'BRAKE_HARD'
            elif dist < 60 and rel_vel < 0:
                command = 'BRAKE_SOFT'
            elif dist > 60 and rel_vel > 0:
                command = 'ACCELERATE'
            else:
                command = 'MAINTAIN'
        elif obj_class == 3: # stop_sign
            if dist < 30:
                command = 'BRAKE_HARD'
            elif dist < 60:
                command = 'BRAKE_SOFT'
            else:
                command = 'MAINTAIN'
        else: # clear
            command = 'MAINTAIN'
            
        data.append([obj_class, dist, rel_vel, conf, command])
        
    df = pd.DataFrame(data, columns=['object_class', 'distance_m', 'relative_velocity', 'confidence', 'command'])
    return df

def main():
    print("Generating synthetic data...")
    df = generate_synthetic_data(800)
    
    X = df[['object_class', 'distance_m', 'relative_velocity', 'confidence']].values
    y = df['command'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training MLPClassifier with StandardScaler...")
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=500, random_state=42))
    ])
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc * 100:.2f}%")
    
    if acc < 0.90:
        print("Warning: Accuracy is below the 90% target. You may want to tune the data generation.")
        
    # Save model
    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
