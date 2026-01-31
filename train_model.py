import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import cv2
import os
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

class BloodCellModelTrainer:
    def __init__(self):
        self.model = None
        self.feature_names = [
            "Histogram Mean", "Histogram Std", "Histogram Var",
            "Image Mean", "Image Std", "Image Var", "Image Median",
            "Gradient Mean", "Gradient Std",
            "Edge Density", "Edge Mean",
            "Contour Area", "Contour Perimeter", "Area/Perimeter Ratio",
            "Hue Mean", "Saturation Mean", "Value Mean"
        ]
    
    def extract_features(self, image_path):
        """Extract features from an image (same as in the Streamlit app)"""
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path
        
        # Convert to grayscale for feature extraction
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Resize to standard size for feature extraction
        gray = cv2.resize(gray, (64, 64))
        
        # Extract various features
        features = []
        
        # 1. Histogram features
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_features = [np.mean(hist), np.std(hist), np.var(hist)]
        features.extend(hist_features)
        
        # 2. Statistical features
        features.extend([np.mean(gray), np.std(gray), np.var(gray), np.median(gray)])
        
        # 3. Texture features (GLCM-like)
        # Calculate gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features.extend([np.mean(gradient_magnitude), np.std(gradient_magnitude)])
        
        # 4. Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.extend([np.sum(edges > 0) / edges.size, np.mean(edges)])
        
        # 5. Shape features
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            features.extend([area, perimeter, area/perimeter if perimeter > 0 else 0])
        else:
            features.extend([0, 0, 0])
        
        # 6. Color features (if RGB)
        if len(image.shape) == 3:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            features.extend([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])
        else:
            features.extend([0, 0, 0])
        
        return np.array(features)
    
    def generate_synthetic_data(self, n_samples=1000):
        """Generate synthetic blood cell data for demonstration"""
        print("Generating synthetic blood cell data...")
        
        features_list = []
        labels = []
        
        for i in range(n_samples):
            # Generate synthetic features that mimic blood cell characteristics
            # Positive samples (abnormal cells) will have different feature distributions
            
            if i < n_samples // 2:  # Negative samples (normal cells)
                # Normal cell features
                hist_mean = np.random.normal(120, 20)
                hist_std = np.random.normal(40, 10)
                hist_var = np.random.normal(1600, 400)
                img_mean = np.random.normal(120, 20)
                img_std = np.random.normal(40, 10)
                img_var = np.random.normal(1600, 400)
                img_median = np.random.normal(120, 20)
                grad_mean = np.random.normal(30, 8)
                grad_std = np.random.normal(15, 4)
                edge_density = np.random.normal(0.1, 0.02)
                edge_mean = np.random.normal(10, 3)
                contour_area = np.random.normal(2000, 500)
                contour_perimeter = np.random.normal(200, 50)
                area_perimeter_ratio = contour_area / contour_perimeter if contour_perimeter > 0 else 0
                hue_mean = np.random.normal(100, 20)
                saturation_mean = np.random.normal(80, 15)
                value_mean = np.random.normal(120, 20)
                label = 0
            else:  # Positive samples (abnormal cells)
                # Abnormal cell features
                hist_mean = np.random.normal(80, 25)
                hist_std = np.random.normal(60, 15)
                hist_var = np.random.normal(3600, 900)
                img_mean = np.random.normal(80, 25)
                img_std = np.random.normal(60, 15)
                img_var = np.random.normal(3600, 900)
                img_median = np.random.normal(80, 25)
                grad_mean = np.random.normal(50, 12)
                grad_std = np.random.normal(25, 6)
                edge_density = np.random.normal(0.2, 0.04)
                edge_mean = np.random.normal(20, 5)
                contour_area = np.random.normal(1500, 400)
                contour_perimeter = np.random.normal(250, 60)
                area_perimeter_ratio = contour_area / contour_perimeter if contour_perimeter > 0 else 0
                hue_mean = np.random.normal(120, 25)
                saturation_mean = np.random.normal(100, 20)
                value_mean = np.random.normal(90, 25)
                label = 1
            
            features = [
                hist_mean, hist_std, hist_var,
                img_mean, img_std, img_var, img_median,
                grad_mean, grad_std,
                edge_density, edge_mean,
                contour_area, contour_perimeter, area_perimeter_ratio,
                hue_mean, saturation_mean, value_mean
            ]
            
            features_list.append(features)
            labels.append(label)
        
        return np.array(features_list), np.array(labels)
    
    def train_model(self, X, y, model_type='random_forest'):
        """Train the model"""
        print(f"Training {model_type} model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Choose model
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'svm':
            self.model = SVC(probability=True, random_state=42)
        else:
            raise ValueError("Model type must be 'random_forest' or 'svm'")
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test) if hasattr(self.model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained successfully!")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return accuracy, X_test, y_test, y_pred, y_pred_proba
    
    def save_model(self, filename='blood_cell_model.sav'):
        """Save the trained model"""
        if self.model is not None:
            joblib.dump(self.model, filename)
            print(f"Model saved as {filename}")
        else:
            print("No model to save. Train a model first.")
    
    def load_model(self, filename):
        """Load a trained model"""
        try:
            self.model = joblib.load(filename)
            print(f"Model loaded from {filename}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def main():
    # Create trainer instance
    trainer = BloodCellModelTrainer()
    
    # Generate synthetic data
    X, y = trainer.generate_synthetic_data(n_samples=1000)
    
    print(f"Generated {len(X)} samples with {len(X[0])} features each")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Train model
    accuracy, X_test, y_test, y_pred, y_pred_proba = trainer.train_model(X, y, model_type='random_forest')
    
    # Save model
    trainer.save_model('blood_cell_model.sav')
    
    # Create feature importance plot for Random Forest
    if hasattr(trainer.model, 'feature_importances_'):
        feature_importance = trainer.model.feature_importances_
        feature_df = pd.DataFrame({
            'Feature': trainer.feature_names,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_df.head(10), x='Importance', y='Feature')
        plt.title('Top 10 Most Important Features')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    print("\nModel training completed! You can now use 'blood_cell_model.sav' in the Streamlit app.")

if __name__ == "__main__":
    main() 