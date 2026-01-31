# 🩸 Blood Cell Classification System

A simplified Roboflow-like web application for blood cell image classification using Streamlit and Python. This application provides a complete workflow for image preprocessing, feature extraction, model prediction, and evaluation metrics.

## Features

### 1. **Input Data**
- Upload blood cell images in various formats (PNG, JPG, JPEG, BMP, TIFF)
- Real-time image preview
- Support for multiple image types

### 2. **Preprocessing Options** (Roboflow-style)
- **Grayscale Conversion**: Convert images to grayscale
- **Resize Options**: Multiple predefined sizes (64x64, 128x128, 256x256, 512x512) or keep original size
- **Data Augmentation**: 
  - **Rotate**: Random rotation (-30° to +30°)
  - **Flip**: Random horizontal flipping
  - **Zoom**: Random zoom (0.8x to 1.2x scale)

### 3. **Feature Extraction**
- **Histogram Features**: Mean, standard deviation, variance
- **Statistical Features**: Mean, std, variance, median
- **Texture Features**: Gradient-based features using Sobel operators
- **Edge Features**: Canny edge detection features
- **Shape Features**: Contour area, perimeter, and ratios
- **Color Features**: HSV color space features

### 4. **Machine Learning Model**
- Load pre-trained scikit-learn models (.sav or .pkl files)
- Support for any scikit-learn classifier
- Real-time prediction with confidence scores
- Probability visualization

### 5. **Evaluation Metrics**
- **Accuracy**: Overall prediction accuracy
- **Precision**: Precision for positive class
- **Recall**: Recall for positive class
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions
- **Manual Evaluation**: Add true labels to calculate metrics

## Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## Usage

### Step 1: Train a Model (Optional)
If you don't have a trained model, you can use the provided training script:

```bash
python train_model.py
```

This will:
- Generate synthetic blood cell data
- Train a Random Forest classifier
- Save the model as `blood_cell_model.sav`
- Create visualization plots

### Step 2: Use the Streamlit Application

1. **Open the application** in your browser (usually at `http://localhost:8501`)

2. **Load your model**:
   - Use the sidebar to upload your trained model (.sav file)
   - The application will confirm when the model is loaded successfully

3. **Upload an image**:
   - Click "Browse files" to upload a blood cell image
   - The original image will be displayed

4. **Configure preprocessing**:
   - Choose grayscale conversion if needed
   - Select resize options
   - Enable augmentation options (rotate, flip, zoom)
   - Click "Process Image" to apply preprocessing

5. **View results**:
   - See extracted features in a table
   - View prediction results (Positive/Negative)
   - Check prediction probabilities

6. **Evaluate performance**:
   - Select the true label for the image
   - Add to evaluation to calculate metrics
   - View accuracy, precision, recall, and F1-score
   - See the confusion matrix

## File Structure

```
blood-cell-classification/
├── app.py                 # Main Streamlit application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── blood_cell_model.sav  # Trained model (generated)
├── confusion_matrix.png  # Training results (generated)
└── feature_importance.png # Feature importance plot (generated)
```

## Model Compatibility

The application is compatible with any scikit-learn classifier that has:
- `predict()` method
- `predict_proba()` method (optional, for probability scores)

Supported model types:
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Neural Networks (sklearn)
- And any other scikit-learn classifier

## Customization

### Adding New Features
To add new features to the feature extraction:

1. Modify the `extract_features()` method in `app.py`
2. Update the `feature_names` list
3. Ensure your trained model expects the same number of features

### Adding New Preprocessing Options
To add new preprocessing options:

1. Modify the `preprocess_image()` method in `app.py`
2. Add UI controls in the preprocessing section
3. Update the processing logic

### Using Your Own Data
To use your own blood cell dataset:

1. Replace the synthetic data generation in `train_model.py`
2. Use your actual image files and labels
3. Ensure your images are compatible with OpenCV

## Technical Details

### Feature Extraction
The application extracts 17 features from each image:
- **Histogram features** (3): Statistical properties of pixel intensity distribution
- **Statistical features** (4): Mean, std, variance, median of pixel values
- **Texture features** (2): Gradient-based texture analysis
- **Edge features** (2): Edge density and mean edge strength
- **Shape features** (3): Contour area, perimeter, and compactness
- **Color features** (3): HSV color space statistics

### Preprocessing Pipeline
1. **Image Loading**: Convert to numpy array
2. **Grayscale Conversion**: Optional RGB to grayscale conversion
3. **Resizing**: Optional resizing to standard dimensions
4. **Augmentation**: Optional random transformations
5. **Feature Extraction**: Extract 17-dimensional feature vector
6. **Prediction**: Use loaded model for classification

## Troubleshooting

### Common Issues

1. **Model loading fails**:
   - Ensure the model file is a valid scikit-learn model
   - Check that the model was saved with `joblib.dump()`

2. **Feature mismatch**:
   - Ensure your model was trained with the same feature extraction method
   - The model should expect 17 features

3. **Image loading issues**:
   - Check that the image format is supported
   - Ensure the image file is not corrupted

4. **Dependencies issues**:
   - Install all requirements: `pip install -r requirements.txt`
   - Use Python 3.7+ for compatibility

### Performance Tips

1. **Large images**: Use resize options to reduce processing time
2. **Batch processing**: Process multiple images sequentially
3. **Model optimization**: Use smaller models for faster predictions

## Contributing

Feel free to contribute to this project by:
- Adding new preprocessing options
- Improving feature extraction methods
- Enhancing the UI/UX
- Adding new evaluation metrics
- Optimizing performance

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Inspired by Roboflow's computer vision platform
- Built with Streamlit for easy web deployment
- Uses OpenCV for image processing
- Scikit-learn for machine learning capabilities

---

**Note**: This is a simplified version of Roboflow focused specifically on blood cell classification. For production use, consider additional validation, error handling, and security measures. 