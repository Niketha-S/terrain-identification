# Terrain Recognition using BiLSTM

A Bidirectional LSTM model that classifies terrain of human activity from accelerometer and gyroscope sensor data. The model recognizes four activities walking, going downstairs, going upstairs, and walking on grass achieving **93% test accuracy**.

## Overview

This project uses IMU sensor data (3-axis accelerometer + 3-axis gyroscope) collected from multiple subjects to train a deep learning classifier. The data is preprocessed into sliding time windows, upsampled to align sensor readings with labels, and fed into a Bidirectional LSTM network.

## Model Architecture

```
Input (30 timesteps × 6 features)
    ↓
Bidirectional LSTM (125 units)
    ↓
Dropout (0.5)
    ↓
Dense (125 units, ReLU)
    ↓
Dense (4 units, Softmax)
```

- **Loss:** Categorical Cross-Entropy
- **Optimizer:** Adam
- **Class balancing:** Computed class weights to handle imbalanced data

## Results

| Class                | Precision | Recall | F1-Score | Support |
|----------------------|-----------|--------|----------|---------|
| Standing / Walking   | 0.94      | 0.97   | 0.95     | 58,991  |
| Going Downstairs     | 0.85      | 0.98   | 0.91     | 2,892   |
| Going Upstairs       | 0.94      | 0.98   | 0.96     | 3,745   |
| Walking on Grass     | 0.91      | 0.81   | 0.86     | 19,000  |
| **Overall Accuracy** |           |        | **0.93** | 84,628  |

Training accuracy reached 96.7% after 5 epochs.

## Dataset

The dataset consists of CSV files from multiple subjects, each containing:

- **X files** - 6 columns: `acc_x`, `acc_y`, `acc_z`, `gyro_x`, `gyro_y`, `gyro_z`
- **Y files** - 1 column: `label` (0 = walking, 1 = downstairs, 2 = upstairs, 3 = grass)

Data is split by subject:
- **Training:** Subjects 001–008 (25 recordings)
- **Validation:** 2 held-out recordings
- **Test:** 2 held-out recordings

### Expected folder structure

```
TrainingData/
├── subject_001_01__x.csv
├── subject_001_01__y.csv
├── subject_001_02__x.csv
├── subject_001_02__y.csv
├── ...
TestData/
├── subject_009_01__x.csv
├── ...
```

## Files

| File | Description |
|------|-------------|
| `lstm.ipynb` | Main notebook - data visualization, preprocessing, training, evaluation |
| `lstm_2.ipynb` | Copy of the main notebook |
| `lstm_final.h5` | Trained model weights (Keras H5 format) |

## How to Run

### Prerequisites

- Python 3.8-3.12
- TensorFlow / Keras
- NumPy, Pandas, Scikit-learn, SciPy, Matplotlib

### Setup

```bash
pip install tensorflow numpy pandas scikit-learn scipy matplotlib
```

Or with uv:

```bash
uv init
uv add tensorflow numpy pandas scikit-learn scipy matplotlib
```

### Training

1. Place the dataset CSV files in a `TrainingData/` folder
2. Open `lstm.ipynb` in Jupyter or VS Code
3. Run all cells - the notebook will:
   - Visualize the sensor data
   - Preprocess and create sliding windows (window size = 30, step = 1)
   - Train the BiLSTM model for 5 epochs
   - Save the trained model as `lstm_final.h5`

### Inference

To use the pre-trained model on new data:

```python
import keras
import numpy as np
import pandas as pd

model = keras.models.load_model('lstm_final.h5')

# Load sensor data (6 columns: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z)
data = pd.read_csv('your_sensor_data.csv')

# Reshape for single-sample prediction
X = data.values.reshape(1, data.shape[0], data.shape[1])

prediction = model.predict(X)
activity = np.argmax(prediction, axis=1)
# 0 = walking, 1 = downstairs, 2 = upstairs, 3 = grass
```

## Preprocessing Pipeline

1. **Upsampling** - Labels are recorded at 1/4 the sensor rate, so each label is repeated 4× to align
2. **Sliding window** - Sensor data is segmented into windows of 30 timesteps with step size 1
3. **Mode labeling** - Each window gets the most frequent label (statistical mode)
4. **One-hot encoding** - Labels are converted to 4-class one-hot vectors
5. **Class weighting** - Computed from training labels to handle class imbalance

## License

This project is for educational purposes.