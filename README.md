# meter_ai

## Project Description
meter_ai is a machine learning project focused on object detection and synthetic data generation using YOLO and PyTorch frameworks. It includes components for training models, generating synthetic meter images, and making predictions on input data.

## Key Components
- **YOLO Model**: Implements YOLO object detection for identifying objects in images.
- **PyTorch Integration**: Utilizes PyTorch for model training and prediction tasks.
- **Synthetic Data Generation**: Scripts to create synthetic meter images for training purposes.
- **Prediction Pipeline**: Tools to apply trained models to new images for detection.

## Features
- Object detection using YOLO architecture.
- Synthetic meter image generation for data augmentation.
- Pre-trained models stored in the `models/` directory.
- Flexible pipeline for training and inference.

## Installation
1. Clone the repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Ensure Python 3.8+ and required libraries (PyTorch, OpenCV) are installed.

## Usage
1. **Training**: Run `train pytorch.py` to train models on available data.
2. **Prediction**: Use `predict pytorch.py` to apply trained models to new images.
3. **Data Generation**: Execute `create_synthetic_meters.py` to generate synthetic meter images.

## Directory Structure
- `masks/`: Contains training/test images with masks.
- `models/`: Stores trained models (e.g., `EF303complete.pt`).
- `scripts/`: Python scripts for training, prediction, and data generation.

## Contributing
- Fork the repository.
- Create a new branch for your changes.
- Submit a pull request with detailed documentation.

## License
MIT License

## Requirements
- Python 3.8+
- PyTorch 2.20.0
- OpenCV 4.12.0
- Other dependencies listed in `requirements.txt`