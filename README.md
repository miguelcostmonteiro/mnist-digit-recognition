# MNIST Digit Recognition

A professional MNIST digit recognition project using **PyTorch** with the following features:

## Features
- **Deeper CNN** with 3 convolutional layers
- **Dropout & Batch Normalization** for better generalization
- **Data Augmentation** (rotation, affine transforms)
- **Learning Rate Scheduler**
- **Best Model Saving** and **Early Stopping**
- Training metrics plotted (loss & accuracy)
- Confusion matrix visualization

## Requirements
- Python 3.10+
- PyTorch
- torchvision
- matplotlib
- scikit-learn

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
