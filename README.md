# 🎯 Waste Material Instance Segmentation

A Gradio-powered web application for detecting and segmenting waste materials using a fine-tuned **Mask R-CNN** model. Upload an image and get instant instance segmentation results for containers, metal, and plastic objects.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch)
![Gradio](https://img.shields.io/badge/Gradio-Interface-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- **Instance Segmentation**: Detects and segments individual objects with pixel-level masks
- **Multi-class Detection**: Identifies 3 waste material categories:
  - 📦 **Container**
  - 🔩 **Metal**
  - 🥤 **Plastic**
- **Interactive Web UI**: Easy-to-use Gradio interface for uploading and viewing results
- **GPU Support**: Automatically utilizes CUDA if available for faster inference

---

## 🏗️ Model Architecture

This project uses **Mask R-CNN** with a ResNet-50 FPN backbone, fine-tuned on a custom waste materials dataset.

| Component | Details |
|-----------|---------|
| Backbone | ResNet-50 + FPN |
| Base Weights | COCO pre-trained |
| Box Head | FastRCNN Predictor |
| Mask Head | MaskRCNN Predictor |
| Classes | 4 (background + 3 materials) |

---

## 📁 Project Structure

```
gradio/
├── app.py                      # Main application with Gradio interface
├── maskrcnn_best_val_loss.pth  # Trained model weights
└── README.md                   # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, for faster inference)

### Installation

1. **Clone or navigate to the project directory**

   ```bash
   cd /path/to/gradio
   ```

2. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install torch torchvision gradio pillow
   ```

   > **Note**: For GPU support, install PyTorch with CUDA. Visit [pytorch.org](https://pytorch.org/get-started/locally/) for the appropriate command.

### Running the App

```bash
python app.py
```

The app will start and display a local URL (typically `http://127.0.0.1:7860`). Open it in your browser to use the interface.

---

## 🖥️ Usage

1. **Launch** the application with `python app.py`
2. **Upload** an image containing waste materials
3. **View** the segmentation results with:
   - Colored masks overlaid on detected objects
   - Bounding boxes with class labels
4. **Download** the annotated image if needed

### Example

| Input | Output |
|-------|--------|
| Original image with waste | Segmented output with masks & labels |

---

## ⚙️ Configuration

You can modify these parameters in `app.py`:

```python
# Model weights path
WEIGHTS_PATH = "maskrcnn_best_val_loss.pth"

# Detection confidence threshold (default: 0.5)
keep = scores >= 0.5  # Line 86 - adjust for more/fewer detections

# Mask opacity for visualization
vis_img = draw_segmentation_masks(vis_img, masks, alpha=0.4)  # Adjust alpha
```

---

## 🔧 Technical Details

### Input Processing

- Images are converted to tensors and normalized using ImageNet statistics:
  - **Mean**: `[0.485, 0.456, 0.406]`
  - **Std**: `[0.229, 0.224, 0.225]`

### Output Format

- **Bounding Boxes**: `[x_min, y_min, x_max, y_max]`
- **Masks**: Binary masks at 0.5 probability threshold
- **Labels**: Class names (container, metal, plastic)
- **Scores**: Confidence scores (filtered at ≥ 0.5)

---

## 📊 Class Mapping

| ID | Class Name |
|----|------------|
| 0  | Background |
| 1  | Container  |
| 2  | Metal      |
| 3  | Plastic    |

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

- Report bugs or issues
- Suggest new features
- Submit pull requests

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- [PyTorch](https://pytorch.org/) for the deep learning framework
- [Torchvision](https://pytorch.org/vision/stable/index.html) for Mask R-CNN implementation
- [Gradio](https://gradio.app/) for the web interface framework

---

<p align="center">
  Made with ❤️ for waste material detection
</p>

