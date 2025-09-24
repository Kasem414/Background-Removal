# Background Removal Application

## Overview

This application provides a simple and effective way to remove backgrounds from images using deep learning models. It leverages the U2Net and U2Net-p models in ONNX format to generate high-quality alpha masks for image segmentation.

## Features

- Automatic background removal from images
- High-quality alpha mask generation
- Support for various image formats
- GPU acceleration (when available)
- Simple and easy-to-use interface

## Requirements

- Python 3.6+
- PyTorch
- torchvision
- PIL (Python Imaging Library)
- scikit-image
- numpy
- matplotlib
- transformers

## Installation

1. Clone this repository or download the files
2. Install the required dependencies:
   ```
   pip install torch torchvision pillow scikit-image numpy matplotlib transformers
   ```

## Usage

### Using the Jupyter Notebook

1. Open the `code.ipynb` notebook in Jupyter
2. Run all cells to load the model and helper functions
3. Modify the `image_paths` list to include the paths to your images
4. Run the remaining cells to process the images and display the results

### Using the Functions Directly

The main function for background removal is `remove_bg()`. You can use it as follows:

```python
from PIL import Image
from skimage import io
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageSegmentation
from torchvision.transforms.functional import normalize
import numpy as np
import matplotlib.pyplot as plt

# Load the model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4", trust_remote_code=True)
model.to(device)
model.eval()

# Process an image
orig_image, no_bg_image = remove_bg("path/to/your/image.jpg")

# Save the result
no_bg_image.save("background_removed.png")
```

## Model Information

This application uses two pre-trained models:

1. **U2Net** (`u2net.onnx`, ~176MB): A larger model with higher accuracy
2. **U2Net-p** (`u2netp.onnx`, ~4.6MB): A smaller, more efficient model

The models are automatically loaded based on availability. The application uses the RMBG-1.4 model from the transformers library, which is built using the IS-Net architecture, an improved version of the U2Net architecture.

## How It Works

The background removal process consists of several steps:

1. **Image Loading**: The input image is loaded using scikit-image
2. **Preprocessing**: The image is resized and normalized for the model
3. **Inference**: The model generates an alpha mask that separates foreground from background
4. **Postprocessing**: The alpha mask is refined and applied to the original image
5. **Output**: The result is an image with a transparent background (PNG format)

## Examples

The repository includes several example images with their backgrounds removed:

- `background_removed.png`
- `background_removed_1.png`
- `background_removed_2.png`
- `background_removed_3.png`

## Additional Resources

For more information about the U-Net and IS-Net architectures used in this application, refer to the included PDF document: `Background-Removal-with-U-Net-and-IS-Net.pdf`.

## IS-Net Architecture

IS-Net (Improved Salient Object Detection Network) is an advanced architecture used in the RMBG-1.4 model for background removal. Key features of IS-Net include:

- Enhanced encoder-decoder structure compared to U-Net
- Multi-scale feature extraction for better boundary detection
- Residual connections that improve gradient flow during training
- Attention mechanisms to focus on salient objects
- Optimized for real-time performance while maintaining high accuracy

The IS-Net architecture is particularly effective for background removal tasks because it can accurately identify the boundaries between foreground objects and backgrounds, even in complex images with intricate details.

## License

This project uses pre-trained models that may have their own licenses. Please refer to the model documentation for more information.

## Acknowledgements

- U2Net: [GitHub Repository](https://github.com/xuebinqin/U-2-Net)
- RMBG-1.4: [Hugging Face Model](https://huggingface.co/briaai/RMBG-1.4)
