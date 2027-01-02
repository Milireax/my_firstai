# my_firstai

My first machine learning and neural network project built with **PyTorch**, trained on the **MNIST** handwritten digits dataset.

This repository is based on the [official PyTorch documentation and tutorials](https://pytorch.org) to learn the fundamentals of building, training, and evaluating deep learning models.

## Project Structure

* `brain.py` — defines the neural network architecture (layers, activation functions, and forward pass).
* `train.py` — handles MNIST dataset loading, the training loop, and model evaluation.
* `requirements.txt` — lists the Python dependencies required to run the project.
* `site/` — browser-based interactive canvas UI for testing the exported ONNX model via ONNX Runtime Web (generated with AI assistance).

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Milireax/my_firstai
   cd my_firstai
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment. Install the required packages using:
   ```bash
   pip install -r requirements.txt
   ```

3. **Dataset Setup (Important!):**
   > **Note:** The `data/` folder is excluded from the repository via `.gitignore`. Before running `train.py` for the first time, add `download=True` to both dataset initializations so PyTorch can fetch the MNIST files automatically:
   ```python
   training_data = datasets.MNIST(
       root="./data", 
       train=True,
       download=True,
       transform=transforms.ToTensor()
   )

   testing_data = datasets.MNIST(
       root="./data",
       train=False,
       download=True,
       transform=transforms.ToTensor()
   )
   ```

4. **Train the model:**
   ```bash
   python train.py
   ```

5. **Export the model to ONNX**
   ```bash
   python export_onnx.py
   ```
## Web Demo & AI Notice
The browser interface in `site/` (intended for GitHub Pages) was written with AI assistance. The core PyTorch model architecture, training pipeline, and ONNX export remain my own work.