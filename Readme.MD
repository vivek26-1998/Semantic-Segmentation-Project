# Semantic Segmentation of CFRP Micrographs Using U-Net

This project was developed for the **Image Segmentation Challenge** in the *Fortgeschrittenenpraktikum Data Science* course at Technische Universität Braunschweig during the Winter Semester 2024/2025.

The objective is to perform **semantic segmentation of carbon-fiber-reinforced polymer (CFRP) micrographs** using a U-Net-based deep learning model.

## Project Overview

CFRP micrographs contain several visually distinct material structures. The model assigns each pixel in a micrograph to one of four semantic classes:

1. **0° Fiber**
2. **90° Fiber**
3. **Resin**
4. **Other**

The available dataset consists of **three high-resolution, manually labeled micrographs**.

## Preprocessing Workflow

The preprocessing and training workflow used in the project was:

1. Start with the original high-resolution micrographs.
2. Split the three source images into a total of 12 images.
3. Divide the images into `512 × 512` pixel patches.
4. Apply TensorFlow-based preprocessing.
5. Use the processed patches to train the segmentation model.

Patch-based processing was used because the original micrographs were too large to be passed directly through the model efficiently.

## Model Architecture

The project uses a **U-Net** architecture for multi-class semantic segmentation.

U-Net was selected because its encoder-decoder structure combines:

- an **encoder** that learns hierarchical image features,
- a **decoder** that reconstructs pixel-level segmentation maps, and
- **skip connections** that transfer spatial information from the encoder to the decoder.

These skip connections are particularly useful for retaining fine structural details in material micrographs.

## Results

The trained model achieved the following evaluation results:

| Metric | Score |
|---|---:|
| Pixel Accuracy | `0.8936` |
| Mean Jaccard Index / mIoU | `0.5947` |

Pixel accuracy measures the proportion of correctly classified pixels across the image. The mean Intersection over Union evaluates the overlap between predicted and ground-truth regions across the segmentation classes.

## Loading the Trained U-Net Model

There are two supported ways to load the trained model.

### Option 1: Use the Original Training Environment

For maximum compatibility, recreate the Anaconda environment used on the cluster where the model was trained.

In this environment, the model should load directly with the original model-loading code, such as `model.load()` or the corresponding TensorFlow/Keras loading function used in the project.

#### Steps

1. Load the required Anaconda module:

   ```bash
   module load anaconda/3-5.0.1
   ```

2. Create the Conda environment from the provided file:

   ```bash
   conda env create -f environment.yml
   ```

3. Activate the created environment:

   ```bash
   conda activate <environment-name>
   ```

   Replace `<environment-name>` with the environment name defined inside `environment.yml`.

4. Run the model-loading or inference code in this environment.

The provided `environment.yml` file contains the package versions required to reproduce the original software environment.

### Option 2: Use the Custom Loading Script

When using a different Python environment, load the model with the provided custom script:

```bash
python Load_model_final.py
```

The script contains the compatibility handling required to restore the trained model outside the original cluster environment.

Before running it, install all dependencies required by the script and the saved model.

> Loading the model in a different environment should be validated carefully to ensure that the model architecture, weights, preprocessing, and predictions remain unchanged.

## Recommended Validation After Loading

After loading the model, verify that it behaves consistently by:

1. Running inference on one or more known validation patches.
2. Checking that the output shape matches the expected segmentation-map dimensions.
3. Confirming that predictions contain the expected four classes.
4. Comparing predictions with results produced in the original training environment.
5. Recomputing representative metrics when ground-truth masks are available.

This is especially important when TensorFlow, Keras, CUDA, or Python versions differ from those used during training.

## Expected Input and Output

### Input

A preprocessed CFRP micrograph patch with a spatial resolution of:

```text
512 × 512 pixels
```

The exact tensor shape, channel order, normalization method, and batch dimension must match the preprocessing used during training.

### Output

A pixel-wise segmentation map in which each pixel is assigned to one of the four CFRP material classes:

```text
0° Fiber, 90° Fiber, Resin, or Other
```

## Important Compatibility Notes

Model loading may fail or produce inconsistent predictions when there are differences in:

- TensorFlow or Keras versions,
- Python versions,
- CUDA or cuDNN versions,
- custom layers, losses, or metrics,
- serialization formats,
- image normalization,
- class-index ordering, or
- input tensor dimensions.

The original Conda environment is therefore the preferred option when exact reproducibility is required.

## Files

| File | Purpose |
|---|---|
| `environment.yml` | Recreates the original Conda environment used for training and model loading. |
| `Load_model_final.py` | Loads the trained model in an alternative environment. |
| Trained model file | Contains the saved U-Net architecture and/or trained weights. |
| Dataset and masks | CFRP micrographs and their pixel-wise ground-truth annotations. |


