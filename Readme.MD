# Ways to Load the UNet Model

## 1. Using the Original Training Environment

To ensure compatibility, load the model using the same environment of the cluster in which it was trained. In this case, the model should load directly using `model.load()` without requiring any modifications.

### Steps:

1. Load the appropriate Anaconda module:

   ```bash
   module load anaconda/3-5.0.1
   ```
2. Create and activate the environment using the provided `environment.yml` file:

   ```bash
   conda env create -f environment.yml
   ```
3. The `environment.yml` file is uploaded to the cloud for easy access.

## 2. Using a Custom Script

If using a different environment, the model can be loaded using a custom script named `Load_model_final.py`. This script ensures the model can be loaded in any environment, provided it does not affect the model's prediction capability.

### Steps:

1. Run the `Load_model_final.py` script to load the model in any environment:

   ```bash
   python Load_model_final.py
   ```
2. Ensure that any required dependencies are installed in the environment before executing the script.