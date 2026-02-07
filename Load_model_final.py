from tensorflow import keras

# Define a custom layer function to ignore `groups`
def custom_Conv2DTranspose(*args, **kwargs):
    kwargs.pop("groups", None)  # Remove unsupported argument
    return keras.layers.Conv2DTranspose(*args, **kwargs)

custom_objects = {"Conv2DTranspose": custom_Conv2DTranspose}

# Load model with custom handling
model = keras.models.load_model("DLR_unet_model_final.h5", custom_objects=custom_objects)
model.summary()