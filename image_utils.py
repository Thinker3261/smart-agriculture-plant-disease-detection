from PIL import Image
import numpy as np

IMAGE_SIZE = (128, 128)

def prepare_image(image_path):
    """Prepare one image in the same format used during model training."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)

def get_leaf_observation(image_path):
    """
    Return a basic colour observation for learning/demo purposes.
    This is not a medical or scientific diagnosis of the plant.
    """
    image = Image.open(image_path).convert("RGB").resize((128, 128))
    pixels = np.asarray(image, dtype=np.float32) / 255.0

    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]

    green_ratio = float(np.mean((green > red * 1.05) & (green > blue * 1.05)))
    yellow_ratio = float(np.mean((red > green * 0.85) & (green > blue * 1.15) & (red > blue * 1.3)))
    brown_ratio = float(np.mean((red > green * 1.15) & (green > blue * 1.05) & (red < 0.65)))

    return {
        "green_area": round(green_ratio * 100, 1),
        "yellow_area": round(yellow_ratio * 100, 1),
        "brown_area": round(brown_ratio * 100, 1)
    }
