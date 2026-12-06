import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

def extract_features(image):
    image = image.convert("L")
    image = image.resize((128, 128))
    pixels = np.array(image)

    lbp = local_binary_pattern(
        pixels, P=8, R=1, method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(), bins=10, range=(0, 10)
    )

    histogram = histogram.astype(float)
    histogram /= histogram.sum() + 1e-10

    return histogram


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b) + 1e-10
    )


def euclidean_distance(a, b):
    return np.linalg.norm(a - b)