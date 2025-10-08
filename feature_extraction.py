import io
import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import torch
from torchvision.transforms import v2
import argparse
from datasets import load_dataset

import skimage.feature as feat
import skimage.color as color
import skimage.draw as draw
import torchvision.transforms.functional as visF
import numpy as np

import ssl

ssl._create_default_https_context = ssl._create_unverified_context

Image.MAX_IMAGE_PIXELS = None

# Define transform
transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.uint8, scale=True),
        v2.ToPureTensor(),
        v2.Resize((200, 200)),
    ]
)


def download_and_process(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        tensor = transform(img)  # shape [3, 200, 200]
        return tensor
    except (requests.RequestException, UnidentifiedImageError, OSError):
        return None  # skip bad images


def build_cache(
    urls, labels, start_index, save_path="food_100k_cache/batch_", batch_size=1000
):
    features = []
    tensors = []
    out_labels = []
    for i, url in enumerate(tqdm(urls)):
        t = download_and_process(url)
        if t is not None:
            tensors.append(t)
            features.append(image_feature_extract(t)[0])
            out_labels.append(labels[i])
        if (i + 1) % batch_size == 0:
            # Save incrementally to avoid memory blowup
            torch.save(
                tensors, f"{save_path}_images_{(start_index // batch_size) + 1}.pt"
            )
            torch.save(
                features, f"{save_path}_features_{(start_index // batch_size) + 1}.pt"
            )
            torch.save(
                out_labels, f"{save_path}_labels_{(start_index // batch_size) + 1}.pt"
            )
            features = []
            out_labels = []
            tensors = []
    if features:
        torch.save(tensors, f"{save_path}_images_final.pt")
        torch.save(features, f"{save_path}_features_final.pt")
        torch.save(out_labels, f"{save_path}_labels_final.pt")


def skew(image):
    return torch.pow(
        torch.mean(torch.pow(image - torch.mean(image), 3))
        / torch.pow(torch.std(image), 3),
        1 / 3,
    )


def image_feature_extract(image):
    features = []

    image = image.float()

    grey_image = visF.rgb_to_grayscale(image)

    rr, cc = draw.disk((100, 100), 80)
    mask = np.ones(shape=grey_image[0].shape, dtype=bool)
    mask[rr, cc] = 0

    masked_grey_image = grey_image[0].numpy()
    masked_grey_image[mask] = 0

    # ---------------   Color Features   --------------------------------------

    # ** First three color moments **
    # Mean
    red_mean = torch.mean(image[0].flatten())
    green_mean = torch.mean(image[1].flatten())
    blue_mean = torch.mean(image[2].flatten())
    features.extend([red_mean, green_mean, blue_mean])

    # Standard Deviation
    red_std = torch.std(image[0].flatten())
    green_std = torch.std(image[1].flatten())
    blue_std = torch.std(image[2].flatten())
    features.extend([red_std, green_std, blue_std])

    # Skewness
    red_skew = skew(image[0].flatten())
    green_skew = skew(image[1].flatten())
    blue_skew = skew(image[2].flatten())
    features.extend([red_skew, green_skew, blue_skew])

    # ** Color Histograms **
    red_hist = torch.histc(image[0], bins=256, min=0, max=255)
    green_hist = torch.histc(image[1], bins=256, min=0, max=255)
    blue_hist = torch.histc(image[2], bins=256, min=0, max=255)
    features.extend(red_hist)
    features.extend(green_hist)
    features.extend(blue_hist)

    # Color histogram in HSV
    hsv = torch.tensor(color.rgb2hsv(image.permute(1, 2, 0)))
    h = hsv[0]
    hist_h = torch.histogram(h, bins=16, range=(0, 180), density=True)[0]
    features.extend(hist_h)

    # Color ratios
    total_color = torch.sum(image)
    red_ratio = torch.sum(image[0]) / total_color
    green_ratio = torch.sum(image[1]) / total_color
    blue_ratio = torch.sum(image[2]) / total_color
    features.extend([red_ratio, green_ratio, blue_ratio])

    # Color Percentiles
    percentiles = torch.Tensor([0.10, 0.25, 0.50, 0.75, 0.90])
    red_p = torch.quantile(image[0], percentiles)
    green_p = torch.quantile(image[1], percentiles)
    blue_p = torch.quantile(image[2], percentiles)
    features.extend(red_p)
    features.extend(green_p)
    features.extend(blue_p)
    # -------------------------------------------------------------------------

    # ---------------   Texture Features   ------------------------------------
    glcm_properties = feat.graycoprops(
        feat.graycomatrix(
            grey_image[0, :, :].numpy().astype(int),
            [1],
            [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=int(max(grey_image.flatten())) + 1,
        )
    )

    lbp = feat.local_binary_pattern(
        grey_image[0, :, :].numpy().astype(int), P=100, R=4, method="uniform"
    )
    lbp_hist = torch.histogram(torch.Tensor(lbp).flatten(), density=True)[0]
    features.extend(lbp_hist)
    # -------------------------------------------------------------------------

    # ---------------  Shape and Contours   -----------------------------------
    # TODO: Implement contour/shape methods
    # -------------------------------------------------------------------------

    # ---------------   Blob detection     ------------------------------------
    blobs = feat.blob_dog(grey_image[0], min_sigma=10, max_sigma=30, overlap=0.6)
    blobs = sorted(blobs, key=lambda x: x[-1])[::-1]
    blobs = [
        x
        for x in [
            x if ((x[0] - 100) ** 2 + (x[1] - 100) ** 2) ** (1 / 2) < 80 else None
            for x in blobs
        ]
        if x is not None
    ][:4]
    while len(blobs) < 4:
        blobs.append([-1, -1, -1])

    for y, x, r in blobs:
        if (y == -1) and (x == -1) and (r == -1):
            features.extend([-1, -1, -1])
            continue

        mean_vals = []
        std_vals = []
        for i in range(3):
            radius = np.sqrt(2) * r

            rr, cc = draw.disk((x, y), radius)
            mask = np.zeros(shape=image[i, :, :].shape, dtype=bool)
            mask[rr, cc] = 1

            masked_image = image[i, :, :].numpy()

            pixel_vals = masked_image[mask]

            mean_vals.append(np.mean(pixel_vals))
            std_vals.append(np.std(pixel_vals))

        features.extend(mean_vals)
        features.extend(std_vals)
        features.append(r * np.sqrt(2))
    # -------------------------------------------------------------------------

    return features, blobs, masked_grey_image


parser = argparse.ArgumentParser()

# parser.add_argument("--ds", "-dataset_path",)
parser.add_argument(
    "--bs",
    "-batch_size",
)
parser.add_argument(
    "--s",
    "-start_index",
)

args = parser.parse_args()

# dataset_path = args.dataset_path
batch_size = int(args.bs)
start_index = int(args.s)

dataset = load_dataset("Codatta/MM-Food-100K", split="train")

build_cache(
    dataset["image_url"][start_index : start_index + batch_size],
    dataset["nutritional_profile"][start_index : start_index + batch_size],
    start_index,
    batch_size=batch_size,
)
