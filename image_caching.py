import io
import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import torch
from torchvision.transforms import v2
import argparse

import subprocess
import sys

try:
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
    from datasets import load_dataset

# Define transform
transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.uint8, scale=True),
        v2.ToPureTensor(),
        v2.Resize((200, 200), antialias=True),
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


def build_cache(urls, nutritional_info, dish_name, save_index, save_path="food_100k_cache/batch", batch_size=1000):
    tensors = []
    out_labels = []
    dish_names = []
    for i, url in enumerate(tqdm(urls)):
        t = download_and_process(url)
        if t is not None:
            tensors.append(t)
            out_labels.append(nutritional_info[i])
            dish_names.append(dish_name[i])
        if (i + 1) % batch_size == 0:
            # Save incrementally to avoid memory blowup
            torch.save(tensors, f"{save_path}_{(save_index+1) // batch_size}.pt")
            torch.save(out_labels, f"{save_path}_labels_{(save_index+1) // batch_size}.pt")
            torch.save(dish_names, f"{save_path}_dish_names_{(save_index+1) // batch_size}.pt")
            tensors = []
    if tensors:
        torch.save(tensors, f"{save_path}_final.pt")


parser = argparse.ArgumentParser()

parser.add_argument(
    "--ds",
    "-dataset_path",
)
parser.add_argument(
    "--bs",
    "-batch_size",
)
parser.add_argument(
    "--s",
    "-start_index",
)

args = parser.parse_args()

print(args)

dataset_path = str(args.ds)
batch_size = int(args.bs)
start_index = int(args.s)

print(dataset_path, batch_size, start_index)

dataset = load_dataset(dataset_path, split="train")

start = int(start_index)
end = min(int(start_index + batch_size), len(dataset))

build_cache(
    dataset["image_url"][start:end],
    dataset["nutritional_profile"][start:end],
    dataset["dish_name"][start:end],
    save_index=end,
    batch_size=batch_size,
)
