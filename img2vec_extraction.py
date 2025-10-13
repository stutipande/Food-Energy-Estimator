from img2vec_pytorch import Img2Vec
import torch

import kagglehub
import numpy as np
from tqdm import tqdm

from time import time

abs_start_time = time()

raw_dataset = kagglehub.dataset_download('camerontaylorjpg/food-100k-thumbnails')
dataset_path = raw_dataset + "/food_100k_comb/"

start_time = time()
print("Loading image data...", end="")
image_data = torch.load(dataset_path + "combined_images.pt")
print(f" Done! ({time() - start_time:.2f} seconds)")

alexnet_output_path = "food_100k_alexnet_features.pt"
resnet_output_path = "food_100k_resnet50_features.pt"
efficientnet_output_path = "food_100k_efficientnetB0_features.pt"

start_time = time()
print("Extracting features using pre-trained models...", end="")
img2vec_resnet50 = Img2Vec(cuda=torch.cuda.is_available(), model='resnet50')
img2vec_alexnet = Img2Vec(cuda=torch.cuda.is_available(), model='alexnet')
img2vec_efficient_B0 = Img2Vec(cuda=torch.cuda.is_available(), model='efficientnet_b0')
print(f" Done! ({time() - start_time:.2f} seconds)")

batch_size = 256  # adjust based on your RAM/GPU

def extract_features(img_data, model, batch_size=64):
    all_embeddings = []
    for i in tqdm(range(0, len(img_data), batch_size)):
        batch = img_data[i:i+batch_size]
        batch_emb = model.get_vec(batch, tensor=True)
        all_embeddings.append(batch_emb)
        del batch, batch_emb
    return torch.cat(all_embeddings)

# ResNet50
start_time = time()
print("Extracting ResNet50 features...")
resnet_output_path = "food_100k_resnet50_features.pt"
resnet50_embeddings = extract_features(image_data, img2vec_resnet50, batch_size)
resnet50_embeddings = resnet50_embeddings.view(resnet50_embeddings.size(0), -1)  # Flatten
print(resnet50_embeddings.shape)
torch.save(resnet50_embeddings, resnet_output_path)
print(f"ResNet50 feature extraction completed! ({time() - start_time:.2f} seconds)")

# AlexNet
start_time = time()
print("Extracting AlexNet features...")
alexnet_output_path = "food_100k_alexnet_features.pt"
alexnet_embeddings = extract_features(image_data, img2vec_alexnet, batch_size)
print(alexnet_embeddings.shape)
torch.save(alexnet_embeddings, alexnet_output_path)
print(f"AlexNet feature extraction completed! ({time() - start_time:.2f} seconds)")

# EfficientNetB0
start_time = time()
print("Extracting EfficientNetB0 features...")
efficientnet_output_path = "food_100k_efficientnetB0_features.pt"
efficientnetB0_embeddings = extract_features(image_data, img2vec_efficient_B0, batch_size)
efficientnetB0_embeddings = efficientnetB0_embeddings.mean(dim=[2,3])  # Global Average Pooling
print(efficientnetB0_embeddings.shape)
torch.save(efficientnetB0_embeddings, efficientnet_output_path)
print(f"EfficientNetB0 feature extraction completed! ({time() - start_time:.2f} seconds)")

print(f"All feature extractions completed! Total time: {time() - abs_start_time:.2f} seconds")