from os import listdir
import torch
import ast


def concat_images(in_dir, out_file):

    all_data = []

    for file in sorted(listdir(in_dir)):
        print(f"Extracting data from {file}")

        data = torch.load(in_dir + file, weights_only=False)

        for instance in data:
            all_data.append(instance)

    torch.save(all_data, out_file)


def concat_features(in_dir, out_file):

    all_data = []

    for file in sorted(listdir(in_dir)):
        print(f"Extracting data from {file}")

        data = torch.load(in_dir + file, weights_only=False)

        for instance in data:
            # Convert numpy scalars or arrays to tensors
            instance = [
                (
                    x
                    if isinstance(x, torch.Tensor)
                    else torch.tensor(x, dtype=torch.float32)
                )
                for x in instance
            ]

            # Now it's safe to concatenate
            all_data.append(torch.tensor(instance).half())

    torch.save(all_data, out_file)


def concat_labels(in_dir, out_file):

    all_data = []

    for file in sorted(listdir(in_dir)):
        print(f"Extracting data from {file}")

        data = torch.load(in_dir + file, weights_only=False)

        for instance in data:
            inst_dict = ast.literal_eval(instance)
            inst_list = list(inst_dict.values())

            all_data.append(torch.tensor(inst_list))

    torch.save(all_data, out_file)


# concat_images(
#     "food_100k_cache/images/",
#     "combined_images.pt",
# )

concat_features(
    "food_100k_cache/image_features/",
    "combined_features.pt",
)

# concat_labels(
#     "food_100k_cache/labels/",
#     "combined_labels.pt",
# )
