#%%
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions, visualize_triangle_soup
from Settings import Settings
from preprocessing import load_processed_data, load_and_process_fbx
from DataSplit import split_data
from jax import random
from jax import numpy as jnp
import numpy as np

# Potentially add data augmentation. 

""" 

    Model generation through current models with rotation, translation.

    Scalability is questionable. 

    Adjust initial learning rate with subsequent reduction.

    Introduce dropout during training

    


"""
label_dict = Settings.LABEL_DICT
print(label_dict)
# %%


label = ["Tree"]
data, labels = load_processed_data(input_filter=[label_dict[key] for key in label])

# %%
def random_scale(points, scale_range=(0.7, 1.3), key=None):
    scale = random.uniform(key, shape=(), minval=scale_range[0], maxval=scale_range[1])
    return points * scale

def random_noise(points, stddev=0.01, key=None):
    noise = random.normal(key, shape=points.shape) * stddev
    return points + noise

def random_translate(points, translate_range=(-0.1, 0.1), key=None):
    # Generate translation vector for x, y, z
    translation = random.uniform(key, shape=(3,), minval=translate_range[0], maxval=translate_range[1])
    # Apply translation to each point in the triangle
    translated_points = points.reshape(-1, 3) + translation  # Reshape to (N*3, 3), apply translation
    return translated_points.reshape(-1, 9)

def random_rotate(points, key=None):

    angles = random.uniform(key, shape=(3,), minval=0, maxval=2 * jnp.pi)
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)

    rx = jnp.array([[1, 0, 0],
                    [0, cos[0], -sin[0]],
                    [0, sin[0], cos[0]]])

    ry = jnp.array([[cos[1], 0, sin[1]],
                    [0, 1, 0],
                    [-sin[1], 0, cos[1]]])

    rz = jnp.array([[cos[2], -sin[2], 0],
                    [sin[2], cos[2], 0],
                    [0, 0, 1]])

    rotation_matrix = rz @ ry @ rx

    points_rotated = points.reshape(-1, 3)
    points_rotated = points_rotated @ rotation_matrix.T 
    return points_rotated.reshape(-1, 9)

def augment_data(points, key):
    key, subkey = random.split(key)
    points = random_scale(points, key=subkey)  # Random Scaling

    key, subkey = random.split(key)
    points = random_rotate(points, key=subkey)
    #key, subkey = random.split(key)
    #points = random_noise(points, key=subkey)  # Random Noise
    key, subkey = random.split(key)
    points = random_translate(points, key=subkey)  # Random Translation
    
    return points

def augment_and_create_labels(data, labels, key, indices=None):
    
    if len(data) != len(labels):
        raise ValueError(f"Data and labels must be of equal lengthh. "
                         f"Got {data.shape[0]} and {jnp.array(labels).shape[0]}.")
    
    if indices is None:
        indices = jnp.arange(len(data)) 

    subset_data = data[indices]
    subset_labels = jnp.array(labels)[indices]

    key, *subkeys = random.split(key, num=len(indices) + 1)

    augmented = jnp.array([augment_data(entry, subkeys[i]) for i, entry in enumerate(subset_data)])

    return augmented, subset_labels
# %%
key = random.PRNGKey(17)
augmented, aug_labels = augment_and_create_labels(data, labels, key)

combined = jnp.append(data, augmented, axis=0)
combined_labels = jnp.append(jnp.array(labels), aug_labels)

for i in range(1):
    visualize_triangle_soup(np.array(data[i]), "orignal", multiple_angles=True)
    visualize_triangle_soup(np.array(augmented[i]), "augmented", multiple_angles=True)

print(combined.shape)
# %%
train, val, test = split_data(labels=combined_labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=combined)

# %% 
model = train_auto_encoder(num_epochs=1000, train_set=train, validation_set=val, VAE=False)

#%% 
visualize_reconstructions(model,test)

# %%
