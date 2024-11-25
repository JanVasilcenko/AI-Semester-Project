# %%
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from VisualizeOBJ import visualize_triangle_soup
from preprocessing import load_processed_data
from DataSplit import split_data
from  Utils import save_model, load_model, one_hot

#%% Interpolation functions 

def interpolate_latent_vectors(vec1, vec2, ratio=0.5):
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("The ratio must be between 0.0 and 1.0 inclusive.")
    return (1 - ratio) * vec1 + ratio * vec2

#%% Data Loading
dir = 'Models/Data'
label_filter = [2, 5]
data, labels = load_processed_data(dir, 128, input_filter=label_filter)
train_set, validation_set, test_set = split_data(data, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
# %% Sanity Check

# %% Training
model = train_auto_encoder(num_epochs=500,
    train_set=train_set,
    validation_set=None)


# %%
save_model(model, "trained-models/Overfit_test_25-11-24")
# %%
visualize_reconstructions(model, train_set)

# %%
import numpy as np
import jax.numpy as jnp
index = 20
m, l = train_set[0][index], train_set[1][index]
m = np.array(m)
v_data = jnp.array(np.expand_dims(m, axis=0))
labels = one_hot(np.expand_dims(l, axis=0))
latent = model.encoder(v_data, labels)
logits = model.decoder(latent) # Doesn't work yet...

# %%
visualize_triangle_soup(np.array(logits), "reconst-" + str(index), multiple_angles=True)
visualize_triangle_soup(np.array(m), "org-"  + str(index), multiple_angles=True)
# %%


# %%
