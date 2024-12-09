#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model, epic_start, done
from preprocessing import load_processed_data
from DataSplit import split_data

from Settings import Settings

epic_start()
#%% train (V)AE

label_dict = Settings.LABEL_DICT

print(label_dict)

label = "Potions"
data, labels = load_processed_data(input_filter=[label_dict[label]])
# data, labels = load_processed_data(input_filter=[label_dict["Tree"]])

print(data.shape)

train, validation, test = split_data(labels=labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=data)

print(len(train[0]))

model = train_auto_encoder(num_epochs=Settings.EPOCH_NUMBER,
                            train_set=train, 
                            validation_set=validation, 
                            VAE=True)

visualize_reconstructions(model=model, data=train, VAE=True)

# %% test AutoEncoder
import jax as jax
import numpy as np
from Utils import one_hot
from LatentInterpolation import interpolate_latent_vectors, visualize_triangle_soup
from jax import nn
import jax.numpy as jnp

# save_model(model, "trained-models/VAE_21_11")
#loaded_model = load_model("trained-models/VAE_21_11")
#visualize_reconstructions(loaded_model, train)

indices = [1, 5]

steps = 5
for i in range(steps+1):
    ratio = i / steps

    D, L = np.array(train[0])[indices], np.array(train[1])[indices]

    v_data = jnp.array(D)
    labels = one_hot(L)
    mean, logvar = model.encoder(v_data, labels)

    latent = model.reparameterize(mean, logvar)
    print(latent.shape)
    interpolated_latent = interpolate_latent_vectors(latent[0], latent[1], ratio=ratio)
    label = interpolate_latent_vectors(labels[0], labels[1], ratio=ratio)
    print(np.expand_dims(interpolated_latent, axis=0).shape)
    print(np.expand_dims(label, axis=0).shape) 
    logits = model.decoder(np.expand_dims(interpolated_latent, axis=0), np.expand_dims(label, axis=0))


    # visualize_reconstructions(model, (D, L))
    visualize_triangle_soup(np.array(logits), "reconstructed interpolation" , multiple_angles=True)

done()
# %%
save_model(model, "trained-models/VAE_02_12_3000_iterations")
# %%
