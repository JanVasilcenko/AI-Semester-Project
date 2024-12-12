#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model, epic_start, done
from preprocessing import load_processed_data
from DataSplit import split_data
import jax as jax
import numpy as np
import jax.numpy as jnp
from Metrics import evaluate_model
from Settings import Settings
from Augmentation import get_augmented_data

# epic_start()
#%% train (V)AE

VAE = True
label_dict = Settings.LABEL_DICT

mesh_labels = ["Chairs"]
digit_labels = [label_dict[label] for label in mesh_labels]
data, labels = load_processed_data(input_filter=digit_labels)
data, labels = get_augmented_data(data, labels)

print("Starting training on ", mesh_labels[0], " data shape: ", data.shape)

train, validation, test = split_data(labels=labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=data)

# train = (data, labels)
model, vanilla_model = train_auto_encoder(num_epochs=Settings.EPOCH_NUMBER,
                            train_set=train,
                            validation_set=validation, 
                            VAE=VAE)

# %% save model
prefix = "VAE" if VAE else "AE"
model_name = prefix + "_model" + "_".join(mesh_labels)
save_model(model, model_name)

print("EVALUATING MODEL ON TRAIN DATA")
print("Hierarchical")
evaluate_model(model, train, Settings.LATENT_DIM, VAE)
print("---")

print("Vanilla")
evaluate_model(vanilla_model, train, Settings.LATENT_DIM, VAE)

print("---")
print("---")
print("---")

print("EVALUATING MODEL ON TEST DATA")
print("Hierarchical")
evaluate_model(model, test, Settings.LATENT_DIM, VAE)
print("---")

print("Vanilla")
evaluate_model(vanilla_model, test, Settings.LATENT_DIM, VAE)
visualize_reconstructions(model=vanilla_model, data=test, VAE=VAE, Tag="Vanilla")
visualize_reconstructions(model=model, data=test, VAE=VAE, Tag="Hierarchical")


# # %% Sample laten space to for mesh generation
# key = jax.random.PRNGKey(0)
# latent_size = Settings.LATENT_DIM
# random_latent_sample = jax.random.normal(key, shape=(1, latent_size))  # (batch_size, latent_size)
# label = one_hot(train[1][0])
# logitcs = None

# logits = model.decoder(np.expand_dims(random_latent_sample, axis=0), np.expand_dims(label, axis=0))

# visualize_triangle_soup(logits, "random latent sample", multiple_angles=True)

# # %% Inrwepolate between two latent vectors

# indices = [0, 1]

# steps = 70
# for i in range(steps+1):
#     ratio = i / steps

#     D, L = np.array(train[0])[indices], np.array(train[1])[indices]

#     v_data = jnp.array(D)
#     labels = one_hot(L)
#     latent : jnp.ndarray = None

#     if VAE:
#         mean, logvar = model.encoder(v_data, labels)
#         latent = model.reparameterize(mean, logvar)
#     else:
#         latent = model.encoder(v_data, labels)
    
#     interpolated_latent = interpolate_latent_vectors(latent[0], latent[1], ratio=ratio)
#     label = interpolate_latent_vectors(labels[0], labels[1], ratio=ratio)
#     logits = model.decoder(np.expand_dims(interpolated_latent, axis=0), np.expand_dims(label, axis=0))

#     visualize_triangle_soup(np.array(logits), str(i) + "_interpolation_" + str(ratio) , multiple_angles=False, save=True)

# done()

# # %%
