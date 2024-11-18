# %%
from jax import random, vmap
import jax.numpy as jnp
import jax
from GAN import GAN
from EquinoxAE import Autoencoder
from Utils import load_model, one_hot
import equinox as eqx
from VisualizeOBJ import visualize_triangle_soup
from Settings import Settings
# Temporary import
from preprocessing import load_processed_data
from DataSplit import split_data

def train_GAN(train_set, validation_set, filename):
    

    # Parameters
    batch_size = 8         # Number of samples in a batch
    num_groups = 128        # Number of groups (e.g., triangles in your data)
    features = 9 # Dimension of features per group
    label_dim = 4          # Number of classes (e.g., 'tree', 'gun', 'flower', 'chairs')

    hidden_size_1 = 128
    hidden_size_2 = 256
    hidden_size_3 = 512
    hidden_size_4 = 1024
    hidden_size_5 = 2048
    hidden_size_6 = 4096
    hidden_size_7 = 8192

    # maybe save them in Global thing too
    dimension_dict = {
        "ENCODER_INPUT_DIMS": [features * 2, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
        "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],
        "DECODER_INPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, hidden_size_1],
        "DECODER_OUTPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, 18]
        }
    autoencoder = load_model(filename, dimension_dict)
    # Parameters for testing
    latent_dim = 128*4
    output_dim = dimension_dict["DECODER_INPUT_DIMS"][0]
    num_epochs = 100
    batch_size = 8
    key = random.PRNGKey(0)

    # Initialize the GAN and autoencoder
    key, gan_key, autoenc_key = random.split(key, 3)
    gan = GAN(latent_dim=latent_dim, output_dim=output_dim + Settings.LABEL_DIM, key=gan_key)

    # Unpack data and one-hot encode labels
    train_data, train_labels = train_set
    val_data, val_labels = validation_set
    train_data, val_data = jnp.array(train_data), jnp.array(val_data)
    train_labels, val_labels = one_hot(train_labels), one_hot(val_labels)

    # Encode the data to get real latent vectors for training the GAN
    encoded_data = autoencoder.get_GAN_traindata(train_data, train_labels)

    gen_opt_state = gan.gen_optimizer.init(gan.generator)
    disc_opt_state = gan.disc_optimizer.init(gan.discriminator)

    for epoch in range(num_epochs):
        gen_loss, disc_loss, generator, discriminator, gen_opt_state, disc_opt_state = gan.train_step(
            real_data=encoded_data,
            key=key,
            gen_opt_state=gen_opt_state,
            disc_opt_state=disc_opt_state,
        )

        # Update the GAN module with new generator and discriminator
        gan = eqx.tree_at(
            lambda g: (g.generator, g.discriminator),
            gan,
            (generator, discriminator)
        )

        if epoch % 1 == 0:
            print(f"Epoch {epoch}, Generator Loss: {gen_loss:.4f}, Discriminator Loss: {disc_loss:.4f}")

    # Generate samples from the trained generator and decode them
    generated_latent_space = gan.generate_samples(num_samples=batch_size, key=gan_key)

    generated_latent_space = generated_latent_space.reshape(batch_size, 1, hidden_size_7+Settings.LABEL_DIM)
    decoded_output = autoencoder.decoder(generated_latent_space)

    # Evaluate the results (e.g., by checking shapes or displaying some information)
    print("Generated decoded output shape:", decoded_output.shape)
    # print("Sample output (first item):", decoded_output[0])

    # visualize
    #for i in range(batch_size):
        #visualize_triangle_soup(decoded_output[0], filename="whatever", multiple_angles=True)
# %%
label_dict = Settings.LABEL_DICT
label = "Tree"
print(label_dict)
data, labels = load_processed_data(input_filter=[label_dict[label]])

train, validation, test = split_data(labels=labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=data)
train_GAN(train_set=train, validation_set=validation, filename="trained-models/trees_18_11_2024")

# %%
