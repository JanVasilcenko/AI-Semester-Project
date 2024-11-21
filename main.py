#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model
from preprocessing import load_processed_data
from DataSplit import split_data

from Settings import Settings

#%% train (V)AE
label_dict = Settings.LABEL_DICT
label = "Tree"
print(label_dict)
data, labels = load_processed_data(input_filter=[label_dict[label]])

train, validation, test = split_data(labels=labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=data)

hidden_size_1 = 128
hidden_size_2 = 256
hidden_size_3 = 512
hidden_size_4 = 1024
hidden_size_5 = 2048
hidden_size_6 = 4096
hidden_size_7 = 8192

dimension_dict = {
    "ENCODER_INPUT_DIMS": [18, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
    "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],
    "DECODER_INPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, hidden_size_1],
    "DECODER_OUTPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, 18]
    }

model = train_auto_encoder(num_epochs=50, train_set=train, validation_set=validation, dimensions=dimension_dict, VAE=True)

# %% test AutoEncoder
loaded_model = load_model("trained-models/trees_18_11_2024", dimensions=dimension_dict)
visualize_reconstructions(loaded_model, train)


# %% train GAN

