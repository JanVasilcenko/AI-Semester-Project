#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model

#%% train and validate auto encoder
label = "Combined"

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

model = train_auto_encoder(num_epochs=500, label=label, dimensions=dimension_dict)
# save_model(model, "trained-models/ae-combined-XX-11")

#%% save and load model test
loaded_model = load_model("trained-models/ae-combined-12-11", dimensions=dimension_dict)


#%% visualize
visualize_reconstructions(model, "Chairs")
visualize_reconstructions(model, "Vehicles")
visualize_reconstructions(model, "Potions")