#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model

#%% train and validate auto encoder
label = "Combined"

dimension_dict = {
    "ENCODER_INPUT_DIMS": [18, 128, 256, 512, 1024, 2048, 2048*2],
    "ENCODER_OUTPUT_DIMS": [64, 128, 256, 512, 1024, 2048, 2048*2],
    "DECODER_INPUT_DIMS": [2048*2, 2048, 1024, 512, 256, 128, 64],
    "DECODER_OUTPUT_DIMS": [2048*2, 2048, 1024, 512, 256, 128, 18]
    }

model = train_auto_encoder(num_epochs=200, label=label, dimensions=dimension_dict)

visualize_reconstructions(model, label)

# %% save and load model test
save_model(model, "trained-models/ae-combined-12-11")
loaded_model = load_model("trained-models/ae-combined-12-11", dimensions=dimension_dict)

# visualize_reconstructions(loaded_model, label)
# %%
