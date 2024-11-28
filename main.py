#%% Imports
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Utils import save_model, load_model, epic_start, done
from preprocessing import load_processed_data
from DataSplit import split_data

from Settings import Settings

# epic_start()
#%% train (V)AE

label_dict = Settings.LABEL_DICT

label = "Potions"
data, labels = load_processed_data(input_filter=[label_dict[label]])
# data, labels = load_processed_data(input_filter=[label_dict["Tree"]])

train, validation, test = split_data(labels=labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, data=data)

model = train_auto_encoder(num_epochs=500,
                            train_set=train, 
                            validation_set=validation, 
                            VAE=True)

visualize_reconstructions(model=model, data=train, VAE=True)

# %% test AutoEncoder
# save_model(model, "trained-models/VAE_21_11")
#loaded_model = load_model("trained-models/VAE_21_11")
#visualize_reconstructions(loaded_model, train)

done()
# %%
