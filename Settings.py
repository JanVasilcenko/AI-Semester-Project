import pickle
import os

# @staticmethod
def debug(message):
    if Settings.DEBUG:
        print(message)

class Settings:
    TRIANGLE_TARGET_COUNT = 64*2
    LABEL_DICT = {}
    LABEL_DIM = -1

    DEBUG = True

    START_LEARNING_RATE = 0.01
    END_LEARNING_RATE = 0.0001
    MAX_BETA = 1.5
    L2_PENALTY_WEIGHT = 0.001
    LAMBDA_REG = 0.0025
    EPOCH_NUMBER = 500
    DROPOUT_RATE = 0.05
    BATCH_SIZE = 32

    VANILLA_HIDDEM_DIM = 724

    hidden_size_1 = 512
    hidden_size_2 = 512
    hidden_size_3 = 512
    hidden_size_4 = 512
    hidden_size_5 = 512
    hidden_size_6 = 512
    hidden_size_7 = 128

    LATENT_DIM = hidden_size_7

    DIMENSIONS = {
    "ENCODER_INPUT_DIMS": [18, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
    "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],

    "DECODER_INPUT_DIMS": [hidden_size_7, hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2],
    "DECODER_OUTPUT_DIMS": [hidden_size_7 * 2, hidden_size_6 * 2, hidden_size_5 * 2, hidden_size_4 * 2, hidden_size_3 * 2, hidden_size_2 * 2, 18]
    }

    @staticmethod
    def load_label_dict():
        file_path = 'LABEL-DICT.pkl'

        if not Settings.LABEL_DICT:
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    Settings.LABEL_DICT = pickle.load(f)
                    Settings.LABEL_DIM = len(Settings.LABEL_DICT)
            else:
                print("LABEL-DICT.pkl does not exist. LABEL_DICT will remain empty")

Settings.load_label_dict()
