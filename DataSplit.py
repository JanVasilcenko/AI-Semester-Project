# %%
import numpy as np

def split_data(data, labels, train_ratio=0.8, val_ratio=0.0, test_ratio=0.2):
    assert (train_ratio + test_ratio + val_ratio) == 1.0
    
    # Only allows for equal validation and test splits
    if(val_ratio > 0): assert val_ratio == test_ratio

    # Initialize lists for splits
    train_data, test_data, val_data = [], [], []
    train_labels, test_labels, val_labels = [], [], []

    # Get unique labels
    unique_labels = np.unique(labels)

    for label in unique_labels:
        # Select data and labels corresponding to the current label using list comprehension
        label_data = [data[i] for i in range(len(data)) if labels[i] == label]
        label_labels = [labels[i] for i in range(len(labels)) if labels[i] == label]
        np.random.shuffle(label_data)  # Shuffle within each label group

        # Calculate split indices for this label group
        num_samples = len(label_data)
        train_end = int(train_ratio * num_samples)
        val_end = train_end + int(val_ratio * num_samples)

        # Append splits to the respective lists
        train_data.extend(label_data[:train_end])
        train_labels.extend(label_labels[:train_end])
        
        if val_ratio > 0:
            val_data.extend(label_data[train_end:val_end])
            val_labels.extend(label_labels[train_end:val_end])
            test_data.extend(label_data[val_end:])
            test_labels.extend(label_labels[val_end:])
        else:
            test_data.extend(label_data[train_end:])
            test_labels.extend(label_labels[train_end:])

    if val_ratio > 0:
        return (train_data, train_labels), (val_data, val_labels), (test_data, test_labels)
    else:
        return (train_data, train_labels), (test_data, test_labels)


def default_test():
    dict = {0 : 'zero',
            1 : 'one',
            2 : 'two'}

    data = np.array([0, 0, 0, 0 ,1, 2, 0, 0, 1, 1, 2, 2, 2 ,2 ,1 , 2, 1, 1, 1, 0])
    labels = np.array([dict[i] for i in data])


    (x_train, y_train), (x_test, y_test) = split_data(data, labels)

    def printdata(xt, yt, xte,yte):
        print(f"Training data: {xt},\nTraining Labels: {yt}\n")
        print(f"Test data: {xte},\nTest Labels: {yte}\n")


    printdata(x_train, y_train, x_test, y_test)

