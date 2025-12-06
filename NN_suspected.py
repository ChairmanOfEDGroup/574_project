import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# --- 1. Hyperparameter Setup ---
WINDOW_SIZE = 10
TARGET_COLUMN = 'Suspected'
LEARNING_RATE = 0.001
EPOCHS = 200
BATCH_SIZE = 16
N_SPLITS = 5 # Number of folds for cross-validation

# --- 2. Data Loading and Preprocessing ---
try:
    df = pd.read_csv('Guinea.csv', index_col='Date', parse_dates=True)
except FileNotFoundError:
    print("Error: 'Guinea.csv' not found. Please place it in the same directory as the script.")
    exit()

confirmed_cases = df[TARGET_COLUMN].values.reshape(-1, 1)

# Normalize data to the [0, 1] range
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_cases = scaler.fit_transform(confirmed_cases)

# --- 3. Create Sliding Window Dataset ---
def create_dataset(data, window_size):
    """Creates features (X) and labels (y) from time series data."""
    X, y = [], []
    for i in range(len(data) - window_size):
        window = data[i:(i + window_size), 0]
        X.append(window)
        label = data[i + window_size, 0]
        y.append(label)
    return np.array(X), np.array(y)

X, y = create_dataset(scaled_cases, WINDOW_SIZE)

# --- 4. Neural Network Model Definition ---
class SimpleNN(nn.Module):
    def __init__(self, input_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

# --- 5. Time Series Cross-Validation, Training, and Evaluation ---

tscv = TimeSeriesSplit(n_splits=N_SPLITS)
fold_metrics = []

print(f"Starting {N_SPLITS}-Fold Time Series Cross-Validation...")

full_data_range = df.index # For plotting x-axis consistently

for fold, (train_index, val_index) in enumerate(tscv.split(X)):
    print(f"\n--- Fold {fold+1}/{N_SPLITS} ---")

    # 1. Split data for the current fold
    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y[train_index], y[val_index]

    # 2. Convert to PyTorch Tensors
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).float().view(-1, 1)
    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).float().view(-1, 1)
    
    # 3. Create DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Re-initialize model and optimizer for each fold
    model = SimpleNN(input_size=WINDOW_SIZE)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. Training loop
    for epoch in range(EPOCHS):
        model.train()
        for seq, labels in train_loader:
            optimizer.zero_grad()
            y_pred = model(seq)
            loss = loss_function(y_pred, labels)
            loss.backward()
            optimizer.step()
    
    print(f"Fold {fold+1} training completed.")

    # 6. Evaluation on the validation set
    model.eval()
    with torch.no_grad():
        val_pred_scaled = model(X_val_tensor)

    # Inverse transform predictions and true values to original scale
    val_pred_orig = scaler.inverse_transform(val_pred_scaled.numpy())
    y_val_orig = scaler.inverse_transform(y_val_tensor.numpy())

    # Calculate metrics on the original scale
    mse = mean_squared_error(y_val_orig, val_pred_orig)
    mae = mean_absolute_error(y_val_orig, val_pred_orig)
    fold_metrics.append({'MSE': mse, 'MAE': mae})
    print(f"Fold {fold+1} Validation MSE: {mse:.4f}")
    print(f"Fold {fold+1} Validation MAE: {mae:.4f} (This means the average prediction error is about {mae:.0f} cases)")

    # 7. Plotting results for the current fold
    plt.figure(figsize=(15, 7))
    ax = plt.gca()
    
    # Plot entire original data for context
    plt.plot(df.index, confirmed_cases, label='Full Original Data', color='gray', alpha=0.3)

    # Get date indices for train and validation sets
    train_dates = df.index[train_index + WINDOW_SIZE]
    val_dates = df.index[val_index + WINDOW_SIZE]
    
    # Plot train, validation ground truth, and validation predictions
    plt.plot(train_dates, scaler.inverse_transform(y_train.reshape(-1,1)), label='Train Data (True)', color='blue')
    plt.plot(val_dates, y_val_orig, label='Validation Data (True)', color='green')
    plt.plot(val_dates, val_pred_orig, label='Validation Prediction', color='red', linestyle='--')
    
    plt.title(f'Fold {fold+1} Prediction vs Actual')
    plt.xlabel('Date')
    plt.ylabel('Confirmed Cases')
    ax.set_xlim(full_data_range.min(), full_data_range.max()) # Set consistent x-axis
    plt.legend()
    plt.grid(True)
    
    # Save the plot to a file
    plot_filename = f'fold_{fold+1}_prediction.png'
    plt.savefig(plot_filename)
    plt.close() # Close the figure to free memory
    print(f"Plot for Fold {fold+1} saved as '{plot_filename}'")


# --- 6. Cross-Validation Summary ---
avg_mse = np.mean([m['MSE'] for m in fold_metrics])
avg_mae = np.mean([m['MAE'] for m in fold_metrics])

print("\n--- Cross-Validation Summary ---")
print(f"Average Validation MSE across all folds: {avg_mse:.4f}")
print(f"Average Validation MAE across all folds: {avg_mae:.4f}")

# --- 7. Final Model Training on All Data ---
print("\n--- Training Final Model on All Data ---")
full_dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float().view(-1, 1))
full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)

final_model = SimpleNN(input_size=WINDOW_SIZE)
final_loss_function = nn.MSELoss()
final_optimizer = torch.optim.Adam(final_model.parameters(), lr=LEARNING_RATE)

for epoch in range(EPOCHS):
    final_model.train()
    for seq, labels in full_loader:
        final_optimizer.zero_grad()
        y_pred = final_model(seq)
        loss = final_loss_function(y_pred, labels)
        loss.backward()
        final_optimizer.step()
    if (epoch + 1) % 20 == 0:
         print(f'Final Model Training Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}')

# --- 8. Save Final Model Weights ---
model_save_path = 'final_model_weights.pth'
torch.save(final_model.state_dict(), model_save_path)
print(f"\nFinal model trained and weights saved to '{model_save_path}'")