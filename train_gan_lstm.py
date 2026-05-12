"""
GAN+LSTM Training Script for Renewable Energy Forecasting

This script trains a GAN+LSTM model on renewable energy data.
Run this on a machine with GPU for faster training.

Usage:
    python train_gan_lstm.py --station solar --epochs 100
    python train_gan_lstm.py --station wind --epochs 100
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class LSTMGenerator(nn.Module):
    """LSTM-based generator for time series forecasting"""

    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.3):
        super(LSTMGenerator, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm1 = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
            dropout=dropout
        )
        self.lstm2 = nn.LSTM(
            hidden_size,
            hidden_size // 2,
            batch_first=True,
            dropout=dropout
        )
        self.lstm3 = nn.LSTM(
            hidden_size // 2,
            hidden_size // 4,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size // 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        out, _ = self.lstm3(out)
        # Take last timestep
        out = out[:, -1, :]
        out = self.fc(out)
        return out


class Discriminator(nn.Module):
    """Discriminator to distinguish real vs generated power values"""

    def __init__(self, input_size):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size + 1, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, features, power):
        # features: (batch, input_size), power: (batch, 1)
        x = torch.cat([features, power], dim=1)
        return self.model(x)


class TimeSeriesDataset(Dataset):
    """Dataset for time series with sequence windows"""

    def __init__(self, data, features, target, seq_len=96):
        self.data = data
        self.features = features
        self.target = target
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        X_seq = self.data[self.features].iloc[idx:idx+self.seq_len].values
        y = self.data[self.target].iloc[idx+self.seq_len]
        X_current = self.data[self.features].iloc[idx+self.seq_len].values
        return (
            torch.FloatTensor(X_seq),
            torch.FloatTensor(X_current),
            torch.FloatTensor([y])
        )


def prepare_features(df):
    """Prepare time and weather features"""
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['month'] = df['timestamp'].dt.month
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    return df


def train_gan(generator, discriminator, train_loader, epochs=100, lr=0.0002):
    """Train GAN+LSTM model"""
    criterion = nn.BCELoss()
    mse_loss = nn.MSELoss()

    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    generator.train()
    discriminator.train()

    for epoch in range(epochs):
        g_losses = []
        d_losses = []

        for X_seq, X_current, y_real in train_loader:
            X_seq = X_seq.to(device)
            X_current = X_current.to(device)
            y_real = y_real.to(device)

            batch_size = X_seq.size(0)
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # --- Train Discriminator ---
            d_optimizer.zero_grad()

            # Real samples
            d_real = discriminator(X_current, y_real)
            d_real_loss = criterion(d_real, real_labels)

            # Fake samples
            y_fake = generator(X_seq)
            d_fake = discriminator(X_current, y_fake.detach())
            d_fake_loss = criterion(d_fake, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_optimizer.step()

            # --- Train Generator ---
            g_optimizer.zero_grad()

            y_fake = generator(X_seq)
            d_fake = discriminator(X_current, y_fake)

            # Generator loss: fool discriminator + MSE with real
            g_adv_loss = criterion(d_fake, real_labels)
            g_mse_loss = mse_loss(y_fake, y_real)
            g_loss = g_adv_loss + 10.0 * g_mse_loss

            g_loss.backward()
            g_optimizer.step()

            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] "
                  f"D_loss: {np.mean(d_losses):.4f}, "
                  f"G_loss: {np.mean(g_losses):.4f}")

    return generator, discriminator


def main():
    parser = argparse.ArgumentParser(description='Train GAN+LSTM for renewable energy forecasting')
    parser.add_argument('--station', type=str, required=True, choices=['solar', 'wind'],
                        help='Station type: solar or wind')
    parser.add_argument('--data_dir', type=str, default='environment/data',
                        help='Data directory')
    parser.add_argument('--output_dir', type=str, default='pretrained_models',
                        help='Output directory for saved models')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--seq_len', type=int, default=96,
                        help='Sequence length (number of timesteps)')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Learning rate')

    args = parser.parse_args()

    # Load data
    print(f"\nLoading {args.station} data...")
    hist_file = f'{args.data_dir}/{args.station}_historical_data.csv'
    params_file = f'{args.data_dir}/{args.station}_system_params.json'

    # Check if files exist to avoid crash
    if not os.path.exists(hist_file) or not os.path.exists(params_file):
        print(f"Error: Data files not found in {args.data_dir}")
        return

    historical = pd.read_csv(hist_file)
    with open(params_file) as f:
        params = json.load(f)

    rated_power = params['rated_power_mw']
    print(f"Rated power: {rated_power} MW")
    print(f"Historical data: {len(historical)} records")

    # Prepare features
    historical = prepare_features(historical)

    if args.station == 'solar':
        base_features = ['irradiance', 'temperature', 'humidity', 'pressure']
    else:
        base_features = ['wind_speed', 'temperature', 'humidity', 'pressure']

    time_features = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month', 'day_of_week']
    features = base_features + time_features

    # Normalize features
    feature_means = historical[features].mean()
    feature_stds = historical[features].std()
    historical[features] = (historical[features] - feature_means) / (feature_stds + 1e-8)

    # Normalize target
    power_mean = historical['power'].mean()
    power_std = historical['power'].std()
    historical['power_normalized'] = (historical['power'] - power_mean) / (power_std + 1e-8)

    # Create dataset
    print(f"\nCreating dataset with sequence length {args.seq_len}...")
    dataset = TimeSeriesDataset(historical, features, 'power_normalized', seq_len=args.seq_len)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    print(f"Training samples: {len(dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Create models
    print(f"\nInitializing models on {device}...")
    input_size = len(features)
    generator = LSTMGenerator(input_size, hidden_size=128, num_layers=3, dropout=0.3).to(device)
    discriminator = Discriminator(input_size).to(device)

    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    # Train
    print(f"\nTraining for {args.epochs} epochs...")
    generator, discriminator = train_gan(
        generator, discriminator, train_loader,
        epochs=args.epochs, lr=args.lr
    )

    # Save models
    os.makedirs(args.output_dir, exist_ok=True)

    model_path = f'{args.output_dir}/{args.station}_gan_lstm.pth'
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'feature_means': feature_means.to_dict(),
        'feature_stds': feature_stds.to_dict(),
        'power_mean': power_mean,
        'power_std': power_std,
        'rated_power': rated_power,
        'features': features,
        'base_features': base_features,
        'time_features': time_features,
        'seq_len': args.seq_len,
        'input_size': input_size
    }, model_path)

    print(f"\nModel saved to {model_path}")
    print(f"File size: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")

    # Save metadata
    metadata = {
        'station_type': args.station,
        'rated_power_mw': rated_power,
        'training_samples': len(dataset),
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'seq_len': args.seq_len,
        'learning_rate': args.lr,
        'features': features,
        'base_features': base_features,
        'time_features': time_features,
        'device': str(device),
        'model_architecture': {
            'generator': 'LSTM (3 layers, 128->64->32 hidden units)',
            'discriminator': '4-layer MLP (128->64->32->1)'
        }
    }

    metadata_path = f'{args.output_dir}/{args.station}_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to {metadata_path}")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()