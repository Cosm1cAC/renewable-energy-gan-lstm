"""
GAN+LSTM Inference Script for Renewable Energy Forecasting
This script loads pretrained GAN+LSTM models and makes predictions.
Models are automatically downloaded from GitHub if not found locally.

Usage:
    python inference_gan_lstm.py
"""

import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import urllib.request

# Model architecture (must match training script)


class LSTMGenerator(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.3):
        super(LSTMGenerator, self).__init__()
        self.lstm1 = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
            dropout=dropout)
        self.lstm2 = nn.LSTM(
            hidden_size,
            hidden_size // 2,
            batch_first=True,
            dropout=dropout)
        self.lstm3 = nn.LSTM(
            hidden_size // 2,
            hidden_size // 4,
            batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size // 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        out, _ = self.lstm3(out)
        out = self.fc(out[:, -1, :])
        return out


def download_model(station_type, model_dir='pretrained_models'):
    """Download pretrained model from GitHub"""
    os.makedirs(model_dir, exist_ok=True)

    # TODO: Replace with actual GitHub URL after upload
    base_url = 'https://github.com/YOUR_USERNAME/renewable-energy-gan-lstm/releases/download/v1.0'
    model_file = f'{station_type}_gan_lstm.pth'
    model_path = f'{model_dir}/{model_file}'

    if os.path.exists(model_path):
        print(f"Model already exists: {model_path}")
        return model_path

    print(f"Downloading {station_type} model from GitHub...")
    url = f'{base_url}/{model_file}'

    try:
        urllib.request.urlretrieve(url, model_path)
        print(f"Downloaded to {model_path}")
        return model_path
    except Exception as e:
        print(f"Error downloading model: {e}")
        print("Please train the model first using train_gan_lstm.py")
        return None


def load_model(station_type, model_dir='pretrained_models'):
    """Load pretrained GAN+LSTM model"""
    model_path = f'{model_dir}/{station_type}_gan_lstm.pth'

    if not os.path.exists(model_path):
        model_path = download_model(station_type, model_dir)
        if model_path is None:
            raise FileNotFoundError(
                f"Model not found: {station_type}_gan_lstm.pth")

    checkpoint = torch.load(model_path, map_location='cpu')

    # Create model
    input_size = checkpoint['input_size']
    generator = LSTMGenerator(
        input_size,
        hidden_size=128,
        num_layers=3,
        dropout=0.3)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()

    return generator, checkpoint


def prepare_features(df, feature_means, feature_stds, features):
    """Prepare and normalize features"""
    df = df.copy()  # Avoid modifying original dataframe
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['month'] = df['timestamp'].dt.month
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    # Normalize
    for feat in features:
        if feat in df.columns:
            df[feat] = (df[feat] - feature_means[feat]) / (feature_stds[feat] + 1e-8)

    return df


def predict(generator, historical, weather_forecast, checkpoint):
    """Make predictions using trained model"""
    features = checkpoint['features']
    seq_len = checkpoint['seq_len']
    power_mean = checkpoint['power_mean']
    power_std = checkpoint['power_std']
    rated_power = checkpoint['rated_power']

    # Prepare features
    feature_means = checkpoint['feature_means']
    feature_stds = checkpoint['feature_stds']

    historical = prepare_features(
        historical,
        feature_means,
        feature_stds,
        features)
    weather_forecast = prepare_features(
        weather_forecast, 
        feature_means, 
        feature_stds, 
        features)

    # Normalize historical power
    historical['power_normalized'] = (
        historical['power'] - power_mean) / (power_std + 1e-8)

    # Generate predictions
    predictions = []
    # Take the last window from historical data as initial context
    context = historical[features].tail(seq_len).copy()

    with torch.no_grad():
        for i in range(len(weather_forecast)):
            # Prepare sequence
            X_seq = torch.FloatTensor(context[features].values).unsqueeze(0)

            # Predict normalized power
            pred_normalized = generator(X_seq).item()

            # Denormalize
            pred = pred_normalized * power_std + power_mean
            pred = np.clip(pred, 0, rated_power)
            predictions.append(pred)

            # Update context for autoregressive forecasting
            # Use current weather forecast data for the next step
            new_row = weather_forecast[features].iloc[i:i+1].copy()
            context = pd.concat([context.iloc[1:], new_row], ignore_index=True)

    return np.array(predictions)


def main():
    # Detect environment
    if os.path.exists('/root/data'):
        data_dir = '/root/data'
        output_dir = '/root/output'
    else:
        data_dir = 'environment/data'
        output_dir = 'environment/data'

    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")

    # Process each station
    station_configs = []
    if os.path.exists(f'{data_dir}/solar_system_params.json'):
        station_configs.append({
            'type': 'solar',
            'params_file': 'solar_system_params.json',
            'hist_file': 'solar_historical_data.csv',
            'forecast_file': 'solar_weather_forecast.csv',
            'output_file': 'solar_power_forecast.csv'
        })
    if os.path.exists(f'{data_dir}/wind_system_params.json'):
        station_configs.append({
            'type': 'wind',
            'params_file': 'wind_system_params.json',
            'hist_file': 'wind_historical_data.csv',
            'forecast_file': 'wind_weather_forecast.csv',
            'output_file': 'wind_power_forecast.csv'
        })

    for config in station_configs:
        station_type = config['type']
        print(f"\n{'=' * 60}")
        print(f"Processing {station_type.upper()} station")
        print(f"{'=' * 60}")

        # Load model
        print("Loading pretrained GAN+LSTM model...")
        try:
            generator, checkpoint = load_model(station_type)
            print(f"Model loaded successfully")
        except Exception as e:
            print(f"Failed to load {station_type} model: {e}")
            continue

        # Load data
        hist_path = f'{data_dir}/{config["hist_file"]}'
        forecast_path = f'{data_dir}/{config["forecast_file"]}'
        
        if not os.path.exists(hist_path) or not os.path.exists(forecast_path):
            print(f"Skipping: Data files missing for {station_type}")
            continue
            
        historical = pd.read_csv(hist_path)
        weather_forecast = pd.read_csv(forecast_path)

        # Make predictions
        print("Generating predictions...")
        forecast = predict(generator, historical, weather_forecast, checkpoint)

        rated_power = checkpoint['rated_power']

        # Save results
        output_df = pd.DataFrame({
            'timestamp': pd.to_datetime(weather_forecast['timestamp']).dt.strftime('%Y-%m-%dT%H:%M:%S'),
            'power_mw': forecast,
            'confidence_lower': np.clip(forecast * 0.8, 0, rated_power),
            'confidence_upper': np.clip(forecast * 1.2, 0, rated_power)
        })

        os.makedirs(output_dir, exist_ok=True)
        output_df.to_csv(f'{output_dir}/{config["output_file"]}', index=False)
        print(f"Saved predictions to {config['output_file']}")

    print(f"\n{'=' * 60}")
    print("ALL FORECASTS COMPLETED")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()