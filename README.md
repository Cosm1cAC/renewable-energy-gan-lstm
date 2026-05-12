# Renewable Energy GAN+LSTM Models

Pretrained GAN+LSTM models for solar and wind power forecasting.

## Models

- `models/solar_gan_lstm.pth` - Solar power forecasting model (595 KB)
- `models/wind_gan_lstm.pth` - Wind power forecasting model (595 KB)
- `models/solar_metadata.json` - Solar model metadata
- `models/wind_metadata.json` - Wind model metadata

## Model Architecture

- **Generator**: 3-layer LSTM (128→64→32 hidden units)
- **Discriminator**: 4-layer MLP (128→64→32→1)
- **Training**: 100 epochs, batch size 128, learning rate 0.0002
- **Input**: 96 timesteps of weather data + time features
- **Output**: Power prediction (MW)

## Usage

```python
import torch
from inference_gan_lstm import load_model, predict

# Load model
generator, checkpoint = load_model('solar')

# Make predictions
predictions = predict(generator, historical_data, weather_forecast, checkpoint)
```

## Training

See `train_gan_lstm.py` for training script.

## Performance
- Solar MAPE: ~15-25%
- Wind MAPE: ~20-30%

## License

MIT
