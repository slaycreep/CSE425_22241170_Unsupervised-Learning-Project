"""
Convolutional VAE for mel-spectrograms and hybrid features
"""
import torch
import torch.nn as nn

class ConvEncoder(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.relu = nn.ReLU()
        self.flatten_size = None
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return x
    
    def get_flatten_size(self, input_shape):
        with torch.no_grad():
            x = torch.zeros(1, *input_shape)
            out = self.forward(x)
            return out.view(1, -1).shape[1]

class ConvDecoder(nn.Module):
    def __init__(self, latent_dim=32, output_channels=1, flatten_size=None):
        super().__init__()
        self.latent_dim = latent_dim
        self.flatten_size = flatten_size
        
        # Reshape to (128, h, w)
        self.fc = nn.Linear(latent_dim, flatten_size)
        
        self.deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, z):
        x = self.fc(z)
        # Reshape to (batch, 128, h, w)
        x = x.view(-1, 128, 16, 16)  # Adjust dimensions based on input
        x = self.relu(self.deconv1(x))
        x = self.relu(self.deconv2(x))
        x = self.sigmoid(self.deconv3(x))
        return x

class ConvVAE(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32, input_shape=(1, 128, 256)):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        
        self.encoder = ConvEncoder(input_channels, latent_dim)
        
        # Calculate flatten size
        flatten_size = self.encoder.get_flatten_size(input_shape)
        
        self.mu = nn.Linear(flatten_size, latent_dim)
        self.logvar = nn.Linear(flatten_size, latent_dim)
        
        self.decoder = ConvDecoder(latent_dim, input_channels, flatten_size)
        
    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

class HybridVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z
