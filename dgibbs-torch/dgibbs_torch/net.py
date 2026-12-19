import torch
from torch import nn

from .external import BlurPool, convdecoder, skipdecoder


class UpsampleBlur(nn.Module):
    def __init__(self, size, mode, num_channels, blur_size):
        self.upsample = nn.Upsample(
            size=[s + max(blur_size - 1, 0) for s in size], mode=mode
        )
        self.blur = (
            BlurPool(num_channels, filt_size=blur_size, stride=1, disable_pad=True)
            if blur_size
            else nn.Sequential()
        )

    def forward(self, x):
        x = self.upsample(x)
        x = self.blur(x)
        return x


class DeepImage(nn.Module):
    def __init__(
        self,
        out_size=(256, 256),
        in_size=(16, 16),
        num_layers=6,
        num_channels=64,
        blur_size=1,
        net_type="CD",
        complex_valued=False,
        z_multiplier=0.1,
        reg_noise_std=0,
        denorm_mean=0,
        denorm_std=1,
        extra_net_kwargs=dict(),
    ):
        super().__init__()
        assert net_type in ["CD", "DD"]
        net_fn = convdecoder if net_type == "CD" else skipdecoder
        self.net = net_fn(
            out_size=out_size,
            in_size=in_size,
            num_layers=num_layers,
            num_channels=num_channels,
            blur_size=blur_size,
            num_output_channels=2 if complex_valued else 1,
            **extra_net_kwargs
        )
        self.register_buffer("z", z_multiplier * torch.rand(1, num_channels, *in_size))
        self.complex_valued = complex_valued
        self.reg_noise_std = reg_noise_std
        self.denorm_mean = denorm_mean
        self.denorm_std = denorm_std

    def forward(self):
        z = self.z
        if self.training:
            z = z + self.reg_noise_std * torch.randn_like(self.z)
        x = self.net(z).squeeze(0)
        if self.complex_valued:
            x = torch.complex(x[0], x[1])
        x = x.squeeze(0)
        x = self.denorm_std * x + self.denorm_mean
        return x
