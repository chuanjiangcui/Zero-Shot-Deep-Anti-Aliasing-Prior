import torch
from torch import nn

from .model.decoder_conv import convdecoder
from .model.decoder_skip import skipdecoder
from .model.blurpool import BlurPool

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
        z_multiplier=1,
        reg_noise_std=3e-1,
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


class EMAHelper:
    def __init__(self, decay=0.999):
        """
        decay 가까울수록 (예: 0.999, 0.9995) 오래된 평균을 더 많이 유지.
        """
        self.decay = decay
        self.buffer = None  # EMA 이미지 저장될 곳

    @torch.no_grad()
    def update(self, new_value):
        """
        new_value: model() output (detach된 tensor, shape [B,C,H,W] 혹은 [H,W])
        """
        if self.buffer is None:
            # 첫 호출이면 그냥 카피
            self.buffer = new_value.detach().clone()
        else:
            d = self.decay
            self.buffer.mul_(d).add_((1.0 - d) * new_value.detach())

    def get(self):
        return self.buffer

