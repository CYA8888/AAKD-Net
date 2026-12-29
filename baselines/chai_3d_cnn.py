from __future__ import annotations

"""19-layer Chai 3-D reconstruction network.

The decoder repeats voxels and concatenates skip features. The layer
specification defines a network with 27,235,489 trainable parameters.
"""

LAYER_LEDGER = (
    (1, 16, 5),
    (16, 16, 5),
    (16, 32, 5),
    (32, 32, 5),
    (32, 64, 5),
    (64, 64, 5),
    (64, 128, 5),
    (128, 128, 5),
    (128, 256, 5),
    (256, 256, 5),
    (384, 128, 5),
    (128, 128, 5),
    (192, 64, 5),
    (64, 64, 5),
    (96, 32, 5),
    (32, 32, 5),
    (48, 16, 5),
    (16, 16, 5),
    (16, 1, 1),
)


def ledger_parameter_count() -> int:
    return sum(out_ch * in_ch * kernel**3 + out_ch for in_ch, out_ch, kernel in LAYER_LEDGER)


EXPECTED_TRAINABLE_PARAMETERS = 27_235_489


try:
    import torch
    from torch import nn
except ImportError:  # The CPU identity gate still works without torch.
    torch = None
    nn = None


if nn is not None:
    class Chai3DReconstructionNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            channels = LAYER_LEDGER
            self.convs = nn.ModuleList(
                nn.Conv3d(i, o, k, padding=k // 2, bias=True) for i, o, k in channels
            )
            self.pool = nn.MaxPool3d(2)
            self.act = nn.ReLU(inplace=True)

        @staticmethod
        def _up(x):
            return x.repeat_interleave(2, 2).repeat_interleave(2, 3).repeat_interleave(2, 4)

        def forward(self, x):
            c = self.convs
            e1 = self.act(c[1](self.act(c[0](x))))
            e2 = self.act(c[3](self.act(c[2](self.pool(e1)))))
            e3 = self.act(c[5](self.act(c[4](self.pool(e2)))))
            e4 = self.act(c[7](self.act(c[6](self.pool(e3)))))
            z = self.act(c[9](self.act(c[8](self.pool(e4)))))
            z = self.act(c[11](self.act(c[10](torch.cat((self._up(z), e4), 1)))))
            z = self.act(c[13](self.act(c[12](torch.cat((self._up(z), e3), 1)))))
            z = self.act(c[15](self.act(c[14](torch.cat((self._up(z), e2), 1)))))
            z = self.act(c[17](self.act(c[16](torch.cat((self._up(z), e1), 1)))))
            return c[18](z)


def runtime_parameter_count() -> int | None:
    if nn is None:
        return None
    model = Chai3DReconstructionNetwork()
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


assert len(LAYER_LEDGER) == 19
assert ledger_parameter_count() == EXPECTED_TRAINABLE_PARAMETERS
