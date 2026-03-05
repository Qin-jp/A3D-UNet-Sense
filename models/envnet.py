import torch
import torch.nn as nn
from .modules import *

__all__ = ["create_model", "EnvNet3D"]

def create_model(cfg='config.yaml'):
    import yaml, os
    if isinstance(cfg, str) and os.path.exists(cfg):
        with open(cfg, 'r') as f:
            cfg = yaml.safe_load(f)
    return EnvNet3D(hidden_width=cfg['hidden_width'], padding_mode=cfg['padding_mode'], factorization=cfg['factorization'])


class EnvNet3D(nn.Module):
    def __init__(self, hidden_width=5, padding_mode='circular', factorization=False, factorization_num=3, anchor_num=1, use_pointcloud_pred=False, enable_amp_pred=False, enable_phase_head=False):
        super().__init__()
        # Backbone
        self.multiconv1 = MultiConv3d(2, hidden_width, 3, 7, 9, padding_mode, True, factorization=factorization, factorization_num=factorization_num)
        self.conv1 = ConvBN3d(hidden_width, hidden_width*2, 3, 2, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.multiconv2 = MultiConv3d(hidden_width*2, hidden_width*2, 3, 5, 7, padding_mode, True, factorization=factorization, factorization_num=factorization_num)
        self.conv2 = ConvBN3d(hidden_width*2, hidden_width*4, 3, 2, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.multiconv3 = MultiConv3d(hidden_width*4, hidden_width*4, 3, 3, 5, padding_mode, True, factorization=factorization, factorization_num=factorization_num)
        self.conv3 = ConvBN3d(hidden_width*4, hidden_width*2, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)

        # Neck
        self.upcatconv1 = UpCatConv3d(hidden_width*2, hidden_width, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.upcatconv2 = UpCatConv3d(hidden_width, hidden_width, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.downcatconv1 = DownCatConv3d(hidden_width, hidden_width*2, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.downcatconv2 = DownCatConv3d(hidden_width*2, hidden_width*4, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)

        # -------- Head Separation --------
        # Pos/Obj：4*anchor
        pos_out_channels = 4 * anchor_num

        # Amp/Phase(sin&cos)：3 channels
        amp_out_channels = 1 if enable_amp_pred else 0
        phase_out_channels = 1 if enable_phase_head else 0
        # Position heads
        self.head1 = HeadConv3d(hidden_width, pos_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.head2 = HeadConv3d(hidden_width*2, pos_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
        self.head3 = HeadConv3d(hidden_width*4, pos_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)

        # Amplitude heads (independent)
        if enable_amp_pred:
            if enable_phase_head:
                self.head1_amp = HeadConv3d(hidden_width, amp_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head2_amp = HeadConv3d(hidden_width*2, amp_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head3_amp = HeadConv3d(hidden_width*4, amp_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head1_phase = ResPhaseHead(hidden_width, phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head2_phase = ResPhaseHead(hidden_width*2, phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head3_phase = ResPhaseHead(hidden_width*4, phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
            else:
                self.head1_amp = HeadConv3d(hidden_width, amp_out_channels + phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head2_amp = HeadConv3d(hidden_width*2, amp_out_channels + phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)
                self.head3_amp = HeadConv3d(hidden_width*4, amp_out_channels + phase_out_channels, 3, 1, padding_mode, factorization=factorization, factorization_num=factorization_num)


        self.enable_amp_pred = enable_amp_pred
        self.enable_phase_head = enable_phase_head


    def forward(self, x):
        # x: (B, C, D, H, W)
        x1 = self.multiconv1(x)
        x2 = self.multiconv2(self.conv1(x1))
        x3 = self.multiconv3(self.conv2(x2))

        x3_2 = self.conv3(x3)
        x2_2 = self.upcatconv1(x3_2, x2)
        x1_2 = self.upcatconv2(x2_2, x1)

        x1_3 = x1_2
        x2_3 = self.downcatconv1(x1_3, x2_2)
        x3_3 = self.downcatconv2(x2_3, x3_2)

        # ----- Separate Heads -----
        pos1 = self.head1(x1_3)
        pos2 = self.head2(x2_3)
        pos3 = self.head3(x3_3)

        if self.enable_amp_pred:
            amp1 = self.head1_amp(x1_3)
            amp2 = self.head2_amp(x2_3)
            amp3 = self.head3_amp(x3_3)
            if self.enable_phase_head:
                phase1 = self.head1_phase(x1_3)
                phase2 = self.head2_phase(x2_3)
                phase3 = self.head3_phase(x3_3)
                amp1 = torch.cat([amp1,phase1], dim=1)
                amp2 = torch.cat([amp2,phase2], dim=1)
                amp3 = torch.cat([amp3,phase3], dim=1)

            # concat → interface unchanged
            out1 = torch.cat([pos1, amp1], dim=1)
            out2 = torch.cat([pos2, amp2], dim=1)
            out3 = torch.cat([pos3, amp3], dim=1)
        else:
            out1, out2, out3 = pos1, pos2, pos3

        return [out1, out2, out3]

