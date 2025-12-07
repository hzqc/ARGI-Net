import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, padding=1,
                               stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, padding=1, stride=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        out =self.dropout(x)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, stride=stride,
                               bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.conv3 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel * self.expansion, kernel_size=1,
                               stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channel * self.expansion)
        self.relu = nn.ReLU()
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, blocks_num, num_classes=1000, include_top=True):
        super().__init__()
        self.include_top = include_top
        self.in_channel = 64
        self.conv1 = nn.Conv2d(1, self.in_channel, kernel_size=7, stride=2, bias=False, padding=3)
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU()

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, blocks_num[0])
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2)
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)

        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion)
            )
        layers = []

        layers.append(block(
            self.in_channel,
            channel,
            downsample=downsample,
            stride=stride
        ))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):
            layers.append(block(self.in_channel, channel))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        #(batch_size, 512, 7, 7)
        if self.include_top:
            x = self.avgpool(x)#(batch_size, 512, 1, 1)
            x = torch.flatten(x, 1)#(batch_size, 512)
            x = self.fc(x)#(batch_size, 1000)

        return x


def resnet18(num_classes=1000, include_top=True, pretrained=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, include_top=include_top)


def resnet34(num_classes=1000, include_top=True, pretrained=False):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=1000, include_top=True, pretrained=False):
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)

#num_classes
def resnet101(num_classes=1000, include_top=True, pretrained=False):
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)

class ARGINet(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers,num_classes, tsk_rule_num=15,include_top=True):
        super(ARGINet, self).__init__()
        self.lstm=nn.LSTM(input_size=input_size,hidden_size=hidden_size,num_layers=num_layers,batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(input_size + hidden_size, input_size),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.LayerNorm(input_size)
        )
        self.resnet=resnet101(include_top=include_top)
        self.flatten = nn.Flatten()
        self.feature_dim = 1000

        self.tsk = TSKLayer(input_dim=self.feature_dim, rule_num=tsk_rule_num, output_dim=num_classes)

    def forward(self,x):
        if x.dim() == 4:
            x.squeeze_()

        lstm_out, _ = self.lstm(x)  # [batch, 30, lstm_hidden_size]
        global_feat = lstm_out[:, -1, :]  # [batch, lstm_hidden_size]

        last_step = x[:, -1, :]  # [batch, input_size]

        x = torch.cat([last_step, global_feat], dim=-1)  # [batch, input_size+lstm_hidden_size]
        x = self.fusion(x)

        batch_size = x.size(0)
        x = x.view(batch_size, 14,16)

        # padding
        padded = torch.zeros(batch_size, 16, 18, device=x.device)
        padded[:, 1:-1, 1:-1] = x

        # [0,1]
        padded = (padded - padded.min()) / (padded.max() - padded.min()+1e-8) * 255
        x = padded.unsqueeze(1)
        x = self.resnet(x)
        feat = self.flatten(x)  # [B, 1000]

        out = self.tsk(feat)

        return out


class CTRPMLayer(nn.Module):

    def __init__(self, input_dim, rule_num):
        super().__init__()
        self.rule_num = rule_num
        self.input_dim = input_dim

        self.rho   = nn.Parameter(torch.rand(rule_num, 1))      # (R,1)
        self.alpha = nn.Parameter(torch.ones(rule_num, 1) * 2.) # >1
        self.beta  = nn.Parameter(torch.zeros(rule_num, 1))     # ≥0


        idx = torch.arange(input_dim).float()
        x = (idx % 40) / 40.        # 0~1
        y = (idx // 40) / 25.       # 0~1
        cx, cy = 0.5, 0.5
        dx = (x - cx) / 0.5
        dy = (y - cy) / 0.5
        d = torch.sqrt(dx ** 2 + dy ** 2)          # (D,)
        self.register_buffer('d', d.unsqueeze(0))  # (1,D)

    def forward(self, x):

        B, D = x.shape
        d = self.d  # (1,D)

        rho   = torch.sigmoid(self.rho)           # (R,1)   -> (0,1)
        alpha = 1 + F.softplus(self.alpha)        # (R,1)   > 1
        beta  = F.softplus(self.beta)             # (R,1)   >=0

        inner = torch.clamp(1 - (d / (rho + 1e-6)) ** 2, min=0)  # (R,D)
        power = inner ** alpha
        exp_decay = torch.exp(-beta * d)                         # (R,D)
        mu = power * exp_decay                                   # (R,D)

        mu = mu / (mu.max(dim=-1, keepdim=True)[0] + 1e-8)

        return x.unsqueeze(1) * mu.unsqueeze(0)   # (B,R,D)


class TSKLayer(nn.Module):

    def __init__(self, input_dim, rule_num, output_dim):
        super().__init__()
        self.rule_num = rule_num
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.mf = CTRPMLayer(input_dim, rule_num)

        self.linear = nn.Linear(rule_num * input_dim, rule_num * output_dim)

    def forward(self, x):
        B = x.size(0)

        mf = self.mf(x)

        firing_strength = mf.mean(dim=-1)        # [B,R]
        norm_fs = firing_strength / (firing_strength.sum(1, keepdim=True) + 1e-8)

        x_repeat = x.unsqueeze(1).repeat(1, self.rule_num, 1)  # [B,R,D]
        rule_inputs = (x_repeat * norm_fs.unsqueeze(-1)).view(B, -1)

        output = self.linear(rule_inputs).view(B, self.rule_num, self.output_dim)
        final_output = (output * norm_fs.unsqueeze(-1)).sum(dim=1)  # [B,output_dim]
        return final_output