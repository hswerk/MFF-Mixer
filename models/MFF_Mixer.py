import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize
import math
from layers.TrendAwareAttention import TrendAwareAttention
from layers.gatefusion import GateFusion


class FrequencyDecomp(nn.Module):

    def __init__(self, configs):
        super(FrequencyDecomp, self).__init__()
        self.configs = configs

    def forward(self, level_list):

        level_list_reverse = level_list.copy()
        level_list_reverse.reverse()
        out_low = level_list_reverse[0]
        out_high = level_list_reverse[1]
        out_level_list = [out_low]
        for i in range(len(level_list_reverse) - 1):
            out_high_res = self.frequency_interpolation(out_low.transpose(1, 2),
                                                        self.configs.seq_len // (self.configs.down_sampling_window ** (
                                                                    self.configs.down_sampling_layers - i)),
                                                        self.configs.seq_len // (self.configs.down_sampling_window ** (
                                                                    self.configs.down_sampling_layers - i - 1))
                                                        ).transpose(1, 2)
            out_high_left = out_high - out_high_res
            out_low = out_high
            if i + 2 <= len(level_list_reverse) - 1:
                out_high = level_list_reverse[i + 2]
            out_level_list.append(out_high_left)
        out_level_list.reverse()
        return out_level_list

    def frequency_interpolation(self, x, seq_len, target_len):
        x_fft = torch.fft.rfft(x, dim=2)
        out_fft = torch.zeros([x_fft.size(0), x_fft.size(1), target_len // 2 + 1], dtype=x_fft.dtype).to(x_fft.device)
        out_fft[:, :, :seq_len // 2 + 1] = x_fft
        out = torch.fft.irfft(out_fft, dim=2)
        out = out * self.configs.len_ratio
        return out


class FrequencyMixing(nn.Module):

    def __init__(self, configs):
        super(FrequencyMixing, self).__init__()
        self.configs = configs

    def forward(self, level_list):
        level_list_reverse = level_list.copy()
        level_list_reverse.reverse()
        out_low = level_list_reverse[0]
        out_high = level_list_reverse[1]
        out_level_list = [out_low]
        for i in range(len(level_list_reverse) - 1):
            out_high_res = self.frequency_interpolation(out_low.transpose(1, 2),
                                                        self.configs.seq_len // (self.configs.down_sampling_window ** (
                                                                    self.configs.down_sampling_layers - i)),
                                                        self.configs.seq_len // (self.configs.down_sampling_window ** (
                                                                    self.configs.down_sampling_layers - i - 1))
                                                        ).transpose(1, 2)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(level_list_reverse) - 1:
                out_high = level_list_reverse[i + 2]
            out_level_list.append(out_low)
        out_level_list.reverse()
        return out_level_list

    def frequency_interpolation(self, x, seq_len, target_len):
        x_fft = torch.fft.rfft(x, dim=2)
        out_fft = torch.zeros([x_fft.size(0), x_fft.size(1), target_len // 2 + 1], dtype=x_fft.dtype).to(x_fft.device)
        out_fft[:, :, :seq_len // 2 + 1] = x_fft
        out = torch.fft.irfft(out_fft, dim=2)
        out = out * self.configs.len_ratio
        return out

class Trans_CNN(nn.Module):
    def __init__(self, d_model, seq_len, order , configs):
        super().__init__()

        self.conv = BasicConv(d_model, d_model, kernel_size=3, degree=order, groups=d_model, dropout=configs.dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.att = TrendAwareAttention(configs.n_heads,d_model,3)
        self.c_in = configs.enc_in
        self.linear = nn.Sequential(
            nn.Linear(d_model, 2*d_model),
            nn.GELU(),
            nn.Linear(2*d_model, d_model)
        )
        self.gatedFusion = GateFusion(d_model)
        self.flatten = nn.Flatten(start_dim=-2)

    def forward(self, x):
        x_conv = self.conv(x)

        x_tmp = x.unsqueeze(1)
        x_att = self.att(x_tmp)
        x_att = x_tmp + self.dropout(x_att)
        x_att = self.norm(x_att)
        x_tmp = x_att
        x_att = self.linear(x_att)
        x_att = x_tmp + self.dropout(x_att)
        x_att = self.norm(x_att)
        x_att = x_att.squeeze(1)

        outfinal = self.gatedFusion(x_att,x_conv)

        return outfinal

class BasicConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, degree, stride=1, padding=0, dilation=1, groups=1, act=False, bn=False,
                 bias=False, dropout=0.1):
        super(BasicConv, self).__init__()
        self.out_channels = c_out
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.LayerNorm(c_out) if bn else None  
        self.act = nn.GELU() if act else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.bn is not None:
            x = self.bn(x.transpose(-1, -2)).transpose(-1, -2)  
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)
        if self.act is not None:
            x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x

class HighLow_Mixing(nn.Module):

    def __init__(self, configs):
        super(HighLow_Mixing, self).__init__()

        self.down_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),

                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, list):

        out_high = list[0]
        out_low = list[1]
        out_list = [out_high.permute(0, 2, 1)]

        for i in range(len(list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(list) - 1:
                out_low = list[i + 2]
            out_list.append(out_high.permute(0, 2, 1))

        return out_list


class LowHigh_Mixing(nn.Module):

    def __init__(self, configs):
        super(LowHigh_Mixing, self).__init__()

        self.up_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ])

    def forward(self, list):

        list_reverse = list.copy()
        list_reverse.reverse()
        out_low = list_reverse[0]
        out_high = list_reverse[1]
        out_list = [out_low.permute(0, 2, 1)]

        for i in range(len(list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(list_reverse) - 1:
                out_high = list_reverse[i + 2]
            out_list.append(out_low.permute(0, 2, 1))

        out_list.reverse()
        return out_list


class TimeMixing(nn.Module):
    def __init__(self, configs):
        super(TimeMixing, self).__init__()
        
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window

        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.channel_independence = configs.channel_independence
        self.decompsition = series_decomp(configs.moving_avg)

        if configs.channel_independence == 0:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
                nn.GELU(),
                nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
            )

        self.mixing_high_to_low = HighLow_Mixing(configs)

        self.mixing_low_to_high = LowHigh_Mixing(configs)

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
            nn.GELU(),
            nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
        )

        self.GateFusion = GateFusion(configs.d_model)

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        high_to_low_list = []
        low_to_high_list = []
        for x in x_list:
            if self.channel_independence == 0:
                x1 = self.cross_layer(x)
                x2 = self.cross_layer(x)
            else:
                x1, x2 = x, x
            high_to_low_list.append(x1.permute(0, 2, 1))
            low_to_high_list.append(x2.permute(0, 2, 1))

        out_high_to_low_list = self.mixing_high_to_low(high_to_low_list)
        out_low_to_high_list = self.mixing_low_to_high(low_to_high_list)

        out_list = []
        for ori, out_high, out_low, length in zip(x_list, out_high_to_low_list, out_low_to_high_list,
                                                      length_list):

            out = out_high + out_low
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.res_blocks = nn.ModuleList([FrequencyDecomp(configs)
                                         for _ in range(configs.e_layers)])
        self.add_blocks = nn.ModuleList([FrequencyMixing(configs)
                                         for _ in range(configs.e_layers)])
        self.TimeMixing = nn.ModuleList([TimeMixing(configs)
                                                     for _ in range(configs.e_layers)])

        self.front_blocks = torch.nn.ModuleList(
            [
                Trans_CNN(configs.d_model,
                      self.configs.seq_len // (
                                  self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i)),
                      order=i + configs.begin_order , configs = configs)
                for i in range(configs.down_sampling_layers)
            ])

        self.front_block = Trans_CNN(configs.d_model,
                                 self.configs.seq_len // (
                                         self.configs.down_sampling_window ** (self.configs.down_sampling_layers)),
                                 order=configs.begin_order, configs=configs)

        self.preprocess = series_decomp(configs.moving_avg)
        self.enc_in = configs.enc_in
        self.use_future_temporal_feature = configs.use_future_temporal_feature

        self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq,
                                                  configs.dropout)
        self.layer = configs.e_layers
        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(self.configs.enc_in, affine=True, non_norm=True if configs.use_norm == 0 else False)
                for i in range(configs.down_sampling_layers + 1)
            ]
        )
        self.projection_layer = nn.Linear(
            configs.d_model, 1, bias=True)
        self.predict_layer = nn.Linear(
            configs.seq_len,
            configs.pred_len,
        )

        self.predict_layers = torch.nn.ModuleList(
            [
                torch.nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** i),
                    configs.pred_len,
                )
                for i in range(configs.down_sampling_layers + 1)
            ]
        )

    def forecast(self, x_enc):
        x_enc = self.__multi_level_process_inputs(x_enc)
        x_list = []
        for i, x in zip(range(len(x_enc)), x_enc, ):
            B, T, N = x.size()
            x = self.normalize_layers[i](x, 'norm')
            x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
            x_list.append(x)


        enc_out_list = []
        for i, x in zip(range(len(x_list)), x_list):
            enc_out = self.enc_embedding(x, None)  
            enc_out_list.append(enc_out)

        for i in range(self.layer):
            for j in range(self.configs.down_sampling_layers):
                enc_out_list[j] = self.front_blocks[j](enc_out_list[j])
            enc_out_list = self.res_blocks[i](enc_out_list)
            enc_out_list = self.TimeMixing[i](enc_out_list)
            enc_out_list = self.add_blocks[i](enc_out_list)

        dec_out = enc_out_list[0]

        dec_out = self.predict_layer(dec_out.permute(0, 2, 1)).permute(0, 2, 1)

        dec_out = self.projection_layer(dec_out).reshape(B, self.configs.c_out, self.pred_len).permute(0, 2, 1).contiguous()
        dec_out = self.normalize_layers[0](dec_out, 'denorm')
        return dec_out

    def __multi_level_process_inputs(self, x_enc):
        if self.configs.down_sampling_method == 'max':
            down_pool = torch.nn.MaxPool1d(self.configs.down_sampling_window, return_indices=False)
        elif self.configs.down_sampling_method == 'avg':
            down_pool = torch.nn.AvgPool1d(self.configs.down_sampling_window)
        elif self.configs.down_sampling_method == 'conv':
            padding = 1 if torch.__version__ >= '1.5.0' else 2
            down_pool = nn.Conv1d(in_channels=self.configs.enc_in, out_channels=self.configs.enc_in,
                                  kernel_size=3, padding=padding,
                                  stride=self.configs.down_sampling_window,
                                  padding_mode='circular',
                                  bias=False).to(x_enc.device)
        else:
            return x_enc

        x_enc = x_enc.permute(0, 2, 1)
        x_enc_ori = x_enc
        x_enc_sampling_list = []
        x_enc_sampling_list.append(x_enc.permute(0, 2, 1))
        for i in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling
        x_enc = x_enc_sampling_list
        return x_enc

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out
        else:
            raise ValueError('Other tasks implemented yet')


