"""LSDN model: reconstruction branch, ALFF, temporal embeddings, and DGCN.

Source attribution: the DGCN forecasting backbone follows the STIDGCN
implementation cited in the manuscript. Original computational operations
and state-dictionary parameter names are preserved in this reorganized file.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GLU(nn.Module):
    def __init__(self, features, dropout=0.1):
        super(GLU, self).__init__()
        self.conv1 = nn.Conv2d(features, features, (1, 1))
        self.conv2 = nn.Conv2d(features, features, (1, 1))
        self.conv3 = nn.Conv2d(features, features, (1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        out = x1 * torch.sigmoid(x2)
        out = self.dropout(out)
        out = self.conv3(out)
        return out


class TemporalEmbedding(nn.Module):
    def __init__(self, time, features):
        super(TemporalEmbedding, self).__init__()

        self.time = time
        self.time_day = nn.Parameter(torch.empty(time, features))
        nn.init.xavier_uniform_(self.time_day)

        self.time_week = nn.Parameter(torch.empty(7, features))
        nn.init.xavier_uniform_(self.time_week)

    def forward(self, x):
        day_emb = x[..., 1]
        time_day = self.time_day[(day_emb[:, :, :] * self.time).type(torch.LongTensor)]
        time_day = time_day.transpose(1, 2).contiguous()

        week_emb = x[..., 2]
        time_week = self.time_week[(week_emb[:, :, :]).type(torch.LongTensor)]
        time_week = time_week.transpose(1, 2).contiguous()

        tem_emb = time_day + time_week

        tem_emb = tem_emb.permute(0,3,1,2)

        return tem_emb


    
class Diffusion_GCN(nn.Module):
    def __init__(self, channels=128, diffusion_step=1, dropout=0.1):
        super().__init__()
        self.diffusion_step = diffusion_step
        self.conv = nn.Conv2d(diffusion_step * channels, channels, (1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        out = []
        for i in range(0, self.diffusion_step):
            if adj.dim() == 3:
                x = torch.einsum("bcnt,bnm->bcmt", x, adj).contiguous()
                out.append(x)
            elif adj.dim() == 2:
                x = torch.einsum("bcnt,nm->bcmt", x, adj).contiguous()
                out.append(x)
        x = torch.cat(out, dim=1)
        x = self.conv(x)
        output = self.dropout(x)
        return output

    
class Graph_Generator(nn.Module):
    def __init__(self, channels=128, num_nodes=170, diffusion_step=1, dropout=0.1):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(channels, num_nodes))
        nn.init.xavier_uniform_(self.memory)
        self.fc = nn.Linear(2,1)
        
    def forward(self, x):
        adj_dyn_1 = torch.softmax(
            F.relu(
                torch.einsum("bcnt, cm->bnm", x, self.memory).contiguous()
                / math.sqrt(x.shape[1])
            ),
            -1,
        )
        adj_dyn_2 = torch.softmax(
            F.relu(
                torch.einsum("bcn, bcm->bnm", x.sum(-1), x.sum(-1)).contiguous()
                / math.sqrt(x.shape[1])
            ),
            -1,
        )
        # adj_dyn = (adj_dyn_1 + adj_dyn_2 + adj)/2
        adj_f = torch.cat([(adj_dyn_1).unsqueeze(-1)] + [(adj_dyn_2).unsqueeze(-1)], dim=-1)
        adj_f = torch.softmax(self.fc(adj_f).squeeze(-1), -1)

        topk_values, topk_indices = torch.topk(adj_f, k=int(adj_f.shape[1]*0.8), dim=-1)
        mask = torch.zeros_like(adj_f)
        mask.scatter_(-1, topk_indices, 1)
        adj_f = adj_f * mask
        
        return adj_f


class DGCN(nn.Module):
    def __init__(self, channels=128, num_nodes=170, diffusion_step=1, dropout=0.1, emb=None):
        super().__init__()
        self.conv = nn.Conv2d(channels,channels,(1,1))
        self.generator = Graph_Generator(channels, num_nodes, diffusion_step, dropout)
        self.gcn = Diffusion_GCN(channels, diffusion_step, dropout)
        self.emb = emb

    def forward(self, x):
        skip = x
        x = self.conv(x)
        adj_dyn = self.generator(x)
        x = self.gcn(x, adj_dyn) 
        x = x*self.emb + skip
        return x


class Splitting(nn.Module):
    def __init__(self):
        super(Splitting, self).__init__()

    def even(self, x):
        return x[:, :, :, ::2]

    def odd(self, x):
        return x[:, :, :, 1::2]

    def forward(self, x):
        return (self.even(x), self.odd(x))


class IDGCN(nn.Module):
    def __init__(
        self,
        device,
        channels=64,
        diffusion_step=1,
        splitting=True,
        num_nodes=170,
        dropout=0.2, emb = None
    ):
        super(IDGCN, self).__init__()

        device = device
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.splitting = splitting
        self.split = Splitting()

        Conv1 = []
        Conv2 = []
        Conv3 = []
        Conv4 = []
        pad_l = 3
        pad_r = 3

        k1 = 5
        k2 = 3
        Conv1 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels, kernel_size=(1, k1)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels, kernel_size=(1, k2)),
            nn.Tanh(),
        ]
        Conv2 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels, kernel_size=(1, k1)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels, kernel_size=(1, k2)),
            nn.Tanh(),
        ]
        Conv4 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels, kernel_size=(1, k1)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels, kernel_size=(1, k2)),
            nn.Tanh(),
        ]
        Conv3 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels, kernel_size=(1, k1)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels, kernel_size=(1, k2)),
            nn.Tanh(),
        ]

        self.conv1 = nn.Sequential(*Conv1)
        self.conv2 = nn.Sequential(*Conv2)
        self.conv3 = nn.Sequential(*Conv3)
        self.conv4 = nn.Sequential(*Conv4)

        self.dgcn = DGCN(channels, num_nodes, diffusion_step, dropout, emb)

    def forward(self, x):
        if self.splitting:
            (x_even, x_odd) = self.split(x)
        else:
            (x_even, x_odd) = x

  
        x1 = self.conv1(x_even)
        x1 = self.dgcn(x1)
        d = x_odd.mul(torch.tanh(x1))

        x2 = self.conv2(x_odd)
        x2 = self.dgcn(x2)
        c = x_even.mul(torch.tanh(x2))

        x3 = self.conv3(c)
        x3 = self.dgcn(x3)
        x_odd_update = d + x3

        x4 = self.conv4(d)
        x4 = self.dgcn(x4)
        x_even_update = c + x4

        return (x_even_update, x_odd_update)


class DGCNTree(nn.Module):
    def __init__(
        self, device, channels=64, diffusion_step=1, num_nodes=170, dropout=0.1
    ):
        super().__init__()

        self.memory1 = nn.Parameter(torch.randn(channels, num_nodes, 6))
        self.memory2 = nn.Parameter(torch.randn(channels, num_nodes, 3))
        self.memory3 = nn.Parameter(torch.randn(channels, num_nodes, 3))

        self.IDGCN1 = IDGCN(
            device=device,
            splitting=True,
            channels=channels,
            diffusion_step=diffusion_step,
            num_nodes=num_nodes,
            dropout=dropout,emb=self.memory1
        )
        self.IDGCN2 = IDGCN(
            device=device,
            splitting=True,
            channels=channels,
            diffusion_step=diffusion_step,
            num_nodes=num_nodes,
            dropout=dropout,emb=self.memory2
        )
        self.IDGCN3 = IDGCN(
            device=device,
            splitting=True,
            channels=channels,
            diffusion_step=diffusion_step,
            num_nodes=num_nodes,
            dropout=dropout,emb=self.memory2
        )

    def concat(self, even, odd):
        even = even.permute(3, 1, 2, 0)
        odd = odd.permute(3, 1, 2, 0)
        len = even.shape[0]
        _ = []
        for i in range(len):
            _.append(even[i].unsqueeze(0))
            _.append(odd[i].unsqueeze(0))
        return torch.cat(_, 0).permute(3, 1, 2, 0)

    def forward(self, x):
        x_even_update1, x_odd_update1 = self.IDGCN1(x)
        x_even_update2, x_odd_update2 = self.IDGCN2(x_even_update1)
        x_even_update3, x_odd_update3 = self.IDGCN3(x_odd_update1)
        concat1 = self.concat(x_even_update2, x_odd_update2)
        concat2 = self.concat(x_even_update3, x_odd_update3)
        concat0 = self.concat(concat1, concat2)
        output = concat0 + x
        return output


class ConvAutoencoder(nn.Module):
    def __init__(self, input_len, input_dim, hidden_dim, bottleneck_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, bottleneck_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1)
        )
        
        self.decoder = nn.Sequential(
            nn.Conv1d(bottleneck_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=3, padding=1)
        )
    
    def encode(self, x):
        """
        x: [batch_size, num_nodes, seq_len] -> 视为 [B*N, 1, T]
        """
        batch_size, num_nodes, seq_len = x.shape
        x_reshaped = x.unsqueeze(1).reshape(batch_size * num_nodes, 1, seq_len)
        
        return self.encoder(x_reshaped)  # [B*N, bottleneck, T]

    def forward(self, x, reconstruct=True):
        batch_size, num_nodes, seq_len = x.shape
        bottleneck = self.encode(x)
       
        reconstructed = (self.decoder(bottleneck).reshape(batch_size, num_nodes, seq_len)
                         if reconstruct else None)
        
        bottleneck = bottleneck.reshape(batch_size, num_nodes, -1, seq_len)
        
        return reconstructed, bottleneck

class AdaptiveLatentFeatureFusion(nn.Module):
    """
    ALFF: forecasting representations provide Q; auxiliary temporal representations provide K/V.
    """
    def __init__(self, spatial_channels, ae_channels):
        super().__init__()
        self.query_proj = nn.Conv2d(spatial_channels, spatial_channels, 1)
        self.key_proj = nn.Conv2d(ae_channels, spatial_channels, 1) 
        self.value_proj = nn.Conv2d(ae_channels, spatial_channels, 1)
        
        self.softmax = nn.Softmax(dim=-1)
        self.out_proj = nn.Conv2d(spatial_channels, spatial_channels, 1)
        self.norm = nn.LayerNorm([spatial_channels, 1, 1], elementwise_affine=True) 

    def forward(self, spatial_x, ae_x):
        """
        spatial_x: [B, C, N, T]
        ae_x:      [B, C_ae, N, T]
        """
        B, C, N, T = spatial_x.shape
        
        Q = self.query_proj(spatial_x).permute(0, 2, 3, 1) # [B, N, T, C]
      
        K = self.key_proj(ae_x).permute(0, 2, 3, 1)        # [B, N, T, C]
        V = self.value_proj(ae_x).permute(0, 2, 3, 1)      # [B, N, T, C]
        
        
        scores = torch.matmul(Q.unsqueeze(-2), K.unsqueeze(-1)).squeeze(-1) 
        attn_weights = torch.sigmoid(scores) 
        
    
        fused = V * attn_weights
        fused = fused.permute(0, 3, 1, 2) # [B, C, N, T]
        
        out = self.out_proj(fused)
        return spatial_x + out 

class LSDN(nn.Module):
    def __init__(self, device, input_dim, num_nodes, channels, granularity, dropout=0.1):
        super().__init__()
        
        self.device = device
        self.num_nodes = num_nodes
        self.output_len = 12
        
        self.Temb = TemporalEmbedding(granularity, channels)
        self.start_conv = nn.Conv2d(input_dim, channels, kernel_size=(1, 1))
        
        self.tree = DGCNTree(
            device=device,
            channels=channels * 2,
            diffusion_step=1,
            num_nodes=num_nodes,
            dropout=dropout,
        )
        
        self.glu = GLU(channels * 2, dropout)
        self.regression_layer = nn.Conv2d(channels * 2, self.output_len, kernel_size=(1, self.output_len))
        
        self.ae_dim = 32
        self.autoencoder = ConvAutoencoder(
            input_len=12,    
            input_dim=1,     
            hidden_dim=32,
            bottleneck_dim=self.ae_dim
        )
        
        # === Adaptive Latent Feature Fusion ===
        self.fusion_layer = AdaptiveLatentFeatureFusion(channels, self.ae_dim)

    def forward(self, input, return_ae_outputs=False):
        """
        input: [batch_size, input_dim, num_nodes, seq_len]
        """
      
        input_for_ae = input[:, 0:1, :, :] 
        input_for_ae = input_for_ae.squeeze(1) 
        
        # ae_feat: [B, N, ae_dim, 12]
        ae_reconstructed, ae_feat = self.autoencoder(input_for_ae, reconstruct=return_ae_outputs)
        

        ae_feat = ae_feat.permute(0, 2, 1, 3) 
        
        time_emb = self.Temb(input.permute(0, 3, 2, 1))
        spatial_emb = self.start_conv(input) # [B, C, N, T]
        
        fused_spatial = self.fusion_layer(spatial_emb, ae_feat)
        
    
        x_emb = torch.cat([fused_spatial, time_emb], dim=1)
        x_tree = self.tree(x_emb)
        
        gcn_out = self.glu(x_tree) + x_tree
        prediction = self.regression_layer(F.relu(gcn_out))
        
        if return_ae_outputs:
            return prediction, ae_reconstructed, ae_feat
        return prediction
    
    def param_num(self):
        return sum(p.numel() for p in self.parameters())
