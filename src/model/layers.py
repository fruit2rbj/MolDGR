"""Neural layers used by the MolDGR visual and expression branches."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

class Decoder(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=1, depth=3):
        """Build an MLP decoder with at least two linear layers."""
        super(Decoder, self).__init__()
        if depth < 2:
            raise ValueError('Decoder depth must be at least 2')
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.GELU())
        layers.append(nn.LayerNorm(hidden_dim))
        for _ in range(depth - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

class STDecoder(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=1, depth=3):
        """Build the decoder for individual gene tokens."""
        super(STDecoder, self).__init__()
        if depth < 2:
            raise ValueError('Decoder depth must be at least 2')
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.GELU())
        layers.append(nn.LayerNorm(hidden_dim))
        for _ in range(depth - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

class PositionalEncoding(nn.Module):
    """Add sinusoidal position information to a batch-first sequence."""

    def __init__(self, d_model: int, dropout: float=0.1, max_len: int=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:, :d_model // 2])
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class STEncoder(nn.Module):
    """Encode expression with intra-spot gene attention and inter-spot attention."""

    def __init__(self, num_genes: int, embedding_dim: int, num_heads_intra: int, num_heads_inter: int, num_layers_intra: int, num_layers_inter: int, dim_feedforward_intra: int, dim_feedforward_inter: int, dropout_rate: float=0.1, max_spots: int=5000):
        super().__init__()
        self.num_genes = num_genes
        self.embedding_dim = embedding_dim
        self.gene_value_encoders = nn.ModuleList([nn.Linear(1, embedding_dim) for _ in range(num_genes)])
        self.gene_value_gelu = nn.GELU()
        self.gene_value_layernorm = nn.LayerNorm(embedding_dim)
        self.gene_name_embedding = nn.Embedding(num_genes, embedding_dim)
        self.gene_positional_encoding = PositionalEncoding(embedding_dim, dropout_rate, max_len=num_genes)
        self.mask_token_embed = nn.Parameter(torch.randn(1, 1, embedding_dim))
        intra_spot_encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=num_heads_intra, dim_feedforward=dim_feedforward_intra, dropout=dropout_rate, activation='gelu', batch_first=True)
        self.intra_spot_transformer = nn.TransformerEncoder(encoder_layer=intra_spot_encoder_layer, num_layers=num_layers_intra, norm=nn.LayerNorm(embedding_dim))
        self.spot_positional_encoding = PositionalEncoding(embedding_dim, dropout_rate, max_len=max_spots)
        inter_spot_encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=num_heads_inter, dim_feedforward=dim_feedforward_inter, dropout=dropout_rate, activation='gelu', batch_first=True)
        self.inter_spot_transformer = nn.TransformerEncoder(encoder_layer=inter_spot_encoder_layer, num_layers=num_layers_inter, norm=nn.LayerNorm(embedding_dim))

    def forward(self, st_data: torch.Tensor, gene_dropout_mask: torch.Tensor=None, spot_padding_mask: torch.Tensor=None):
        """
        Encode expression values shaped (spots, genes) as (spots, genes, embedding_dim).

        gene_dropout_mask marks observed expression values with True.
        spot_padding_mask marks real spots with True for inter-spot attention.
        """
        num_spots, num_genes_data = st_data.shape
        if num_genes_data != self.num_genes:
            raise ValueError(f'The input has {num_genes_data} genes, but the encoder expects {self.num_genes} genes.')
        gene_embeddings_list = []
        for i in range(self.num_genes):
            gene_value = st_data[:, i].unsqueeze(1)
            encoded_value = self.gene_value_encoders[i](gene_value)
            gene_embeddings_list.append(encoded_value.unsqueeze(1))
        x = torch.cat(gene_embeddings_list, dim=1)
        x = self.gene_value_gelu(x)
        x = self.gene_value_layernorm(x)
        gene_ids = torch.arange(self.num_genes, device=x.device).unsqueeze(0).expand(num_spots, -1)
        name_embeds = self.gene_name_embedding(gene_ids)
        x = x + name_embeds
        x = self.gene_positional_encoding(x)
        if gene_dropout_mask is not None:
            x = torch.where(gene_dropout_mask.unsqueeze(-1), x, self.mask_token_embed.to(x.device))
        x = self.intra_spot_transformer(x)
        x = x.permute(1, 0, 2)
        x = self.spot_positional_encoding(x)
        inter_spot_attn_padding_mask = None
        if spot_padding_mask is not None:
            inter_spot_attn_padding_mask = ~spot_padding_mask.unsqueeze(0).expand(self.num_genes, -1)
            inter_spot_attn_padding_mask = inter_spot_attn_padding_mask.to(x.device)
        x = self.inter_spot_transformer(x, src_key_padding_mask=inter_spot_attn_padding_mask)
        st_embedding = x.permute(1, 0, 2)
        return st_embedding
