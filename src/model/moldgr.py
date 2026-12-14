"""MolDGR with a LoRA-adapted UNI encoder and dual graph attention."""
from copy import deepcopy
from pathlib import Path

import pytorch_lightning as pl
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, LayerNorm
from torch_geometric.utils import dropout_edge
from peft import LoraConfig, get_peft_model

from .layers import Decoder, STEncoder, STDecoder


def load_uni_model(ckpt_path, *, dynamic_img_size=False):
    """Load the original UNI ViT-L checkpoint from a local file."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    if dynamic_img_size:
        model = timm.create_model("vit_large_patch16_224", pretrained=False,
                                  init_values=1e-5, num_classes=0, dynamic_img_size=True)
    else:
        model = timm.create_model("vit_large_patch16_224", embed_dim=1024, depth=24,
                                  num_heads=16, num_classes=0, init_values=1e-5)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if dynamic_img_size:
        state = {name.replace("module.", ""): tensor for name, tensor in state.items()
                 if "head" not in name}
    model.load_state_dict(state, strict=True)
    return model
class GATNet(torch.nn.Module):

    def __init__(self, num_genes, num_heads=8, drop_edge=0.2):
        super(GATNet, self).__init__()
        dim1 = 448
        dim2 = 384
        dim3 = 256
        headn = num_heads
        self.drop_edge = drop_edge
        self.nn1 = GATConv(1024, dim1, headn)
        self.layer_norm1 = LayerNorm(dim1 * headn)
        self.nn2 = GATConv(dim1 * headn, dim2, headn)
        self.layer_norm2 = LayerNorm(dim2 * headn)
        self.nn3 = GATConv(dim2 * headn, dim3, headn)
        self.layer_norm3 = LayerNorm(dim3 * headn)
        self.nn4 = GATConv(dim3 * headn, num_genes)

    def forward(self, x, edge_index):
        edge_index, _ = dropout_edge(edge_index, p=self.drop_edge, training=self.training)
        x = F.relu(self.nn1(x, edge_index))
        x = self.layer_norm1(x)
        x = F.relu(self.nn2(x, edge_index))
        x = self.layer_norm2(x)
        x = F.relu(self.nn3(x, edge_index))
        x = self.layer_norm3(x)
        x = self.nn4(x, edge_index)
        return x

class GatedTriModalFusion(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate_spatial = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1), nn.Sigmoid())
        self.gate_semantic = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1), nn.Sigmoid())
        self.fusion_fc = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())

    def forward(self, h_visual, h_spatial, h_semantic):
        gate_s = self.gate_spatial(torch.cat([h_visual, h_spatial], dim=-1))
        gate_f = self.gate_semantic(torch.cat([h_visual, h_semantic], dim=-1))
        h_fused = h_visual + gate_s * h_spatial + gate_f * h_semantic
        h_fused = self.fusion_fc(self.norm(h_fused))
        return h_fused

class ContrastiveHead(nn.Module):
    """Project features into an L2-normalized contrastive embedding."""

    def __init__(self, in_dim, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

class GeneToSpotAggregator(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.attention_weights = nn.Sequential(nn.Linear(dim, 1), nn.Tanh())

    def forward(self, x):
        scores = self.attention_weights(x)
        weights = F.softmax(scores, dim=1)
        global_feat = (weights * x).sum(dim=1)
        return global_feat

class NGHist2ST(pl.LightningModule):

    def __init__(self, num_genes=250, emb_dim=512, depth1=2, num_heads1=8, mlp_ratio1=2.0, dropout1=0.1, res_neighbor=(5, 5), learning_rate=0.0001, temperature1=0.05, temperature2=0.05, loss_ratio1=1.0, loss_ratio2=0.5, genes_path=None, target_genes=None, graph_dir=None, tau=0.07, graph_drop_edge=0.1, graph_num_heads=8, aux_loss_weight=0.5, graph_cl_weight=0.1, exp_cl_weight=0.5, exp_recon_weight=0.0, gnn_lr_mult=5.0, weight_decay=0.0001, scheduler_step_size=25, scheduler_gamma=0.6, lora_rank=16, lora_alpha=32, lora_dropout=0.1, st_dropout=0.1, *, uni_weights):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.num_genes = num_genes
        self.alpha = 0.3
        self.num_n = res_neighbor[0]
        self.ratio1 = loss_ratio1
        self.ratio2 = loss_ratio2
        self.temperature1 = temperature1
        self.temperature2 = temperature2
        self.genes_path = genes_path
        self.graph_dir = graph_dir
        self.tau = tau
        self.aux_loss_weight = aux_loss_weight
        self.graph_cl_weight = graph_cl_weight
        self.exp_cl_weight = exp_cl_weight
        self.exp_recon_weight = exp_recon_weight
        self.gnn_lr_mult = gnn_lr_mult
        self.weight_decay = weight_decay
        self.scheduler_step_size = scheduler_step_size
        self.scheduler_gamma = scheduler_gamma
        if isinstance(target_genes, str):
            target_genes = [gene.strip() for gene in target_genes.split(',') if gene.strip()]
        self.target_genes = target_genes
        uni_model, uni_output_dim = load_uni_model(uni_weights), 1024
        for param in uni_model.parameters():
            param.requires_grad = False
        lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=['qkv', 'proj'], lora_dropout=lora_dropout, bias='none')
        self.target_encoder = get_peft_model(uni_model, lora_config)
        self.target_encoder.print_trainable_parameters()
        self.fc = nn.Linear(uni_output_dim, emb_dim)
        self.decoder1 = Decoder(input_dim=emb_dim, output_dim=num_genes)
        self.gnn_spatial = GATNet(num_genes=emb_dim, num_heads=graph_num_heads, drop_edge=graph_drop_edge)
        self.decoder2 = Decoder(input_dim=emb_dim, output_dim=num_genes)
        self.gnn_semantic = GATNet(num_genes=emb_dim, num_heads=graph_num_heads, drop_edge=graph_drop_edge)
        self.decoder3 = Decoder(input_dim=emb_dim, output_dim=num_genes)
        self.fusion_module = GatedTriModalFusion(dim=emb_dim)
        self.decoder_fusion = Decoder(input_dim=emb_dim, output_dim=num_genes)
        self.proj_head = ContrastiveHead(in_dim=emb_dim, out_dim=128)
        self.st_encoder = STEncoder(num_genes=num_genes, embedding_dim=emb_dim, num_heads_intra=4, num_heads_inter=4, num_layers_intra=2, num_layers_inter=2, dim_feedforward_intra=512, dim_feedforward_inter=512, dropout_rate=st_dropout, max_spots=num_genes + 600)
        self.st_decoder = STDecoder(input_dim=emb_dim, hidden_dim=emb_dim * 2, output_dim=1, depth=3)
        self.gene_aggregator = GeneToSpotAggregator(emb_dim)
        # Preserve the initial visual weights with independent molecular parameters.
        self.molecular_proj_head = deepcopy(self.proj_head)

    def get_dual_graph_feats(self, batch_names, node_indices):
        """Gather the spatial and semantic embeddings of aligned spot nodes."""
        results = {}
        for name in sorted(set(batch_names)):
            section = name.split("+", 1)[0]
            data = torch.load(Path(self.graph_dir) / f"{section}_graph.pt",
                              map_location=self.device, weights_only=False)
            results[name] = (self.gnn_spatial(data.x, data.edge_index_spatial),
                             self.gnn_semantic(data.x, data.edge_index_semantic))
        return tuple(torch.stack([results[name][branch][idx]
                                  for name, idx in zip(batch_names, node_indices)])
                     for branch in (0, 1))

    def forward(self, x, exp, names, node_indices):
        if x.dim() == 5:
            x = x.squeeze(1)
        if x.dim() != 4:
            x = x.unsqueeze(0)
        patch_feature = self.target_encoder(x)
        if patch_feature.dim() == 3:
            patch_feature = patch_feature.mean(dim=1)
        patch_fc = self.fc(patch_feature)
        patch_pred = self.decoder1(patch_fc)
        h_spatial, h_semantic = self.get_dual_graph_feats(names, node_indices)
        if h_spatial.dim() == 3:
            h_spatial = h_spatial.squeeze(1)
        if h_semantic.dim() == 3:
            h_semantic = h_semantic.squeeze(1)
        pred_spatial = self.decoder2(h_spatial)
        pred_sementic = self.decoder3(h_semantic)
        fused_feat = self.fusion_module(patch_fc, h_spatial, h_semantic)
        fusion_pred = self.decoder_fusion(fused_feat)
        proj_visual = self.proj_head(patch_fc)
        proj_spatial = self.proj_head(h_spatial)
        proj_semantic = self.proj_head(h_semantic)
        proj_fusion = self.proj_head(fused_feat)
        if exp != None:
            exp_feature = self.st_encoder(exp).to(x.device)
            exp_pred = self.st_decoder(exp_feature)
            exp_feature_global = self.gene_aggregator(exp_feature)
            proj_exp = self.molecular_proj_head(exp_feature_global)
            return (fusion_pred, patch_pred, pred_spatial, pred_sementic, exp_pred, proj_visual, proj_spatial, proj_semantic, proj_fusion, proj_exp)
        else:
            return (fusion_pred, patch_pred, pred_spatial, pred_sementic, proj_visual, proj_spatial, proj_semantic)
