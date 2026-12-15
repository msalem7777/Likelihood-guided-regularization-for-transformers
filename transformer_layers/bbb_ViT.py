#!/usr/bin/env python
# coding: utf-8

# In[17]:


from transformer_layers.bbb_linear import BBBLinear  # Import the custom BBBLinear layer
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_linear(linear_layer_cls, in_features, out_features, linear_layer_kwargs):
    """Construct one projection while keeping the ViT independent of layer type."""
    return linear_layer_cls(in_features, out_features, **linear_layer_kwargs)

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout=0.0, p_bayes = 0.0, dropconnect_delta = 0.5, posterior_log_std=-4.0, linear_layer_cls=BBBLinear, linear_layer_kwargs=None):
        super(MultiHeadAttention, self).__init__()
        
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        
        # Ensure that the dimension is divisible by the number of heads
        assert self.head_dim * heads == dim, "Embedding dimension must be divisible by number of heads"
        
        if linear_layer_kwargs is None:
            linear_layer_kwargs = {"p": p_bayes, "posterior_log_std": posterior_log_std}

        # Linear layers for queries, keys, and values.
        self.query = _make_linear(linear_layer_cls, dim, dim, linear_layer_kwargs)
        self.key = _make_linear(linear_layer_cls, dim, dim, linear_layer_kwargs)
        self.value = _make_linear(linear_layer_cls, dim, dim, linear_layer_kwargs)
        
        # Output linear layer.
        self.out_projection = _make_linear(linear_layer_cls, dim, dim, linear_layer_kwargs)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)

    def ising_groups(self):
        # Forward-order groups; V/K/Q are parallel, Q is the LM representative.
        return ((self.value, self.key, self.query), (self.out_projection,))

    def forward(self, values, keys, query, mask=None):
        N = query.shape[0]  # Batch size
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]
        
        # Linear transformations to get Q, K, V
        queries = self.query(query)
        keys = self.key(keys)
        values = self.value(values)
        
        # Split into multiple heads
        queries = queries.view(N, query_len, self.heads, self.head_dim).transpose(1, 2)
        keys = keys.view(N, key_len, self.heads, self.head_dim).transpose(1, 2)
        values = values.view(N, value_len, self.heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        energy = torch.matmul(queries, keys.transpose(-2, -1))  # (N, heads, query_len, key_len)
        
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float('-inf'))
        
        attention = torch.softmax(energy / (self.head_dim ** (1 / 2)), dim=-1)  # (N, heads, query_len, key_len)
        attention = self.dropout(attention)
        
        # Apply attention to values
        out = torch.matmul(attention, values)  # (N, heads, query_len, head_dim)
        
        # Concatenate heads and pass through output layer
        out = out.transpose(1, 2).contiguous().view(N, query_len, self.heads * self.head_dim)
        out = self.out_projection(out)
        
        return out

class TransformerEncoderLayerWithBBB(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=16.0, dropout=0.0, p_bayes = 0.0, dropconnect_delta = 0.5, posterior_log_std=-4.0, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), linear_layer_cls=BBBLinear, linear_layer_kwargs=None):
        super(TransformerEncoderLayerWithBBB, self).__init__()

        if linear_layer_kwargs is None:
            linear_layer_kwargs = {"p": p_bayes, "posterior_log_std": posterior_log_std}

        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.self_attn = MultiHeadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            p_bayes=p_bayes,
            dropconnect_delta=dropconnect_delta,
            posterior_log_std=posterior_log_std,
            linear_layer_cls=linear_layer_cls,
            linear_layer_kwargs=linear_layer_kwargs,
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.mlp = nn.Sequential(
            _make_linear(linear_layer_cls, embed_dim, int(embed_dim * mlp_ratio), linear_layer_kwargs),
            nn.GELU(),
            nn.Dropout(dropout),
            _make_linear(linear_layer_cls, int(embed_dim * mlp_ratio), embed_dim, linear_layer_kwargs),
            nn.Dropout(dropout),
        )

    def ising_groups(self):
        # Compose attention and the MLP without referring to numeric indices.
        return self.self_attn.ising_groups() + tuple(
            (layer,) for layer in self.mlp if isinstance(layer, BBBLinear)
        )

    def forward(self, x):
        # PRE-LayerNorm for Attention
        x_norm = self.norm1(x)
        attn_output = self.self_attn(x_norm, x_norm, x_norm)
        x = x + attn_output  # Residual connection

        # PRE-LayerNorm for MLP
        x_norm = self.norm2(x)
        mlp_output = self.mlp(x_norm)
        x = x + mlp_output  # Residual connection
        return x

class VisionTransformerWithBBB(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        num_classes,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio=16.0,
        dropout=0.0,
        p_bayes=0.0,
        dropconnect_delta=0.5,
        posterior_log_std=-4.0,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        epoch_tracker=None,
        linear_layer_cls=BBBLinear,
        linear_layer_kwargs=None,
    ):
        super(VisionTransformerWithBBB, self).__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.device = device
        self.epoch_tracker = epoch_tracker

        if linear_layer_kwargs is None:
            linear_layer_kwargs = {"p": p_bayes, "posterior_log_std": posterior_log_std}

        # Patch Embedding Layer
        self.patch_embedding = _make_linear(
            linear_layer_cls,
            3 * patch_size * patch_size,
            embed_dim,
            linear_layer_kwargs,
        )

        # Transformer Encoder
        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayerWithBBB(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    dropout,
                    p_bayes,
                    dropconnect_delta,
                    posterior_log_std=posterior_log_std,
                    device=device,
                    linear_layer_cls=linear_layer_cls,
                    linear_layer_kwargs=linear_layer_kwargs,
                )
                for _ in range(depth)
            ]
        )

        # Classification Head
        self.classification_head = nn.Sequential(
            _make_linear(linear_layer_cls, embed_dim, embed_dim // 2, linear_layer_kwargs),
            nn.ReLU(),
            nn.Dropout(dropout),
            _make_linear(linear_layer_cls, embed_dim // 2, num_classes, linear_layer_kwargs),
        )

    def ising_groups(self):
        # Declare the maskable groups in input-to-output order at any depth.
        groups = [(self.patch_embedding,)]
        for block in self.encoder:
            groups.extend(block.ising_groups())
        groups.extend((layer,) for layer in self.classification_head
                      if isinstance(layer, BBBLinear))
        return tuple(groups)

    def forward(self, x):

        # Reshape and flatten patches
        batch_size = x.shape[0]
        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.reshape(batch_size, 3, -1, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 1, 3, 4).reshape(batch_size, self.num_patches, -1)

        # Apply patch embedding
        x = self.patch_embedding(patches)

        # Forward through transformer encoder layers
        for layer in self.encoder:
            x = layer(x)

        # Use CLS token for classification
        cls_token = x.mean(dim=1)
        
        # Forward through classification head
        logits = self.classification_head(cls_token)
        return logits
