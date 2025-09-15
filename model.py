import torch
import torch.nn as nn
import math


class EmbeddingModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(EmbeddingModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        return self.embedding(x)


class PositionalEmbeddingModel(nn.Module):
    def __init__(
        self, vocab_size, embedding_dim, seq_len=100, device=torch.device("cpu")
    ):
        super().__init__()
        self.embedding = EmbeddingModel(vocab_size, embedding_dim)
        self.seq_len = seq_len
        self.embedding_dim = embedding_dim
        self.device = device
        self.dropout = nn.Dropout(0.1)  # Add dropout for embeddings
        positional_embedded = self.sinusoidal_positional_embeddings(
            seq_len, embedding_dim
        )
        self.register_buffer("positional_embedded", positional_embedded)

    def forward(self, x):
        embedded = self.embedding(x)
        positional_embedded = self.positional_embedded[: x.size(1), :]
        # Add and apply dropout
        output = self.dropout(embedded + positional_embedded)
        return output

    @staticmethod
    def sinusoidal_positional_embeddings(seq_len, d_model):
        pe = torch.zeros(seq_len, d_model)
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = math.sin(pos / (10000 ** (i / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = math.cos(pos / (10000 ** (i / d_model)))
        return pe


class MultiHeadAttentionModel(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # Use integer division

        assert self.head_dim * n_heads == d_model, (
            "d_model must be divisible by n_heads"
        )

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape

        Q = (
            self.w_q(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        K = (
            self.w_k(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        V = (
            self.w_v(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        x, _ = self.scaled_dot_product_attention(Q, K, V, mask)

        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        x = self.fc_out(x)
        return x

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # Apply mask directly
            scores = scores.masked_fill(mask == 0, float("-1e9"))

        attention = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)

        return output, attention


class MultiHeadCrossAttention(MultiHeadAttentionModel):
    def forward(self, x, enc_output, mask=None):
        batch_size, seq_len, d_model = x.shape

        Q = (
            self.w_q(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        K = (
            self.w_k(enc_output)
            .view(batch_size, -1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        V = (
            self.w_v(enc_output)
            .view(batch_size, -1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        # For cross-attention, we need a different mask approach
        # Create a simple padding mask for encoder output
        enc_mask = (enc_output != 0).any(dim=-1).unsqueeze(1).unsqueeze(2)
        enc_mask = enc_mask.expand(-1, self.n_heads, seq_len, -1)

        # Scaled dot-product attention
        x, _ = self.scaled_dot_product_attention(Q, K, V, enc_mask)

        # Concat heads and pass through final linear layer
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        x = self.fc_out(x)

        return x


class FeedForwardModel(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class MoEFeedForward(nn.Module):
    """
    Simple gated Mixture-of-Experts feed-forward layer.
    Gating: a linear layer that produces softmax over experts per token.
    Experts: list of small feed-forward networks applied to inputs, outputs combined by gate.
    This is a basic, CPU/GPU-friendly implementation intended for research/prototyping.
    """
    def __init__(self, d_model, d_ff, num_experts=4, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = nn.Dropout(dropout)

        # gating network: maps d_model -> num_experts
        self.gate = nn.Linear(d_model, num_experts)

        # create experts: each is a two-layer MLP like FeedForwardModel
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
            for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        batch, seq_len, d_model = x.size()

        # compute gating scores -> (batch, seq_len, num_experts)
        gates = torch.softmax(self.gate(x), dim=-1)

        # compute each expert output and weight by gate
        expert_outputs = []
        for expert in self.experts:
            # expert expects (batch*seq_len, d_model) or supports batched input
            out = expert(x)
            expert_outputs.append(out)

        # stack experts -> (num_experts, batch, seq_len, d_model)
        stacked = torch.stack(expert_outputs, dim=0)

        # reshape gates for broadcasting: (1, batch, seq_len, num_experts) -> permute to match
        # but easier: move experts to (batch, seq_len, num_experts, d_model)
        stacked = stacked.permute(1, 2, 0, 3)  # -> (batch, seq_len, num_experts, d_model)

        gates = gates.unsqueeze(-1)  # (batch, seq_len, num_experts, 1)

        # weighted sum across experts
        weighted = (stacked * gates).sum(dim=2)  # (batch, seq_len, d_model)
        return self.dropout(weighted)


class AddNormModel(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)  # Add dropout

    def forward(self, x, sublayer):
        return self.norm(
            x + self.dropout(sublayer(x))
        )  # Apply dropout to sublayer output


class EncoderLayerModel(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttentionModel(d_model, n_heads)
        self.add_norm1 = AddNormModel(d_model, dropout)
        # By default use dense FFN. Can be swapped for MoE externally after construction if desired.
        self.feed_forward = FeedForwardModel(d_model, d_ff, dropout)
        self.add_norm2 = AddNormModel(d_model, dropout)

    def forward(self, x, mask=None):
        x = self.add_norm1(x, lambda x: self.self_attn(x, mask))
        x = self.add_norm2(x, self.feed_forward)
        return x


class EncoderModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        seq_len,
        n_layers,
        n_heads,
        d_ff,
        dropout=0.1,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.embedding = PositionalEmbeddingModel(
            vocab_size, embedding_dim, seq_len, device
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayerModel(embedding_dim, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, mask=None):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderLayerModel(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttentionModel(d_model, n_heads)
        self.add_norm1 = AddNormModel(d_model, dropout)
        self.cross_attn = MultiHeadCrossAttention(d_model, n_heads)
        self.add_norm2 = AddNormModel(d_model, dropout)
        # By default use dense FFN. Can be swapped for MoE externally after construction if desired.
        self.feed_forward = FeedForwardModel(d_model, d_ff, dropout)
        self.add_norm3 = AddNormModel(d_model, dropout)

    def forward(self, x, enc_output, mask=None):
        x = self.add_norm1(x, lambda x: self.self_attn(x, mask))
        # Don't pass mask to cross attention - it handles its own masking
        x = self.add_norm2(x, lambda x: self.cross_attn(x, enc_output))
        x = self.add_norm3(x, self.feed_forward)
        return x


class DecoderModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        seq_len,
        n_layers,
        n_heads,
        d_ff,
        dropout=0.1,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.embedding = PositionalEmbeddingModel(
            vocab_size, embedding_dim, seq_len, device
        )
        self.layers = nn.ModuleList(
            [
                DecoderLayerModel(embedding_dim, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, enc_output, mask=None):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, enc_output, mask)
        return self.norm(x)


class TransformerModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        seq_len,
        n_layers,
        n_heads,
        d_ff,
        dropout=0.1,
        device=torch.device("cpu"),
        use_moe: bool = False,
        num_experts: int = 4,
    ):
        super().__init__()
        self.use_moe = use_moe
        self.num_experts = num_experts

        # Build encoder and decoder, injecting MoE layers if requested
        self.encoder = EncoderModel(
            vocab_size, embedding_dim, seq_len, n_layers, n_heads, d_ff, dropout, device
        )
        self.decoder = DecoderModel(
            vocab_size, embedding_dim, seq_len, n_layers, n_heads, d_ff, dropout, device
        )

        if self.use_moe:
            # Replace feed-forward modules in each encoder and decoder layer with MoE
            for enc_layer in self.encoder.layers:
                enc_layer.feed_forward = MoEFeedForward(embedding_dim, d_ff, num_experts=num_experts, dropout=dropout)
            for dec_layer in self.decoder.layers:
                dec_layer.feed_forward = MoEFeedForward(embedding_dim, d_ff, num_experts=num_experts, dropout=dropout)
        self.fc_out = nn.Linear(embedding_dim, vocab_size)

    def forward(self, src, trg, src_mask=None, trg_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(trg, enc_output, trg_mask)
        dec_output = self.fc_out(dec_output)
        return dec_output
