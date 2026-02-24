#!/usr/bin/env python3
"""
Transformer Model from Scratch — Dialogue Summarization
========================================================
A complete implementation of the Transformer architecture (Vaswani et al., 2017)
built from scratch in PyTorch for dialogue summarization on the SAMSum dataset.

Architecture:
  - Multi-Head Self-Attention (from scratch)
  - Positional Encoding (sinusoidal)
  - Encoder-Decoder with cross-attention
  - Greedy & Beam Search decoding

Author: Prabhash aj
"""

import json
import math
import os
import re
import time
import random
from collections import Counter
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================================
# Configuration
# ============================================================================

class Config:
    """All hyperparameters in one place."""
    # Data
    data_dir = "data/corpus"
    vocab_size = 8000
    encoder_maxlen = 120       # max dialogue tokens (trimmed for 4GB GPU)
    decoder_maxlen = 40        # max summary tokens

    # Model architecture
    d_model = 256              # embedding dimension
    num_heads = 8              # attention heads
    d_ff = 512                 # feed-forward hidden dim
    num_encoder_layers = 3
    num_decoder_layers = 3
    dropout = 0.1

    # Training
    batch_size = 32
    epochs = 15
    warmup_steps = 4000
    label_smoothing = 0.1
    gradient_clip = 1.0
    checkpoint_every = 3       # save every N epochs

    # Inference
    beam_size = 4
    length_penalty = 0.6

    # Reproducibility
    seed = 42

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Paths
    save_dir = "checkpoints"
    model_save_path = "transformer_summarizer.pt"


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 1. TOKENIZER — Word-level with special tokens
# ============================================================================

class Tokenizer:
    """
    Word-level tokenizer built from corpus.

    Special tokens:
        [PAD] = 0, [UNK] = 1, [SOS] = 2, [EOS] = 3
    """

    PAD_IDX = 0
    UNK_IDX = 1
    SOS_IDX = 2
    EOS_IDX = 3

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self._init_special_tokens()

    def _init_special_tokens(self):
        specials = ["[PAD]", "[UNK]", "[SOS]", "[EOS]"]
        for idx, tok in enumerate(specials):
            self.word2idx[tok] = idx
            self.idx2word[idx] = tok

    @staticmethod
    def clean_text(text: str) -> str:
        """Lowercase, strip whitespace/newlines, normalize punctuation."""
        text = text.lower().strip()
        text = re.sub(r"[\n\r\t]+", " ", text)
        text = re.sub(r"\s+", " ", text)
        # Add space around punctuation so tokenizer splits them
        text = re.sub(r"([.!?,;:'\"\-\(\)])", r" \1 ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def build_vocab(self, texts: List[str]):
        """Build vocabulary from list of raw texts."""
        counter = Counter()
        for text in texts:
            tokens = self.clean_text(text).split()
            counter.update(tokens)

        # Keep top (vocab_size - 4) words (4 special tokens)
        most_common = counter.most_common(self.vocab_size - 4)
        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        print(f"  Vocabulary built: {len(self.word2idx)} tokens "
              f"(from {len(counter)} unique words)")

    def encode(self, text: str, add_special: bool = True, max_len: int = None) -> List[int]:
        """Convert text → token IDs. Optionally add [SOS]/[EOS]."""
        tokens = self.clean_text(text).split()
        ids = [self.word2idx.get(w, self.UNK_IDX) for w in tokens]

        if add_special:
            ids = [self.SOS_IDX] + ids + [self.EOS_IDX]

        if max_len is not None:
            ids = ids[:max_len]

        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Convert token IDs → text string."""
        special = {self.PAD_IDX, self.UNK_IDX, self.SOS_IDX, self.EOS_IDX}
        words = []
        for idx in ids:
            if idx == self.EOS_IDX:
                break
            if skip_special and idx in special:
                continue
            words.append(self.idx2word.get(idx, "[UNK]"))
        return " ".join(words)

    def save(self, path: str):
        """Save tokenizer vocabulary to file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "vocab_size": self.vocab_size}, f)

    def load(self, path: str):
        """Load tokenizer vocabulary from file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.word2idx = data["word2idx"]
        self.vocab_size = data["vocab_size"]
        self.idx2word = {int(v): k for k, v in self.word2idx.items()}


# ============================================================================
# 2. DATASET — SAMSum dialogue summarization
# ============================================================================

class SummarizationDataset(Dataset):
    """
    SAMSum dataset for dialogue summarization.

    Each sample returns:
        encoder_input:  [SOS] dialogue tokens [EOS]  (padded to encoder_maxlen)
        decoder_input:  [SOS] summary tokens          (teacher forcing input)
        decoder_target:  summary tokens [EOS]          (shifted right target)
    """

    def __init__(self, data: List[dict], tokenizer: Tokenizer,
                 encoder_maxlen: int, decoder_maxlen: int):
        self.data = data
        self.tokenizer = tokenizer
        self.encoder_maxlen = encoder_maxlen
        self.decoder_maxlen = decoder_maxlen

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Encode dialogue (encoder input)
        enc_ids = self.tokenizer.encode(item["dialogue"], add_special=True,
                                        max_len=self.encoder_maxlen)

        # Encode summary
        sum_ids = self.tokenizer.encode(item["summary"], add_special=True,
                                        max_len=self.decoder_maxlen)

        # Decoder input: [SOS, w1, w2, ..., wN]  (drop last token)
        dec_input = sum_ids[:-1]
        # Decoder target: [w1, w2, ..., wN, EOS]  (drop first token)
        dec_target = sum_ids[1:]

        # Pad sequences
        enc_ids = self._pad(enc_ids, self.encoder_maxlen)
        dec_input = self._pad(dec_input, self.decoder_maxlen - 1)
        dec_target = self._pad(dec_target, self.decoder_maxlen - 1)

        return (torch.tensor(enc_ids, dtype=torch.long),
                torch.tensor(dec_input, dtype=torch.long),
                torch.tensor(dec_target, dtype=torch.long))

    def _pad(self, ids: List[int], max_len: int) -> List[int]:
        """Pad or truncate to max_len."""
        if len(ids) < max_len:
            ids = ids + [Tokenizer.PAD_IDX] * (max_len - len(ids))
        return ids[:max_len]


# ============================================================================
# 3. POSITIONAL ENCODING — Sinusoidal (Vaswani et al., 2017)
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + positional encoding, with dropout
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================================
# 4. MULTI-HEAD ATTENTION — From scratch
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism (from scratch).

    Splits d_model into num_heads parallel attention heads, each of dimension
    d_k = d_model // num_heads. Computes scaled dot-product attention in
    parallel, then concatenates and projects.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)
        self.attn_weights = None  # Store for visualization

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for stable training."""
        for module in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def scaled_dot_product_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Scaled Dot-Product Attention.

        Args:
            Q: (batch, heads, seq_q, d_k)
            K: (batch, heads, seq_k, d_k)
            V: (batch, heads, seq_k, d_k)
            mask: broadcastable mask, True = masked position

        Returns:
            output: (batch, heads, seq_q, d_k)
            attn_weights: (batch, heads, seq_q, seq_k)
        """
        # Step 1: QK^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Step 2: Apply mask (set masked positions to -inf before softmax)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # Step 3: Softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Step 4: Weighted sum of values
        output = torch.matmul(attn_weights, V)

        return output, attn_weights

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Multi-Head Attention forward pass.

        Args:
            query: (batch, seq_q, d_model)
            key:   (batch, seq_k, d_model)
            value: (batch, seq_k, d_model)
            mask:  (batch, 1, 1, seq_k) or (batch, 1, seq_q, seq_k)

        Returns:
            output: (batch, seq_q, d_model)
        """
        batch_size = query.size(0)

        # 1. Linear projections: (batch, seq, d_model) → (batch, seq, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Split into heads: (batch, seq, d_model) → (batch, heads, seq, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Scaled dot-product attention
        attn_output, self.attn_weights = self.scaled_dot_product_attention(
            Q, K, V, mask
        )

        # 4. Concatenate heads: (batch, heads, seq, d_k) → (batch, seq, d_model)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )

        # 5. Final linear projection
        output = self.W_o(attn_output)

        return output


# ============================================================================
# 5. FEED-FORWARD NETWORK
# ============================================================================

class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    FFN(x) = max(0, xW1 + b1)W2 + b2

    Two linear layers with ReLU activation in between.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq, d_model) → (batch, seq, d_model)"""
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
# 6. ENCODER LAYER & ENCODER
# ============================================================================

class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder Layer.

    Components:
        1. Multi-Head Self-Attention + Residual + LayerNorm
        2. Position-wise FFN + Residual + LayerNorm
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, src_len, d_model)
            src_mask: padding mask for source

        Returns:
            (batch, src_len, d_model)
        """
        # Sub-layer 1: Self-Attention
        attn_output = self.self_attention(x, x, x, mask=src_mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Sub-layer 2: Feed-Forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x


class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder: Embedding + Positional Encoding + N Encoder Layers.
    """

    def __init__(self, vocab_size: int, d_model: int, num_heads: int,
                 d_ff: int, num_layers: int, max_len: int,
                 dropout: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            src: (batch, src_len) — token IDs
            src_mask: padding mask

        Returns:
            (batch, src_len, d_model) — encoder output
        """
        # Embedding + scale + positional encoding
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        # Pass through each encoder layer
        for layer in self.layers:
            x = layer(x, src_mask)

        return self.norm(x)


# ============================================================================
# 7. DECODER LAYER & DECODER
# ============================================================================

class DecoderLayer(nn.Module):
    """
    Single Transformer Decoder Layer.

    Components:
        1. Masked Multi-Head Self-Attention + Residual + LayerNorm
        2. Multi-Head Cross-Attention (over encoder output) + Residual + LayerNorm
        3. Position-wise FFN + Residual + LayerNorm
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        self.masked_self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, tgt_len, d_model)
            encoder_output: (batch, src_len, d_model)
            tgt_mask: combined look-ahead + padding mask for target
            memory_mask: padding mask for encoder output (source)

        Returns:
            (batch, tgt_len, d_model)
        """
        # Sub-layer 1: Masked Self-Attention (causal)
        self_attn_output = self.masked_self_attention(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_output))

        # Sub-layer 2: Cross-Attention (attend to encoder output)
        cross_attn_output = self.cross_attention(x, encoder_output, encoder_output,
                                                  mask=memory_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))

        # Sub-layer 3: Feed-Forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))

        return x


class TransformerDecoder(nn.Module):
    """
    Full Transformer Decoder: Embedding + Positional Encoding + N Decoder Layers.
    """

    def __init__(self, vocab_size: int, d_model: int, num_heads: int,
                 d_ff: int, num_layers: int, max_len: int,
                 dropout: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            tgt: (batch, tgt_len) — token IDs
            encoder_output: (batch, src_len, d_model)
            tgt_mask: combined causal + padding mask
            memory_mask: source padding mask

        Returns:
            (batch, tgt_len, d_model)
        """
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask, memory_mask)

        return self.norm(x)


# ============================================================================
# 8. FULL TRANSFORMER MODEL
# ============================================================================

class Transformer(nn.Module):
    """
    Complete Transformer for Sequence-to-Sequence (Dialogue → Summary).

    Architecture:
        Encoder: Embedding → Positional Encoding → N × EncoderLayer
        Decoder: Embedding → Positional Encoding → N × DecoderLayer
        Output:  Linear projection to vocabulary
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.encoder = TransformerEncoder(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            d_ff=cfg.d_ff,
            num_layers=cfg.num_encoder_layers,
            max_len=cfg.encoder_maxlen,
            dropout=cfg.dropout,
            pad_idx=Tokenizer.PAD_IDX,
        )

        self.decoder = TransformerDecoder(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            d_ff=cfg.d_ff,
            num_layers=cfg.num_decoder_layers,
            max_len=cfg.decoder_maxlen,
            dropout=cfg.dropout,
            pad_idx=Tokenizer.PAD_IDX,
        )

        # Output projection (ties with decoder embedding for efficiency)
        self.output_projection = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: share decoder embedding weights with output projection
        self.output_projection.weight = self.decoder.embedding.weight

        self._count_parameters()

    def _count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Model parameters: {total:,} total, {trainable:,} trainable")
        print(f"  Estimated size: {total * 4 / 1024**2:.1f} MB (fp32)")

    def create_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        Create padding mask for encoder input.

        Args:
            src: (batch, src_len) — token IDs
        Returns:
            (batch, 1, 1, src_len) — True where padded
        """
        return (src == Tokenizer.PAD_IDX).unsqueeze(1).unsqueeze(2)

    def create_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        Create combined causal + padding mask for decoder.

        The causal (look-ahead) mask prevents attending to future tokens.
        The padding mask prevents attending to [PAD] tokens.

        Args:
            tgt: (batch, tgt_len) — token IDs
        Returns:
            (batch, 1, tgt_len, tgt_len) — True where masked
        """
        batch_size, tgt_len = tgt.size()

        # Look-ahead mask: upper triangular (True above diagonal)
        look_ahead = torch.triu(
            torch.ones(tgt_len, tgt_len, device=tgt.device, dtype=torch.bool),
            diagonal=1,
        )

        # Padding mask for target
        tgt_pad_mask = (tgt == Tokenizer.PAD_IDX).unsqueeze(1).unsqueeze(2)
        # (batch, 1, 1, tgt_len) → broadcast with look_ahead

        # Combine: mask if EITHER is True
        combined = look_ahead.unsqueeze(0) | tgt_pad_mask

        return combined

    def create_memory_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        Padding mask for cross-attention (decoder attending to encoder).

        Args:
            src: (batch, src_len)
        Returns:
            (batch, 1, 1, src_len)
        """
        return (src == Tokenizer.PAD_IDX).unsqueeze(1).unsqueeze(2)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Full forward pass.

        Args:
            src: (batch, src_len) — encoder input token IDs
            tgt: (batch, tgt_len) — decoder input token IDs

        Returns:
            (batch, tgt_len, vocab_size) — logits over vocabulary
        """
        # Create masks
        src_mask = self.create_src_mask(src)
        tgt_mask = self.create_tgt_mask(tgt)
        memory_mask = self.create_memory_mask(src)

        # Encode
        encoder_output = self.encoder(src, src_mask)

        # Decode
        decoder_output = self.decoder(tgt, encoder_output, tgt_mask, memory_mask)

        # Project to vocabulary
        logits = self.output_projection(decoder_output)

        return logits

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """Encode source (for inference — encode once, decode autoregressively)."""
        src_mask = self.create_src_mask(src)
        return self.encoder(src, src_mask)

    def decode_step(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        src: torch.Tensor,
    ) -> torch.Tensor:
        """Single decode step (for inference)."""
        tgt_mask = self.create_tgt_mask(tgt)
        memory_mask = self.create_memory_mask(src)
        decoder_output = self.decoder(tgt, encoder_output, tgt_mask, memory_mask)
        logits = self.output_projection(decoder_output)
        return logits


# ============================================================================
# 9. LEARNING RATE SCHEDULER — Warmup + Inverse Square Root Decay
# ============================================================================

class TransformerScheduler:
    """
    Learning rate schedule from "Attention Is All You Need":
        lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))

    Warmup phase: linear increase
    After warmup: inverse square root decay
    """

    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _get_lr(self) -> float:
        step = max(self.step_num, 1)
        return (self.d_model ** -0.5) * min(
            step ** -0.5,
            step * (self.warmup_steps ** -1.5),
        )

    def get_lr(self) -> float:
        return self._get_lr()


# ============================================================================
# 10. TRAINING
# ============================================================================

class Trainer:
    """Handles training loop, validation, checkpointing, and metrics."""

    def __init__(self, model: Transformer, cfg: Config, tokenizer: Tokenizer):
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.tokenizer = tokenizer

        # Optimizer: Adam with betas from the paper
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9
        )

        # LR Scheduler
        self.scheduler = TransformerScheduler(
            self.optimizer, cfg.d_model, cfg.warmup_steps
        )

        # Loss: Cross-entropy with label smoothing, ignore padding
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=Tokenizer.PAD_IDX,
            label_smoothing=cfg.label_smoothing,
        )

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_tokens = 0

        for batch_idx, (src, dec_input, dec_target) in enumerate(dataloader):
            src = src.to(self.cfg.device)
            dec_input = dec_input.to(self.cfg.device)
            dec_target = dec_target.to(self.cfg.device)

            # Forward pass
            logits = self.model(src, dec_input)

            # Loss: reshape for cross-entropy
            # logits: (batch, tgt_len, vocab) → (batch*tgt_len, vocab)
            # target: (batch, tgt_len) → (batch*tgt_len)
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                dec_target.reshape(-1),
            )

            # Count non-padding tokens for accurate loss tracking
            non_pad = (dec_target != Tokenizer.PAD_IDX).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.gradient_clip
            )

            # Optimizer & scheduler step
            self.optimizer.step()
            self.scheduler.step()

            # Progress logging
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                lr = self.scheduler.get_lr()
                print(f"    Batch {batch_idx+1}/{len(dataloader)} | "
                      f"Loss: {loss.item():.4f} | LR: {lr:.2e}")

        avg_loss = total_loss / max(total_tokens, 1)
        return avg_loss

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> float:
        """Compute validation loss."""
        self.model.eval()
        total_loss = 0
        total_tokens = 0

        for src, dec_input, dec_target in dataloader:
            src = src.to(self.cfg.device)
            dec_input = dec_input.to(self.cfg.device)
            dec_target = dec_target.to(self.cfg.device)

            logits = self.model(src, dec_input)
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                dec_target.reshape(-1),
            )

            non_pad = (dec_target != Tokenizer.PAD_IDX).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad

        return total_loss / max(total_tokens, 1)

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Full training loop."""
        print("\n" + "=" * 70)
        print("  TRAINING TRANSFORMER — Dialogue Summarization")
        print("=" * 70)
        print(f"  Device: {self.cfg.device}")
        print(f"  Epochs: {self.cfg.epochs}")
        print(f"  Batch size: {self.cfg.batch_size}")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches: {len(val_loader)}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
        print("=" * 70)

        os.makedirs(self.cfg.save_dir, exist_ok=True)

        for epoch in range(1, self.cfg.epochs + 1):
            start = time.time()

            # Train
            print(f"\n  Epoch {epoch}/{self.cfg.epochs}")
            print(f"  {'—' * 50}")
            train_loss = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)

            # Validate
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)

            elapsed = time.time() - start

            # GPU memory info
            gpu_info = ""
            if torch.cuda.is_available():
                mem = torch.cuda.max_memory_allocated() / 1024**3
                gpu_info = f" | GPU Mem: {mem:.2f} GB"

            print(f"\n  → Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Time: {elapsed:.1f}s{gpu_info}")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint("best_model.pt", epoch, val_loss)
                print(f"  ★ New best model saved! (val_loss={val_loss:.4f})")

            # Periodic checkpoint
            if epoch % self.cfg.checkpoint_every == 0:
                self._save_checkpoint(f"checkpoint_epoch_{epoch}.pt", epoch, val_loss)

            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save final model
        self._save_checkpoint("final_model.pt", self.cfg.epochs, val_loss)
        print(f"\n  Training complete! Best val loss: {self.best_val_loss:.4f}")

        return self.train_losses, self.val_losses

    def _save_checkpoint(self, filename: str, epoch: int, val_loss: float):
        """Save model checkpoint."""
        path = os.path.join(self.cfg.save_dir, filename)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_step": self.scheduler.step_num,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "config": {
                "vocab_size": self.cfg.vocab_size,
                "d_model": self.cfg.d_model,
                "num_heads": self.cfg.num_heads,
                "d_ff": self.cfg.d_ff,
                "num_encoder_layers": self.cfg.num_encoder_layers,
                "num_decoder_layers": self.cfg.num_decoder_layers,
                "encoder_maxlen": self.cfg.encoder_maxlen,
                "decoder_maxlen": self.cfg.decoder_maxlen,
                "dropout": self.cfg.dropout,
            },
        }, path)


# ============================================================================
# 11. INFERENCE — Greedy Decoding & Beam Search
# ============================================================================

class Inference:
    """
    Inference engine for the trained Transformer.
    Supports greedy decoding and beam search.
    """

    def __init__(self, model: Transformer, tokenizer: Tokenizer, cfg: Config):
        self.model = model.to(cfg.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.cfg = cfg

    @torch.no_grad()
    def greedy_decode(self, dialogue: str, max_len: int = None) -> str:
        """
        Greedy decoding: always pick the highest-probability token.

        Args:
            dialogue: raw dialogue text
            max_len: maximum summary length

        Returns:
            Generated summary string
        """
        if max_len is None:
            max_len = self.cfg.decoder_maxlen - 1

        # Encode source
        src_ids = self.tokenizer.encode(dialogue, add_special=True,
                                        max_len=self.cfg.encoder_maxlen)
        src_ids += [Tokenizer.PAD_IDX] * (self.cfg.encoder_maxlen - len(src_ids))
        src = torch.tensor([src_ids], dtype=torch.long, device=self.cfg.device)

        # Get encoder output (computed once)
        encoder_output = self.model.encode(src)

        # Start with [SOS]
        generated = [Tokenizer.SOS_IDX]

        for _ in range(max_len):
            tgt = torch.tensor([generated], dtype=torch.long, device=self.cfg.device)

            # Decode
            logits = self.model.decode_step(tgt, encoder_output, src)
            next_token_logits = logits[0, -1, :]  # last position

            # Greedy: pick argmax
            next_token = next_token_logits.argmax().item()

            if next_token == Tokenizer.EOS_IDX:
                break

            generated.append(next_token)

        return self.tokenizer.decode(generated, skip_special=True)

    @torch.no_grad()
    def beam_search(self, dialogue: str, beam_size: int = None,
                    max_len: int = None, length_penalty: float = None) -> str:
        """
        Beam search decoding with length penalty.

        Maintains `beam_size` hypotheses and expands the most promising ones.

        Args:
            dialogue: raw dialogue text
            beam_size: number of beams
            max_len: max summary tokens
            length_penalty: alpha for length normalization

        Returns:
            Best summary string
        """
        if beam_size is None:
            beam_size = self.cfg.beam_size
        if max_len is None:
            max_len = self.cfg.decoder_maxlen - 1
        if length_penalty is None:
            length_penalty = self.cfg.length_penalty

        # Encode source
        src_ids = self.tokenizer.encode(dialogue, add_special=True,
                                        max_len=self.cfg.encoder_maxlen)
        src_ids += [Tokenizer.PAD_IDX] * (self.cfg.encoder_maxlen - len(src_ids))
        src = torch.tensor([src_ids], dtype=torch.long, device=self.cfg.device)

        encoder_output = self.model.encode(src)

        # Initialize beams: (sequence, log_probability)
        beams = [([Tokenizer.SOS_IDX], 0.0)]
        completed = []

        for step in range(max_len):
            candidates = []

            for seq, score in beams:
                if seq[-1] == Tokenizer.EOS_IDX:
                    completed.append((seq, score))
                    continue

                tgt = torch.tensor([seq], dtype=torch.long, device=self.cfg.device)
                logits = self.model.decode_step(tgt, encoder_output, src)
                log_probs = F.log_softmax(logits[0, -1, :], dim=-1)

                # Top-k candidates
                topk_probs, topk_ids = log_probs.topk(beam_size)

                for prob, token_id in zip(topk_probs.tolist(), topk_ids.tolist()):
                    new_seq = seq + [token_id]
                    new_score = score + prob
                    candidates.append((new_seq, new_score))

            if not candidates:
                break

            # Length-normalized scores for ranking
            def norm_score(item):
                seq, score = item
                length = len(seq) - 1  # exclude SOS
                return score / (length ** length_penalty) if length > 0 else score

            # Keep top beams
            candidates.sort(key=norm_score, reverse=True)
            beams = candidates[:beam_size]

        # Add remaining beams to completed
        completed.extend(beams)

        if not completed:
            return ""

        # Pick best by normalized score
        def final_score(item):
            seq, score = item
            length = max(len(seq) - 1, 1)
            return score / (length ** length_penalty)

        best_seq, _ = max(completed, key=final_score)
        return self.tokenizer.decode(best_seq, skip_special=True)

    def summarize(self, dialogue: str, method: str = "greedy") -> str:
        """
        Generate summary for a dialogue.

        Args:
            dialogue: raw dialogue string
            method: "greedy" or "beam"

        Returns:
            Summary string
        """
        if method == "beam":
            return self.beam_search(dialogue)
        return self.greedy_decode(dialogue)


# ============================================================================
# 12. EVALUATION — ROUGE Scores
# ============================================================================

def evaluate_model(inference: Inference, test_data: List[dict],
                   num_samples: int = None, method: str = "greedy") -> dict:
    """
    Evaluate model on test data using ROUGE scores.

    Args:
        inference: Inference engine
        test_data: list of {"dialogue": ..., "summary": ...}
        num_samples: number of samples to evaluate (None = all)
        method: "greedy" or "beam"

    Returns:
        Dictionary with ROUGE scores and sample outputs
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        has_rouge = True
    except ImportError:
        print("  Warning: rouge-score not installed. Skipping ROUGE evaluation.")
        has_rouge = False

    if num_samples is not None:
        test_data = test_data[:num_samples]

    predictions = []
    references = []
    rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    print(f"\n  Evaluating on {len(test_data)} samples ({method} decoding)...")

    for i, item in enumerate(test_data):
        pred = inference.summarize(item["dialogue"], method=method)
        ref = item["summary"]
        predictions.append(pred)
        references.append(ref)

        if has_rouge:
            scores = scorer.score(ref, pred)
            for key in rouge_scores:
                rouge_scores[key].append(scores[key].fmeasure)

        if (i + 1) % 50 == 0:
            print(f"    Evaluated {i+1}/{len(test_data)}...")

    # Compute averages
    results = {}
    if has_rouge:
        for key in rouge_scores:
            results[key] = np.mean(rouge_scores[key])

    # Print results
    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    if has_rouge:
        for key, val in results.items():
            print(f"  {key.upper():>10}: {val:.4f}")
    print("=" * 50)

    # Print sample outputs
    print("\n  Sample Predictions:")
    for i in range(min(5, len(predictions))):
        print(f"\n  --- Sample {i+1} ---")
        print(f"  Dialogue:   {test_data[i]['dialogue'][:150]}...")
        print(f"  Reference:  {references[i]}")
        print(f"  Predicted:  {predictions[i]}")

    results["predictions"] = predictions
    results["references"] = references
    return results


# ============================================================================
# 13. MAIN — Data Loading, Training, Evaluation Pipeline
# ============================================================================

def load_data(data_dir: str) -> Tuple[List[dict], List[dict], List[dict]]:
    """Load SAMSum dataset splits."""
    splits = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(data_dir, f"{split}.json")
        with open(path, "r", encoding="utf-8") as f:
            splits[split] = json.load(f)
        print(f"  Loaded {split}: {len(splits[split])} samples")
    return splits["train"], splits["val"], splits["test"]


def main():
    """Full pipeline: load data → build tokenizer → train → evaluate."""
    cfg = Config()
    set_seed(cfg.seed)

    print("=" * 70)
    print("  TRANSFORMER FROM SCRATCH — Dialogue Summarization")
    print("  SAMSum Dataset | PyTorch Implementation")
    print("=" * 70)

    # ---- 1. Load Data ----
    print("\n[1/6] Loading data...")
    train_data, val_data, test_data = load_data(cfg.data_dir)

    # ---- 2. Build Tokenizer ----
    print("\n[2/6] Building tokenizer...")
    tokenizer = Tokenizer(vocab_size=cfg.vocab_size)
    all_texts = ([d["dialogue"] for d in train_data] +
                 [d["summary"] for d in train_data])
    tokenizer.build_vocab(all_texts)
    # Update config with actual vocab size
    cfg.vocab_size = len(tokenizer.word2idx)

    # Save tokenizer
    os.makedirs(cfg.save_dir, exist_ok=True)
    tokenizer.save(os.path.join(cfg.save_dir, "tokenizer.json"))

    # ---- 3. Create Datasets & DataLoaders ----
    print("\n[3/6] Creating datasets...")
    train_dataset = SummarizationDataset(train_data, tokenizer,
                                         cfg.encoder_maxlen, cfg.decoder_maxlen)
    val_dataset = SummarizationDataset(val_data, tokenizer,
                                       cfg.encoder_maxlen, cfg.decoder_maxlen)
    test_dataset = SummarizationDataset(test_data, tokenizer,
                                        cfg.encoder_maxlen, cfg.decoder_maxlen)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    print(f"  Train: {len(train_dataset)} samples -> {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples -> {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples")

    # ---- 4. Build Model ----
    print("\n[4/6] Building Transformer model...")
    print(f"  Architecture: {cfg.num_encoder_layers} encoder layers, "
          f"{cfg.num_decoder_layers} decoder layers")
    print(f"  d_model={cfg.d_model}, heads={cfg.num_heads}, d_ff={cfg.d_ff}")
    print(f"  Vocab: {cfg.vocab_size}, Dropout: {cfg.dropout}")

    model = Transformer(cfg)

    # ---- 5. Train ----
    print("\n[5/6] Starting training...")
    trainer = Trainer(model, cfg, tokenizer)
    train_losses, val_losses = trainer.train(train_loader, val_loader)

    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "config": {
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "d_ff": cfg.d_ff,
            "num_encoder_layers": cfg.num_encoder_layers,
            "num_decoder_layers": cfg.num_decoder_layers,
            "vocab_size": cfg.vocab_size,
            "batch_size": cfg.batch_size,
            "epochs": cfg.epochs,
        },
    }
    with open(os.path.join(cfg.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ---- 6. Evaluate ----
    print("\n[6/6] Evaluating model...")
    # Load best model for evaluation
    best_ckpt = torch.load(
        os.path.join(cfg.save_dir, "best_model.pt"),
        map_location=cfg.device, weights_only=False
    )
    model.load_state_dict(best_ckpt["model_state_dict"])
    print(f"  Loaded best model from epoch {best_ckpt['epoch']} "
          f"(val_loss={best_ckpt['val_loss']:.4f})")

    inference = Inference(model, tokenizer, cfg)

    # Evaluate on test set
    results = evaluate_model(inference, test_data, num_samples=100, method="greedy")

    # Save evaluation results
    eval_path = os.path.join(cfg.save_dir, "evaluation_results.json")
    eval_out = {k: v for k, v in results.items()
                if k not in ("predictions", "references")}
    with open(eval_path, "w") as f:
        json.dump(eval_out, f, indent=2)

    # ---- Interactive Demo ----
    print("\n" + "=" * 70)
    print("  INTERACTIVE DEMO")
    print("=" * 70)

    demo_dialogues = [
        "Amanda: I baked cookies. Do you want some?\nJerry: Sure!\nAmanda: I'll bring you tomorrow :-)",
        "Hannah: Hey, do you have Betty's number?\nAmanda: Letme check\nHannah: Ok\nAmanda: Sorry, I don't have it.\nHannah: Do you know who might have it?\nAmanda: Try Tom, he's her close friend.\nHannah: Ok, thanks!",
        "Eric: Have you heard about the new movie?\nRob: Which one?\nEric: The one with Tom Hanks.\nRob: Oh yeah, I saw the trailer. Looks amazing!\nEric: Want to go see it this weekend?\nRob: Sure, Saturday evening works for me.\nEric: Perfect, I'll book the tickets.",
    ]

    for i, dialogue in enumerate(demo_dialogues):
        print(f"\n  Demo {i+1}:")
        print(f"  Dialogue: {dialogue}")
        greedy_summary = inference.summarize(dialogue, method="greedy")
        beam_summary = inference.summarize(dialogue, method="beam")
        print(f"  Greedy:   {greedy_summary}")
        print(f"  Beam:     {beam_summary}")

    print("\n" + "=" * 70)
    print("  DONE! Model and tokenizer saved in:", cfg.save_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
