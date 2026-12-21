"""Sequence-to-sequence LSTM with Bahdanau additive attention."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import BOS_ID, EOS_ID, PAD_ID


class AdditiveAttention(nn.Module):
    """Bahdanau additive attention over encoder hidden states."""

    def __init__(self, hidden_size: int, attention_size: int) -> None:
        super().__init__()
        self.query_projection = nn.Linear(hidden_size, attention_size, bias=False)
        self.key_projection = nn.Linear(hidden_size, attention_size, bias=True)
        self.score_projection = nn.Linear(attention_size, 1, bias=False)

    def project_keys(self, encoder_outputs: Tensor) -> Tensor:
        return self.key_projection(encoder_outputs)

    def forward(
        self,
        query: Tensor,
        encoder_outputs: Tensor,
        src_mask: Tensor,
        projected_keys: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if projected_keys is None:
            projected_keys = self.project_keys(encoder_outputs)
        projected_query = self.query_projection(query).unsqueeze(1)
        scores = self.score_projection(torch.tanh(projected_query + projected_keys)).squeeze(-1)
        scores = scores.masked_fill(~src_mask, -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class LSTMAttentionTranslator(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 128,
        hidden_size: int = 192,
        attention_size: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        attention_dim = hidden_size if attention_size is None else attention_size
        self.source_embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD_ID)
        self.target_embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD_ID)
        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.attention = AdditiveAttention(hidden_size, attention_dim)
        self.decoder = nn.LSTM(embedding_size + hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def encode(self, src_ids: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor]:
        src_mask = src_ids.ne(PAD_ID)
        lengths = src_mask.sum(dim=1).cpu()
        embeddings = self.embedding_dropout(self.source_embedding(src_ids))
        packed = pack_padded_sequence(
            embeddings, lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, state = self.encoder(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=src_ids.size(1)
        )
        return encoder_outputs, state, src_mask

    def decode_step(
        self,
        tgt_token: Tensor,
        encoder_outputs: Tensor,
        projected_keys: Tensor,
        src_mask: Tensor,
        state: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor]:
        embedding = self.embedding_dropout(self.target_embedding(tgt_token))
        context, weights = self.attention(
            state[0][-1], encoder_outputs, src_mask, projected_keys
        )
        decoder_input = torch.cat((embedding, context.unsqueeze(1)), dim=-1)
        hidden, next_state = self.decoder(decoder_input, state)
        return self.output(hidden), next_state, weights

    def forward(self, src_ids: Tensor, tgt_input_ids: Tensor) -> Tensor:
        encoder_outputs, state, src_mask = self.encode(src_ids)
        projected_keys = self.attention.project_keys(encoder_outputs)
        step_logits = []
        for step in range(tgt_input_ids.size(1)):
            logits, state, _ = self.decode_step(
                tgt_input_ids[:, step:step + 1],
                encoder_outputs,
                projected_keys,
                src_mask,
                state,
            )
            step_logits.append(logits)
        return torch.cat(step_logits, dim=1)

    @torch.inference_mode()
    def generate(self, src_ids: Tensor, max_new_tokens: int = 64) -> tuple[Tensor, Tensor]:
        encoder_outputs, state, src_mask = self.encode(src_ids)
        projected_keys = self.attention.project_keys(encoder_outputs)
        previous = src_ids.new_full((src_ids.size(0), 1), BOS_ID)
        finished = torch.zeros_like(previous, dtype=torch.bool)
        generated = []
        attention_weights = []
        for _ in range(max_new_tokens):
            logits, state, weights = self.decode_step(
                previous, encoder_outputs, projected_keys, src_mask, state
            )
            logits[..., [PAD_ID, BOS_ID]] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, PAD_ID)
            generated.append(next_token)
            attention_weights.append(weights.unsqueeze(1))
            finished |= next_token.eq(EOS_ID)
            if finished.all():
                break
            previous = next_token
        return torch.cat(generated, dim=1), torch.cat(attention_weights, dim=1)
