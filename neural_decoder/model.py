import torch
import math
from torch import nn

from .augmentations import GaussianSmoothing


class GRUDecoder(nn.Module):
    def __init__(
        self,
        neural_dim,
        n_classes,
        hidden_dim,
        layer_dim,
        nDays=24,
        dropout=0,
        device="cuda",
        strideLen=4,
        kernelLen=14,
        gaussianSmoothWidth=0,
        bidirectional=False,
    ):
        super(GRUDecoder, self).__init__()

        # Defining the number of layers and the nodes in each layer
        self.layer_dim = layer_dim
        self.hidden_dim = hidden_dim
        self.neural_dim = neural_dim
        self.n_classes = n_classes
        self.nDays = nDays
        self.device = device
        self.dropout = dropout
        self.strideLen = strideLen
        self.kernelLen = kernelLen
        self.gaussianSmoothWidth = gaussianSmoothWidth
        self.bidirectional = bidirectional
        self.inputLayerNonlinearity = torch.nn.Softsign()
        self.unfolder = torch.nn.Unfold(
            (self.kernelLen, 1), dilation=1, padding=0, stride=self.strideLen
        )
        self.gaussianSmoother = GaussianSmoothing(
            neural_dim, 20, self.gaussianSmoothWidth, dim=1
        )
        self.dayWeights = torch.nn.Parameter(torch.randn(nDays, neural_dim, neural_dim))
        self.dayBias = torch.nn.Parameter(torch.zeros(nDays, 1, neural_dim))

        for x in range(nDays):
            self.dayWeights.data[x, :, :] = torch.eye(neural_dim)

        self.input_dropout = nn.Dropout(p=self.dropout) if self.dropout > 0 else nn.Identity()

        # GRU layers
        self.gru_decoder = nn.GRU(
            (neural_dim) * self.kernelLen,
            hidden_dim,
            layer_dim,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
        )

        for name, param in self.gru_decoder.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        # Input layers
        for x in range(nDays):
            setattr(self, "inpLayer" + str(x), nn.Linear(neural_dim, neural_dim))

        for x in range(nDays):
            thisLayer = getattr(self, "inpLayer" + str(x))
            thisLayer.weight = torch.nn.Parameter(
                thisLayer.weight + torch.eye(neural_dim)
            )

        # rnn outputs
        # if self.bidirectional:
        #     self.fc_decoder_out = nn.Linear(
        #         hidden_dim * 2, n_classes + 1
        #     )  # +1 for CTC blank
        # else:
        #     self.fc_decoder_out = nn.Linear(hidden_dim, n_classes + 1)  # +1 for CTC blank
        gru_out_dim = hidden_dim * 2 if self.bidirectional else hidden_dim

        self.post_rnn_layernorm = nn.LayerNorm(gru_out_dim)
        self.post_rnn_dropout = nn.Dropout(p=self.dropout) if self.dropout > 0 else nn.Identity()

        self.fc_decoder_out = nn.Linear(gru_out_dim, n_classes + 1)

    def forward(self, neuralInput, dayIdx):
        neuralInput = torch.permute(neuralInput, (0, 2, 1))
        neuralInput = self.gaussianSmoother(neuralInput)
        neuralInput = torch.permute(neuralInput, (0, 2, 1))

        # apply day layer
        dayWeights = torch.index_select(self.dayWeights, 0, dayIdx)
        transformedNeural = torch.einsum(
            "btd,bdk->btk", neuralInput, dayWeights
        ) + torch.index_select(self.dayBias, 0, dayIdx)
        transformedNeural = self.inputLayerNonlinearity(transformedNeural)

        # stride/kernel
        stridedInputs = torch.permute(
            self.unfolder(
                torch.unsqueeze(torch.permute(transformedNeural, (0, 2, 1)), 3)
            ),
            (0, 2, 1),
        )
        stridedInputs = self.input_dropout(stridedInputs)
        # print("lol", self.unfolder(
        #         torch.unsqueeze(torch.permute(transformedNeural, (0, 2, 1)), 3)
        #     ).shape)
        # print("bruh", stridedInputs.shape)

        # apply RNN layer
        if self.bidirectional:
            h0 = torch.zeros(
                self.layer_dim * 2,
                transformedNeural.size(0),
                self.hidden_dim,
                device=self.device,
            ).requires_grad_()
        else:
            h0 = torch.zeros(
                self.layer_dim,
                transformedNeural.size(0),
                self.hidden_dim,
                device=self.device,
            ).requires_grad_()

        hid, _ = self.gru_decoder(stridedInputs, h0.detach())
        hid = self.post_rnn_layernorm(hid)    # normalization per time step
        hid = self.post_rnn_dropout(hid)
        # get seq
        seq_out = self.fc_decoder_out(hid)
        return seq_out

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        t = x.size(0)
        return x + self.pe[:t]


class ARDecoder(nn.Module):
    def __init__(
        self,
        neural_dim,
        n_classes,
        hidden_dim,
        layer_dim,
        nDays=24,
        dropout=0.0,
        device="cuda",
        strideLen=4,
        kernelLen=14,
        gaussianSmoothWidth=0,
        nhead=8,
        ff_mult=4,
        max_len_enc=1024,
        max_len_dec=512,
    ):
        super(ARDecoder, self).__init__()

        self.layer_dim = layer_dim
        self.hidden_dim = hidden_dim
        self.neural_dim = neural_dim
        self.n_classes = n_classes
        self.vocab_size = n_classes + 1 
        self.nDays = nDays
        self.device = device
        self.dropout = dropout
        self.strideLen = strideLen
        self.kernelLen = kernelLen
        self.gaussianSmoothWidth = gaussianSmoothWidth

        self.inputLayerNonlinearity = torch.nn.Softsign()
        self.unfolder = torch.nn.Unfold(
            (self.kernelLen, 1), dilation=1, padding=0, stride=self.strideLen
        )
        self.gaussianSmoother = GaussianSmoothing(
            neural_dim, 20, self.gaussianSmoothWidth, dim=1
        )

        self.dayWeights = torch.nn.Parameter(torch.randn(nDays, neural_dim, neural_dim))
        self.dayBias = torch.nn.Parameter(torch.zeros(nDays, 1, neural_dim))

        with torch.no_grad():
            for x in range(nDays):
                self.dayWeights.data[x, :, :] = torch.eye(neural_dim)

        self.encoder_proj = nn.Linear(neural_dim * self.kernelLen, hidden_dim)

        self.enc_pos = PositionalEncoding(hidden_dim, max_len=max_len_enc)
        self.dec_pos = PositionalEncoding(hidden_dim, max_len=max_len_dec)

        self.token_embed = nn.Embedding(self.vocab_size, hidden_dim)
        self.transformer_decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=ff_mult * hidden_dim,
            dropout=dropout,
            batch_first=False,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            self.transformer_decoder_layer, num_layers=layer_dim
        )

        self.out_proj = nn.Linear(hidden_dim, self.vocab_size)
        self.ctc_vocab_size = n_classes + 1
        self.ctc_head = nn.Linear(hidden_dim, self.ctc_vocab_size)

    def _build_causal_mask(self, T, device):
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def forward(self, neuralInput, dayIdx, tgt_tokens):
        neuralInput = torch.permute(neuralInput, (0, 2, 1))
        neuralInput = self.gaussianSmoother(neuralInput)
        neuralInput = torch.permute(neuralInput, (0, 2, 1))

        dayWeights = torch.index_select(self.dayWeights, 0, dayIdx)   # (B, D, D)
        dayBias = torch.index_select(self.dayBias, 0, dayIdx)         # (B, 1, D)
        transformedNeural = torch.einsum(
            "btd,bdk->btk", neuralInput, dayWeights
        ) + dayBias
        transformedNeural = self.inputLayerNonlinearity(transformedNeural)

        x = torch.permute(transformedNeural, (0, 2, 1))
        x = torch.unsqueeze(x, 3)
        strided = self.unfolder(x)
        strided = torch.permute(strided, (0, 2, 1))     # (B, T_enc, F * kernelLen)

        enc = self.encoder_proj(strided)                # (B, T_enc, H)
        enc = enc.transpose(0, 1)                       # (T_enc, B, H)
        enc = self.enc_pos(enc)

        ctc_logits = self.ctc_head(enc)                 # (T_enc, B, ctc_vocab_size)
        tgt_emb = self.token_embed(tgt_tokens)          # (B, T_dec, H)
        tgt_emb = tgt_emb.transpose(0, 1)               # (T_dec, B, H)
        tgt_emb = self.dec_pos(tgt_emb)

        T_dec = tgt_emb.size(0)
        tgt_mask = self._build_causal_mask(T_dec, tgt_emb.device)

        dec_out = self.transformer_decoder(
            tgt=tgt_emb,
            memory=enc,
            tgt_mask=tgt_mask,
        )                                               # (T_dec, B, H)

        logits = self.out_proj(dec_out)                 # (T_dec, B, V)
        logits = logits.transpose(0, 1)                 # (B, T_dec, V)

        return logits, ctc_logits
