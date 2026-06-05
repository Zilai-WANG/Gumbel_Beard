"""Model components for BEARD pretraining.

Contains:

  * :class:`WhisperEncoderWithBESTRQ` -- a Whisper encoder extended with a
    BEST-RQ prediction head and an optional learnable layer-selection mechanism
    (Gumbel-softmax mixture over candidate layers).
  * :class:`RandomProjectionQuantizer` -- the frozen random-projection quantiser
    that produces BEST-RQ target codes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.whisper.modeling_whisper import WhisperEncoder

from transformers.utils import (
    logging,
)

from transformers.models.whisper.configuration_whisper import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperAttention

try:
    from transformers.models.whisper.modeling_whisper import WhisperFlashAttention2
except ImportError:
    WhisperFlashAttention2 = None

try:
    from transformers.models.whisper.modeling_whisper import WhisperSdpaAttention
except ImportError:
    WhisperSdpaAttention = None


logger = logging.get_logger(__name__)

WHISPER_ATTENTION_CLASSES = {
    "eager": WhisperAttention,
}
if WhisperFlashAttention2 is not None:
    WHISPER_ATTENTION_CLASSES["flash_attention_2"] = WhisperFlashAttention2
if WhisperSdpaAttention is not None:
    WHISPER_ATTENTION_CLASSES["sdpa"] = WhisperSdpaAttention

class WhisperEncoderWithBESTRQ(WhisperEncoder):
    """Whisper encoder with a BEST-RQ head and optional learnable layer selection.

    Args:
        config: Whisper configuration.
        layer_to_compute_similarity: Index of the encoder layer used as the
            ``inner`` representation for distillation / BEST-RQ when
            ``layer_selection == "fixed"``.
        num_codebooks: Number of BEST-RQ codes. If ``None``, the BEST-RQ head is
            not created (e.g. for the frozen teacher).
        layer_selection: Either ``"fixed"`` or ``"learnable_gumbel"``. In the
            learnable mode a weight is learned over ``candidate_layers`` (via an
            annealed Gumbel-softmax) and the inner representation is their
            weighted mixture.
        candidate_layers: Encoder layer indices eligible for selection. Defaults
            to all layers.
        gumbel_tau: Initial Gumbel-softmax temperature (learnable_gumbel only).
        gumbel_hard: Whether to use straight-through hard samples.
        return_candidate_hidden_states: Whether to stack and return the hidden
            states of all candidate layers (required by the learnable mode).
    """

    def __init__(
        self,
        config: WhisperConfig,
        layer_to_compute_similarity: int | None = None,
        num_codebooks: int | None = None,
        layer_selection: str = "fixed",
        candidate_layers: list[int] | None = None,
        gumbel_tau: float = 1.0,
        gumbel_hard: bool = True,
        return_candidate_hidden_states: bool = False,
    ):
        super().__init__(config)
        self.layer_to_compute_similarity = layer_to_compute_similarity

        self.layer_selection = layer_selection
        self.return_candidate_hidden_states = return_candidate_hidden_states

        if candidate_layers is None:
            candidate_layers = list(range(len(self.layers)))
        self.candidate_layers = list(candidate_layers)
        self._candidate_layer_set = set(self.candidate_layers)

        self.gumbel_tau = float(gumbel_tau)
        self.gumbel_hard = bool(gumbel_hard)

        if self.layer_selection != "fixed":
            self.layer_logits = nn.Parameter(torch.zeros(len(self.candidate_layers), dtype=torch.float32))
        else:
            self.layer_logits = None

        self.num_codebooks = num_codebooks
        if num_codebooks is not None:
            self.ln = nn.LayerNorm(config.d_model)
            self.output_to_quant = nn.Linear(
                config.d_model, num_codebooks, bias=False
            )

    def set_gumbel_tau(self, tau: float):
        self.gumbel_tau = float(tau)

    def _layer_weights(self):
        if self.layer_logits is None:
            return None

        if self.layer_selection == "learnable_gumbel":
            # Use Gumbel-Softmax during training; fall back to Softmax in eval for determinism.
            if self.training:
                return F.gumbel_softmax(
                    self.layer_logits,
                    tau=max(self.gumbel_tau, 1e-6),
                    hard=self.gumbel_hard,
                    dim=-1,
                )
            return F.softmax(self.layer_logits, dim=-1)

        raise ValueError(f"Unknown layer_selection: {self.layer_selection}")
        
    def forward(
        self,
        input_features,
        attention_mask=None,
        head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        r"""
        Args:
            input_features (`torch.LongTensor` of shape `(batch_size, feature_size, sequence_length)`):
                Float values of mel features extracted from the raw speech waveform. Raw speech waveform can be
                obtained by loading a `.flac` or `.wav` audio file into an array of type `List[float]` or a
                `numpy.ndarray`, *e.g.* via the soundfile library (`pip install soundfile`). To prepare the array into
                `input_features`, the [`AutoFeatureExtractor`] should be used for extracting the mel features, padding
                and conversion into a tensor of type `torch.FloatTensor`. See [`~WhisperFeatureExtractor.__call__`]
            attention_mask (`torch.Tensor`)`, *optional*):
                Whisper does not support masking of the `input_features`, this argument is preserved for compatibility,
                but it is not used. By default the silence in the input log mel spectrogram are ignored.
            head_mask (`torch.Tensor` of shape `(encoder_layers, encoder_attention_heads)`, *optional*):
                Mask to nullify selected heads of the attention modules. Mask values selected in `[0, 1]`:

                - 1 indicates the head is **not masked**,
                - 0 indicates the head is **masked**.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        """

        expected_seq_length = self.config.max_source_positions * self.conv1.stride[0] * self.conv2.stride[0]
        if input_features.shape[-1] != expected_seq_length:
            raise ValueError(
                f"Whisper expects the mel input features to be of length {expected_seq_length}, but found {input_features.shape[-1]}. Make sure to pad the input mel features to {expected_seq_length}."
            )

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        inputs_embeds = nn.functional.gelu(self.conv1(input_features))
        inputs_embeds = nn.functional.gelu(self.conv2(inputs_embeds))

        inputs_embeds = inputs_embeds.permute(0, 2, 1)
        embed_pos = self.embed_positions.weight

        hidden_states = inputs_embeds + embed_pos
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        inner_hidden_states = None
        candidate_hidden_states = {} if self.return_candidate_hidden_states else None

        # check if head_mask has a correct number of layers specified if desired
        if head_mask is not None:
            assert head_mask.size()[0] == (
                len(self.layers)
            ), f"The head_mask should be specified for {len(self.layers)} layers, but it is for {head_mask.size()[0]}."

        for idx, encoder_layer in enumerate(self.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            # add LayerDrop (see https://arxiv.org/abs/1909.11556 for description)
            to_drop = False
            if self.training:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:  # skip the layer
                    to_drop = True

            if to_drop:
                layer_outputs = (hidden_states, None)
            else:
                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                        encoder_layer.__call__,
                        hidden_states,
                        None,
                        (head_mask[idx] if head_mask is not None else None),
                        output_attentions,
                    )
                else:
                    layer_outputs = encoder_layer(
                        hidden_states,
                        None,
                        layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                        output_attentions=output_attentions,
                    )

            hidden_states = layer_outputs[0]

            if idx == self.layer_to_compute_similarity:
                inner_hidden_states = hidden_states

            if candidate_hidden_states is not None and idx in self._candidate_layer_set:
                candidate_hidden_states[idx] = hidden_states

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        candidate_stack = None
        layer_weights = None
        if candidate_hidden_states is not None:
            candidate_stack = torch.stack([candidate_hidden_states[i] for i in self.candidate_layers], dim=0)

        if self.layer_selection != "fixed":
            if candidate_stack is None:
                raise RuntimeError("layer_selection != 'fixed' requires return_candidate_hidden_states=True")
            layer_weights = self._layer_weights()
            # BEST-RQ consumes the weighted-SUM of candidate-layer representations.
            # (Inner distillation instead uses a weighted sum of per-layer losses;
            # see compute_distillation_losses in training.py.)
            inner_hidden_states = (layer_weights.view(-1, 1, 1, 1) * candidate_stack).sum(dim=0)

        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        to_quant = None
        if self.num_codebooks is not None:
            to_quant = self.output_to_quant(self.ln(inner_hidden_states))

        return hidden_states, inner_hidden_states, to_quant, candidate_stack, layer_weights
    
    def load_encoder_weights(self, state_dict):
        """
        Load the encoder weights from a state dictionary.
        """
        # Load the filtered state dictionary into the encoder
        self.load_state_dict(state_dict=state_dict, strict=False)
    

class RandomProjectionQuantizer(nn.Module):
    """
    Random-projection BEST-RQ quantiser.

    Args
    ----
    input_features_dim : int   # per-frame feature size (e.g. 80 mel bins)
    num_codebooks      : int   # C = number of discrete codes
    codebook_size      : int   # D = dimension of each code vector (the proj dim)

    Forward
    -------
    input_values : (B, L, F)   # batch, time, feature
    Returns      : (B, L)      # hard code-IDs 0 … C-1
    """
    def __init__(self, input_features_dim: int,
                 num_codebooks: int,
                 codebook_size: int):
        super().__init__()

        self.ln = nn.LayerNorm(input_features_dim, elementwise_affine=False)
        self.input_dim = input_features_dim
        self.cb_dim = codebook_size
        self.cb_vocab = num_codebooks

        # Section 3.1 "projection matrix A use Xavier initialization"
        P_init = torch.empty((self.input_dim, self.cb_dim))
        self.register_buffer("P", nn.init.xavier_uniform_(P_init))

        # normalize random matrix for codebook
        self.register_buffer("CB", F.normalize(torch.randn(self.cb_vocab, self.cb_dim)))

    def forward(self, x):
        """Forward the latent vector to obtain a quantised output"""
        x = self.ln(x)
        x = F.normalize(x @ self.P, dim=2)  # (B, L, cb_dim), unit norm
        # With unit-norm vectors, argmin L2 distance == argmax dot product.
        sim = torch.matmul(x, self.CB.t())  # (B, L, C)
        return sim.argmax(dim=-1)
    def forward_with_logits(self, x):
        """Return raw codebook similarity logits (B, L, num_codebooks) for confidence scoring."""
        x = self.ln(x)
        x = F.normalize(x @ self.P, dim=2)
        return torch.matmul(x, self.CB.t())
