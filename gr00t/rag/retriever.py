import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import normalize, cross_entropy, cosine_similarity as F_cosine_similarity
from transformers import BertConfig, BertPreTrainedModel
from transformers.models.bert.modeling_bert import BertEncoder


def get_config(args):
    config = BertConfig(
        hidden_size=args["hidden_size"],
        num_hidden_layers=args["num_hidden_layers"],
        num_attention_heads=args["num_attention_heads"],
        intermediate_size=args["intermediate_size"],
        llm_hidden_size=args["llm_hidden_size"],
        history_config=args.get("history_config"),
        args=args,
    )
    return config


def retrieve_from_memory(memory, k, tasks, queries, *, return_similarities=False, return_pixels=True):
    """Retrieve context; policies can omit unused image gathering/concatenation."""
    ret_keys, ret_pixel_values, ret_actions = [], [], []
    ret_backbone_features, ret_backbone_attention_masks = [], []
    similarities = []

    for task, query in zip(tasks, queries):
        scores = query @ memory[task]["keys"].T
        indices = scores.topk(k).indices.tolist()

        keys = memory[task]["keys"][indices]
        if return_similarities:
            # Keep existing ranking; score selected keys in FP32 to avoid
            # flattening small confidence differences with BF16 rounding.
            similarities.append(F_cosine_similarity(query.float().unsqueeze(0), keys.float(), dim=-1))
        actions = memory[task]["action"][indices]

        ret_keys.append(keys)
        if return_pixels:
            ret_pixel_values.append(memory[task]["pixel_values"][indices].flatten(0, 1))
        ret_actions.append(actions)

        features = memory[task]["backbone_features"][indices]
        attention_masks = memory[task]["backbone_attention_mask"][indices]

        ret_backbone_features.extend(list(features))
        ret_backbone_attention_masks.extend(list(attention_masks))

    ret_keys = torch.concat(ret_keys)
    ret_pixel_values = torch.concat(ret_pixel_values) if return_pixels else None
    ret_actions = torch.concat(ret_actions)

    ret_backbone_features = pad_sequence(ret_backbone_features, batch_first=True, padding_side="left")
    ret_backbone_attention_masks = pad_sequence(
        ret_backbone_attention_masks, batch_first=True, padding_side="left"
    )

    result = ((ret_keys, ret_pixel_values, ret_actions), (ret_backbone_features, ret_backbone_attention_masks))
    return (result, torch.stack(similarities)) if return_similarities else result


def retrieve_from_memory_traj(memory, k, tasks, queries):
    ret_actions = []

    for task, query in zip(tasks, queries):
        scores = query @ memory[task]["keys"].T
        indices = scores.topk(k).indices.tolist()

        actions = [memory[task]["action"][i] for i in indices]
        ret_actions.append(actions)

    return ret_actions


class RetrieverWrapperWithHead(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.linear = nn.Linear(config.llm_hidden_size, config.hidden_size)
        self.encoder = BertEncoder(config)
        self.history_config = getattr(config, "history_config", None)
        if self.history_config is not None:
            from gr00t.data.memory_config import validate_memory_config

            validate_memory_config(self.history_config)
            features = self.history_config["memory_feature"]
            self.history_image_projection = nn.Linear(features["img"]["input_dim"], config.hidden_size)
            if self.history_config["use_pos_emb"]:
                self.history_position_projection = nn.Linear(
                    features["pos"]["input_dim"], config.hidden_size, bias=False
                )
            self.history_stream_embedding = nn.Embedding(2, config.hidden_size)
            nn.init.normal_(self.history_stream_embedding.weight, std=config.initializer_range)

    def average_pooling(self, last_hidden_state, attention_mask):
        masked = last_hidden_state.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
        return masked.sum(1) / attention_mask.sum(1)[:, None]

    def encode_tokens(self, llm_embeds, attention_mask, history=None):
        """Encode frozen image/text tokens plus an optional causal FrameSamp prefix.

        History is concatenated outside Eagle, so its frozen language model is
        never run on the extra tokens. The caller supplies each row's own prefix.
        This entry point also permits diagnostics to hold current tokens fixed.
        """
        if (history is not None) != (self.history_config is not None):
            raise ValueError("History inputs must match the retriever checkpoint's history_config")
        device, dtype = self.linear.weight.device, self.linear.weight.dtype
        llm_embeds = llm_embeds.detach().to(device=device, dtype=dtype)
        attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        if llm_embeds.ndim != 3 or attention_mask.shape != llm_embeds.shape[:2]:
            raise ValueError("Expected current tokens [batch,tokens,width] and matching mask")
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every observation needs at least one current image/text token")
        hidden_states = self.linear(llm_embeds.masked_fill(~attention_mask[..., None], 0))
        if history is not None:
            from gr00t.data.memory_transform import MEMORY_KEYS

            if set(MEMORY_KEYS) - history.keys():
                raise ValueError("Missing history fields for the history-conditioned retriever")
            images, positions, mask = (torch.as_tensor(history[key], device=device) for key in MEMORY_KEYS)
            features = self.history_config["memory_feature"]
            if (
                images.ndim != 3
                or images.shape[0] != len(llm_embeds)
                or images.shape[2] != features["img"]["input_dim"]
                or positions.shape != (*images.shape[:2], features["pos"]["input_dim"])
                or mask.shape != images.shape[:2]
                or images.shape[1] > self.history_config["budget"]
                or mask.dtype != torch.bool
            ):
                raise ValueError("History image/position/mask shapes or dtype differ from checkpoint settings")
            if not mask.any(dim=1).all():
                raise ValueError("Every observation needs at least one valid history token")
            # Sanitize padding before projections: even NaN padding must have
            # no effect on activations, gradients or valid-token pooling.
            images = images.detach().to(dtype).masked_fill(~mask[..., None], 0)
            positions = positions.detach().to(dtype).masked_fill(~mask[..., None], 0)
            if not torch.isfinite(images).all() or not torch.isfinite(positions).all():
                raise ValueError("Observed history features must be finite")
            history_states = self.history_image_projection(images)
            if self.history_config["use_pos_emb"]:
                history_states = history_states + self.history_position_projection(positions)
            streams = self.history_stream_embedding.weight
            hidden_states = torch.cat([hidden_states + streams[0], history_states + streams[1]], dim=1)
            attention_mask = torch.cat([attention_mask, mask], dim=1)

        extended_mask = self.get_extended_attention_mask(attention_mask, attention_mask.shape)
        last_hidden_state = self.encoder(hidden_states, extended_mask)[0]
        return normalize(self.average_pooling(last_hidden_state, attention_mask), p=2, dim=-1)

    def current_tokens(self, vla, inputs):
        """Reuse RA-VLA's frozen pre-LLM image/text embedding path."""
        with torch.no_grad():
            backbone_inputs, _ = vla.prepare_input(inputs)
            pixel_values = backbone_inputs["eagle_pixel_values"]
            input_ids = backbone_inputs["eagle_input_ids"]
            attention_mask = backbone_inputs["eagle_attention_mask"]

            vit_embeds = vla.backbone.eagle_model.extract_feature(pixel_values)
            llm_embeds = vla.backbone.eagle_model.get_input_embeddings()(input_ids)

            B, L, D = llm_embeds.shape
            llm_embeds = llm_embeds.reshape(B * L, D)
            selected = input_ids.reshape(B * L) == vla.backbone.eagle_model.image_token_index

            llm_embeds[selected] = llm_embeds[selected] * 0.0 + vit_embeds.reshape(-1, D)
            llm_embeds = llm_embeds.reshape(B, L, D)

        return llm_embeds, attention_mask

    def forward(self, vla, inputs):
        from gr00t.data.memory_transform import MEMORY_KEYS

        history = {key: inputs[key] for key in MEMORY_KEYS if key in inputs}
        if self.history_config is not None and len(history) != len(MEMORY_KEYS):
            raise ValueError("Missing history fields for the history-conditioned retriever")
        if self.history_config is None and history:
            raise ValueError("Current-only retriever received history fields; select a history checkpoint")
        llm_embeds, attention_mask = self.current_tokens(vla, inputs)
        return self.encode_tokens(llm_embeds, attention_mask, history or None)

    def compute_simclr_loss(self, vl_embeds, temperature):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if vl_embeds.ndim != 2 or len(vl_embeds) < 4 or len(vl_embeds) % 2:
            raise ValueError("Expected two equal halves containing at least two positive pairs")
        # Keep similarity logits/loss in FP32 even when encoder weights are BF16.
        y_pred = (vl_embeds.float() @ vl_embeds.float().T) / temperature
        y_pred.fill_diagonal_(torch.finfo(y_pred.dtype).min)
        y = torch.arange(len(vl_embeds), device=vl_embeds.device).roll(len(vl_embeds) // 2)
        return cross_entropy(y_pred, y)
