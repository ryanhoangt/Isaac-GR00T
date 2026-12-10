from copy import deepcopy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_normal_, constant_, normal_
from transformers.feature_extraction_utils import BatchFeature
from gr00t.model.transforms import DefaultDataCollator
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.action_head.flow_matching_action_head import (
    FlowmatchingActionHeadConfig,
    FlowmatchingActionHead,
)
from gr00t.model.action_head.cross_attention_dit import DiT
from gr00t.rag.retriever import retrieve_from_memory
from gr00t.rag.global_context import GlobalTaskPerceiver, collate_global_demonstrations
from gr00t.rag.global_conditioning import GatedGlobalCrossAttention
from gr00t.rag.delta_reconstruction import FeatureDeltaDecoder
from gr00t.rag.support_memory import SCHEMA_VERSION, VIEW_KEYS


class RAVLADataCollator(DefaultDataCollator):
    def __call__(self, features):
        tasks = []
        for feature in features:
            text = feature["eagle_content"]["text_list"][0]
            task = text.split("<image-1><image-2>")[1].split("<|im_end|>")[0]
            tasks.append(task)

        batch = super().__call__(features)
        batch["tasks"] = tasks

        return batch


class RAVLA(GR00T_N1_5):
    def __init__(self, config, local_model_path, margin=0.0, lambda_=0.0):
        super().__init__(config, local_model_path)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = RAVLAActionHead(action_head_cfg, margin, lambda_)
        if getattr(config, "global_context_cfg", None) is not None:
            self.enable_global_context(**config.global_context_cfg)
        if getattr(config, "delta_reconstruction_cfg", None) is not None:
            self.enable_delta_reconstruction(**config.delta_reconstruction_cfg)

    def enable_global_context(self, perceiver_config=None, attention_dim=512, attention_heads=8):
        """Add only new modules after loading a local RA-VLA checkpoint.

        The resulting config is saved by save_pretrained and reconstructs the
        global modules on reload. Do not call init_new_weights for this warm start.
        """
        if getattr(self, "k", 1) != 1:
            raise ValueError("Global context currently supports top-k=1 only")
        self.action_head.enable_global_context(perceiver_config, attention_dim, attention_heads)
        self.config.global_context_cfg = deepcopy(self.action_head.global_context_cfg)

    def enable_delta_reconstruction(self, weight=0.1, heads=8):
        self.action_head.enable_delta_reconstruction(weight, heads)
        self.config.delta_reconstruction_cfg = deepcopy(self.action_head.delta_reconstruction_cfg)

    def set_global_memory(self, cache):
        """Attach frozen descriptors; trainable global tokens are never cached."""
        if self.action_head.global_context_cfg is None or getattr(self, "k", 1) != 1:
            raise ValueError("Enable global context with top-k=1 before attaching its memory")
        if cache["schema_version"] != SCHEMA_VERSION or cache["view_keys"] != list(VIEW_KEYS):
            raise ValueError("Unsupported global feature cache version or camera order")
        self.global_memory = cache["demonstrations"]
        self.global_memory_is_tokens = False

    def set_global_token_memory(self, cache):
        """Attach validated per-demo deployment tokens instead of raw descriptors."""
        if self.action_head.global_context_cfg is None or getattr(self, "k", 1) != 1:
            raise ValueError("Enable global context with top-k=1 before attaching tokens")
        if cache.get("kind") != "gl_vla_global_tokens" or cache.get("schema_version") != 1:
            raise ValueError("Unsupported global token cache")
        if cache["global_context_cfg"] != self.action_head.global_context_cfg or cache["view_keys"] != list(VIEW_KEYS):
            raise ValueError("Global token architecture or camera order differs")
        config = self.action_head.global_context_cfg["perceiver_config"]
        for record in cache["demonstrations"].values():
            tokens = record["tokens"]
            if tokens.shape != (config["num_latents"], config["dim"]) or tokens.requires_grad or not torch.isfinite(tokens).all():
                raise ValueError("Global token shape or values are invalid")
        self.global_memory = cache["demonstrations"]
        self.global_memory_is_tokens = True

    def prepare_input(self, inputs):
        # Keep raw support positions in FP32 and compute trainable global tokens
        # later in the action head, outside augment_inputs' no_grad context.
        global_inputs = {key: inputs[key] for key in ("global_context", "global_tokens") if key in inputs}
        local_inputs = {key: value for key, value in inputs.items() if key not in global_inputs}
        backbone_inputs, action_inputs = super().prepare_input(local_inputs)
        for key, value in global_inputs.items():
            if key == "global_context":
                action_inputs[key] = {name: tensor.to(self.device) for name, tensor in value.items()}
            else:
                action_inputs[key] = value.to(self.device)
        return backbone_inputs, action_inputs

    def set_retrieval_components(self, retriever, memory, k):
        if self.action_head.global_context_cfg is not None and k != 1:
            raise ValueError("Global context currently supports top-k=1 only")
        self.retriever = [retriever]
        self.memory = memory
        self.k = k

    def init_new_weights(self):
        xavier_normal_(self.action_head.ret_action_encoder.weight)
        constant_(self.action_head.ret_action_encoder.bias, 0)
        normal_(self.action_head.ret_position_embedding.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def augment_inputs(self, inputs):
        tasks = inputs.pop("tasks")
        auto_global = hasattr(self, "global_memory")
        cached_tokens = auto_global and getattr(self, "global_memory_is_tokens", False)
        if cached_tokens and self.training:
            raise ValueError("Precomputed global tokens are inference-only; train with frozen descriptors")
        if auto_global and ("global_context" in inputs or "global_tokens" in inputs):
            raise ValueError("Automatic global lookup cannot be combined with manual global inputs")
        queries = self.retriever[0](self, inputs)

        retrieved = retrieve_from_memory(self.memory, self.k, tasks, queries, return_indices=auto_global)
        (_, _, ret_actions), (ret_backbone_features, ret_backbone_attention_masks) = retrieved[:2]
        if auto_global:
            records = []
            for task, indices in zip(tasks, retrieved[2]):
                row = indices[0]
                record = self.global_memory[int(self.memory[task]["demo_ids"][row])]
                if record["task"] != task or any(
                    record[key] != int(self.memory[task][column][row])
                    for key, column in (("trajectory_id", "trajectory_ids"), ("dataset_id", "dataset_ids"))
                ):
                    raise ValueError("Retrieved segment and global demo provenance differ")
                records.append(record)
            if cached_tokens:
                inputs["global_tokens"] = torch.stack([record["tokens"] for record in records])
            else:
                inputs["global_context"] = collate_global_demonstrations(records)
        # inputs["action"]: (    B, 16, 32)
        #      ret_actions: (B * k, 16, 32)

        inputs["ret_actions"] = ret_actions
        inputs["ret_backbone_output"] = BatchFeature(data={
            "backbone_features": ret_backbone_features,
            "backbone_attention_mask": ret_backbone_attention_masks,
        })
        return inputs

    def forward(self, inputs):
        inputs = self.augment_inputs(inputs)
        return super().forward(inputs)

    @torch.no_grad()
    def get_action(self, inputs):
        inputs = self.augment_inputs(inputs)
        return super().get_action(inputs)


class RAVLAActionHead(FlowmatchingActionHead):
    def __init__(self, config, margin=0.0, lambda_=0.0):
        super().__init__(config)
        self.model = RAVLADiT(**config.diffusion_model_cfg)

        cross_attention_dim = config.diffusion_model_cfg["cross_attention_dim"]
        self.ret_action_encoder = nn.Linear(config.action_dim, cross_attention_dim)
        self.ret_position_embedding = nn.Embedding(config.action_horizon, cross_attention_dim)

        self.margin = margin
        self.lambda_ = lambda_
        self.global_context_cfg = None
        self.delta_reconstruction_cfg = None

    def enable_global_context(self, perceiver_config=None, attention_dim=512, attention_heads=8):
        if self.global_context_cfg is not None:
            raise ValueError("Global context is already enabled")
        perceiver_config = {
            "input_dim": self.config.backbone_embedding_dim, "dim": 512,
            "num_latents": 16, "depth": 2, "heads": 8, "num_views": 2,
            "ff_mult": 4, "temporal_scale": 1000.0, **(perceiver_config or {}),
        }
        if perceiver_config["input_dim"] != self.config.backbone_embedding_dim:
            raise ValueError("Perceiver input dimension must match frozen backbone features")
        perceiver = GlobalTaskPerceiver(**perceiver_config).to(device=self.device, dtype=self.dtype)
        self.model.enable_global_context(perceiver.dim, attention_dim, attention_heads)
        self.global_perceiver = perceiver
        self.global_perceiver.train(self.training)
        self.global_context_cfg = {
            "perceiver_config": perceiver_config,
            "attention_dim": attention_dim, "attention_heads": attention_heads,
        }

    def enable_delta_reconstruction(self, weight=0.1, heads=8):
        if self.global_context_cfg is None or self.delta_reconstruction_cfg is not None:
            raise ValueError("Enable global context first and add the delta decoder only once")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Delta weight must be finite and nonnegative")
        config = self.global_context_cfg["perceiver_config"]
        self.feature_delta_decoder = FeatureDeltaDecoder(
            input_dim=config["input_dim"], dim=config["dim"], heads=heads,
            num_views=config["num_views"], temporal_scale=config["temporal_scale"],
        ).to(device=self.device, dtype=self.dtype)
        self.feature_delta_decoder.train(self.training)
        self.delta_reconstruction_cfg = {"weight": weight, "heads": heads}

    def _prepare_global_tokens(self, action_input):
        context = action_input.pop("global_context", None)
        tokens = action_input.pop("global_tokens", None)
        if self.global_context_cfg is None:
            if context is not None or tokens is not None:
                raise ValueError("Enable global context before supplying global inputs")
            return None
        if (context is None) == (tokens is None):
            raise ValueError("Supply exactly one of global_context or global_tokens")
        if context is not None:
            tokens = self.global_perceiver(**context)
        expected = (action_input["state"].shape[0], self.global_context_cfg["perceiver_config"]["dim"])
        if tokens.ndim != 3 or (tokens.shape[0], tokens.shape[-1]) != expected or tokens.shape[1] == 0:
            raise ValueError("Global tokens must match the action batch and configured context dimension")
        return tokens

    def forward(self, backbone_output, action_input):
        self.set_frozen_modules_to_eval_mode()
        delta_context = action_input.get("global_context")
        global_tokens = self._prepare_global_tokens(action_input)
        delta_stats = {}
        if self.delta_reconstruction_cfg is not None:
            if delta_context is None:
                raise ValueError("Delta training requires raw global_context, not cached tokens")
            delta_stats = self.feature_delta_decoder(global_tokens, **delta_context)

        ret_actions = action_input.pop("ret_actions")
        ret_backbone_output = action_input.pop("ret_backbone_output")

        backbone_output = self.process_backbone_output(backbone_output)
        ret_backbone_output = self.process_backbone_output(ret_backbone_output)

        ret_action_features = self.ret_action_encoder(ret_actions)
        ret_action_features += self.ret_position_embedding.weight.unsqueeze(0)

        states, actions = action_input.state, action_input.action
        embodiment_ids = action_input.embodiment_id

        B, L, D = actions.shape
        k = ret_actions.shape[0] // B
        noise = ret_actions.reshape(B, k, L, D).mean(1)

        t = self.sample_time(B, dtype=self.dtype, device=self.device)
        noisy_actions = t[:, None, None] * actions + (1 - t[:, None, None]) * noise
        velocity = actions - noise

        t_discretized = (t * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_actions, t_discretized, embodiment_ids)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(L, device=self.device)
            pos_embeds = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embeds

        state_features = self.state_encoder(states, embodiment_ids)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
        input_embeds = torch.cat([state_features, future_tokens, action_features], dim=1)

        hidden_states = self.model(
            hidden_states=input_embeds,
            encoder_hidden_states=backbone_output.backbone_features,
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            ret_encoder_hidden_states=ret_backbone_output.backbone_features,
            ret_encoder_attention_mask=ret_backbone_output.backbone_attention_mask,
            ret_action_features=ret_action_features,
            timestep=t_discretized,
            global_tokens=global_tokens,
        )
        preds = self.action_decoder(hidden_states, embodiment_ids)
        pred_velocity = preds[:, -L:]

        hidden_states_r = self.model(
            hidden_states=input_embeds,
            encoder_hidden_states=backbone_output.backbone_features,
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            ret_encoder_hidden_states=ret_backbone_output.backbone_features,
            ret_encoder_attention_mask=ret_backbone_output.backbone_attention_mask,
            ret_action_features=ret_action_features,
            timestep=t_discretized,
            ret_random=True,
            global_tokens=global_tokens,
        )
        preds_r = self.action_decoder(hidden_states_r, embodiment_ids)
        pred_velocity_r = preds_r[:, -L:]

        action_mask = action_input.action_mask
        mse = F.mse_loss(pred_velocity, velocity, reduction="none") * action_mask
        mse_r = F.mse_loss(pred_velocity_r, velocity, reduction="none") * action_mask
        mse_loss = mse.sum() / action_mask.sum()

        mse = mse.sum((1, 2)) / action_mask.sum((1, 2))
        mse_r = mse_r.sum((1, 2)) / action_mask.sum((1, 2))
        margin_loss = (self.margin - (mse_r - mse)).clamp(min=0).mean()

        loss = mse_loss  + self.lambda_ * margin_loss
        if delta_stats:
            delta_stats["action_loss"] = loss
            loss = loss + self.delta_reconstruction_cfg["weight"] * delta_stats["delta_loss"]
        return BatchFeature(data={
            "mse_loss": mse_loss,
            "margin_loss": margin_loss,
            "loss": loss,
            **delta_stats,
        })

    @torch.no_grad()
    def get_action(self, backbone_output, action_input):
        global_tokens = self._prepare_global_tokens(action_input)
        ret_actions = action_input.pop("ret_actions")
        ret_backbone_output = action_input.pop("ret_backbone_output")

        backbone_output = self.process_backbone_output(backbone_output)
        ret_backbone_output = self.process_backbone_output(ret_backbone_output)

        ret_action_features = self.ret_action_encoder(ret_actions)
        ret_action_features += self.ret_position_embedding.weight.unsqueeze(0)

        states = action_input.state
        embodiment_ids = action_input.embodiment_id

        B, L, D = states.shape[0], self.config.action_horizon, self.config.action_dim
        k = ret_actions.shape[0] // B
        actions = ret_actions.reshape(B, k, L, D).mean(1)

        state_features = self.state_encoder(states, embodiment_ids)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = i / num_steps
            t_discretized = int(t * self.num_timestep_buckets)
            t_discretized = torch.full((B,), t_discretized, device=self.device)
            action_features = self.action_encoder(actions, t_discretized, embodiment_ids)

            if self.config.add_pos_embed:
                pos_ids = torch.arange(L, device=self.device)
                pos_embeds = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embeds

            input_embeds = torch.cat([state_features, future_tokens, action_features], dim=1)

            hidden_states = self.model(
                hidden_states=input_embeds,
                encoder_hidden_states=backbone_output.backbone_features,
                encoder_attention_mask=backbone_output.backbone_attention_mask,
                ret_encoder_hidden_states=ret_backbone_output.backbone_features,
                ret_encoder_attention_mask=ret_backbone_output.backbone_attention_mask,
                ret_action_features=ret_action_features,
                timestep=t_discretized,
                global_tokens=global_tokens,
            )
            preds = self.action_decoder(hidden_states, embodiment_ids)
            pred_velocity = preds[:, -L:]

            actions = actions + dt * pred_velocity
        return BatchFeature(data={"action_pred": actions})


class RAVLADiT(DiT):
    def enable_global_context(self, context_dim=512, attention_dim=512, attention_heads=8):
        if hasattr(self, "global_attentions"):
            raise ValueError("Global attention is already enabled")
        reference = next(self.parameters())
        self.global_attentions = nn.ModuleDict({
            str(i): GatedGlobalCrossAttention(self.inner_dim, context_dim, attention_dim, attention_heads)
            for i in range(len(self.transformer_blocks))
            if not (i % 2 == 1 and self.config.interleave_self_attention)
        }).to(device=reference.device, dtype=reference.dtype)
        self.global_attentions.train(self.training)

    def forward(
        self, hidden_states, encoder_hidden_states, encoder_attention_mask=None,
        timestep=None, return_all_hidden_states=False,
        ret_encoder_hidden_states=None, ret_encoder_attention_mask=None,
        ret_action_features=None, ret_random=False, global_tokens=None,
    ):
        t_embeds = self.timestep_encoder(timestep)

        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        ret_encoder_hidden_states = ret_encoder_hidden_states.contiguous()
        ret_action_features = ret_action_features.contiguous()

        all_hidden_states = [hidden_states]

        ret_encoder_hidden_states = torch.cat(
            [ret_encoder_hidden_states, ret_action_features], dim=1)

        k = len(ret_encoder_hidden_states) // len(encoder_hidden_states)
        if global_tokens is not None:
            if not hasattr(self, "global_attentions"):
                raise ValueError("Enable global attention before supplying global tokens")
            if k != 1:
                raise ValueError("Global context currently supports top-k=1 only")
        if ret_random:
            ret_encoder_hidden_states = ret_encoder_hidden_states.roll(k, dims=0)
            if global_tokens is not None:
                # Preserve the inherited irrelevant-context pairing: the full
                # demo must follow its local segment when RA-VLA rolls a batch.
                global_tokens = global_tokens.roll(1, dims=0)

        ret_encoder_hidden_states = [ret_encoder_hidden_states[i::k] for i in range(k)]
        # NOTE: hard-coded indices, num_layers(=16)
        ret_encoder_hidden_states_indices = {
            1: [0, 0, 0, 0, 0, 0, 0, 0],
            2: [1, 1, 1, 1, 0, 0, 0, 0],
            3: [2, 2, 1, 1, 1, 0, 0, 0],
            4: [3, 3, 2, 2, 1, 1, 0, 0],
            5: [4, 3, 2, 2, 1, 1, 0, 0],
            6: [5, 4, 3, 2, 1, 1, 0, 0],
            7: [6, 5, 4, 3, 2, 1, 0, 0],
            8: [7, 6, 5, 4, 3, 2, 1, 0],
        }[k]

        for block_index, block in enumerate(self.transformer_blocks):
            if block_index % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    temb=t_embeds
                )
            else:
                # NOTE: WHY encoder_attention_mask=None?
                index = ret_encoder_hidden_states_indices[block_index // 2]
                cat_encoder_hidden_states = torch.cat(
                    [encoder_hidden_states, ret_encoder_hidden_states[index]], dim=1)
                hidden_states = block(
                    hidden_states,
                    encoder_hidden_states=cat_encoder_hidden_states,
                    temb=t_embeds,
                )
                if global_tokens is not None:
                    hidden_states = self.global_attentions[str(block_index)](hidden_states, global_tokens)
            all_hidden_states.append(hidden_states)

        shift, scale = self.proj_out_1(F.silu(t_embeds)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        hidden_states = self.proj_out_2(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
