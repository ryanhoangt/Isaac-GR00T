import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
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
from gr00t.data.memory_transform import MEMORY_KEYS
from gr00t.model.history_context import FrameSampContext
from gr00t.model.action_head.memory import MemoryFeatureEncoder
from gr00t.rag.history import policy_history_spec, staged_cross_attention_split


class RAVLADataCollator(DefaultDataCollator):
    def __init__(self, *args, require_memory_key=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.require_memory_key = require_memory_key

    def __call__(self, features):
        supplied = ["memory_key" in feature for feature in features]
        if any(supplied) and not all(supplied):
            raise ValueError("Mixed canonical and instruction memory keys in one batch")
        if self.require_memory_key and not all(supplied):
            raise ValueError("Canonical memory lookup requires memory_key from the dataset")
        tasks = []
        for feature in features:
            if all(supplied):
                task = feature["memory_key"]
                if not isinstance(task, str) or not task.strip():
                    raise ValueError("Invalid canonical memory key")
            else:
                text = feature["eagle_content"]["text_list"][0]
                task = text.split("<image-1><image-2>")[1].split("<|im_end|>")[0]
            tasks.append(task)

        clean = [{key: value for key, value in feature.items() if key != "memory_key"} for feature in features]
        batch = super().__call__(clean)
        batch["tasks"] = tasks

        return batch


class RAVLA(GR00T_N1_5):
    def __init__(
        self,
        config,
        local_model_path,
        margin=0.0,
        lambda_=0.0,
        mask_padding=None,
        history_config=None,
        history_integration=None,
        flow_init=None,
    ):
        saved_flow_init = getattr(config, "ravla_flow_init", None)
        if saved_flow_init is not None and flow_init is not None and saved_flow_init != flow_init:
            raise ValueError("Checkpoint and requested flow initialization differ")
        flow_init = flow_init or saved_flow_init or "retrieved"
        if flow_init not in ("retrieved", "gaussian"):
            raise ValueError("flow_init must be retrieved or gaussian")
        config.ravla_flow_init = flow_init
        saved_history = getattr(config, "ravla_history_config", None)
        saved_integration = getattr(config, "ravla_history_integration", "concat")
        if (
            saved_history is not None
            and history_integration is not None
            and history_integration != saved_integration
        ):
            raise ValueError("Checkpoint and requested policy history integration differ")
        if history_config is not None:
            if saved_history is not None and saved_history != history_config:
                raise ValueError("Checkpoint and requested policy history configuration differ")
            config.ravla_history_config = copy.deepcopy(history_config)
        history_config = getattr(config, "ravla_history_config", None)
        integration = history_integration or saved_integration
        dit_config = config.action_head_cfg["diffusion_model_cfg"]
        inner_dim = dit_config.get("num_attention_heads", 8) * dit_config.get("attention_head_dim", 64)
        policy_spec = policy_history_spec(history_config, integration, inner_dim=inner_dim)
        if history_config is not None:
            config.ravla_history_integration = integration
        if integration == "modulation":
            fusion = policy_spec["fusion_config"]
            recorded = getattr(config, "ravla_history_fusion_config", None)
            if recorded is not None and recorded != fusion:
                raise ValueError("Checkpoint history fusion configuration differs")
            config.ravla_history_fusion_config = copy.deepcopy(fusion)
        super().__init__(config, local_model_path)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = RAVLAActionHead(
            action_head_cfg,
            margin,
            lambda_,
            history_config=history_config,
            history_integration=integration,
            flow_init=flow_init,
        )
        if mask_padding is not None:
            config.ravla_mask_padding = mask_padding
        self.action_head.model.mask_padding = getattr(config, "ravla_mask_padding", False)
        if history_config is not None and not self.action_head.model.mask_padding:
            raise ValueError("History policy requires padding-aware RA-VLA")

    def set_retrieval_components(self, retriever, memory, k):
        if getattr(self.config, "ravla_history_config", None) != getattr(retriever, "history_config", None):
            raise ValueError("Policy and retriever history configurations must match")
        self.retriever = [retriever.eval().requires_grad_(False)]
        self.memory = memory
        self.k = k

    def init_new_weights(self):
        xavier_normal_(self.action_head.ret_action_encoder.weight)
        constant_(self.action_head.ret_action_encoder.bias, 0)
        normal_(self.action_head.ret_position_embedding.weight, mean=0.0, std=0.02)
        if self.action_head.history_context is not None:
            self.action_head.history_context.reset_parameters()
        if self.action_head.memory_encoder is not None:
            self.action_head.memory_encoder.reset_parameters()
            for block in self.action_head.model.transformer_blocks:
                block.memory_modulation.reset_parameters()

    @torch.no_grad()
    def augment_inputs(self, inputs):
        tasks = inputs.pop("tasks")
        queries = self.retriever[0](self, inputs)

        guided = getattr(self.action_head, "prior_guidance", None) is not None
        result = (
            retrieve_from_memory(
                self.memory, self.k, tasks, queries, return_similarities=True, return_pixels=False
            )
            if guided
            else retrieve_from_memory(self.memory, self.k, tasks, queries, return_pixels=False)
        )
        if guided:
            result, similarities = result
            inputs["retrieval_similarity"] = similarities.mean(1)
        (_, _, ret_actions), (ret_backbone_features, ret_backbone_attention_masks) = result
        # inputs["action"]: (    B, 16, 32)
        #      ret_actions: (B * k, 16, 32)

        inputs["ret_actions"] = ret_actions
        inputs["ret_backbone_output"] = BatchFeature(
            data={
                "backbone_features": ret_backbone_features,
                "backbone_attention_mask": ret_backbone_attention_masks,
            }
        )
        return inputs

    def prepare_input(self, inputs):
        backbone_inputs, action_inputs = super().prepare_input(inputs)
        if "retrieval_similarity" in inputs:
            # Keep confidence resolution when GR00T casts other inputs to BF16.
            action_inputs["retrieval_similarity"] = inputs["retrieval_similarity"].to(
                device=self.device, dtype=torch.float32
            )
        return backbone_inputs, action_inputs

    def forward(self, inputs):
        inputs = self.augment_inputs(inputs)
        return super().forward(inputs)

    @torch.no_grad()
    def get_action(self, inputs):
        inputs = self.augment_inputs(inputs)
        return super().get_action(inputs)


class RAVLAActionHead(FlowmatchingActionHead):
    def __init__(
        self,
        config,
        margin=0.0,
        lambda_=0.0,
        history_config=None,
        history_integration="concat",
        flow_init="retrieved",
    ):
        if flow_init not in ("retrieved", "gaussian"):
            raise ValueError("flow_init must be retrieved or gaussian")
        super().__init__(config)
        self.flow_init = flow_init
        self.prior_guidance = None  # Runtime inference setting, not checkpoint weights.
        self.model = RAVLADiT(**config.diffusion_model_cfg)
        self.model.staged_history_split = (
            staged_cross_attention_split(config.diffusion_model_cfg) if history_integration == "staged" else None
        )

        cross_attention_dim = config.diffusion_model_cfg["cross_attention_dim"]
        self.ret_action_encoder = nn.Linear(config.action_dim, cross_attention_dim)
        self.ret_position_embedding = nn.Embedding(config.action_horizon, cross_attention_dim)
        self.history_integration = history_integration
        self.history_config = copy.deepcopy(history_config)
        self.history_context = (
            FrameSampContext(history_config, cross_attention_dim)
            if history_config and history_integration in ("concat", "staged")
            else None
        )
        self.memory_encoder = None
        spec = policy_history_spec(history_config, history_integration, inner_dim=self.model.inner_dim)
        if history_config and history_integration == "modulation":
            self.memory_encoder = MemoryFeatureEncoder(spec["fusion_config"])
            self.model.enable_memory(spec["fusion_config"])
            self.memory_encoder.requires_grad_(self.tune_diffusion_model)

        self.margin = margin
        self.lambda_ = lambda_

    def set_trainable_parameters(self, tune_projector, tune_diffusion_model):
        super().set_trainable_parameters(tune_projector, tune_diffusion_model)
        for name in ("history_context", "memory_encoder"):
            module = getattr(self, name, None)
            if module is not None:
                module.requires_grad_(tune_diffusion_model)

    def set_frozen_modules_to_eval_mode(self):
        super().set_frozen_modules_to_eval_mode()
        if self.training and not self.tune_diffusion_model:
            for name in ("history_context", "memory_encoder"):
                module = getattr(self, name, None)
                if module is not None:
                    module.eval()

    def prepare_policy_history(self, backbone_output, action_input):
        if self.history_integration == "staged":
            if not getattr(self.model, "mask_padding", False):
                raise ValueError("Staged history requires padding-aware attention")
            current = backbone_output["backbone_features"]
            features, mask = self.history_context(
                current, backbone_output["backbone_attention_mask"], action_input
            )
            # Reuse the naive projection, but keep history out of the current
            # stream so late blocks cannot attend directly to history tokens.
            length = current.shape[1]
            return backbone_output, {
                "history_hidden_states": features[:, length:],
                "history_attention_mask": mask[:, length:],
            }
        if self.memory_encoder is None:
            return self.append_history(backbone_output, action_input), {}
        if not getattr(self.model, "mask_padding", False):
            raise ValueError("History modulation requires padding-aware attention")
        if set(MEMORY_KEYS) - action_input.keys():
            raise ValueError("History policy requires all FrameSamp input fields")
        device, dtype = (
            self.memory_encoder.encoder_static.weight.device,
            self.memory_encoder.encoder_static.weight.dtype,
        )
        images, positions, mask = (torch.as_tensor(action_input[k], device=device) for k in MEMORY_KEYS)
        config = self.history_config
        batch = len(backbone_output["backbone_features"])
        if (
            images.shape != (batch, config["budget"], config["memory_feature"]["img"]["input_dim"])
            or positions.shape != (batch, config["budget"], config["memory_feature"]["pos"]["input_dim"])
            or mask.dtype != torch.bool
            or mask.shape != images.shape[:2]
            or not mask.any(-1).all()
        ):
            raise ValueError("History modulation image/position/mask differs from checkpoint settings")
        images = images.detach().to(dtype).masked_fill(~mask[..., None], 0)
        positions = positions.detach().to(dtype).masked_fill(~mask[..., None], 0)
        if not torch.isfinite(images).all() or not torch.isfinite(positions).all():
            raise ValueError("Observed history features must be finite")
        # Autocast can return BF16 memory features while FP32 learned future
        # tokens promote the DiT inputs. Match their dtype without detaching.
        tokens = self.memory_encoder(images, positions).to(self.future_tokens.weight.dtype)
        return backbone_output, {"memory_tokens": tokens, "memory_mask": mask}

    def append_history(self, backbone_output, action_input):
        module = getattr(self, "history_context", None)
        if module is None:
            if any(key in action_input for key in MEMORY_KEYS):
                raise ValueError("Current-only policy received history fields")
            return backbone_output
        if not getattr(self.model, "mask_padding", False):
            raise ValueError("History context requires padding-aware attention")
        features, mask = module(
            backbone_output["backbone_features"], backbone_output["backbone_attention_mask"], action_input
        )
        backbone_output["backbone_features"] = features
        backbone_output["backbone_attention_mask"] = mask
        return backbone_output

    def process_backbone_output(self, backbone_output):
        if not getattr(self.model, "mask_padding", False):
            return super().process_backbone_output(backbone_output)
        # The VL self-attention has absolute positions and no padding-mask API.
        # Process equal-length, unpadded sequences together, then restore layout.
        features = backbone_output["backbone_features"]
        valid = backbone_output["backbone_attention_mask"].bool()
        lengths = valid.sum(-1)
        if not lengths.all():
            raise ValueError("Backbone context must contain valid tokens")
        output = None
        for length in lengths.unique().tolist():
            rows = (lengths == length).nonzero(as_tuple=True)[0]
            packed = features[rows][valid[rows]].reshape(len(rows), length, features.shape[-1])
            processed = self.vl_self_attention(self.vlln(packed))
            # FP32 layer norms/residuals can promote BF16 encoder features under
            # autocast. Preserve the processed dtype when restoring padding.
            if output is None:
                output = processed.new_zeros(features.shape)
            padded = processed.new_zeros(features[rows].shape).masked_scatter(
                valid[rows].unsqueeze(-1).expand_as(features[rows]), processed.reshape(-1)
            )
            output = output.index_copy(0, rows, padded)
        backbone_output["backbone_features"] = output
        return backbone_output

    def initial_flow_state(self, ret_actions, batch_size):
        """Choose the flow source; retrieved actions still condition the DiT in both modes."""
        if self.flow_init == "gaussian":
            return torch.randn(
                batch_size,
                self.config.action_horizon,
                self.config.action_dim,
                device=self.device,
                dtype=self.dtype,
            )
        return ret_actions.reshape(batch_size, -1, self.config.action_horizon, self.config.action_dim).mean(1)

    def forward(self, backbone_output, action_input):
        if self.prior_guidance is not None:
            raise ValueError("Prior guidance is inference-only")
        self.set_frozen_modules_to_eval_mode()

        ret_actions = action_input.pop("ret_actions")
        ret_backbone_output = action_input.pop("ret_backbone_output")

        backbone_output = self.process_backbone_output(backbone_output)
        ret_backbone_output = self.process_backbone_output(ret_backbone_output)
        backbone_output, memory_kwargs = self.prepare_policy_history(backbone_output, action_input)

        ret_action_features = self.ret_action_encoder(ret_actions)
        ret_action_features += self.ret_position_embedding.weight.unsqueeze(0)

        states, actions = action_input.state, action_input.action
        embodiment_ids = action_input.embodiment_id

        B, L, D = actions.shape
        noise = self.initial_flow_state(ret_actions, B)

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
            **memory_kwargs,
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
            **memory_kwargs,
        )
        preds_r = self.action_decoder(hidden_states_r, embodiment_ids)
        pred_velocity_r = preds_r[:, -L:]

        action_mask = action_input.action_mask
        mse = F.mse_loss(pred_velocity.float(), velocity.float(), reduction="none") * action_mask
        mse_r = F.mse_loss(pred_velocity_r.float(), velocity.float(), reduction="none") * action_mask
        mse_loss = mse.sum() / action_mask.sum()

        mse = mse.sum((1, 2)) / action_mask.sum((1, 2))
        mse_r = mse_r.sum((1, 2)) / action_mask.sum((1, 2))
        margin_loss = (self.margin - (mse_r - mse)).clamp(min=0).mean()

        loss = mse_loss + self.lambda_ * margin_loss
        return BatchFeature(
            data={
                "mse_loss": mse_loss,
                "margin_loss": margin_loss,
                "loss": loss,
            }
        )

    @torch.no_grad()
    def get_action(self, backbone_output, action_input):
        if self.prior_guidance is not None and self.flow_init != "gaussian":
            raise ValueError("Prior guidance requires a Gaussian-trained checkpoint")
        ret_actions = action_input.pop("ret_actions")
        ret_backbone_output = action_input.pop("ret_backbone_output")

        backbone_output = self.process_backbone_output(backbone_output)
        ret_backbone_output = self.process_backbone_output(ret_backbone_output)
        backbone_output, memory_kwargs = self.prepare_policy_history(backbone_output, action_input)

        ret_action_features = self.ret_action_encoder(ret_actions)
        ret_action_features += self.ret_position_embedding.weight.unsqueeze(0)

        states = action_input.state
        embodiment_ids = action_input.embodiment_id

        B, L = states.shape[0], self.config.action_horizon
        actions = self.initial_flow_state(ret_actions, B)
        start = None
        if self.prior_guidance is not None:
            prior = ret_actions.reshape(B, -1, L, self.config.action_dim).mean(1)
            actions, start = self.prior_guidance.initialize(
                actions, prior, action_input.pop("retrieval_similarity", None)
            )

        state_features = self.state_encoder(states, embodiment_ids)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for i in range(num_steps):
            if start is None:
                t_discretized = torch.full(
                    (B,), int(i / num_steps * self.num_timestep_buckets), device=self.device
                )
            else:
                t = start + (1 - start) * (i / num_steps)
                t_discretized = (t * self.num_timestep_buckets).long()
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
                **memory_kwargs,
            )
            preds = self.action_decoder(hidden_states, embodiment_ids)
            pred_velocity = preds[:, -L:]

            if start is None:
                actions = actions + dt * pred_velocity
            else:
                delta = (pred_velocity.float() * ((1 - start) * dt)[:, None, None]).to(actions.dtype)
                actions = actions + delta
        return BatchFeature(data={"action_pred": actions})


class RAVLADiT(DiT):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        encoder_attention_mask=None,
        timestep=None,
        return_all_hidden_states=False,
        ret_encoder_hidden_states=None,
        ret_encoder_attention_mask=None,
        ret_action_features=None,
        ret_random=False,
        memory_tokens=None,
        memory_mask=None,
        history_hidden_states=None,
        history_attention_mask=None,
    ):
        split = getattr(self, "staged_history_split", None)
        if split is not None:
            if (
                not getattr(self, "mask_padding", False)
                or history_hidden_states is None
                or history_attention_mask is None
                or history_hidden_states.ndim != 3
                or history_hidden_states.shape[0] != hidden_states.shape[0]
                or history_hidden_states.shape[-1] != encoder_hidden_states.shape[-1]
                or history_attention_mask.shape != history_hidden_states.shape[:2]
                or history_attention_mask.dtype != torch.bool
                or not history_attention_mask.any(-1).all()
            ):
                raise ValueError("Staged attention requires valid projected history and padding masks")
        elif history_hidden_states is not None or history_attention_mask is not None:
            raise ValueError("Separate history context requires staged integration")
        memory_kwargs = self._memory_kwargs(hidden_states, memory_tokens, memory_mask)
        t_embeds = self.timestep_encoder(timestep)

        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        ret_encoder_hidden_states = ret_encoder_hidden_states.contiguous()
        ret_action_features = ret_action_features.contiguous()

        all_hidden_states = [hidden_states]

        ret_encoder_hidden_states = torch.cat([ret_encoder_hidden_states, ret_action_features], dim=1)

        k = len(ret_encoder_hidden_states) // len(encoder_hidden_states)
        ret_masks = None
        if getattr(self, "mask_padding", False):
            if encoder_attention_mask is None or ret_encoder_attention_mask is None:
                raise ValueError("Padding-aware RA-VLA requires query and memory masks")
            encoder_attention_mask = encoder_attention_mask.bool()
            ret_masks = torch.cat(
                [
                    ret_encoder_attention_mask.bool(),
                    torch.ones(ret_action_features.shape[:2], dtype=torch.bool, device=ret_action_features.device),
                ],
                dim=1,
            )
        if ret_random:
            ret_encoder_hidden_states = ret_encoder_hidden_states.roll(k, dims=0)
            if ret_masks is not None:
                ret_masks = ret_masks.roll(k, dims=0)

        ret_encoder_hidden_states = [ret_encoder_hidden_states[i::k] for i in range(k)]
        if ret_masks is not None:
            ret_masks = [ret_masks[i::k] for i in range(k)]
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
                hidden_states = block(hidden_states, temb=t_embeds, **memory_kwargs)
            else:
                index = ret_encoder_hidden_states_indices[block_index // 2]
                early_history = split is not None and block_index // 2 < split
                extra_context = history_hidden_states if early_history else ret_encoder_hidden_states[index]
                extra_mask = history_attention_mask if early_history else (ret_masks[index] if ret_masks else None)
                cat_encoder_hidden_states = torch.cat([encoder_hidden_states, extra_context], dim=1)
                hidden_states = block(
                    hidden_states,
                    encoder_hidden_states=cat_encoder_hidden_states,
                    attention_mask=(
                        torch.cat([encoder_attention_mask, extra_mask], dim=1)[:, None, :]
                        if ret_masks is not None
                        else None
                    ),
                    temb=t_embeds,
                    **memory_kwargs,
                )
            all_hidden_states.append(hidden_states)

        shift, scale = self.proj_out_1(F.silu(t_embeds)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        hidden_states = self.proj_out_2(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
