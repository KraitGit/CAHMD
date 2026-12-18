"""CAHMD predictor for image-report pairs: ViT patches and BERT tokens fused by a DiT backbone."""

import torch
import torch.nn as nn

from src.backbone import DiTBackbone
from src.model import CAHMD
from tasks.image.model import ImageOutputClamp, unpatchify


class ImageTextTransformer(CAHMD):
    """Images are continuous coordinates, report tokens are discrete coordinates.

    The latent of a token is its (frozen) BERT word embedding. Text enters the
    backbone through the BERT encoder, with masked tokens replaced by [MASK];
    a masked position additionally receives a projection of its latent z_t.
    """

    def __init__(
        self,
        schedules,
        image_shape,
        text,
        patch_size=16,
        d_model=768,
        n_layers=15,
        n_heads=12,
        dropout=0.1,
        freeze_text_encoder=True,
        partition_image="block",
        partition_text="coordinate",
        max_block=32,
        train_clamp="none",
    ):
        from transformers import AutoModel

        C, H, W = image_shape
        length = text.max_length
        super().__init__(
            schedules, C * H * W, length, latent_dim=d_model, image_shape=image_shape,
            partition_cont=partition_image, partition_disc=partition_text, max_block=max_block,
        )
        self.patch_size = patch_size
        self.output_clamp = ImageOutputClamp(train_clamp)
        self.freeze_text_encoder = freeze_text_encoder

        # Image tokens.
        self.vit_patch_embed = nn.Conv2d(2 * C + 1, d_model, kernel_size=patch_size, stride=patch_size)
        nn.init.trunc_normal_(self.vit_patch_embed.weight, std=0.02)
        nn.init.zeros_(self.vit_patch_embed.bias)
        self.img_pos_emb = nn.Parameter(torch.zeros(1, (H // patch_size) * (W // patch_size), d_model))
        nn.init.trunc_normal_(self.img_pos_emb, std=0.02)
        self.img_norm = nn.LayerNorm(d_model)

        # Text tokens.
        self.text_encoder = AutoModel.from_pretrained(text.model_name, low_cpu_mem_usage=True)
        self.text_encoder.pooler = None
        if getattr(self.text_encoder, "use_kernels", False):  # keep the stock PyTorch layers
            self.text_encoder.set_use_kernels(False)
        if freeze_text_encoder:
            self.text_encoder.requires_grad_(False)
        self.word_embeddings = [self.text_encoder.get_input_embeddings()]  # not registered twice
        if self.word_embeddings[0].embedding_dim != d_model:
            raise ValueError(f"model.d_model must equal the text encoder width ({self.word_embeddings[0].embedding_dim})")
        self.txt_phi_mask = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.txt_mask_emb = nn.Embedding(length, d_model)
        self.txt_pos_emb = nn.Embedding(length, d_model)
        nn.init.trunc_normal_(self.txt_mask_emb.weight, std=0.02)
        nn.init.trunc_normal_(self.txt_pos_emb.weight, std=0.02)
        self.txt_norm = nn.LayerNorm(d_model)

        self.backbone = DiTBackbone(d_model, n_layers, n_heads, dropout)
        self.img_head = nn.Linear(d_model, C * patch_size * patch_size)
        self.txt_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, text.vocab_size),
        )

        # [PAD] / [CLS] / [SEP] are never masked; they and [MASK] are never sampled.
        special = torch.tensor([text.pad_token_id, text.cls_token_id, text.sep_token_id], dtype=torch.long)
        allowed = torch.ones((1, text.vocab_size), dtype=torch.bool)
        allowed[:, special] = False
        allowed[:, text.mask_token_id] = False
        self.pad_token_id, self.sep_token_id, self.mask_token_id = text.pad_token_id, text.sep_token_id, text.mask_token_id
        self.mask_tokens = torch.full((length,), text.mask_token_id, dtype=torch.long)
        self.register_buffer("special_tokens", special, persistent=False)
        self.register_buffer("allowed_tokens", allowed, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_text_encoder:
            self.text_encoder.eval()
        return self

    def embed_tokens(self, tokens):
        return self.word_embeddings[0](tokens)

    def corruptible(self, x_disc):
        return ~torch.isin(x_disc, self.special_tokens)

    def _segment_ids(self, tokens):
        """0 for the findings (up to the first [SEP]), 1 for the impression, 0 for padding."""
        length = tokens.shape[1]
        is_sep = tokens == self.sep_token_id
        first_sep = torch.where(is_sep.any(dim=1), is_sep.float().argmax(dim=1), torch.full_like(tokens[:, 0], length - 1))
        segment = (torch.arange(length, device=tokens.device).unsqueeze(0) > first_sep.unsqueeze(1)).long()
        return torch.where(tokens == self.pad_token_id, torch.zeros_like(segment), segment)

    def denoise(self, x_cont, z_cont, mask_cont, x_disc, z_disc, mask_disc, t):
        batch = t.shape[0]
        shape = (batch, *self.image_shape)

        pixel_mask = mask_cont.view(shape).any(dim=1, keepdim=True).to(x_cont.dtype)
        inputs = torch.cat([x_cont.view(shape), z_cont.view(shape), pixel_mask], dim=1)
        img_tokens = self.img_norm(self.vit_patch_embed(inputs).flatten(2).transpose(1, 2))
        img_tokens = img_tokens + self.img_pos_emb.to(img_tokens.dtype)
        dtype = img_tokens.dtype

        masked = mask_disc.unsqueeze(-1).to(dtype)
        mask_embedding = self.word_embeddings[0].weight[self.mask_token_id].view(1, 1, -1).to(dtype)
        bert_inputs = (1.0 - masked) * self.embed_tokens(x_disc).to(dtype) + masked * mask_embedding
        context = self.text_encoder(
            inputs_embeds=bert_inputs.to(self.text_encoder.embeddings.LayerNorm.weight.dtype),
            attention_mask=(x_disc != self.pad_token_id).long(),
            token_type_ids=self._segment_ids(x_disc),
            return_dict=True,
        ).last_hidden_state.to(dtype)
        latent_tokens = self.txt_phi_mask(z_disc.to(dtype)) + self.txt_mask_emb.weight.to(dtype)
        txt_tokens = self.txt_norm(context + masked * latent_tokens) + self.txt_pos_emb.weight.to(dtype)

        h = self.backbone(torch.cat([img_tokens, txt_tokens], dim=1), t, self.schedules.T)
        n_patches = img_tokens.shape[1]
        patches = self.output_clamp(self.img_head(h[:, :n_patches]))
        pred_cont = unpatchify(patches, self.image_shape, self.patch_size).to(x_cont.dtype)
        logits = self.txt_head(h[:, n_patches:] + context)
        return pred_cont, logits
