import torch
import torch.nn as nn
from transformers import RobertaModel


class AdditiveAttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden_states, mask):
        attn_weights = self.attention(hidden_states).squeeze(-1)

        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, -1e4)

        attn_probs = torch.softmax(attn_weights, dim=-1)

        # Сохраняем вероятности, чтобы забрать их в Jupyter!

        pooled_output = torch.bmm(attn_probs.unsqueeze(1), hidden_states).squeeze(1)
        return pooled_output


class ConformerMotifBlock(nn.Module):
    def __init__(self, hidden_size, kernel_size=7):
        super().__init__()

        self.pointwise_conv1 = nn.Conv1d(hidden_size, hidden_size * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)

        self.depthwise_conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_size,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.activation = nn.SiLU()

    def forward(self, x):

        residual = x

        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = x.transpose(1, 2)

        x = self.norm(x)
        x = self.activation(x)
        return residual + x


class MiRNAInteractionHF(nn.Module):
    def __init__(
        self,
        pretrained_model_path,
        hidden_size=256,
        num_heads=8,
        dropout=0.1,
        num_decoder_layers=1,
    ):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(pretrained_model_path)

        # Проекционный слой (если RoBERTa выдает 768, а мы хотим 512 для головы)

        for param in self.encoder.parameters():
            param.requires_grad = False

        for layer in self.encoder.encoder.layer[4:]:
            for param in layer.parameters():
                param.requires_grad = True

        self.mirna_conformer = ConformerMotifBlock(hidden_size, kernel_size=5)
        self.gene_conformer = ConformerMotifBlock(hidden_size, kernel_size=7)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.cross_attention = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.pooler = AdditiveAttentionPooling(hidden_size)

    def forward(
        self, mirna_input_ids, mirna_mask, gene_input_ids, gene_mask, labels=None
    ):
        # 1. Энкодер
        mirna_hidden = self.encoder(
            input_ids=mirna_input_ids, attention_mask=mirna_mask
        ).last_hidden_state
        gene_hidden = self.encoder(
            input_ids=gene_input_ids, attention_mask=gene_mask
        ).last_hidden_state

        # Проекция к нужному размеру головы
        # mirna_hidden = self.proj(mirna_hidden)
        # gene_hidden = self.proj(gene_hidden)

        # 2. Conformer (Поиск локальных seed-мотивов через CNN)
        mirna_hidden = self.mirna_conformer(mirna_hidden)
        gene_hidden = self.gene_conformer(gene_hidden)

        # 2. Перевернутый Cross-Attention (микроРНК ищет в Гене)
        gene_key_padding_mask = gene_mask == 0
        mirna_key_padding_mask = mirna_mask == 0

        # В терминологии Декодера:
        # tgt (Target/Query) = МикроРНК (кто ищет)
        # memory (Key/Value) = Ген (где ищем)
        attn_output = self.cross_attention(
            tgt=mirna_hidden,
            memory=gene_hidden,
            tgt_key_padding_mask=mirna_key_padding_mask,
            memory_key_padding_mask=gene_key_padding_mask,
        )

        # 3. Additive Attention Pooling (только на выходе Cross-Attention)
        pooled_output = self.pooler(attn_output, mirna_mask)
        # mask_expanded = mirna_mask.unsqueeze(-1).bool()

        # Заменяем паддинги на огромное отрицательное число, чтобы они не стали максимумом
        # attn_output_masked = attn_output.masked_fill(~mask_expanded, -1e9)

        # Берем максимум по оси длины последовательности (dim=1)
        # .max() возвращает кортеж (values, indices), нам нужны только values[0]
        # pooled_output = attn_output_masked.max(dim=1)[0]

        # 4. Классификатор
        logits = self.classifier(pooled_output).squeeze(-1)

        # 5. Вычисление потерь
        loss = None
        if labels is not None:
            # .view(-1) предотвращает баг broadcasting (если labels имеет форму [B, 1], а logits [B])
            loss = self.loss_fn(logits.view(-1), labels.float().view(-1))

        return (
            {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}
        )
