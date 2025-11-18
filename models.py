# models.py
import torch
import torch.nn as nn

class PatchEmbedding3D(nn.Module):
    def __init__(self, in_channels=1, embed_dim=128,
                 patch_size=(16, 16, 16),
                 volume_size=(96, 128, 128)):
        super().__init__()
        self.patch_size = patch_size
        self.volume_size = volume_size

        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        num_patches = (volume_size[0] // patch_size[0]) * \
                      (volume_size[1] // patch_size[1]) * \
                      (volume_size[2] // patch_size[2])
        self.num_patches = num_patches

    def forward(self, x):
        # x: (B, C, Z, Y, X)
        x = self.proj(x)                    # (B, embed_dim, Z', Y', X')
        x = x.flatten(2).transpose(1, 2)    # (B, N, embed_dim)
        return x


class ClinPatchAD(nn.Module):
    """
    ClinPatch-AD: patch-based 3D Transformer with clinical fusion and MMSE head.
    """
    def __init__(self,
                 in_channels=1,
                 volume_size=(96, 128, 128),
                 patch_size=(16, 16, 16),
                 embed_dim=128,
                 depth=4,
                 num_heads=8,
                 num_classes=3,
                 clinical_dim=3,    # [age, sex, mmse_input]
                 use_clinical=True):
        super().__init__()
        self.use_clinical = use_clinical

        self.patch_embed = PatchEmbedding3D(
            in_channels=in_channels,
            embed_dim=embed_dim,
            patch_size=patch_size,
            volume_size=volume_size
        )
        self.num_patches = self.patch_embed.num_patches

        # Tokens: [CLS] + patches (+ [CLIN])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        extra_tokens = 1 + (1 if use_clinical else 0)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + extra_tokens, embed_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth
        )

        if use_clinical:
            self.clinical_proj = nn.Sequential(
                nn.Linear(clinical_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim)
            )

        self.norm = nn.LayerNorm(embed_dim)
        self.head_cls = nn.Linear(embed_dim, num_classes)
        self.head_mmse = nn.Linear(embed_dim, 1)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.head_cls.weight)
        nn.init.zeros_(self.head_cls.bias)
        nn.init.xavier_uniform_(self.head_mmse.weight)
        nn.init.zeros_(self.head_mmse.bias)

    def forward(self, x, clinical=None):
        """
        x: (B, 1, Z, Y, X)
        clinical: (B, clinical_dim)
        """
        B = x.size(0)
        patch_tokens = self.patch_embed(x)   # (B, N, embed_dim)

        cls_token = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        tokens = [cls_token, patch_tokens]

        if self.use_clinical and clinical is not None:
            clin_token = self.clinical_proj(clinical).unsqueeze(1)  # (B, 1, embed_dim)
            tokens.append(clin_token)

        tokens = torch.cat(tokens, dim=1)   # (B, 1+N(+1), embed_dim)
        tokens = tokens + self.pos_embed[:, :tokens.size(1), :]

        x_enc = self.transformer(tokens)    # (B, 1+N(+1), embed_dim)
        cls = self.norm(x_enc[:, 0])        # (B, embed_dim)

        logits = self.head_cls(cls)         # (B, num_classes)
        mmse_pred = self.head_mmse(cls).squeeze(-1)  # (B,)

        return logits, mmse_pred


class Baseline3DCNN(nn.Module):
    """
    Simple 3D CNN baseline for AD classification.
    """
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(2),
        )
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        logits = self.classifier(x)
        return logits
