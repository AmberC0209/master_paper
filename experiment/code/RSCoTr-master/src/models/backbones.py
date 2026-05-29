import torch
import torch.nn as nn
from torchvision.models import swin_t, Swin_T_Weights

class SwinTransformerBackbone(nn.Module):
    def __init__(self, pretrained=True, **kwargs):
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        self.model = swin_t(weights=weights)
        # Remove head
        self.model.head = nn.Identity()
        
        # We need to extract intermediate features
        # Torchvision Swin implementation doesn't easily expose intermediates.
        # We might need to wrap features or use hooks.
        # For strict adherence, we should check how mtl used it.
        # Usually it returns a tuple of features.
        
        self.features = self.model.features
        self.norm = self.model.norm
        self.permute = self.model.permute
        
        self.out_indices = (1, 3, 5, 7) # Indices of stages in features

    def forward(self, x):
        outs = []
        # Torchvision Swin features is a Sequential of (0: PatchEmbed, 1: Stage1, 2: PatchMerger, 3: Stage2, ...)
        # Structure:
        # 0: PatchPartition + LinearEmbedding
        # 1: SwinTransformerBlock (Stage 1)
        # 2: PatchMerging
        # 3: SwinTransformerBlock (Stage 2)
        # 4: PatchMerging
        # 5: SwinTransformerBlock (Stage 3)
        # 6: PatchMerging
        # 7: SwinTransformerBlock (Stage 4)
        
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.out_indices:
                # Need to permute back to BCHW for downstream
                out = x.permute(0, 3, 1, 2)
                outs.append(out)
        
        # The last one needs norm? Torchvision does norm at end.
        # But if we take intermediates, they are un-normed?
        # Standard Swin only norms the final output.
        # For FPN, we usually take outputs of each stage.
        
        return tuple(outs)
