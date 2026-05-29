_base_ = '../multi/RSCoTr_Official.py'

# Fig 9: Loss Sensitivity
# Case 1: lambda_cls=0.1, lambda_seg=0.1, lambda_det=1.0
loss_weights = dict(
    cls=0.1,
    seg=0.1,
    det=1.0
)
