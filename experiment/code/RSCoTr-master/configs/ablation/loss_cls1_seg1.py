_base_ = '../multi/RSCoTr_Official.py'

# Fig 9: Loss Sensitivity
# Case 2: lambda_cls=1.0, lambda_seg=1.0, lambda_det=1.0
loss_weights = dict(
    cls=1.0,
    seg=1.0,
    det=1.0
)
