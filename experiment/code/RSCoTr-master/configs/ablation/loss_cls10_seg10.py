_base_ = '../multi/RSCoTr_Official.py'

# Fig 9: Loss Sensitivity
# Case 3: lambda_cls=10.0, lambda_seg=10.0, lambda_det=1.0
loss_weights = dict(
    cls=10.0,
    seg=10.0,
    det=1.0
)
