_base_ = '../multi/RSCoTr_Official.py'

# Table II: Data Imbalance Robustness
# Experiment: Quarter Detection Data
data = dict(
    train=dict(
        dota=dict(root='data', split='train_quarter')
    )
)
