_base_ = '../multi/RSCoTr_Official.py'

# Table I: Training Strategies
# 4. Weighted Random
training_strategy = 'weighted_random'
# Example: Prioritize Det > Seg > Cls
task_probs = [0.2, 0.3, 0.5] # Order: cls, seg, det (aligned with code assumption, verify in logs)
