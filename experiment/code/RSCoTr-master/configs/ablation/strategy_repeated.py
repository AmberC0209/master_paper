_base_ = '../multi/RSCoTr_Official.py'

# Table I: Training Strategies
# 2. Repeated Sequence
training_strategy = 'repeated_sequence'
# Example: Train cls twice, then seg twice, then det once
repeated_sequence = ['cls', 'cls', 'seg', 'seg', 'det']
