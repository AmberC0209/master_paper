import pickle
import json
import os

def dump(obj, file, file_format=None, **kwargs):
    if file_format is None:
        if file.endswith('.json'):
            file_format = 'json'
        elif file.endswith('.pkl') or file.endswith('.pickle'):
            file_format = 'pickle'
    
    if file_format == 'json':
        with open(file, 'w') as f:
            json.dump(obj, f, **kwargs)
    elif file_format == 'pickle':
        with open(file, 'wb') as f:
            pickle.dump(obj, f, **kwargs)
    else:
        raise ValueError(f'Unsupported file format: {file_format}')

def load(file, file_format=None, **kwargs):
    if file_format is None:
        if file.endswith('.json'):
            file_format = 'json'
        elif file.endswith('.pkl') or file.endswith('.pickle'):
            file_format = 'pickle'
            
    if file_format == 'json':
        with open(file, 'r') as f:
            return json.load(f, **kwargs)
    elif file_format == 'pickle':
        with open(file, 'rb') as f:
            return pickle.load(f, **kwargs)
    else:
        raise ValueError(f'Unsupported file format: {file_format}')
