import argparse
import os
import sys
import types
from importlib.machinery import SourceFileLoader
import collections

class Config(dict):
    @staticmethod
    def fromfile(filename):
        filename = os.path.abspath(os.path.expanduser(filename))
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"File not found: {filename}")
            
        cfg_dict = Config._file2dict(filename)
        return Config(cfg_dict)
    
    @staticmethod
    def _file2dict(filename):
        filename = os.path.abspath(os.path.expanduser(filename))
        # Add directory to sys.path to allow imports within config
        file_dir = os.path.dirname(filename)
        sys.path.insert(0, file_dir)
        
        try:
            temp_module_name = os.path.splitext(os.path.basename(filename))[0]
            loader = SourceFileLoader(temp_module_name, filename)
            mod = types.ModuleType(temp_module_name)
            loader.exec_module(mod)
            
            cfg_dict = {
                name: value
                for name, value in mod.__dict__.items()
                if not name.startswith('__')
            }
        finally:
            sys.path.pop(0)
        
        # Handle _base_
        if '_base_' in cfg_dict:
            base_filename = cfg_dict.pop('_base_')
            base_cfg_dict = {}
            if isinstance(base_filename, str):
                base_filename = [base_filename]
                
            for base_file in base_filename:
                base_path = os.path.join(os.path.dirname(filename), base_file)
                base_cfg = Config._file2dict(base_path)
                Config._merge_a_into_b(base_cfg, base_cfg_dict)
                
            Config._merge_a_into_b(cfg_dict, base_cfg_dict)
            cfg_dict = base_cfg_dict
            
        return cfg_dict

    @staticmethod
    def _merge_a_into_b(a, b):
        # Merge dict a into dict b. Values in a will overwrite b.
        for k, v in a.items():
            if isinstance(v, dict) and k in b and isinstance(b[k], dict):
                Config._merge_a_into_b(v, b[k])
            else:
                b[k] = v

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value
        
    def dump(self, file=None):
        import pprint
        if file is None:
            return pprint.pformat(self)
        with open(file, 'w') as f:
            f.write(pprint.pformat(self))

    def merge_from_dict(self, options):
        Config._merge_a_into_b(options, self)

class DictAction(argparse.Action):
    """
    argparse action to split an argument into KEY=VALUE form
    on the first = and append to a dictionary.
    """
    def __call__(self, parser, namespace, values, option_string=None):
        options = {}
        for kv in values:
            key, val = kv.split('=', 1)
            # Simple value parsing
            try:
                val = eval(val)
            except:
                pass
            options[key] = val
        setattr(namespace, self.dest, options)
