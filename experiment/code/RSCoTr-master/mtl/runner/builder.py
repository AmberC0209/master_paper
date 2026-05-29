from .runner import Runner

def build_runner(cfg, default_args=None):
    if default_args is None:
        default_args = {}
    
    runner_type = cfg.get('type', 'EpochBasedRunner')
    
    # We essentially map everything to our custom Runner for now
    # In a real scenario, we would distinguish between EpochBasedRunner and IterBasedRunner
    
    runner = Runner(
        model=default_args.get('model'),
        optimizer=default_args.get('optimizer'),
        work_dir=default_args.get('work_dir'),
        logger=default_args.get('logger'),
        meta=default_args.get('meta')
    )
    
    if 'max_epochs' in cfg:
        runner.max_epochs = cfg['max_epochs']
        
    return runner
