AGENT_REGISTRY = {}

def register(name):
    def decorator(cls):
        AGENT_REGISTRY[name] = cls
        return cls
    return decorator


def make_agent(name, *args, **kwargs):
    if name not in AGENT_REGISTRY:
        raise ValueError(f"{name} not registered")

    return AGENT_REGISTRY[name](*args, **kwargs)