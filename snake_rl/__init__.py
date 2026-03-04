from .snake_env import SnakeEnv, Direction, Action, Point

_LAZY_IMPORTS = {
    "Renderer": (".renderer", "Renderer"),
    "Linear_QNet": (".model", "Linear_QNet"),
    "QTrainer": (".model", "QTrainer"),
    "DQNAgent": (".agent", "DQNAgent"),
}


def __getattr__(name):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        import importlib

        module = importlib.import_module(module_path, __name__)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SnakeEnv", "Direction", "Action", "Point",
    "Renderer", "Linear_QNet", "QTrainer", "DQNAgent",
]
