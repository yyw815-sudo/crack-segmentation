"""配置加载工具：读取 YAML 并转成可点访问的 SimpleNamespace。"""
import yaml
from types import SimpleNamespace


def load_config(path: str) -> SimpleNamespace:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _dict_to_ns(cfg)


def _dict_to_ns(d):
    """递归把 dict 转成 SimpleNamespace，方便 cfg.data.root 这样访问。"""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_dict_to_ns(x) for x in d]
    return d


def save_config(cfg, path: str):
    """把配置对象存回 yaml（记录实验用）。"""
    def _ns_to_dict(o):
        if isinstance(o, SimpleNamespace):
            return {k: _ns_to_dict(v) for k, v in vars(o).items()}
        if isinstance(o, list):
            return [_ns_to_dict(x) for x in o]
        return o
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_ns_to_dict(cfg), f, allow_unicode=True, sort_keys=False)
