"""根据 v4b 基准配置生成评审建议的消融实验配置。"""
import copy
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "configs", "config_sass_v4b.yaml")
OUT_DIR = os.path.join(ROOT, "configs", "ablation")


def load_base():
    with open(BASE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save(name, cfg):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(path)


def main():
    base = load_base()
    base["model"]["diagnose"] = True

    for lam in ["0.0", "0.2", "0.4", "0.6", "0.8"]:
        cfg = copy.deepcopy(base)
        cfg["model"]["junction_guidance_weight"] = float(lam)
        save(f"lambda_{lam.replace('.', '')}", cfg)

    cfg = copy.deepcopy(base)
    cfg["model"]["oracle_guidance"] = True
    save("oracle_junction", cfg)

    for nb, tag in [(1, "main_only"), (2, "main_cross"), (3, "main_cross_junction")]:
        cfg = copy.deepcopy(base)
        cfg["model"]["num_branches"] = nb
        save(f"branch_{tag}", cfg)

    cfg = copy.deepcopy(base)
    cfg["data"]["junction_cluster"] = True
    save("junction_cluster", cfg)

    cfg = copy.deepcopy(base)
    cfg["data"]["junction_soft"] = True
    save("junction_soft", cfg)

    for seed in [43, 44]:
        cfg = copy.deepcopy(base)
        cfg["train"]["seed"] = seed
        save(f"seed_{seed}", cfg)

    variants = {
        "loss_only_bridge": dict(use_bridge=True, aux_quiz_weight=0.0,
                                 use_aux_cldice=False, aux_cldice_weight=0.0,
                                 junction_weight=0.0),
        "loss_only_cldice": dict(use_bridge=False, aux_quiz_weight=0.0,
                                 use_aux_cldice=True, aux_cldice_weight=0.3,
                                 junction_weight=0.0),
        "loss_bridge_cldice": dict(use_bridge=True, aux_quiz_weight=0.2,
                                   use_aux_cldice=True, aux_cldice_weight=0.3,
                                   junction_weight=0.0),
        "loss_no_junction": dict(junction_weight=0.0),
        "loss_no_cldice": dict(use_aux_cldice=False, aux_cldice_weight=0.0),
        "loss_no_bridge": dict(use_bridge=False, aux_quiz_weight=0.0),
    }
    for name, updates in variants.items():
        cfg = copy.deepcopy(base)
        cfg["loss"].update(updates)
        save(name, cfg)


if __name__ == "__main__":
    main()
