"""One evaluation run: the trial loop of reproduce/src/eval/active_qa.py, configured by Hydra (conf/).

    python -m experiments.run model=metatrained dataset=countries n_trials=500
"""
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf
from tqdm import trange

from dataset.common import TextDataClass
from eval.utils import get_target_condition_probs
from experiments import models
from experiments.env import QidEnv
from experiments.paths import ROOT, resolve
from experiments.selectors import SELECTORS


def load_metrics():
    # scripts/ isn't part of the installed package
    spec = importlib.util.spec_from_file_location("metrics", ROOT / "reproduce" / "scripts" / "metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_data(cfg):
    path = Path(resolve(cfg.file))
    if not path.exists():
        if not cfg.build:
            raise FileNotFoundError(f"{path} not found; see docs/experiments.md for how to build it")
        get_method(cfg.build)()
    with open(path) as f:
        return json.load(f)


def save(results, out_dir):
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    unknown = set(cfg.methods) - SELECTORS.keys()
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(SELECTORS)}")
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    device = models.pick_device(cfg.device)
    print(OmegaConf.to_yaml(cfg), f"device: {device}", sep="")

    tokenizer, model = models.load(cfg.model, device)
    answer_tokens = models.answer_tokens(tokenizer, cfg.dataset.answers)
    dataset = TextDataClass(load_data(cfg.dataset), tokenizer)
    env = QidEnv(dataset, cfg.n_targets, cfg.n_designs, cfg.dataset.split, proportion=cfg.proportion)
    embedder = None
    if "similarity" in cfg.methods:
        from eval.info_gain import QuestionEmbedder
        embedder = QuestionEmbedder(tokenizer, dataset.answer_token, device)

    # seeded after loading, as upstream, so the same seed draws the same entities and questions
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    results = {m: [] for m in cfg.methods}
    for n in trange(cfg.n_trials):
        base_context, base_designs, targets, _ = env.reset()
        base_designs_idx = env.design_idx.copy()
        for method in cfg.methods:
            env.design_idx, env.designs = base_designs_idx.copy(), base_designs.clone()
            s = SimpleNamespace(model=model, env=env, context=base_context.clone(), designs=base_designs.clone(),
                                targets=targets, answer_token=dataset.answer_token, answer_tokens=answer_tokens,
                                trial_length=cfg.trial_length, embedder=embedder)
            record, qids, scores = {}, [], {}
            for trial in range(cfg.trial_length):
                s.trial = trial
                probs, next_token = get_target_condition_probs(
                    model, s.context.repeat(targets.shape[0], 1), targets, dataset.answer_token, answer_tokens)
                correct = (next_token.to(device).unsqueeze(1) == answer_tokens.to(device)).nonzero(as_tuple=True)[1]
                record[trial] = probs.cpu().tolist()
                if trial == cfg.trial_length - 1:
                    break
                action, trial_scores = SELECTORS[method](s)
                if trial_scores is not None:
                    scores[trial] = {"QID": env.design_idx.copy(), "Score": trial_scores.cpu().tolist()}
                s.context, s.designs, qid, _ = env.step(s.context, action)
                qids.append(qid)
            record.update({"Correct Answers": correct.cpu().tolist(), "QID": qids, "Scores": scores,
                           "TargetID": env.target_idx, "Trial Length": cfg.trial_length})
            results[method].append(record)
        if (n + 1) % cfg.save_every == 0:
            save(results, out_dir)

    save(results, out_dir)
    table = load_metrics().table([out_dir / "results.json"])
    table.to_csv(out_dir / "metrics.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
