"""One evaluation run: the trial loop of reproduce/src/eval/active_qa.py, configured by Hydra (conf/).

    python -m experiments.run model=metatrained dataset=countries n_trials=500
"""
import importlib.util
import json
import random
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_method, instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import trange

from dataset.common import TextDataClass
from experiments.env import QidEnv
from experiments.models import Trial, answer_tokens, pick_device
from experiments.paths import ROOT, resolve
from experiments.selectors import SELECTORS
from experiments.tracking import RunLog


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


def answer_of(seq, answer_token, options):
    """Index into options of the answer in a Q/A token sequence."""
    seq = seq.flatten()
    token = seq[(seq == answer_token).nonzero()[0] + 1]
    return int((options == token).nonzero()[0])


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    unknown = set(cfg.methods) - SELECTORS.keys()
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(SELECTORS)}")
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    device = pick_device(cfg.device)
    print(OmegaConf.to_yaml(cfg), f"device: {device}", sep="")
    log = RunLog(cfg, out_dir, device)
    try:
        table = evaluate(cfg, out_dir, device)
    except BaseException as e:
        log.finish(error=e)
        raise
    log.finish(table)


def evaluate(cfg, out_dir, device):
    model = instantiate(cfg.model, device=device)
    options = answer_tokens(model.tokenizer, cfg.dataset.answers)
    dataset = TextDataClass(load_data(cfg.dataset), model.tokenizer)
    env = QidEnv(dataset, cfg.n_targets, cfg.n_designs, cfg.dataset.split, proportion=cfg.proportion)
    embedder = None
    if "similarity" in cfg.methods:
        from eval.info_gain import QuestionEmbedder
        embedder = QuestionEmbedder(model.tokenizer, dataset.answer_token, device)

    # seeded after loading, as upstream, so the same seed draws the same entities and questions
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    results = {m: [] for m in cfg.methods}
    for n in trange(cfg.n_trials):
        base_context, base_designs, targets, _ = env.reset()
        base_designs_idx = env.design_idx.copy()
        first = (env.first_qid, cfg.dataset.answers[answer_of(base_context, dataset.answer_token, options)])
        correct = [answer_of(row, dataset.answer_token, options) for row in targets]
        for method in cfg.methods:
            env.design_idx, env.designs = base_designs_idx.copy(), base_designs.clone()
            t = Trial(context=base_context.clone(), designs=base_designs.clone(), targets=targets, asked=[first],
                      candidates=env.design_idx.copy(), target_qids=list(env.target_idx),
                      answers=list(cfg.dataset.answers), answer_token=dataset.answer_token, answer_tokens=options,
                      dataset=dataset, step=0, trial_length=cfg.trial_length)
            record, qids, scores = {}, [], {}
            for step in range(cfg.trial_length):
                t.step = step
                record[step] = model.predict(t).cpu().tolist()
                if step == cfg.trial_length - 1:
                    break
                action, step_scores = SELECTORS[method](model, t, env, embedder)
                if step_scores is not None:
                    scores[step] = {"QID": env.design_idx.copy(), "Score": step_scores.cpu().tolist()}
                answer = cfg.dataset.answers[answer_of(t.designs[action], dataset.answer_token, options)]
                t.context, t.designs, qid, _ = env.step(t.context, action)
                t.asked.append((qid, answer))
                t.candidates = env.design_idx.copy()
                qids.append(qid)
            record.update({"Correct Answers": correct, "QID": qids, "Scores": scores,
                           "TargetID": env.target_idx, "Trial Length": cfg.trial_length})
            results[method].append(record)
        if (n + 1) % cfg.save_every == 0:
            save(results, out_dir)

    save(results, out_dir)
    table = load_metrics().table([out_dir / "results.json"])
    table.to_csv(out_dir / "metrics.csv", index=False)
    print(table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
