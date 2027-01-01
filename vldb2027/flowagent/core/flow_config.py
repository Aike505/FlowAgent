"""Resolve the effective method once for the runner and native child entry points."""
from functools import lru_cache
from pathlib import Path
import json

CONFIG = Path(__file__).resolve().parents[2]/"configs/experiments/flowagent.json"
ABLATIONS = {"no_backward","no_effects","no_observation","no_guidance","no_recovery"}
LEGACY = {"direct-o","direct-o-stat"}
SELECTION = {"K","S","KS","direct"}


@lru_cache(maxsize=1)
def defaults():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def canonical(name, selection=False):
    if name=="guide" or (selection and name=="KS"):
        return "flowagent"
    return name


def resolve(dataset, method, *, extended=None, guidance=None, budget=None, top_k=None):
    cfg=defaults()
    policy=cfg["datasets"][dataset]
    select=policy["profile"]=="selection_only"
    if method not in (SELECTION if select else ABLATIONS|LEGACY|{"guide","full"}) | {"flowagent"}:
        raise ValueError(f"No FlowAgent configuration for {method}")
    if method=="no_recovery" and "recovery" not in policy:
        raise ValueError("Recovery ablation unavailable")
    legacy=method in LEGACY
    working=not legacy and not select and method!="no_guidance"
    effects=working and method!="no_effects"
    backward=working and method!="no_backward"
    observe=working and method!="no_observation"
    ext=policy["extended_statistics"] if extended is None else extended
    if legacy or method in SELECTION:
        fixed=method in ("S","KS","direct-o-stat")
        if extended is not None and extended != fixed:
            raise ValueError("Historical profile is fixed. Use flowagent for explicit overrides.")
        ext=fixed
    variant="full" if method in ("guide","flowagent","full") else method
    mode=(guidance or policy["guidance"]) if working else None
    options={}
    if select:
        options["catalog"]=policy["catalog"]
    if not legacy and "planning" in policy:
        options=dict(planning=policy["planning"], dag_guidance=policy["dag_guidance"] and backward,
                     recovery="F0" if variant=="no_recovery" else policy["recovery"])
    return dict(**options,name=cfg["name"],version=cfg["version"],variant=variant,
                historical=method if legacy else None,
                profiling=dict(basic=True, extended_statistics=ext,
                               policy="legacy_step" if legacy else policy["profile"],
                               statistical_knowledge=method=="direct-o-stat" or
                               (select and method in ("K","KS","flowagent"))),
                retrieval=(dict(policy="full_catalog",size=27,top_k=None) if options.get("catalog")=="S2"
                           else dict(top_k=top_k or cfg["retrieval"]["top_k"])),
                semantics=dict(effects=effects,forward=effects,backward=backward,guidance=mode),
                observation=dict(enabled=observe,policy="immediate" if legacy else "selective" if observe else "predict",
                                 budget=(budget if budget is not None else cfg["observation"]["budget"]) if observe else 0,
                                 trigger=cfg["observation"]["trigger"] if observe else None),
                execution=dict(evidence_based_answer=not select,selection_only=select))


def composition_options(config):
    s,o=config["semantics"],config["observation"]
    return dict(mode="off" if config["variant"]=="no_guidance" else "guide",
                policy=o["policy"],budget=o["budget"],backward=s["backward"],
                contracts=s["effects"],guidance=s["guidance"] or "D0")
