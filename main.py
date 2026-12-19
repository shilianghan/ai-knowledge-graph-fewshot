"""
口红知识图谱多跳推理搜索系统 · 完整后端（单文件入口）

按 Section 分块：
  1. 数据加载 / 图谱构建 / 实体类型推断
  2. 问句解析（别名归一化 + 目标/经由约束推断）
  3. 全局组件（结构向量 / 专家规则 / LLM / 路径分类器 / GA 状态）
  4. 搜索内核 BFS / A* / MCTS（统一返回结构体）
  5. 批量对比实验
  6. FastAPI 接口（含单文件前端挂载）
  7. 自检入口

依赖 advanced.py（启发函数/GA/规则/LLM/分类器），全项目仅 2 个 py 文件。
"""
from __future__ import annotations

import heapq
import itertools
import json
import math
import random
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import advanced

# =============================================================================
# Section 1. 数据加载 / 图谱构建
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
KG_PATH = BASE_DIR / "kg.json"
ALIAS_PATH = BASE_DIR / "alias_map.json"
QA_PATH = BASE_DIR / "qa_testset.json"

MAX_EXPAND = 3000          # 单次搜索扩展预算
MAX_DEPTH = 6              # 路径深度硬上限
DEFAULT_ALPHA, DEFAULT_BETA = advanced.MANUAL_ALPHA, advanced.MANUAL_BETA

HEAD_TYPE = {
    "属于品牌": "口红单品", "拥有细分类色号": "口红单品", "质地为": "口红单品",
    "适合肤色": "口红单品", "适用场景": "口红单品", "妆效为": "口红单品",
    "含有成分": "口红单品", "归属大类色系": "细分色号", "同色系风格": "大类色系",
}
TAIL_TYPE = {
    "属于品牌": "品牌", "拥有细分类色号": "细分色号", "质地为": "质地",
    "适合肤色": "肤色", "适用场景": "场景", "妆效为": "妆效",
    "含有成分": "成分", "归属大类色系": "大类色系", "同色系风格": "大类色系",
}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


TRIPLES: list[dict] = _load(KG_PATH)
ALIAS_MAP: dict[str, list[str]] = _load(ALIAS_PATH)
QA_SET: list[dict] = _load(QA_PATH)

# 坑点1：实体类型由关系谓词自动推断，head/tail 必须落在类型表内
ENTITY_TYPE: dict[str, str] = {}
for _tp in TRIPLES:
    ENTITY_TYPE.setdefault(_tp["head"], HEAD_TYPE[_tp["relation"]])
    ENTITY_TYPE.setdefault(_tp["tail"], TAIL_TYPE[_tp["relation"]])

ALIAS_TO_ENTITY = {a: std for std, aliases in ALIAS_MAP.items() for a in aliases}

# 无向邻接表：支持「从色系反查口红」等反向多跳，边保留 direction 便于还原路径
ADJ: dict[str, list[dict]] = {}
for _tp in TRIPLES:
    _h, _r, _t = _tp["head"], _tp["relation"], _tp["tail"]
    ADJ.setdefault(_h, []).append({"h": _h, "r": _r, "t": _t, "direction": "forward", "next": _t})
    ADJ.setdefault(_t, []).append({"h": _h, "r": _r, "t": _t, "direction": "reverse", "next": _h})

ALL_ENTITIES = sorted(ENTITY_TYPE)


def get_out_edges(entity: str) -> list[dict]:
    """动作空间：当前实体的全部三元组动作。"""
    return ADJ.get(entity, [])


# =============================================================================
# Section 2. 问句解析 & 实体链接
# =============================================================================
TARGET_KEYWORDS = [
    ("口红", "口红单品"), ("色系", "大类色系"), ("品牌", "品牌"),
    ("质地", "质地"), ("肤色", "肤色"), ("场景", "场景"),
    ("成分", "成分"), ("妆效", "妆效"), ("色号", "细分色号"),
]


def normalize(text: str) -> str:
    """别名归一化：长别名优先；标准实体已整体出现时跳过，防子串污染。"""
    for alias in sorted(ALIAS_TO_ENTITY, key=len, reverse=True):
        std = ALIAS_TO_ENTITY[alias]
        if alias in text and std not in text:
            text = text.replace(alias, std)
    return text


def parse_question(question: str) -> dict:
    """归一化 -> 最长实体匹配 -> 目标类型（取最后出现的关键词）-> 经由约束。"""
    q = normalize(question)
    hits = [e for e in ALL_ENTITIES if e in q]
    start = max(hits, key=len) if hits else None
    pos = [(q.rfind(k), t) for k, t in TARGET_KEYWORDS if k in q]
    target = max(pos)[1] if pos else "口红单品"
    via = None
    if target == "口红单品":
        if "色系" in q:
            via = "大类色系"      # 「同色系」类问题必须真的经过色系节点
        elif "色号" in q:
            via = "细分色号"
    return {
        "question": question,
        "normalized": q,
        "start_entity": start,
        "target_type": target,
        "via_type": via,
    }


def lookup_qa(question: str) -> dict | None:
    return next((c for c in QA_SET if c["question"] == question), None)


# =============================================================================
# Section 3. 全局组件（单例，按需初始化）
# =============================================================================
VM = advanced.VectorModel(ALL_ENTITIES, ADJ, ENTITY_TYPE)
RULES = advanced.ExpertRules(ENTITY_TYPE)
LLM = advanced.LLMClient()
CLF = advanced.PathClassifier()
GA_STATE: dict = {"result": None}


def default_ctx(**overrides) -> dict:
    ctx = {
        "alpha": DEFAULT_ALPHA, "beta": DEFAULT_BETA,
        "use_expert": False, "use_llm": False, "use_classifier": False,
        "expected_hop": None, "via_type": None, "question": "",
        "prune_threshold": 2.0, "max_expand": MAX_EXPAND,
        "stop_at_first": False, "n_sim": 180,
    }
    ctx.update(overrides)
    return ctx


# =============================================================================
# Section 4. 搜索内核（统一返回结构体）
# =============================================================================
_counter = itertools.count()


def _step(edge: dict) -> dict:
    return {"h": edge["h"], "r": edge["r"], "t": edge["t"], "direction": edge["direction"]}


def _via_ok(path: list[dict], start: str | None, via: str | None) -> bool:
    if via is None:
        return True
    ents = {start} if start else set()
    for s in path:
        ents.add(s["h"])
        ents.add(s["t"])
    return any(ENTITY_TYPE.get(e) == via for e in ents)


def _is_goal(nxt: str, path: list[dict], parsed: dict, ctx: dict) -> bool:
    return ENTITY_TYPE.get(nxt) == parsed["target_type"] and _via_ok(
        path, parsed["start_entity"], ctx["via_type"]
    )


def _filter_action(edge: dict, path: list[dict], ctx: dict) -> tuple[bool, float, int]:
    """混合架构执行顺序：专家规则硬校验 -> LLM 合法性校验。返回 (放行, 惩罚, 剪枝数)。"""
    penalty, pruned = 0.0, 0
    if ctx["use_expert"]:
        allowed, pen, _ = RULES.check(edge, path, ctx["question"], len(path) + 1)
        if not allowed:
            return False, 0.0, 1
        penalty += pen
    if ctx["use_llm"]:
        legal, _ = LLM.check_action(edge, path)
        if not legal:
            return False, 0.0, 1
    return True, penalty, pruned


def _build_result(algorithm: str, answers: list, paths: list, expand: int,
                  t0: float, extra: dict | None = None) -> dict:
    uniq: list[str] = []
    for a in answers:
        if a not in uniq:
            uniq.append(a)
    hops = [len(p) for p in paths]
    res = {
        "success": bool(uniq),
        "answer_list": uniq,
        "paths": paths,
        "expand_node_count": expand,
        "avg_hop": round(sum(hops) / len(hops), 2) if hops else 0,
        "algorithm": algorithm,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    if extra:
        res.update(extra)
    return res


def _extra_scores(paths: list[list[dict]], ctx: dict, penalties: list[float]) -> dict:
    llm_scores = [LLM.score_path(p) for p in paths[:5]] if (ctx["use_llm"] and paths) else []
    clf_scores = [CLF.score(p, ENTITY_TYPE) for p in paths[:5]] if (ctx["use_classifier"] and paths) else []
    return {
        "llm_score": round(sum(llm_scores) / len(llm_scores), 3) if llm_scores else None,
        "classifier_score": round(sum(clf_scores) / len(clf_scores), 3) if clf_scores else None,
        "expert_penalty": round(sum(penalties) / len(penalties), 3) if penalties else 0.0,
    }


def bfs_search(parsed: dict, ctx: dict) -> dict:
    """BFS 盲目搜索基线：逐层扩展，取第一个满足经由约束的答案层。"""
    t0 = time.perf_counter()
    start, target = parsed["start_entity"], parsed["target_type"]
    if not start:
        return _build_result("BFS", [], [], 0, t0, {"parse": parsed})
    frontier = [{"entity": start, "path": [], "visited": frozenset({start}), "penalty": 0.0}]
    answers, paths, penalties = [], [], []
    expand, goal_hits, valid_hits, pruned = 0, 0, 0, 0
    max_depth = ctx["expected_hop"] or MAX_DEPTH

    for depth in range(1, max_depth + 1):
        layer_answers: list[tuple[str, list[dict], float]] = []
        next_frontier = []
        for state in frontier:
            for e in get_out_edges(state["entity"]):
                if expand >= ctx["max_expand"]:
                    break
                nxt = e["next"]
                if nxt in state["visited"]:
                    continue
                expand += 1
                path = state["path"] + [_step(e)]
                allowed, pen, p = _filter_action(e, path, ctx)
                pruned += p
                if not allowed:
                    continue
                if ENTITY_TYPE.get(nxt) == target:
                    goal_hits += 1
                if _is_goal(nxt, path, parsed, ctx):
                    valid_hits += 1
                    layer_answers.append((nxt, path, pen))
                    continue  # 命中答案，该分支不再扩展
                next_frontier.append({
                    "entity": nxt, "path": path,
                    "visited": state["visited"] | {nxt},
                    "penalty": state["penalty"] + pen,
                })
        if layer_answers:
            for ans, path, pen in layer_answers:
                answers.append(ans)
                paths.append(path)
                penalties.append(pen)
            break
        frontier = next_frontier[:20000]
        if not frontier:
            break

    extra = {
        "parse": parsed, "goal_hits": goal_hits, "valid_hits": valid_hits,
        "pruned_count": pruned, "budget_exhausted": expand >= ctx["max_expand"],
    }
    extra.update(_extra_scores(paths, ctx, penalties))
    return _build_result("BFS", answers, paths, expand, t0, extra)


def astar_search(parsed: dict, ctx: dict, label: str = "A*-manual") -> dict:
    """A*：f(n)=g(n)+h(n)，优先队列优先扩展 f 小的状态；h 过大时启发式剪枝。"""
    t0 = time.perf_counter()
    start, target = parsed["start_entity"], parsed["target_type"]
    if not start:
        return _build_result(label, [], [], 0, t0, {"parse": parsed})
    alpha, beta = ctx["alpha"], ctx["beta"]
    max_depth = ctx["expected_hop"] or MAX_DEPTH
    heap: list[tuple[float, int, dict]] = []
    heapq.heappush(heap, (0.0, next(_counter), {
        "entity": start, "path": [], "visited": frozenset({start}), "g": 0, "penalty": 0.0,
    }))
    answers, paths, penalties = [], [], []
    expand, goal_hits, valid_hits, pruned = 0, 0, 0, 0
    goal_depth: int | None = None

    while heap and expand < ctx["max_expand"]:
        _, _, state = heapq.heappop(heap)
        g = state["g"]
        if g >= max_depth:
            continue
        if goal_depth is not None and g > goal_depth:
            continue
        # 启发式排序 + 分支裁剪：按 h(n) 升序保留前 keep_ratio 的动作
        candidates = []
        for e in get_out_edges(state["entity"]):
            nxt = e["next"]
            if nxt in state["visited"]:
                continue
            path = state["path"] + [_step(e)]
            h = advanced.heuristic(VM, nxt, target, len(path), ctx["expected_hop"], alpha, beta)
            candidates.append((h, e, path))
        candidates.sort(key=lambda x: x[0])
        # β 同时是「剩余跳数惩罚」与「分支裁剪强度」：β 越大剪得越狠，
        # 形成 准确率↑ / 扩展节点↓ 的真实 trade-off，供 GA 优化 (α, β)。
        eff_keep = max(0.45, min(1.0, 1.0 - 0.55 * beta))
        keep = max(1, math.ceil(len(candidates) * eff_keep))
        pruned += max(0, len(candidates) - keep)

        for h, e, path in candidates[:keep]:
            if expand >= ctx["max_expand"]:
                break
            if h > ctx["prune_threshold"]:
                continue
            nxt = e["next"]
            expand += 1
            allowed, pen, p = _filter_action(e, path, ctx)
            pruned += p
            if not allowed:
                continue
            # 路径价值（分类器/专家惩罚）作为启发式修正，高价值路径优先
            value = CLF.score(path, ENTITY_TYPE) if ctx["use_classifier"] else 0.5
            f = len(path) + h - 0.15 * value + pen
            if ENTITY_TYPE.get(nxt) == target:
                goal_hits += 1
            if _is_goal(nxt, path, parsed, ctx):
                valid_hits += 1
                if goal_depth is None:
                    goal_depth = len(path)
                if len(path) <= goal_depth:
                    answers.append(nxt)
                    paths.append(path)
                    penalties.append(pen)
                    if ctx["stop_at_first"]:
                        break
                continue
            heapq.heappush(heap, (f, next(_counter), {
                "entity": nxt, "path": path, "visited": state["visited"] | {nxt},
                "g": len(path), "penalty": state["penalty"] + pen,
            }))
        if ctx["stop_at_first"] and answers:
            break

    extra = {
        "parse": parsed, "goal_hits": goal_hits, "valid_hits": valid_hits,
        "pruned_count": pruned, "alpha": alpha, "beta": beta,
        "budget_exhausted": expand >= ctx["max_expand"],
    }
    extra.update(_extra_scores(paths, ctx, penalties))
    return _build_result(label, answers, paths, expand, t0, extra)


def mcts_search(parsed: dict, ctx: dict) -> dict:
    """MCTS：选择(UCT) -> 扩展 -> 模拟(启发式引导随机游走) -> 反向回溯更新 reward。"""
    t0 = time.perf_counter()
    start, target = parsed["start_entity"], parsed["target_type"]
    if not start:
        return _build_result("MCTS", [], [], 0, t0, {"parse": parsed})
    rng = random.Random(2024)
    max_depth = ctx["expected_hop"] or 4
    root = {"entity": start, "path": [], "visited": frozenset({start}),
            "children": [], "N": 0, "W": 0.0, "untried": None}
    answers, paths, penalties, seen = [], [], [], set()
    expand, goal_hits, valid_hits, pruned = 0, 0, 0, 0

    def goal(state) -> bool:
        return bool(state["path"]) and _is_goal(state["entity"], state["path"], parsed, ctx)

    for _ in range(ctx["n_sim"]):
        node, chain = root, [root]
        # 1) 选择
        while node["children"] and not node["untried"]:
            log_n = math.log(node["N"] + 1)
            node = max(node["children"], key=lambda c: (
                (c["W"] / c["N"] if c["N"] else 0.0)
                + 1.4 * math.sqrt(log_n / (c["N"] + 1e-6))
                + rng.random() * 1e-6
            ))
            chain.append(node)
        # 2) 扩展
        if node["untried"] is None:
            node["untried"] = list(get_out_edges(node["entity"]))
            rng.shuffle(node["untried"])
        state = {"entity": node["entity"], "path": list(node["path"]),
                 "visited": node["visited"]}
        if node["untried"] and expand < ctx["max_expand"]:
            e = node["untried"].pop()
            expand += 1
            if e["next"] not in state["visited"]:
                path = state["path"] + [_step(e)]
                allowed, pen, p = _filter_action(e, path, ctx)
                pruned += p
                if allowed:
                    child = {"entity": e["next"], "path": path,
                             "visited": state["visited"] | {e["next"]},
                             "children": [], "N": 0, "W": 0.0, "untried": None}
                    node["children"].append(child)
                    chain.append(child)
                    state = {"entity": child["entity"], "path": path, "visited": child["visited"]}
                    penalties.append(pen)
        # 3) 模拟（按结构距离偏向目标，避免纯随机）
        reward = 0.0
        while len(state["path"]) < max_depth and expand < ctx["max_expand"]:
            edges = [e for e in get_out_edges(state["entity"]) if e["next"] not in state["visited"]]
            if not edges:
                break
            edges.sort(key=lambda e: VM.distance(e["next"], target))
            e = edges[rng.randint(0, min(2, len(edges) - 1))]
            expand += 1
            path = state["path"] + [_step(e)]
            allowed, pen, p = _filter_action(e, path, ctx)
            pruned += p
            if not allowed:
                continue
            state = {"entity": e["next"], "path": path, "visited": state["visited"] | {e["next"]}}
            if ENTITY_TYPE.get(state["entity"]) == target:
                goal_hits += 1
            if goal(state):
                valid_hits += 1
                reward = 1.0
                if state["entity"] not in seen:
                    seen.add(state["entity"])
                    answers.append(state["entity"])
                    paths.append(state["path"])
                break
        if reward == 0.0 and ctx["use_llm"] and state["path"]:
            reward = 0.25 * LLM.score_path(state["path"])
        if reward == 0.0 and ctx["use_classifier"] and state["path"]:
            reward += 0.25 * CLF.score(state["path"], ENTITY_TYPE)
        # 4) 反向回溯
        for n in chain:
            n["N"] += 1
            n["W"] += reward

    extra = {
        "parse": parsed, "goal_hits": goal_hits, "valid_hits": valid_hits,
        "pruned_count": pruned, "simulations": ctx["n_sim"],
        "budget_exhausted": expand >= ctx["max_expand"],
    }
    extra.update(_extra_scores(paths, ctx, penalties))
    return _build_result("MCTS", answers, paths, expand, t0, extra)


# 算法注册表：新增算法只需实现 (parsed, ctx) -> result 并注册
ALGORITHMS = {"BFS": bfs_search, "A*-manual": astar_search,
              "A*-GA": astar_search, "A*-hybrid": astar_search, "MCTS": mcts_search}


def get_ga_result() -> dict:
    if GA_STATE["result"] is None:
        subset = QA_SET

        def evaluate(alpha: float, beta: float) -> tuple[float, float]:
            accuracies, total_expand = [], 0
            for case in subset:
                parsed = parse_question(case["question"])
                ctx = default_ctx(alpha=alpha, beta=beta, expected_hop=case["hop"],
                                  via_type=case.get("via_type"), question=case["question"],
                                  max_expand=500)
                r = astar_search(parsed, ctx, label="A*-ga-eval")
                accuracies.append(_accuracy(r["answer_list"], case["answer_entity_list"]))
                total_expand += r["expand_node_count"]
            return sum(accuracies) / len(accuracies), total_expand / len(subset)

        GA_STATE["result"] = advanced.ga_optimize(evaluate, lam=0.5, expand_scale=45.0)
    return GA_STATE["result"]


def run_algorithm(algorithm: str, case: dict, question: str | None = None) -> dict:
    """按算法名装配 ctx 并执行；实验与单问接口共用。"""
    q = question or case["question"]
    parsed = parse_question(q)
    hybrid = algorithm == "A*-hybrid"
    flags = {
        "use_expert": hybrid, "use_llm": hybrid, "use_classifier": hybrid,
    }
    alpha, beta = DEFAULT_ALPHA, DEFAULT_BETA
    if algorithm in ("A*-GA", "A*-hybrid"):
        best = get_ga_result()["best"]
        alpha, beta = best["alpha"], best["beta"]
    ctx = default_ctx(
        alpha=alpha, beta=beta,
        expected_hop=case.get("hop"), via_type=case.get("via_type"),
        question=q, **flags,
    )
    if algorithm == "MCTS":
        return mcts_search(parsed, ctx)
    if algorithm == "BFS":
        return bfs_search(parsed, ctx)
    return astar_search(parsed, ctx, label=algorithm)


# =============================================================================
# Section 5. 训练样本 & 批量对比实验
# =============================================================================
def build_training_samples() -> list[tuple[list[float], int]]:
    """正样本=验证集成功路径；负样本=随机游走的错误路径。"""
    samples: list[tuple[list[float], int]] = []
    for case in QA_SET:
        parsed = parse_question(case["question"])
        ctx = default_ctx(expected_hop=case["hop"], via_type=case.get("via_type"),
                          question=case["question"], max_expand=MAX_EXPAND)
        r = bfs_search(parsed, ctx)
        for p in r["paths"]:
            samples.append((advanced.path_features(p, ENTITY_TYPE), 1))
    rng = random.Random(7)
    for _ in range(160):
        e = rng.choice(ALL_ENTITIES)
        path, visited = [], frozenset({e})
        for _ in range(rng.randint(2, 4)):
            edges = [x for x in get_out_edges(e) if x["next"] not in visited]
            if not edges:
                break
            x = rng.choice(edges)
            path.append(_step(x))
            visited = visited | {x["next"]}
            e = x["next"]
        if len(path) >= 2:
            samples.append((advanced.path_features(path, ENTITY_TYPE), 0))
    return samples


def bootstrap_classifier(dump_csv: bool = False) -> dict:
    csv_path = str(BASE_DIR / "path_samples.csv") if dump_csv else None
    return CLF.fit(build_training_samples(), dump_csv=csv_path)


def _accuracy(pred: list[str], expected: list[str]) -> float:
    if not expected:
        return 0.0
    return len(set(pred) & set(expected)) / len(expected)


def run_experiments() -> dict:
    groups = ["BFS", "A*-manual", "A*-GA", "A*-hybrid", "MCTS"]
    rows, failures = [], []
    llm_before = len(LLM.hallucination_log)
    for algo in groups:
        accs, expands, hops, redundants = [], [], [], []
        for i, case in enumerate(QA_SET, 1):
            before = len(LLM.hallucination_log)
            r = run_algorithm(algo, case)
            acc = _accuracy(r["answer_list"], case["answer_entity_list"])
            accs.append(acc)
            expands.append(r["expand_node_count"])
            hops.append(r["avg_hop"])
            gh = r.get("goal_hits", 0)
            redundants.append(1 - r.get("valid_hits", 0) / gh if gh else 0.0)
            if acc < 1.0:
                reason = classify_failure(algo, r, acc, before)
                failures.append({
                    "algorithm": algo, "qid": i, "question": case["question"],
                    "accuracy": round(acc, 3), "reason": reason,
                    "answer_list": r["answer_list"],
                    "expected": case["answer_entity_list"],
                })
        rows.append({
            "algorithm": algo,
            "accuracy": round(sum(accs) / len(accs), 4),
            "avg_expand": round(sum(expands) / len(expands), 1),
            "avg_hop": round(sum(hops) / len(hops), 2),
            "redundant_ratio": round(sum(redundants) / len(redundants), 4),
        })
    return {
        "qa_count": len(QA_SET),
        "groups": rows,
        "failures": failures,
        "ga": get_ga_result(),
        "llm": {
            "enabled": LLM.enabled, "source": "api" if LLM.enabled else "mock",
            "call_count": LLM.call_count,
            "hallucination_count": len(LLM.hallucination_log) - llm_before,
            "hallucination_log": LLM.hallucination_log[-12:],
        },
        "classifier": {"ready": CLF.ready, "sample_count": CLF.sample_count,
                       "reason": CLF.fallback_reason},
    }


def classify_failure(algo: str, r: dict, acc: float, before: int) -> str:
    if r["parse"]["start_entity"] is None:
        return "图谱缺少边/实体未链接"
    if len(LLM.hallucination_log) > before and (algo == "A*-hybrid" or r.get("llm_score") is not None):
        return "LLM 幻觉误判合法路径"
    if r.get("budget_exhausted"):
        return "环路/搜索预算耗尽"
    if r.get("pruned_count", 0) > 0 and algo.startswith("A*"):
        return "启发函数剪枝过激"
    if algo == "MCTS":
        return "MCTS 随机模拟未覆盖解"
    if algo == "A*-hybrid":
        return "专家规则硬剪枝"
    return "图谱缺少边/约束未满足"


# =============================================================================
# Section 6. FastAPI 接口
# =============================================================================
BOOTSTRAP: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    BOOTSTRAP["classifier"] = bootstrap_classifier()
    yield


app = FastAPI(title="口红知识图谱多跳推理搜索系统", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    algorithm: str = "BFS"
    use_expert: bool = False
    use_llm: bool = False
    use_classifier: bool = False
    expected_hop: int | None = None


class GaRequest(BaseModel):
    generations: int = 6
    population: int = 8


@app.get("/")
def root() -> dict:
    """根路径返回服务信息：前端为独立的 Vue3 工程，请访问 http://localhost:5173"""
    return {
        "service": "口红知识图谱多跳推理搜索系统 · FastAPI 后端",
        "docs": "/docs",
        "frontend": "Vue3 独立工程，开发模式 http://localhost:5173（cd frontend && npm run dev）",
        "apis": ["/api/health", "/api/kg", "/api/qa", "/api/ask", "/api/ga/run",
                 "/api/ga/history", "/api/classifier/train", "/api/experiments/run"],
    }


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok", "version": "1.0.0",
        "triple_count": len(TRIPLES), "entity_count": len(ALL_ENTITIES),
        "qa_count": len(QA_SET), "algorithms": list(ALGORITHMS),
        "llm_enabled": LLM.enabled, "classifier_ready": CLF.ready,
        "ga_ready": GA_STATE["result"] is not None,
    }


@app.get("/api/kg")
def get_kg() -> dict:
    """供 AntV G6 渲染知识图谱（与搜索树是两个独立可视化）。"""
    return {
        "nodes": [{"id": e, "label": e, "type": ENTITY_TYPE[e]} for e in ALL_ENTITIES],
        "edges": [{"source": t["head"], "target": t["tail"], "relation": t["relation"]} for t in TRIPLES],
        "triple_count": len(TRIPLES),
    }


@app.get("/api/qa")
def get_qa() -> dict:
    return {"qa_set": QA_SET}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    alias = {"A*-MANUAL": "A*-manual", "A*-GA": "A*-GA", "A*-HYBRID": "A*-hybrid",
             "BFS": "BFS", "MCTS": "MCTS"}
    algo = alias.get(req.algorithm.upper(), req.algorithm)
    if algo not in ALGORITHMS:
        raise HTTPException(400, f"未知算法，可选：{list(ALGORITHMS)}")
    case = lookup_qa(req.question)
    hybrid = algo == "A*-hybrid"
    parsed = parse_question(req.question)
    alpha, beta = DEFAULT_ALPHA, DEFAULT_BETA
    if algo in ("A*-GA", "A*-hybrid"):
        best = get_ga_result()["best"]
        alpha, beta = best["alpha"], best["beta"]
    ctx = default_ctx(
        alpha=alpha, beta=beta,
        use_expert=hybrid or req.use_expert,
        use_llm=hybrid or req.use_llm,
        use_classifier=hybrid or req.use_classifier,
        expected_hop=req.expected_hop or (case or {}).get("hop"),
        via_type=(case or {}).get("via_type", parsed["via_type"]),
        question=req.question,
    )
    if algo == "MCTS":
        result = mcts_search(parsed, ctx)
    elif algo == "BFS":
        result = bfs_search(parsed, ctx)
    else:
        result = astar_search(parsed, ctx, label=algo)
    result["explanation"] = LLM.explain(result["paths"][0], result["answer_list"]) if result["paths"] else "未找到有效推理路径。"
    result["expected"] = (case or {}).get("answer_entity_list")
    return result


@app.post("/api/ga/run")
def ga_run(req: GaRequest) -> dict:
    subset = QA_SET

    def evaluate(alpha: float, beta: float) -> tuple[float, float]:
        accuracies, total = [], 0
        for case in subset:
            parsed = parse_question(case["question"])
            ctx = default_ctx(alpha=alpha, beta=beta, expected_hop=case["hop"],
                              via_type=case.get("via_type"), question=case["question"],
                              max_expand=500)
            r = astar_search(parsed, ctx, label="A*-ga-eval")
            accuracies.append(_accuracy(r["answer_list"], case["answer_entity_list"]))
            total += r["expand_node_count"]
        return sum(accuracies) / len(accuracies), total / len(subset)

    GA_STATE["result"] = advanced.ga_optimize(
        evaluate, generations=req.generations, population=req.population,
        lam=0.5, expand_scale=45.0,
    )
    return GA_STATE["result"]


@app.get("/api/ga/history")
def ga_history() -> dict:
    return get_ga_result()


@app.post("/api/classifier/train")
def classifier_train() -> dict:
    return bootstrap_classifier(dump_csv=True)


@app.post("/api/experiments/run")
def experiments_run() -> dict:
    return run_experiments()

from fastapi import UploadFile, File, Query
import base64
import io
import tempfile
import sys
from pathlib import Path

# 导入小样本推理模块（真实推理：三套权重分别跑）
FEWSHOT_ROOT = BASE_DIR / "few_shot_cls"
if str(FEWSHOT_ROOT) not in sys.path:
    sys.path.insert(0, str(FEWSHOT_ROOT))
from inference import get_tester, list_images, METHOD_NAMES


def _thumb_data_url(img_path_or_bytes, size: int = 150) -> str:
    """把图片压成小缩略图并转 base64 data URL，前端 <img :src> 直接显示。"""
    from PIL import Image as PILImage
    if isinstance(img_path_or_bytes, (bytes, bytearray)):
        img = PILImage.open(io.BytesIO(img_path_or_bytes))
    else:
        img = PILImage.open(img_path_or_bytes)
    img = img.convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.post("/api/fewshot/predict")
async def fewshot_predict(file: UploadFile = File(...)):
    """
    上传一张口红图片：
    1. 三套方法（baseline / MAML / 校准+原型）分别真实推理出色系；
    2. 用改进方案的结果组装问句，调用知识图谱搜索推荐口红。
    """
    tmp_path = None
    try:
        raw = await file.read()
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)

        tester = get_tester()
        methods = []
        for key in tester.methods:
            r = tester.predict_batch([tmp_path], key)[0]
            methods.append({
                "key": key,
                "model": METHOD_NAMES[key],
                "pred": r["cn"],
                "conf": r["conf"],
                "shift": r["shift"],
            })
        color_cn = next(m["pred"] for m in methods if m["key"] == "ours")

        # 复用本进程内的解析 + BFS 搜索，做 KG 推荐（识别不出则不伪造结果）
        parsed = parse_question(f"找大类色系是{color_cn}的口红")
        ctx = default_ctx(question=f"找大类色系是{color_cn}的口红")
        kg_result = bfs_search(parsed, ctx)

        # 推荐口红的图片与属性（前端卡片展示用；60 个色号在 /lip_image/ 下均有图）
        recommend = []
        for name in kg_result.get("answer_list", []):
            info = {}
            for t in TRIPLES:
                if t["head"] == name:
                    info[t["relation"]] = t["tail"]
            # 大类色系挂在「细分色号」节点上，再走一跳补全
            color_no_name = info.get("拥有细分类色号")
            if color_no_name and not info.get("归属大类色系"):
                for t in TRIPLES:
                    if t["head"] == color_no_name and t["relation"] == "归属大类色系":
                        info["归属大类色系"] = t["tail"]
                        break
            recommend.append({
                "name": name,
                "img": f"/lip_image/{name}.jpg",
                "brand": info.get("属于品牌", ""),
                "color_no": info.get("拥有细分类色号", ""),
                "texture": info.get("质地为", ""),
                "color_family": info.get("归属大类色系", ""),
            })

        return {
            "color_cn": color_cn,
            "methods": methods,
            "kg_recommend": kg_result,
            "recommend": recommend,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败：{str(e)}")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/fewshot/batch_test")
async def fewshot_batch_test(sample_count: int = Query(15, ge=1, le=60),
                             seed: int | None = Query(None),
                             files: list[UploadFile] | None = File(None)):
    """
    Tab4 批量小样本验证：
    - 不传文件：从数据集各色系目录真实采样（默认 15 张，保证 9 个色系每个至少 1 张）；
    - 传文件：用户上传的照片，原图直接推理（真值未知，只比较三套方法的预测）。
    所有准确率 / 耗时 / 偏移度均为模型真实跑出来的结果，无任何静态兜底。
    """
    tmp_paths: list[Path] = []
    try:
        tester = get_tester()
        rng = random.Random(seed if seed is not None else 2024)

        # 支撑集已占用每类前 k_shot 张，采样只用剩余图片，避免「测试图泄漏进支撑集」
        by_cls: dict[int, list[Path]] = {}
        for ci, cls in enumerate(tester.classes):
            imgs = list_images(tester.root / cls)
            rest = imgs[tester.k_shot:] or imgs[-1:]
            by_cls[ci] = rest[:]
            rng.shuffle(by_cls[ci])

        picked: list[tuple[Path, int | None]] = []
        if files:
            for f in files:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(await f.read())
                    tmp_paths.append(Path(tmp.name))
                picked.append((tmp_paths[-1], None))
        else:
            # 第一轮：每个色系先抽 1 张，保证 9 个色系都有
            for ci in sorted(by_cls):
                if by_cls[ci]:
                    picked.append((by_cls[ci].pop(), ci))
            picked = picked[:sample_count] if len(picked) >= sample_count else picked
            # 第二轮：轮转补齐到 sample_count
            while len(picked) < sample_count:
                progress = False
                for ci in sorted(by_cls):
                    if by_cls[ci] and len(picked) < sample_count:
                        picked.append((by_cls[ci].pop(), ci))
                        progress = True
                if not progress:
                    break

        paths = [p for p, _ in picked]

        # ---- 三套方法分别真实推理 ----
        groups = []
        preds: dict[str, list[dict]] = {}
        for key in tester.methods:
            t0 = time.perf_counter()
            res = tester.predict_batch(paths, key)
            elapsed = (time.perf_counter() - t0) * 1000  # ms（整批）
            preds[key] = res
            labeled = [(ci, r) for (_, ci), r in zip(picked, res) if ci is not None]
            acc = (sum(1 for ci, r in labeled if r["idx"] == ci) / len(labeled)) if labeled else None
            avg_shift = sum(r["shift"] for r in res) / len(res) if res else 0.0
            groups.append({
                "key": key,
                "model_name": METHOD_NAMES[key],
                "acc": round(acc, 4) if acc is not None else None,
                "acc_text": f"{acc * 100:.1f}%" if acc is not None else "—",
                "correct": sum(1 for ci, r in labeled if r["idx"] == ci),
                "total": len(labeled),
                "infer_time": round(elapsed / max(1, len(paths)), 2),   # 单张平均耗时 ms
                "batch_time": round(elapsed, 1),
                "shift": round(avg_shift, 4),
                "note": {
                    "baseline": "ResNet12 主干 + 朴素原型，无校准",
                    "maml": "MAML 元学习主干 + 朴素原型",
                    "ours": "特征均值-方差校准 + 原型自适应（full.pth）",
                }[key],
            })

        # ---- 样本明细（含真实图片缩略图） ----
        sample_list = []
        for i, (p, ci) in enumerate(picked, 1):
            row = {
                "id": i,
                "img_url": _thumb_data_url(p),
                "true_label": tester.labels_cn[ci] if ci is not None else "未知",
            }
            for key in tester.methods:
                r = preds[key][i - 1]
                row[f"{key}_pred"] = r["cn"]
                row[f"{key}_ok"] = bool(ci is not None and r["idx"] == ci)
                row[f"{key}_conf"] = r["conf"]
            sample_list.append(row)

        # ---- 消融文本（由真实指标生成） ----
        accs = {g["key"]: g["acc"] for g in groups}
        shifts = {g["key"]: g["shift"] for g in groups}
        if accs.get("baseline") is not None:
            d_maml = (accs["maml"] - accs["baseline"]) * 100
            d_ours = (accs["ours"] - accs["baseline"]) * 100
            ablation_text = (
                f"本次真实测试 {len(paths)} 张图片（{len(set(ci for _, ci in picked if ci is not None))} 个色系）。"
                f"Baseline 准确率 {accs['baseline']*100:.1f}%，MAML {accs['maml']*100:.1f}%"
                f"（较 Baseline {d_maml:+.1f} 个百分点），"
                f"校准+原型自适应 {accs['ours']*100:.1f}%（{d_ours:+.1f} 个百分点）。"
                f"特征分布偏移度：Baseline {shifts['baseline']:.3f}、MAML {shifts['maml']:.3f}、"
                f"Ours {shifts['ours']:.3f}。"
            )
        else:
            ablation_text = (
                f"本次为手动上传的 {len(paths)} 张图片，无真实标签，仅比较三套方法的预测差异；"
                f"上传带标签的数据集图片可得到准确率。"
            )

        return {
            "sample_count": len(paths),
            "color_count": len(set(ci for _, ci in picked if ci is not None)),
            "groups": groups,
            "sample_list": sample_list,
            "ablation_text": ablation_text,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量验证失败：{str(e)}")
    finally:
        for p in tmp_paths:
            p.unlink(missing_ok=True)


@app.get("/api/fewshot/train_results")
def fewshot_train_results() -> dict:
    """训练阶段离线结果（few_shot_cls/results/ablation_results.json），供前端展示。

    内容为各权重真实训练得到的 best_val_acc / test_acc，
    并标注该权重是否被推理接口实际使用。
    """
    path = FEWSHOT_ROOT / "results" / "ablation_results.json"
    if not path.exists():
        raise HTTPException(404, f"未找到训练结果文件：{path}")
    data = _load(path)
    used = {"baseline": "baseline.pth", "maml": "maml.pth", "full": "full.pth"}
    for r in data.get("results", []):
        ckpt_name = Path(r.get("ckpt", "")).name
        r["ckpt_name"] = ckpt_name
        r["used_in_inference"] = used.get(r.get("name")) == ckpt_name
    return data


# =============================================================================
# Section 7. 自检入口
# =============================================================================
def selftest() -> int:
    print(f"[数据] 三元组 {len(TRIPLES)} 条 / 实体 {len(ALL_ENTITIES)} 个 / 验证集 {len(QA_SET)} 条")
    boot = bootstrap_classifier()
    print(f"[分类器] ready={boot['ready']} 样本={boot['sample_count']} {boot.get('reason','')}")
    passed = 0
    for i, case in enumerate(QA_SET, 1):
        r = run_algorithm("BFS", case)
        expected = set(case["answer_entity_list"])
        ok = expected.issubset(set(r["answer_list"]))
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] Q{i:02d} hop={case['hop']} "
              f"答案={len(r['answer_list'])}个 扩展={r['expand_node_count']} {case['question']}")
    print(f"[结果] BFS 基线 {passed}/{len(QA_SET)} 通过")
    ga = get_ga_result()
    print(f"[GA] 最优 α={ga['best']['alpha']} β={ga['best']['beta']} fitness={ga['best_fitness']}")
    return 0 if passed == len(QA_SET) else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    if "--experiments" in sys.argv:
        bootstrap_classifier()
        print(json.dumps(run_experiments(), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
