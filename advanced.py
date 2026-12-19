"""
进阶模块（Stage 3-4）：启发函数 / GA 遗传算法 / 专家规则 / LLM 辅助 / 路径分类器。

由 main.py 按需 import，不反向依赖 main，保持单向依赖。
LLM 仅做：动作合法性布尔判断、路径 0-1 打分、自然语言解释；禁止直接输出口红答案。
无 API Key 时自动降级为可复现的本地 mock（含模拟幻觉日志，用于失败案例分析）。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Callable

import numpy as np

# 关系词表（特征工程与解释文本共用）
RELATIONS = [
    "属于品牌", "拥有细分类色号", "归属大类色系", "质地为", "妆效为",
    "适合肤色", "适用场景", "同色系风格", "含有成分",
]
ENTITY_TYPES = [
    "口红单品", "品牌", "细分色号", "大类色系", "质地",
    "妆效", "肤色", "场景", "成分",
]


# =============================================================================
# 1. 结构向量 + 启发函数 h(n)
# =============================================================================
class VectorModel:
    """轻量结构词向量：邻接矩阵 + 2 跳共现，行归一化后作为实体嵌入。

    不依赖 HanLP 等外部大词向量，开箱即用；如需替换为预训练词向量，
    只需保持 distance(entity, target_type) -> [0,1] 接口不变。
    """

    def __init__(self, entities: list[str], adj: dict, entity_type: dict[str, str]):
        self.entities = list(entities)
        self.index = {e: i for i, e in enumerate(self.entities)}
        n = len(self.entities)
        a = np.zeros((n, n), dtype=np.float32)
        for e, edges in adj.items():
            if e not in self.index:
                continue
            for edge in edges:
                nb = edge["next"]
                if nb in self.index:
                    a[self.index[e], self.index[nb]] = 1.0
        np.fill_diagonal(a, 1.0)  # 自身信息
        embed = a + 0.5 * (a @ a)  # 2 跳共现
        norms = np.linalg.norm(embed, axis=1, keepdims=True)
        self.embed = embed / np.maximum(norms, 1e-8)
        self.entity_type = entity_type
        self.type_mean: dict[str, np.ndarray] = {}
        for t in set(entity_type.values()):
            idx = [self.index[e] for e in self.entities if entity_type.get(e) == t]
            if idx:
                self.type_mean[t] = self.embed[idx].mean(axis=0)

    def distance(self, entity: str, target_type: str) -> float:
        """语义距离：1 - 余弦相似度，值越大表示离目标越远。"""
        if entity not in self.index or target_type not in self.type_mean:
            return 1.0
        v, m = self.embed[self.index[entity]], self.type_mean[target_type]
        cos = float(np.dot(v, m) / (np.linalg.norm(v) * np.linalg.norm(m) + 1e-8))
        return round(min(1.0, max(0.0, 1.0 - cos)), 4)


def heuristic(
    vm: VectorModel,
    entity: str,
    target_type: str,
    g: int,
    expected_hop: int | None,
    alpha: float,
    beta: float,
) -> float:
    """h(n) = α·语义距离 + β·剩余跳数惩罚；α、β 为 GA 待优化超参。"""
    sim_dist = vm.distance(entity, target_type)
    if expected_hop:
        hop_penalty = max(0, expected_hop - g) / 4.0
    else:
        hop_penalty = 1.0 / (1.0 + g)
    return alpha * sim_dist + beta * hop_penalty


# 手工固定参数（A*-manual 基线）：刻意取偏激进的初值，用于演示 GA 的优化空间。
# 若采用初版计划书示例的 (0.6, 0.4)，GA 会收敛到该值附近、收益不明显（详见 README）。
MANUAL_ALPHA, MANUAL_BETA = 0.9, 0.85


# =============================================================================
# 2. 遗传算法 GA：自动调 (α, β)
# =============================================================================
def ga_optimize(
    evaluate: Callable[[float, float], tuple[float, float]],
    generations: int = 6,
    population: int = 8,
    lam: float = 0.35,
    expand_scale: float = 800.0,
    seed: int = 42,
) -> dict:
    """evaluate(α, β) -> (推理成功率, 平均扩展节点数)；fitness = 成功率 - λ·扩展惩罚。"""
    rng = random.Random(seed)

    def fitness(alpha: float, beta: float) -> tuple[float, float, float]:
        success, avg_expand = evaluate(alpha, beta)
        f = success - lam * min(1.0, avg_expand / expand_scale)
        return f, success, avg_expand

    pop = [(rng.random(), rng.random()) for _ in range(population)]
    history: list[dict] = []
    best: tuple[float, float, float, float, float] | None = None  # f, α, β, succ, expand

    for gen in range(1, generations + 1):
        scored = []
        for alpha, beta in pop:
            f, succ, exp = fitness(alpha, beta)
            scored.append((f, alpha, beta, succ, exp))
        scored.sort(reverse=True)
        gen_best = scored[0]
        if best is None or gen_best[0] > best[0]:
            best = gen_best
        history.append({
            "generation": gen,
            "best_fitness": round(gen_best[0], 4),
            "avg_fitness": round(sum(s[0] for s in scored) / len(scored), 4),
            "alpha": round(gen_best[1], 4),
            "beta": round(gen_best[2], 4),
            "success_rate": round(gen_best[3], 4),
            "avg_expand": round(gen_best[4], 1),
        })
        # 精英保留 + 锦标赛选择 + 算术交叉 + 高斯变异
        elites = [(s[1], s[2]) for s in scored[:2]]
        new_pop = list(elites)
        while len(new_pop) < population:
            def pick():
                cand = rng.sample(scored, min(3, len(scored)))
                return max(cand)[1], max(cand)[2]
            a1, b1 = pick()
            a2, b2 = pick()
            w = rng.random()
            child = (w * a1 + (1 - w) * a2, w * b1 + (1 - w) * b2)
            child = (
                min(1.0, max(0.0, child[0] + rng.gauss(0, 0.12))),
                min(1.0, max(0.0, child[1] + rng.gauss(0, 0.12))),
            )
            new_pop.append(child)
        pop = new_pop

    f, alpha, beta, succ, exp = best
    return {
        "best": {"alpha": round(alpha, 4), "beta": round(beta, 4)},
        "manual": {"alpha": MANUAL_ALPHA, "beta": MANUAL_BETA},
        "manual_fitness": round(fitness(MANUAL_ALPHA, MANUAL_BETA)[0], 4),
        "best_fitness": round(f, 4),
        "best_success_rate": round(succ, 4),
        "best_avg_expand": round(exp, 1),
        "history": history,
        "config": {
            "generations": generations, "population": population,
            "lambda": lam, "expand_scale": expand_scale, "seed": seed,
        },
    }


# =============================================================================
# 3. 专家规则系统（硬剪枝，优先于 LLM 执行）
# =============================================================================
class ExpertRules:
    def __init__(self, entity_type: dict[str, str]):
        self.entity_type = entity_type
        self.hit_log: list[dict] = []

    def check(self, edge: dict, path: list[dict], question: str, depth: int) -> tuple[bool, float, str]:
        """返回 (是否允许该动作, 路径惩罚系数, 触发规则)。"""
        penalty, reasons = 0.0, []
        chain = path + [edge]
        entities = {edge["next"]} | {s["h"] for s in chain} | {s["t"] for s in chain}

        # R1 哑光 + 素颜：降权
        if "哑光" in entities and "素颜" in question:
            penalty += 0.25
            reasons.append("哑光×素颜降权")
        # R2 裸色系 + 晚宴：降权
        if "裸色系" in entities and "晚宴" in question:
            penalty += 0.25
            reasons.append("裸色系×晚宴降权")
        # R3 连续反向跳转过多：降权（避免绕路）
        if len(chain) >= 3 and all(s.get("direction") == "reverse" for s in chain[-3:]):
            penalty += 0.2
            reasons.append("连续反向跳转降权")
        # R4 无逻辑跨关系：品牌节点后直接跳肤色（图谱中无此边）
        if len(chain) >= 2:
            pair = (chain[-2]["r"], chain[-1]["r"])
            if pair in {("属于品牌", "适合肤色"), ("属于品牌", "归属大类色系")}:
                return False, 1.0, "禁止无逻辑跨关系跳转"
        # R5 深度硬上限
        if depth > 6:
            return False, 1.0, "路径过深剪枝"

        if reasons:
            self.hit_log.append({"rules": reasons, "edge": edge["r"]})
        return True, penalty, ";".join(reasons)


# =============================================================================
# 4. LLM 辅助客户端（严格限制输出，禁止直接给答案）
# =============================================================================
class LLMClient:
    SYSTEM_PROMPT = (
        "你是美妆知识图谱推理校验助手。你只能依据给定的标准术语与三元组做判断，"
        "严禁输出任何口红产品名、品牌名或推荐答案，只允许输出 JSON 中的布尔值或 0~1 分数。"
    )

    def __init__(self):
        self.api_key = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model = os.getenv("LLM_MODEL", "qwen-plus")
        self.enabled = bool(self.api_key)
        self.hallucination_log: list[dict] = []
        self.call_count = 0

    def _mock_flag(self, key: str) -> bool:
        """无 Key 时的可复现模拟幻觉：约 12% 的合法动作被误判为非法。"""
        h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
        return h % 100 < 12

    def _call(self, prompt: str) -> dict | None:
        try:
            import requests
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                },
                timeout=8,
            )
            resp.raise_for_status()
            return json.loads(resp.json()["choices"][0]["message"]["content"])
        except Exception as exc:  # 网络/解析失败统一降级，不阻断搜索
            self.hallucination_log.append({"type": "call_failed", "detail": str(exc)[:120]})
            return None

    def check_action(self, edge: dict, path: list[dict]) -> tuple[bool, str]:
        """动作合法性校验：True=放行，False=剪枝。返回 (bool, 来源)。"""
        self.call_count += 1
        key = f"{edge['h']}|{edge['r']}|{edge['t']}|{edge['direction']}|{len(path)}"
        if not self.enabled:
            legal = not self._mock_flag(key)
            if not legal:
                self.hallucination_log.append({
                    "type": "mock_hallucination",
                    "triple": f"({edge['h']},{edge['r']},{edge['t']})",
                    "detail": "模拟 LLM 把合法美妆关系误判为非法",
                })
            return legal, "mock"
        data = self._call(
            "判断以下图谱跳转是否符合美妆常识，只输出 {\"legal\": true/false}。\n"
            f"三元组：({edge['h']}, {edge['r']}, {edge['t']})，方向：{edge['direction']}。\n"
            "标准关系：属于品牌/拥有细分类色号/归属大类色系/质地为/妆效为/适合肤色/适用场景/同色系风格/含有成分。"
        )
        if data is None:
            return True, "fallback"
        legal = bool(data.get("legal", True))
        if not legal:
            self.hallucination_log.append({
                "type": "llm_reject", "triple": f"({edge['h']},{edge['r']},{edge['t']})",
            })
        return legal, "llm"

    def score_path(self, path: list[dict]) -> float:
        """完整推理路径 reward 打分，0~1。"""
        if not self.enabled:
            rels = {s["r"] for s in path}
            length_factor = max(0.0, 1.0 - 0.08 * max(0, len(path) - 2))
            return round(min(1.0, 0.55 + 0.07 * len(rels) + 0.1 * length_factor), 3)
        data = self._call(
            "给下列推理路径的合理性打 0~1 分，只输出 {\"score\": 0.7}。不要输出任何产品名。\n"
            + " -> ".join(f"({s['h']},{s['r']},{s['t']})" for s in path)
        )
        if data is None:
            return 0.6
        try:
            return round(float(data.get("score", 0.6)), 3)
        except (TypeError, ValueError):
            return 0.6

    def explain(self, path: list[dict], answer_list: list[str]) -> str:
        """基于 path_history 生成自然语言解释（答案由后端拼接，不交给 LLM 生成）。"""
        if not path:
            return "未找到有效推理路径。"
        steps = "；".join(
            f"第{i}跳：{s['h']} —[{s['r']}]→ {s['t']}" if s.get("direction") == "forward"
            else f"第{i}跳：由 {s['t']} 沿 [{s['r']}] 反查到 {s['h']}"
            for i, s in enumerate(path, 1)
        )
        if self.enabled:
            data = self._call(
                "把下列推理步骤改写成一句通顺的中文解释，只输出 {\"text\": \"...\"}，"
                "严禁出现任何口红产品名或品牌名。\n" + steps
            )
            if data and data.get("text"):
                return str(data["text"]) + f" 共得到 {len(answer_list)} 个候选结果。"
        return f"推理过程：{steps}。据此得到 {len(answer_list)} 个候选结果。"


# =============================================================================
# 5. 路径价值分类器（sklearn 逻辑回归）
# =============================================================================
def path_features(path: list[dict], entity_type: dict[str, str]) -> list[float]:
    """路径 -> 特征向量：长度 / 反向边比例 / 关系 one-hot / 实体类型 one-hot / 是否经过色系节点。"""
    if not path:
        return [0.0] * (3 + len(RELATIONS) + len(ENTITY_TYPES))
    rels = [s["r"] for s in path]
    types = [entity_type.get(s["t"]) or entity_type.get(s["h"]) for s in path]
    ents = {s["h"] for s in path} | {s["t"] for s in path}
    base = [
        len(path) / 6.0,
        sum(1 for s in path if s.get("direction") == "reverse") / len(path),
        1.0 if any(entity_type.get(e) == "大类色系" for e in ents) else 0.0,
    ]
    return base + [1.0 if r in rels else 0.0 for r in RELATIONS] + [
        1.0 if t in types else 0.0 for t in ENTITY_TYPES
    ]


class PathClassifier:
    def __init__(self):
        self.model = None
        self.ready = False
        self.sample_count = 0
        self.fallback_reason = ""

    def fit(self, samples: list[tuple[list[float], int]], dump_csv: str | None = None) -> dict:
        """samples: [(feature_vector, label)]，label 1=有效路径，0=无效路径。"""
        self.sample_count = len(samples)
        if len(samples) < 8 or len({y for _, y in samples}) < 2:
            self.fallback_reason = "样本不足或标签单一，降级为规则打分"
            return {"ready": False, "reason": self.fallback_reason, "sample_count": self.sample_count}
        try:
            from sklearn.linear_model import LogisticRegression
            x = np.array([f for f, _ in samples], dtype=np.float32)
            y = np.array([lab for _, lab in samples], dtype=np.int32)
            self.model = LogisticRegression(max_iter=500, class_weight="balanced")
            self.model.fit(x, y)
            self.ready = True
            self.fallback_reason = ""
        except Exception as exc:
            self.model = None
            self.ready = False
            self.fallback_reason = f"sklearn 不可用：{exc}"
        if dump_csv:
            try:
                import csv
                with open(dump_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow([f"f{i}" for i in range(len(samples[0][0]))] + ["label"])
                    for feats, lab in samples:
                        w.writerow(list(feats) + [lab])
            except OSError:
                pass
        return {"ready": self.ready, "reason": self.fallback_reason, "sample_count": self.sample_count}

    def score(self, path: list[dict], entity_type: dict[str, str]) -> float:
        if self.ready and self.model is not None:
            x = np.array([path_features(path, entity_type)], dtype=np.float32)
            return round(float(self.model.predict_proba(x)[0][1]), 3)
        # 降级：路径越短、反向越少、经过色系节点则价值越高
        if not path:
            return 0.0
        rev = sum(1 for s in path if s.get("direction") == "reverse") / len(path)
        has_family = any(entity_type.get(s["t"]) == "大类色系" for s in path)
        return round(max(0.05, min(0.95, 0.75 - 0.25 * rev - 0.05 * len(path) + (0.1 if has_family else 0))), 3)
