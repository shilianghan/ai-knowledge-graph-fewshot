# 知识图谱多跳推理搜索与小样本特征校准系统

《人工智能》选修课程论文配套代码。

- 作者：时靓晗（学号 202425330218，数据科学与大数据技术）
- 指导教师：王美华
- 论文题目：知识图谱多跳推理的搜索策略与小样本特征校准

## 项目构成

```
ai-knowledge-graph-fewshot/
├── main.py                 # 后端入口：图谱加载、问句解析、BFS/A*/MCTS、全部 FastAPI 接口
├── advanced.py             # 进阶模块：启发函数 h(n)、GA 遗传算法、专家规则、LLM 客户端、路径分类器
├── kg.json                 # 口红领域知识图谱（实体—关系—三元组）
├── alias_map.json          # 别名映射字典，别名不进入图谱实体
├── qa_testset.json         # 2–4 跳混合多跳问答验证集
├── requirements.txt        # Python 依赖清单
├── few_shot_cls/           # 小样本图像分类模块（独立，不改动原有推理代码）
│   ├── lip_fewshot/        # 自建口红色系小样本数据集（9 类 × 10 张，84×84）
│   ├── dataset.py          # 自定义 Dataset + Episode 小样本采样器
│   ├── resnet12.py         # ResNet12 主干网络
│   ├── model.py            # 特征均值-方差校准 + 原型自适应更新模块
│   ├── train_main.py       # 主训练 & 消融实验入口
│   ├── train_maml.py       # MAML 元学习基线训练脚本
│   ├── inference.py        # 推理：输入图片输出大类色系标签，对接 KG 接口
│   ├── export_onnx.py      # 导出 ONNX 模型，端侧部署
│   ├── checkpoints/        # 训练权重（baseline / calib_only / proto_only / full / maml）
│   └── results/            # 离线消融实验结果 ablation_results.json
└── frontend/               # Vue3 + Vite 前端工程
    ├── package.json
    ├── vite.config.js       # 代理配置，/api 转发到后端 8000 端口
    ├── index.html
    ├── public/lip_image/    # 前端展示用口红图片
    └── src/
        ├── main.js / App.vue / router.js / style.css
        ├── api/index.js     # 统一封装后端 http 请求
        ├── utils/graph.js   # 节点配色、色系分组布局工具函数
        ├── components/       # G6Canvas.vue（图谱/搜索树画布）、EChart.vue（图表容器）
        └── views/
            ├── GraphView.vue       # Tab1：知识图谱可视化
            ├── AskView.vue         # Tab2：多跳问答推理
            ├── GaView.vue          # Tab3：GA 遗传算法调参
            ├── ExperimentView.vue  # Tab4：批量验证集对比实验
            └── FewShotView.vue     # 小样本色系识别演示
```

## 运行环境

- Python 3.12，依赖见 `requirements.txt`
- Node.js 18+（前端工程）
- 全部实验在 CPU 上可复现；随机种子 42

## 快速运行

### 1. 安装后端依赖

```powershell
pip install -r requirements.txt
```

### 2. 启动后端（FastAPI，端口 8000）

```powershell
python main.py
```

### 3. 启动前端（Vue3 + Vite，端口 5173）

```powershell
cd frontend
npm install
npm run dev
```

浏览器访问 http://localhost:5173 ，`/api` 请求由 Vite 代理到后端 `127.0.0.1:8000`。

### 4. 小样本分类（可选，独立脚本）

```powershell
cd few_shot_cls
python train_main.py        # 训练 + 消融实验，结果写入 results/ablation_results.json
python inference.py         # 单张图片色系识别推理
python export_onnx.py       # 将 full.pth 导出为 ONNX
```

## 方法与实验摘要

- **多跳搜索对照**：在同一份 20 条多跳验证集上比较 BFS、手工参数 A*、GA 调参 A*、混合架构 A*、MCTS 五组策略，指标为答案准确率、平均扩展节点、平均推理步数、冗余路径占比。
- **GA 调参**：对启发函数权重 (α, β) 做实数编码遗传算法搜索，适应度 = 成功率 − λ × 扩展惩罚。
- **小样本分类**：ResNet12 原型网络 + 特征均值-方差校准 + 原型自适应更新，5-way 1-shot 协议下与朴素 ResNet12、MAML（一阶）基线对比并做消融。

## 说明

- 大模型相关接口在未配置密钥时自动降级为本地 mock：用动作三元组、方向与路径长度做哈希，模拟约 12% 的合法动作误判；论文实验数据均在该模式下取得，保证可复现。
- 数据集为自建口红色系试色图，仅用于课程实验；图片版权归对应品牌所有。
- `few_shot_cls/checkpoints/` 内为训练权重，可由 `train_main.py` 重新生成；如仓库体积受限，可删除该目录后自行训练。
