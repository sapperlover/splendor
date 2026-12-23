# 256×4 双网络与注意力消融

R41 后续的采集精度、搜索预算和分支棋力评测见 [R41 自迭代实验流程](r41_iteration_zh-CN.md)。其中的 Policy 与 Value 组合只用于评测。

2026-12-15 更新结构化 Policy。以下命令在仓库根目录、`splendor` 环境中执行。先查看预设，无需实验数据。

```bash
conda activate splendor
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/torchinductor_cache"
tool=scripts/prepare_256x4_variants_20261214.py
python "$tool" models
```

所有主干均为 hidden 256、4 层、8 个注意力头、FFN 1024。双网络的两个主干各自保留这一规格，参数量和联合推理成本会上升。下表为实际模型可训练参数数目。

| 预设 | 与对照相比的变化 | 参数量 |
| --- | --- | ---: |
| `relations` | 共享主干，市场关系特征，Value 读全局、玩家与市场 | 3,828,226 |
| `dual` | 将 relations 拆成独立的 Policy 和 Value | 7,039,746 |
| `color_market` | relations 加 5 个颜色 token，保持 Value 读出 | 4,292,866 |
| `structured` | color_market 加上下文结构化 Policy 残差 | 4,300,555 |
| `color_v2` | color_market 加分层颜色特征 | 4,299,010 |
| `color_v3` | 状态侧逐色共享 MLP，动作侧独立归一化投影 | 4,203,170 |
| `structured_color_v2` | color_v2 加同一上下文结构化 Policy 残差 | 4,306,699 |
| `value_token` | color_market 改为专用 Value Token 读出 | 4,094,978 |
| `combined` | 两个独立主干均用颜色 V2，Policy 加结构化残差，Value 使用专用 token | 7,594,507 |

优先用 `relations` 和 `dual` 比较分离主干的效果。`structured`、`color_v2`、`value_token` 以 `color_market` 为共同对照。`structured_color_v2` 与 `color_v2` 只差结构化头。`combined` 同时改变多项，只能验证组合效果。比较时同时记录留出集 Policy KL、Value MSE、对固定对手的配对得分、每秒局数及显存。梯度隔离本身不能证明原模型存在负迁移。

## 模型与训练约定

- `entity_attention_dual_v1` 以 `policy_branch` 和 `value_branch` 分别定义两个标量注意力模型。两个编码器无共享参数，各自仅保留所需输出头。AdamW 使用两个参数组，动量分离，各自按 `max_grad_norm` 裁剪。默认同学习率，在双网络配置的 `learner` 中可单设正数 `value_learning_rate`。两边仍按同一训练进度保存和恢复。如果某分支整个批次的有效监督权重为零，该分支跳过本次 AdamW 更新，参数、动量及优化器步数保持不变。日志分记 `policy_grad_norm` 和 `value_grad_norm`，原 `grad_norm` 记二者较大值。
- `entity_attention_v2` 支持 `structured_policy` 和 `color_v2`，两者均依赖 `color_tokens=true`。结构化分数加到原候选动作的交叉注意力 logits 上，初值为零。按动作类别、盲留牌层级、取用与归还各色资源、支付、卡牌和贵族特征打分。盲留牌只利用公开层级。候选顺序、合法掩码及数据格式沿用现有实现。
- 颜色 V2 在原有每色 14 维之上增加 24 维。按三层公开市场分别计算最高标价、折扣后最大需求、最大缺口、缺口总和、有缺口的牌数，以及多一枚该色宝石可新买的牌数、最高分和总分。可购买性计入手中黄金。这个假设不检查银行库存和手牌上限，合法动作仍由引擎生成。
- `value_readout="value_token"` 在既有 25 个位置之后、颜色 token 之前插入可学习向量，经过各层自注意力后单独读出。共享版中该向量也参与 Policy 的注意力。组合版中它仅存在于 Value 分支。
- 当前训练入口支持无辅助头的标量目标。搜索设置 `actor_projection=false`。采集噪声、Policy 高预算抽样和 Value 全预算抽样协议保持原样，归档 λ 标签仍来自原搜索统计，未额外无噪声重搜。

## Color V3

2026-12-21 修订。以 `color_v2` 为直接对照，保留分层统计、256×4 主干、动作交叉注意力和市场 Value 读出。保持 `entity_attention_v2`，启用 `color_tokens`、`color_v2` 和 `color_v3`，关闭结构化头。原 V2 配置不加 `color_v3` 字段。本版替换初稿的 8 维共用投影，不能载入初稿的模型或优化器，需从头训练。原始归档格式不变。

- 状态侧按银行、玩家、卡牌、贵族分别设置跨五色共享的 32 维 MLP，在同色特征交互后求和。卡牌和贵族还接收银行、双方资源与折扣，公开市场来源的卡牌另接收对手逐色缺口。局部 MLP 不接收颜色 ID。保留卡牌成本、奖励和贵族需求到颜色 token 的关联投影。颜色身份初始化标准差为 0.02。
- 动作侧复用交叉注意力的 `memory_norm` 输出。用独立投影为每色生成 31 维表示，每组动作字段保留总量及加权和，共 32 维，涵盖拿取、支付、归还、目标牌和目标贵族。移除原拿取、支付、归还的三条额外投影。黄金保留独立输入。
- 初始化诊断使用 32 局随机行动，每 10 步抽一个位置，最多到第 60 步，共 222 个位置。三个初始化下，动作侧颜色投影输入 RMS 均为 1，前半样本平均基的伪逆在后半样本恢复颜色身份的准确率为 83.6%–98.6%。局部共享并未消除上下文中的颜色身份。该诊断不能预测训练后表现。

在包含上述改动和旧数据的云端仓库中，按文首设置环境后执行：

```bash
python -u scripts/offline_256x4_variants_20261214.py --arm color_v3
```

沿用 R32–R41 的 100,000 局、归档 λ 标签、4 个训练 worker、200,000 步和完整留出选点。结果写入 `runs/variants_r32_r41_20261214/color_v3/`。优先比较同一 R31 对手、相同开局的 `evaluation/s128n1.json`（每方总 128），再看 `evaluation/greedy.json` 和训练吞吐。每组 10,000 pair。历史 Color V2 得分分别为 49.49% 和 49.625%，原版 relations 为 47.84% 和 49.56%。单次训练之间的对局区间不衡量训练种子波动。V3 正式结果待测。

## 上下文结构化 Policy

新预设和 `fork --structured` 使用 `structured_policy="contextual"`。原配置 `true` 保持旧版原始牌面匹配和参数布局，`false` 关闭结构化头。已有旧版训练目录沿用原冻结配置，切换打分头需另开训练目录。两版都是零初始化的加性残差，原交叉注意力继续参与打分。

- 市场买牌、买自己的保留牌和留市场牌用三个独立输出读取 Transformer 编码后的目标牌。选贵族读取对应贵族 token。按角色在可见有效槽内匹配原始特征行，完全相同的行取平均分，匹配在低精度推理转换之前进行。支付阶段不重复计算买牌分。盲留只使用动作类型、公开层级和黄金收益。
- 拿不同色与拿两同色使用独立权重。前者叠加所选颜色中每个无序颜色对的分数。支付和归还按颜色分别计分。
- 两种留牌都以银行黄金库存大于零为获得黄金的条件。获得、支付、归还黄金分别计分。超过上限时沿用引擎的后续归还决策。沿用原有候选和状态格式，无需重编码归档。

云端在 `~/splendor-lambda-online` 下执行。下面两条命令各自从随机权重训练 200k 步并评测，依赖原有 R32–R41 池和归档 λ 标签。默认写入 `runs/variants_r32_r41_20261214/<arm>`。可在命令末尾追加 `--prepare-only` 只准备输入。两个新预设均保留共享主干及原市场 Value 读出。

```bash
python -u scripts/offline_256x4_variants_20261214.py --arm structured
python -u scripts/offline_256x4_variants_20261214.py --arm structured_color_v2
```

## 离线训练和独立选点

使用已有的归档搜索标量 λ 配置。下面的例子依赖 12 月 11 日生成的 R32–R41 数据池及其原始归档。新输入目录和训练目录要分开。准备脚本只生成配置，训练入口会校验数据身份。

```bash
arm=combined
inputs=runtime/variants_20261214/offline/$arm
run=runs/variants_20261214/offline/$arm
python "$tool" offline --arm "$arm" \
  --base-config runs/color_ablation_r32_r41_20261211/relations/config.json \
  --output "$inputs"
python -m splendor.offline_outcome --config "$inputs/config.json" --output "$run" --prepare-only
# 正式启动或恢复
python -m splendor.offline_outcome --config "$inputs/config.json" --output "$run"
# 完成训练后选点
python -m splendor.offline_outcome --config "$inputs/config.json" --output "$run" --select-only
```

离线从指定种子随机初始化，各塔依次初始化，不复制另一个塔。复用基准配置的清单、整局划分、种子、学习率、训练预算和按池确定的缓存，设置 4 个只读共享训练 worker。上述基准对应 100,000 局、200,000 步、每 5% 完整验证。换池时应使用该池自己的配置，确保缓存覆盖完整压缩训练池、标签与对齐开销。保留流式累计、Value 只传状态和批量标量回读，见[离线执行指南](offline_execution_zh-CN.md)。

`selection.json` 仍按完整留出 KL + MSE 选择同一步。双网络另写 `selection_dual.json`，在同一批已校验的完整验证节点中分别最小化 `policy_kl` 和 `value_loss`，同分取早。合成的 `checkpoints/best_dual.pt` 仅用于推理和评测。续训使用含优化器和 RNG 的同一步训练检查点。

## 共享检查点拆分

```bash
python "$tool" fork --dual \
  --source runs/entity_attention_256x4_online_p60k_forever_20261203/rounds/round-040/checkpoints/final.pt \
  --output runtime/variants_20261214/r41_dual.pt
```

只接受共享标量 v1 或 v2 的训练检查点。转换按参数名复制权重及 AdamW 状态，继承步数、抽样和 Torch RNG，记录父检查点的 SHA-256。可对已有颜色 token 且尚无结构化头的模型使用 `--structured`，可与 `--dual` 合用。颜色 V2 和新 Value Token 改变输入或读出，采用离线随机初始化。原始 R41 无颜色 token，在线配对只开放 `relations` 和 `dual`。

## R42 在线对照

依赖[原 R42 起点](value_outcome_zh-CN.md#后续-2564-自迭代实验的-r42-分支起点)的固定文件、路径和哈希，包括 R41 final、60,000 局快照、归档、六轮留出和原离线 101,397 步标尺。准备阶段会自动为 dual 转换权重，无需手工先运行 fork。

```bash
arm=dual
inputs=runtime/variants_20261214/online/$arm
run=runs/variants_20261214/online/$arm
python "$tool" online --arm "$arm" --output "$inputs"
python -m splendor.random_budget_iteration --config "$inputs/config.json" --check
# 以新分支累计 6 轮为示例，恢复时复用输入和输出目录
python -m splendor.random_budget_iteration --config "$inputs/config.json" --output "$run" --rounds 6
```

两组均用 λ=0.8，从数据轮 146 开始，继承切换前的高预算 S256N4（总 1,024）与低预算 S128N1（总 128）。每轮先跑 GPU eager W14 greedy，再用配置 A 的 4,000 活跃局版本跑双方 FPU S128N1（各总 128，reduction 0.3，c_puct 1.0）。各 2,000 pair，交换先后手。准备命令要求目标输入目录不存在，恢复直接使用已生成的配置。

本地验证覆盖 CPU 前向、短搜索、小型归档训练、恢复、独立选点和配置生成。R36 真实检查点拆分后在三个开局上的 logits 和 Value 与原模型逐元素相同。新结构化头的正式棋力和训练吞吐仍待实测。
