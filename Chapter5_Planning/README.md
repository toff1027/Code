# 第五章　基于条件响应预测的交互规划

| 目录 | 功能 |
| --- | --- |
| joint_training | 根据主体历史、场景上下文和候选自车动作预测交互响应并学习排序 |
| visual_features | 对齐仿真记录与视觉、世界模型特征 |
| visual_training | 在相同候选动作上比较不同输入模态 |
| safety_rank、ttc_baseline | 风险校准、动作选择和碰撞时间基线 |
| visual_closed_loop | 在 CARLA 中执行候选策略并评估闭环结果 |

在本章目录使用 Bash 加载导入路径。requirements.txt 只列出通用依赖。视觉特征提取和闭环评估还需要外部 SafeDriveVLA、相应权重、Bench2Drive 及匹配 CARLA 0.9.15 的 Python 客户端。按本地安装位置配置外部模块搜索路径。

```bash
source env.sh
python visual_training/train_features.py "$ARCHIVE" "$CACHE" "$OUT" "$PROTOCOL" --seed 1
```

ARCHIVE 指向配对仿真记录，CACHE 指向已对齐的特征缓存，PROTOCOL 指向对应实验协议。训练入口会校验文件摘要、样本顺序和候选动作顺序。闭环评估还需准备选定模型和策略配置。仅用于仿真实验。

运行闭环实验前设置 SAFEDRIVE_ROOT，指向包含 repo 和 runtime_checkpoints 的外部目录。shared 存放意图、响应和几何计算的共享实现。

无需数据即可执行基础检查。加载 env.sh 后运行 `python visual_training/test_forward.py`，使用合成输入检查四种模态的输出形状、有限值和反向传播。
