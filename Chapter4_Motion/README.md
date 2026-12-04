# 第四章　多主体联合运动预测

主实现位于 research2/strong_20261029。cache.py 提取主干特征，model.py 中的 JointRefiner 在场景级候选上联合细化轨迹。共享路由与关系计算位于 research2/full_pipeline。evaluate.py 包含 AV2 联合指标和候选去重。

随附的 DONUT 源码来自 MKnoche/DONUT，实验记录的上游提交为 962c05a15a82bff5ea47541e9fb3842c782b2a1c。保留原许可。请按目标 CUDA 和 PyTorch 版本安装 PyG 扩展，依赖版本见 DONUT/requirements.txt。

在本章目录执行。ROOT 指向外部实验目录，需自行准备 AV2 数据和 weights/donut.ckpt。按 prepare、cache、train、evaluate 的顺序查看各入口参数。缓存准备完成后可运行预热检查。

```bash
export PYTHONPATH="$PWD:$PWD/DONUT:${PYTHONPATH:-}"
python -m research2.strong_20261029.prepare --help
python -m research2.strong_20261029.cache --help
python -m research2.strong_20261029.train --root "$ROOT" --stage warm --devices 1 --smoke
python -m research2.strong_20261029.evaluate --help
```

完整训练分 warm 和 finetune 两阶段。消融参数 --ablation 支持 full、no_intent_router、no_joint_attention 和 no_consistency_feedback，分别对应完整模型、去除意图路由、去除联合注意力、去除一致性反馈。
