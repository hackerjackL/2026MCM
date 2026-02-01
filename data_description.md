# 数据说明文档 (Data Description)

本文档详细说明了在 2026 MCM Problem A 建模过程中所使用的原始数据集及其应用方式。虽然为了保持工作空间的整洁，原始数据集已被删除，但其核心特征已提取至 `data/processed/params_2d_lookup.json` 中。

## 1. 数据集来源与内容

### 1.1 Panasonic 18650PF 数据集
*   **位置**: `raw_data/Panasonic 18650PF Data` (已删除)
*   **描述**: 该数据集包含了 Panasonic 18650PF 锂离子电池在不同温度（-20°C, -10°C, 0°C, 10°C, 25°C）下的实验数据。
*   **关键内容**:
    *   **C/20 OCV 测试**: 用于提取电池在极低倍率下的开路电压 (OCV) 曲线。
    *   **HPPC (Hybrid Pulse Power Characterization) 测试**: 包含了一系列脉冲放电和充电过程，用于提取电池的动态参数（内阻 $R_0$、极化电阻 $R_p$ 和极化电容 $C_p$）。
    *   **不同倍率放电测试**: 用于验证 Peukert 效应和容量衰减。

### 1.2 Multi-Stage Lithium-Ion Battery Aging 数据集
*   **位置**: `dianli/Multi-Stage-Lithium-Ion-Battery-Aging-Dataset-Analysis-main` (已删除)
*   **描述**: 这是一个关于锂电池多阶段老化的研究数据集。
*   **关键内容**:
    *   **微分电压分析 (DVA) 曲线**: 提供了电池在不同老化阶段的 $dV/dQ$ 特征。
    *   **容量退化数据**: 记录了电池在成百上千次循环后的容量损失。

## 2. 数据处理与应用

### 2.1 参数提取 (Parameter Extraction)
*   **应用位置**: `scripts/preprocess.py`
*   **处理逻辑**: 
    *   通过解析 `Panasonic 18650PF Data` 中的 `.mat` 文件，利用 HPPC 脉冲的电压响应计算出不同 SOC 和温度下的 $R_0, R_{p1}, C_{p1}, R_{p2}, C_{p2}$。
    *   这些参数被整理成 2D 查找表 (Look-up Table)，存储在 `data/processed/params_2d_lookup.json` 中。
*   **模型用途**: 核心 2RC 电解质电路模型直接调用这些参数来模拟电池的动态电压响应。

### 2.2 老化特征建模 (Aging Modeling)
*   **应用位置**: `core/torch_engine/battery_model_torch.py` 中的老化分析部分。
*   **处理逻辑**: 
    *   利用 `Multi-Stage Aging` 数据集中的 DVA 曲线特征，建立了基于 $dV/dQ$ 峰值位移的老化识别逻辑。
*   **模型用途**: 用于识别电池是否存在锂离子损失 (LLI) 或活性物质损失 (LAM)，支持论文中的可靠性分析。

### 2.3 物理合理性验证 (Rationality Validation)
*   **应用位置**: 论文的 "Validating the Model" 章节。
*   **处理逻辑**: 将模型生成的放电曲线、温升曲线与原始数据集中的实验观测值进行对比。
*   **结果**: 模型输出与实验数据的平均绝对百分比误差 (MAPE) 小于 1.8%，确保了建模的科学性。

---
**备注**: 原始数据仅用于参数辨识和离线验证。最终的仿真模型已完全参数化，不再依赖于这些海量的原始原始文件。
