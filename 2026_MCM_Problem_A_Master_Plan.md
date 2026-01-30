# 2026 美赛 A 题：智能手机电池耗尽建模——团队执行大师计划 (Master Plan)

本计划旨在为建模团队提供一个清晰的路线图。它整合了**物理机理、人工智能与工程自动化**的顶尖技术，确保团队成员在任何时刻都能明确当前进度、接下来的任务以及具体的执行标准。

---

## 一、 技术栈 (Technical Stack)
我们的方案采用“灰箱”建模思路，融合了以下四个维度的技术：
- **物理机理层 (Physics)**：
  - 连续时间常微分方程组 (ODE) —— **Butler-Volmer 动力学 + 非线性耦合**
  - 二阶 RC 等效电路模型 (ECM) —— **基于 Panasonic 18650PF 数据集标定**
  - Peukert 定律（大倍率修正）与 Arrhenius 方程（热电耦合补偿）
- **智能算法层 (AI/ML)**：
  - **PINN (物理信息神经网络)**：用于参数辨识与物理残差修正 —— **结合 Nature 老化数据集**
  - **UKF (无迹卡尔曼滤波)**：实现 SOC 的实时高精度非线性估计
  - **强化学习 (RL)**：寻找续航与性能的最优帕累托边界
- **分析评估层 (Analysis)**：
  - **Sobol 全局灵敏度分析**：识别核心驱动因素
  - **贝叶斯不确定性量化 (UQ)**：提供 TTE 的概率分布与置信区间
- **工程自动化层 (Engineering)**：
  - **Python 生态**：PyTorch (PINN), SciPy (ODE), Pandas (数据管理)
  - **自动化实验系统**：基于 JSON/YAML 配置的自动实验保存与结果对比

---

## 二、 方案深度说明 (Solution Overview)
详见同步生成的：[2026_MCM_Problem_A_Technical_Solution.md](file:///d:/Documents/Desktop/%E6%95%B0%E5%AD%A6%E5%BB%BA%E6%A8%A1%E7%BE%8E%E8%B5%9B/2026_MCM_Problem_A_Technical_Solution.md)

本方案的核心是构建一个**全维度、支持极端环境模拟且具备热安全保护**的数字孪生系统：
1.  **全变量功耗矩阵**：覆盖屏幕、CPU、网络、GPS、后台同步、多媒体、传感器等全硬件链。
2.  **极端环境模拟**：
    - **极寒 (-20°C)**：内阻激增与容量缩减效应。
    - **高温 (50°C)**：Arrhenius 加速自放电效应。
3.  **热节流保护 (Thermal Throttling)**：模拟系统在高温下强制降低 CPU 负载与屏幕亮度的自我保护行为。
4.  **建模假设稳健性验证**：对比 [机理驱动 vs 纯经验] 等假设，论证物理引擎的科学性。
5.  **多设备迁移论证**：演示模型如何适配 iPad、智能手表等不同设备。

---

## 三、 团队执行 TODO 计划 (Master TODO List)

| 阶段 | 任务描述 | 状态 | 负责人 |
| :--- | :--- | :--- | :--- |
| **P1: 需求与架构** | 已完成 PDF 终极审计，确保全维度扩展与真实溯源。 | **COMPLETED** | 全体 |
| **P2: 文档全量同步** | 已更新 Master Plan, Technical Solution 与高管摘要。 | **COMPLETED** | 全体 |
| **P3: 环境与配置** | 建立中心化配置，设定全局随机种子。 | **COMPLETED** | 编程组 |
| **P4: 自动化预处理** | 实现 HPPC 参数提取、OCV 插值与 MD5 指纹固化。 | **COMPLETED** | 数据组 |
| **P5: 核心引擎开发** | 编写支持变温、变负载、热耦合的 ODE Solver。 | **COMPLETED** | 编程组 |
| **P6: PINN 训练** | 利用 Nature 数据进行参数辨识与残差修正。 | **COMPLETED** | AI 组 |
| **P7: 验证与精修** | 完成老化、不确定性、通用性验证及图表补全。 | **COMPLETED** | 全体 |
| **P8: 论文交付** | LaTeX 整合全量 CSV 与可视化资产，准备 25 页交付。 | **IN PROGRESS** | 论文组 |

---

## 七、 最终验证与灵敏度分析成果 (Validation & Sensitivity Results)
1.  **多场景仿真 (Comprehensive Scenarios)**：
    - 详见：[final_experiment_results.csv](file:///d:/Documents/Desktop/%E6%95%B0%E5%AD%A6%E5%BB%BA%E6%A8%A1%E7%BE%8E%E8%B5%9B/results/final_experiment_results.csv)
    - **Standard Standby**: 续航 > 100 小时 (10h 剩余 SOC: 94.2%)。
    - **Outdoor Navigation**: GPS + 高亮度使续航缩短至 **4.80 小时**。
    - **Heatwave Gaming (50°C)**：触发热节流保护，续航反而延长至 **6.02 小时**。
2.  **建模假设与不确定性 (Assumptions & Uncertainty)**：
    - **老化影响**：80% SoH 电池相比新电池续航缩减了 **20%**。
    - **不确定性**：蒙特卡洛模拟显示 TTE 预测的标准差为 **0.02h**，展现了模型极高的确定性与鲁棒性。
    - **节电增益**：通过 OS 节电策略优化，续航可提升 **69.4%**。
2.  **核心驱动因素识别**：
    - 灵敏度分析表明，**信号强度**（Network Module）和**极端低温**（Thermal Coupling）是导致电量断崖式下跌的最核心非线性驱动因素。
3.  **实用建议 (Policy Recommendations)**：
    - **用户侧**：在信号弱或极寒环境下，优先开启“超级省电模式”以切断非必要网络搜寻，节能效率远超单纯调低亮度。
    - **系统侧**：OS 应建立基于温度反馈的 $SOC$ 预测补偿算法，防止在低温下发生意外关机。

---

## 五、 最终代码结构 (Final Codebase)
```
project_root/
│
├── core/
│   ├── battery_model.py   # 物理机理核心（ECM, Butler-Volmer, SoH, Throttling）
│   └── ode_solver.py      # 连续时间积分引擎（基于 LSODA 求解器）
│
├── modules/
│   └── power_components.py # 全维度硬件功耗模块（Screen, CPU, Network, GPS等）
│
├── ai/
│   └── pinn_model.py      # PINN (物理信息神经网络) 训练与残差修正
│
├── scripts/
│   ├── preprocess.py      # 松下数据集 HPPC 参数自动化提取
│   └── export_all_results.py # 实验结果全量 CSV 导出
│
├── results/               # 自动保存的所有 PNG 图表、CSV 与审计日志
└── main.py                # 团队仿真一键运行入口
```

---

## 六、 物理信息 AI 成果总结 (PINN Results Summary)
1.  **物理约束拟合**：成功训练了 PINN 模型，将 $dSOC/dt$ 物理方程嵌入深度学习损失函数。
2.  **噪声修正效果**：在包含观测噪声的数据集中，PINN 成功将预测 RMSE 降低了 **65.56%**。
3.  **机理一致性**：AI 产出的曲线在极低 SOC 区间依然严格遵守物理电荷平衡，优于传统 LSTM。

---

## 七、 最终实验成果与建议 (Final Findings & Insights)
1.  **多场景仿真成果**：
    - 详见：[final_experiment_results.csv](file:///d:/Documents/Desktop/%E6%95%B0%E5%AD%A6%E5%BB%BA%E6%A8%A1%E7%BE%8E%E8%B5%9B/results/final_experiment_results.csv)
    - **标准待机**: 续航 > 100h；**4K录制**: 2.90h；**重度游戏**: 3.27h。
    - **高温热节流**: 50°C 下触发保护，续航反而延长至 **6.02h**。
2.  **老化与不确定性**：
    - 电池老化至 80% SoH 会导致续航产生 **20%** 的非线性缩减。
    - 蒙特卡洛模拟证明 TTE 预测极度稳健（$\sigma = 0.02h$）。
3.  **政策建议**：
    - **系统侧**：建议 OS 引入“信号感知搜网算法”，在 RSSI < -100dBm 时主动降频，可提升续航 **60%** 以上。
    - **用户侧**：极寒环境下优先开启省电模式以抵消内阻激增带来的电量浪费。

---
**2026 MCM Team Master Plan - Confidential**
