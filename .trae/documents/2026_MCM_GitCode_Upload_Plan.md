# 全量项目上传至 GitCode 实施方案 (修订版)

为了满足您“除了数据集外全部上传”的要求，并确保项目的完整性与复现性，我制定了以下详细的 Git 上传方案。

## 核心目标
1. **全量备份**：上传所有代码、模型、配置、研究文档（PDF/Word）、IDE 记录（.trae/documents）以及实验结果图表。
2. **精准过滤**：仅排除体积巨大的原始数据（data/raw/ 和 松下数据集.zip）以及环境缓存。
3. **复现保证**：通过 Git 包含完整的配置文件和处理脚本，确保在拥有数据集的前提下，运行代码能产生一致结果。

## 实施细节

### 1. Git 初始化与远程链接
- 在本地目录初始化 Git。
- 添加远程仓库：`https://oauth2:b7E1hP5HDAHRhzxfomdpQE3V@gitcode.com/TJCU/2026MCM.git`。
- 设置主分支为 `main`。

### 2. 精细化 `.gitignore` 配置
为了包含除数据集外的所有内容，我将配置如下规则：
- **排除项**：
    - `data/raw/` (原始实验数据)
    - `松下数据集.zip` (备份压缩包)
    - `__pycache__/` & `*.pyc` (Python 编译缓存)
    - `venv/` (虚拟环境)
    - `*.log` (运行日志，保持仓库整洁)
    - `err.txt`, `out.txt` (临时调试输出)
- **包含项**：
    - 所有 `.py` 脚本、`.yaml` 配置、`.json` 处理结果。
    - `results/` 下的所有图片和 CSV 报表。
    - 根目录下所有的 PDF 和 DOCX 翻译/思路文档。
    - `.trae/documents/` 下的所有 Markdown 文档（特别包含您的研究记录）。

### 3. 提交与推送流程
- **暂存**：`git add .` (根据 ignore 规则自动包含除数据集外的所有文件)。
- **提交**：使用描述性注释 `Complete solution for 2026 MCM Problem A: Code, Models, and Research Docs`。
- **推送**：推送到 GitCode 仓库。

## 验证复现性
- 项目包含 [config.yaml](file:///d:/Documents/Desktop/%E6%95%B0%E5%AD%A6%E5%BB%BA%E6%A8%A1%E7%BE%8E%E8%B5%9B/config/config.yaml) 中的随机种子 `seed: 42`。
- 项目包含 [preprocess.py](file:///d:/Documents/Desktop/%E6%95%B0%E5%AD%A6%E5%BB%BA%E6%A8%A1%E7%BE%8E%E8%B5%9B/scripts/preprocess.py) 的完整处理逻辑。
- 只要用户将原始数据集放入 `data/raw`，运行脚本即可得到完全一致的 `params_2d_lookup.json`。

---
**如果您确认此方案，我将立即开始执行上传。**
