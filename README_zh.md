# 🎨 NeMo Data Designer

[![CI](https://github.com/NVIDIA-NeMo/DataDesigner/actions/workflows/ci.yml/badge.svg)](https://github.com/NVIDIA-NeMo/DataDesigner/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10 - 3.13](https://img.shields.io/badge/🐍_Python-3.10_|_3.11_|_3.12_|_3.13-blue.svg)](https://www.python.org/downloads/) [![NeMo Microservices](https://img.shields.io/badge/NeMo-Microservices-76b900)](https://docs.nvidia.com/nemo/microservices/latest/index.html) [![Code](https://img.shields.io/badge/Code-Documentation-8A2BE2.svg)](https://nvidia-nemo.github.io/DataDesigner/) ![Tokens](https://img.shields.io/badge/250+_Billion-Tokens_Generated-76b900.svg?logo=nvidia&logoColor=white)

**从零开始或使用您自己的种子数据生成高质量的合成数据集。**

---

## 欢迎！

Data Designer 帮助您创建超越简单 LLM 提示词的合成数据集。无论您是需要多样的统计分布、字段之间有意义的相关性，还是经过验证的高质量输出，Data Designer 都提供了一个灵活的框架来构建生产级的合成数据。

## 使用 Data Designer 您可以做什么？

- **生成多样化的数据**：使用统计采样器、LLM 或现有的种子数据集
- **控制关联关系**：通过感知依赖的生成方式控制字段之间的关系
- **验证质量**：内置 Python、SQL 以及自定义的本地和远程验证器
- **为输出评分**：使用 LLM-as-a-judge（LLM 担任评委）进行质量评估
- **快速迭代**：在进行全面生成之前使用预览模式进行迭代

---

### ⚠️ 安全通知：LiteLLM 供应链事件 (2026-03-24)

2026 年 3 月 24 日，`litellm` 的恶意版本 ([1.82.7 和 1.82.8](https://github.com/BerriAI/litellm/issues/24518)) 被发布到 PyPI，其中包含凭据窃取程序。这些受损的软件包在被移除前公开了 [大约五个小时](https://www.okta.com/blog/threat-intelligence/litellm-supply-chain-attack--an-explainer-for-identity-pros/) (10:39 – 16:00 UTC)。

可能解析到这些版本的 Data Designer 版本仅有 **v0.2.2** (2025 年 12 月) 和 **v0.2.3** (2026 年 1 月)，因为它们带有较宽松的 `litellm<2` 上限约束。这些版本已有近三个月的历史，并已被随后的八个版本所取代——作为预防措施，这两个版本都已从 PyPI 中撤回。所有其他版本 (v0.3.0 – v0.5.3) 都将 `litellm` 固定在 `>=1.73.6,<1.80.12`，从未与 1.82.x 兼容。从 v0.5.4 开始，`litellm` 不再是依赖项。

要通过 Data Designer 受到影响，您需要明确固定使用这两个旧版本之一，*并且*在 3 月 24 日那五个小时的时间窗口内运行了全新的 `pip install` 或依赖缓存更新，从而解析到了恶意版本的 `litellm`。如果您认为自己可能受到影响，请参阅 [BerriAI 的事件报告](https://github.com/BerriAI/litellm/issues/24518) 以获取补救步骤。

---

## 快速入门

### 1. 安装

```bash
pip install data-designer
```

或者从源码安装：

```bash
git clone https://github.com/NVIDIA-NeMo/DataDesigner.git
cd DataDesigner
make install
```

### 2. 设置您的 API Key

从我们的默认模型提供商之一开始：

- [NVIDIA Build API](https://build.nvidia.com)
- [OpenAI](https://platform.openai.com/api-keys)
- [OpenRouter](https://openrouter.ai)

使用上述链接获取您的 API key，并设置一个或多个以下环境变量：
```bash
export NVIDIA_API_KEY="您的-api-key"

export OPENAI_API_KEY="您的-openai-api-key"

export OPENROUTER_API_KEY="您的-openrouter-api-key"
```

### 3. 开始生成数据！
```python
import data_designer.config as dd
from data_designer.interface import DataDesigner

# 使用默认设置初始化
data_designer = DataDesigner()
config_builder = dd.DataDesignerConfigBuilder()

# 添加产品类别字段
config_builder.add_column(
    dd.SamplerColumnConfig(
        name="product_category",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(
            values=["Electronics", "Clothing", "Home & Kitchen", "Books"],
        ),
    )
)

# 生成个性化的客户评价
config_builder.add_column(
    dd.LLMTextColumnConfig(
        name="review",
        model_alias="nvidia-text",
        prompt="Write a brief product review for a {{ product_category }} item you recently purchased.",
    )
)

# 预览您的数据集
preview = data_designer.preview(config_builder=config_builder)
preview.display_sample_record()
```

---

## 下一步？

### 📚 了解更多

- **[快速入门](https://nvidia-nemo.github.io/DataDesigner/latest/)** – 安装、配置并生成您的第一个数据集
- **[教程 Notebooks](https://nvidia-nemo.github.io/DataDesigner/latest/notebooks/)** – 循序渐进的交互式教程
- **[列类型](https://nvidia-nemo.github.io/DataDesigner/latest/concepts/columns/)** – 探索采样器、LLM 列、验证器等
- **[验证器](https://nvidia-nemo.github.io/DataDesigner/latest/concepts/validators/)** – 了解如何使用 Python、SQL 和远程验证器验证生成的数据
- **[模型配置](https://nvidia-nemo.github.io/DataDesigner/latest/concepts/models/model-configs/)** – 配置自定义模型和提供商
- **[人物采样](https://nvidia-nemo.github.io/DataDesigner/latest/concepts/person_sampling/)** – 了解如何采样带有人口统计属性的真实人物数据

### 🔧 通过 CLI 配置模型

```bash
data-designer config providers # 配置模型提供商
data-designer config models    # 设置您的模型配置
data-designer config list      # 查看当前设置
```

### 🤖 代理技能 (Agent Skill)

Data Designer 为编程代理提供了一项[技能 (skill)](https://nvidia-nemo.github.io/DataDesigner/latest/devnotes/data-designer-got-skills/)。只需描述您想要的数据集，您的代理就会处理架构设计、验证和生成。虽然该技能应该可以与其他支持技能的编程代理配合使用，但在现阶段我们的开发和测试重点是 [Claude Code](https://code.claude.com)。

**通过 [skills.sh](https://skills.sh) 安装**（请务必选择 Claude Code 作为附加代理）：

```bash
npx skills add NVIDIA-NeMo/DataDesigner
```

安装后，输入 `/data-designer` 或描述您想要的数据集，该技能就会启动。

### 🤝 参与其中

本仓库支持代理辅助开发 —— 请参阅 [CONTRIBUTING.md](CONTRIBUTING.md) 以了解推荐的工作流程。

- **[贡献指南](CONTRIBUTING.md)** – 如何参与贡献，包括代理辅助工作流
- **[GitHub Issues](https://github.com/NVIDIA-NeMo/DataDesigner/issues)** – 报告错误或提出功能需求

---

## 遥测 (Telemetry)

Data Designer 收集遥测数据以帮助我们为开发者改进库。我们收集：

* 使用的模型名称
* 输入 token 的数量
* 输出 token 的数量

**不收集任何用户或设备信息。** 这些数据不用于跟踪任何个人用户行为。它被用于汇总查看哪些模型在合成数据生成 (SDG) 中最受欢迎。我们将向社区分享这些使用数据。

具体来说，收集的是在 `ModelConfig` 对象中定义的模型名称。在以下配置示例中：

```python
ModelConfig(
    alias="nv-reasoning",
    model="nvidia/nemotron-3-super-120b-a12b",
    provider="nvidia",
    inference_parameters=ChatCompletionInferenceParams(
        temperature=1.0,
        top_p=0.95,
        max_tokens=4096,
    ),
)
```

`nvidia/nemotron-3-super-120b-a12b` 这个值将被收集。

要禁用遥测捕获，请设置 `NEMO_TELEMETRY_ENABLED=false`。

### 热门模型

此图表展示了从 2026 年 2 月 23 日到 2026 年 3 月 23 日期间，所有合成数据生成任务中 Data Designer 所使用的模型分布。

![用于合成数据生成的热门模型](docs/images/top-models.png)

_最后更新于 2026 年 3 月 23 日_

---

## 许可证

Apache License 2.0 – 详见 [LICENSE](LICENSE)。

---

## 引用

如果您在研究中使用了 NeMo Data Designer，请使用以下 BibTeX 条目进行引用：

```bibtex
@misc{nemo-data-designer,
  author = {The NeMo Data Designer Team, NVIDIA},
  title = {NeMo Data Designer: A framework for generating synthetic data from scratch or based on your own seed data},
  howpublished = {\url{https://github.com/NVIDIA-NeMo/DataDesigner}},
  year = {2025},
  note = {GitHub Repository},
}
```
