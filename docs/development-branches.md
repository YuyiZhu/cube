# Cube 分支协作

从 `main` 安装稳定版，按标签复现实验。日常开发以 `develop` 为基础，功能分支完成后向 `develop` 提交合并请求。通过集成测试后将 `develop` 合入 `main`，在发布提交上打版本标签。第一次发布的标签是 `v0.1`。

| 功能分支 | 主要范围 |
|---|---|
| `feat/charge-carrier` | 载流子跃迁速率、迁移率与收敛报告 |
| `feat/exciton` | 激发态参数、能量转移与激子扩散 |
| `feat/surface-hopping` | FSSH、FOB-SH 和非绝热动力学 |
| `feat/quantum` | 电子结构、转移积分、重组能及 QM/MM |
| `feat/kmc` | 通用 KMC 内核和四语言一致性 |
| `feat/geometry` | MD 帧读取、周期邻居、单体、二聚体与片段提取 |
| `feat/gpu` | GPU 加速、任务调度和资源管理 |
| `feat/polymer` | 聚合物回映射、共轭段识别和输运建模 |

这些分支共享完整的[控制文件模板](../input)。选择计算类型时，在自己的算例目录修改 `input` 开关即可。每个工作树分别运行 `uv sync --locked --extra workflow`，按需要增加其他依赖。具体实现见[各入口说明](site/implementation.md)。

```bash
git clone --branch develop https://github.com/YuyiZhu/cube.git cube
cd cube
git switch --track origin/feat/exciton
git merge --ff-only origin/develop
```

上例用于首次建立本地分支。已有本地提交时先用 `git fetch origin` 和 `git status` 检查分支状态，若无法快进，请合并并测试双方改动。跨模块公共接口改动在 `develop` 集成后，再同步到各功能分支。工作数据、虚拟环境和量化输出留在本地。

## 注册新计算类型

`src/cube/workflow/calculations.py` 是主模块注册表。新类型声明自己自动组织的子模块，可提供延迟加载的 solver。这不是独立子模块的权限表：任何已有子模块都可通过自身 `do=1` 独立运行，不要求主模块开启。

```python
from .calculations import CalculationType, register_calculation

# 示例仅演示接口，不是现有物理求解实现。
def solve_new_calculation(control, preparation_report, *, resume):
    from .new_calculation import solve
    return solve(control, preparation_report, resume=resume)

register_calculation('new-calculation', CalculationType(
    modules=('get_dimers_monomers', 'one-mol'),
    solver=solve_new_calculation,
))
```

注册在 CLI 构造参数之前完成，`$new-calculation / do=1 / $end` 和 `--only new-calculation` 自动可用，不需要逐处修改入口名字列表。模块按公共固定顺序去重；solver 在模块成功后执行，返回包含 `status=completed/partial` 的 JSON 可序列化字典。科学依赖在 solver 内导入，以保持解析与关闭入口无计算副作用。

只提供模块而未提供 solver 时，完整入口结束为 `prepared`；不支持整条计算时设置 `unavailable_reason` 并在预检说明。新增公共模块本身仍需实现其解析和调度，不能只在注册表中添加未知模块名称。

子模块开关使用统一契约：`do=1` 添加独立执行请求；`do=0` 禁用并阻止隐式调用；省略 `do` 保留自动调度。主流程和独立请求共用科学实现、报告和续算。公共改动见 [主模块／子模块设计](plans/2026-11-09-main-submodule-design.md)。

主模块段内可使用其模块名作为 0/1 选择，例如 `one-mol=0` 使该主流程不调用单体；独立子模块 `do=1` 不受这个选择限制。显式主请求 1 与子模块 do=0 冲突时，在执行前报错。详见 [主模块内部选择](plans/2026-11-09-main-module-selectors-design.md)。
