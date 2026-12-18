# Single-exciton KMC

在 Cube 源码根目录运行。两组均为合成参数，程序使用 CPU，`dynamics` 提供可选的 NumPy 后向方程解。

```bash
uv sync --locked --extra dynamics
uv run --no-sync cube examples/exciton/input --check
uv run --no-sync cube examples/exciton/input
uv run --no-sync cube examples/exciton/input-quenching
```

- [周期链](chain.toml) 通过主入口运行。平均寿命应接近 1 ns，衰变时均方根位移应接近 95.46 Å。
- [单向猝灭](quenching.toml) 独立运行子模块。总猝灭产额的理论值为 37.5%。
- 输出在 `build/exciton/chain/` 和 `build/exciton/quenching/`。先查 `result.json` 的 `status` 和 `summary.counts`。`partial` 表示存在未完成衰变的激发。

更换参数时请换输出目录。保持参数不变可加 `--resume`。输入说明、读表脚本与 MD 归档转换见[中文教程](../../docs/site/exciton.md)。
