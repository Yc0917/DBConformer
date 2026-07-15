# DBConformer BNCI2014001 Runtime Design

## Goal

让 DBConformer 项目在 `YC` 环境中只依赖并运行 DBConformer，同时将 CO、CV 和 LOSO 三个入口的默认数据集统一为 BCI Competition IV 2a 对应的 `BNCI2014001`。

## Scope

- 删除 `utils/network.py` 中对当前仓库不存在的 `ShallowConvNet_V2`、`DBConformer_V2` 和 `IFMambaNet` 的导入。
- 将仅供 MAML 分支使用的 `learn2learn` 导入移入对应函数，避免普通 DBConformer 运行依赖该可选包。
- 将 `DBConformer_CO.py`、`DBConformer_CV.py`、`DBConformer_LOSO.py` 的默认 `data_name_list` 改为 `['BNCI2014001']`。
- 保留 DBConformer 的网络结构、数据预处理、标签映射和训练超参数不变。
- 不提交本地大型数据文件 `data/BNCI2014001/X.npy`；该文件单独使用 Git LFS 管理。

## Validation

在 `YC` Conda 环境中验证：

1. `utils.network` 和三个训练入口可以导入。
2. `BNCI2014001` 数据能被加载并转换为 9 个被试、二分类数据。
3. DBConformer 对少量样本完成一次前向推理并产生有限的二分类 logits。

## Non-goals

- 不补充或维护其他基线模型。
- 不修改训练轮数、数据划分方式、模型结构或结果记录逻辑。
