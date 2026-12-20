# D1 五组基线数据说明

[运行索引](runs.csv) 中每行对应一组基线的十轮连续回放。五组方法共用同一条大厅序列，得到 50 张轮末地图、45 条相邻轮次差分记录和 50 条事件匹配记录。

## 固定规则基线的选型依据

- [移椅短段](support/D1_B_sweep.csv) 记录六种固定配置，wait_s 为等待秒数，depth_weight 为深度权重。通过约束的配置中，t2 的变化宏 F1 最高，因此选用 t2 作为 B*。
- [等权配置](support/D1_B_equal.csv) 记录同一大厅的两次等权基线回放。H1 为大厅 D1 的场景代号。等权配置十轮宏 F1 为 0.01819，B* 为 0.01773。短段选型结果不能推及整段表现。

## D1 目录

| 文件 | 用途 |
|---|---|
| summary.csv | 每法一行。add、del 为增删方向，tp、fp、fn 为匹配、错误与遗漏，uncertain 是未判定提交，judged 为可判定总数。 |
| rounds_scored.csv | 每法 9 个相邻轮次。phase 是后图轮号，from_cells、to_cells 为两图占用格心数，unknown 与总表 uncertain 同义。 |
| events_scored.csv | 每法 10 个带方向的变化事件。surface、eligible、observed 依次为完整表面点、合格点和观测到的合格点。matched、missed 按有效窗口累计。target_geom_5cm 为归档辅助值。 |
| events.json、index.json | phase 至 through 为含首尾的有效轮次。cut 为各轮累积建图帧数，flags 为当轮存在的对象。 |
| rounds.csv | 十轮采集时间、事件、传感器数量与轨迹概况。单位为米、秒和毫秒，详见列名。第 9 轮需包含退行段。 |
| mapping_input.csv、holdout.csv | 仿真时间戳为纳秒，底盘世界系位置为米，旋转四元数按 x、y、z、w。1,555 帧点云中建图 1,183 帧，留出 120 帧，排除 252 帧。 |
| calibration.json | 静态留出双向距离的 P95、计分容差和网格尺寸，单位为米。 |
| methods.json | 运行标识、筛选后的配置、版本及原始摘要。raw_map_sha256 针对归档原件，打包后的文件请核对根目录 SHA256SUMS。 |
| maps.npz | 5 种方法各 10 张网格化轮末表面。键为方法代号加轮号，例如 B_p05。 |
| evidence.npz | truth__ 为几何参考，事件名后接 __x 和 __frame 表示可评分点及首次合格帧索引。hits、free、temp 分别为逐轮命中、自由空间位集与临时目标。 |

## 还原第 5 轮 B\* 的世界系格心坐标

在仓库根目录执行。数组按 C 顺序展平，保存有序索引的差分。三维轴依次为 x、y、z。

```python
import numpy as np

with np.load("data/baselines/D1/maps.npz", allow_pickle=False) as maps:
    code = np.cumsum(maps["B_p05"], dtype=np.int64)
ijk = np.column_stack(np.unravel_index(code, (610, 460, 165)))
xyz = (ijk + 0.5) * 0.02 + np.array([-0.10, -4.60, -0.10])
print(xyz.shape)
```

完整计分实现见 [verify_d1.py](../../scripts/verify_d1.py)。地图重采样、证据提取和网格化之前的原始点云不在本包内。

