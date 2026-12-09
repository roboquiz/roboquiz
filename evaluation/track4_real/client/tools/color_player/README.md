# 颜色序列播放器

在本机显示器全屏播放任意长度的颜色序列，每个颜色默认显示 2 秒。播放一轮后保持黑屏。

```bash
cd evaluation/track4_real/client/tools/color_player
./start.sh RBGR
```

天轶 NVIDIA 上请在本机图形桌面登录后运行；`start.sh` 会自动选择
`DISPLAY=:0` 和可用的 `XAUTHORITY`。未登录桌面时全屏播放无法打开显示器。

默认在编号 1 的显示器播放。支持任意长度的 `RBGR` 或 `R B G R` 两种写法，以及
`R/G/B/Y`、中英文颜色名和重复颜色。K 开始或重播，Esc 退出；这两个
快捷键不要求颜色窗口获得焦点。

等待时只保持纯黑屏：

```bash
./start.sh --black --monitor 1
```

查看当前桌面的显示器编号：

```bash
./start.sh --list-monitors
```

如需覆盖默认设置，可指定其他显示器：

```bash
./start.sh RGBR --monitor 0
```
