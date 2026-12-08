# 布局对齐工具

将实时 ROS 相机画面与所选 MCAP 的任意彩色帧叠加，默认参考帧透明度为 40%。
实时画面和历史 MCAP 都会按 `calibration_bundle_optimized.json` 投影夹爪角点（绿=左，蓝=右），可在页面上关闭。
支持在叠加画面上自由标记，并将实时底图、参考帧和画笔标记合成为 PNG 保存。

```bash
cd /home/agilex/bmk_infra/tools/layout_alignment
./start.sh
```

浏览器打开 <http://localhost:5050>。可在网页中：

- 填写任意本机 MCAP/bag 目录并扫描（同名 `.mcap` 损坏时自动改读 `.bag`）
- 使用滑动条选择参考帧
- 调整画笔颜色和粗细、清空标记
- 填写本机 `.png` 保存路径并保存合成图

默认 MCAP 目录为 `/home/agilex/毛巾参考`，保存目录为 `/home/agilex/毛巾参考/marked_images/`。启动时终端会打印访问网址。
