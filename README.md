# Vibe Coding 图像特征检测与匹配

本项目提供图像特征检测、匹配和全景拼接的演示代码，包含以下功能：

1. Canny 边缘检测，展示非最大值抑制前后的对比。
2. Harris 与 SIFT 特征点检测，并在图像上可视化不同方法的关键点。
3. 两幅图像特征匹配，可视化初始匹配、RANSAC 过滤后的内点匹配、以及变换对齐结果。
4. 多幅图像全景拼接，比较线性混合（linear）和羽化混合（feather）效果。

## 安装

```bash
pip install -r requirements.txt
```

> 如果在 Streamlit 或无显示环境中部署，请使用 `opencv-contrib-python-headless` 以避免 `cv2` 导入失败。
>
> 如果系统无法直接访问 PyPI 或遇到 SSL 证书错误，可尝试：
>
> ```bash
> pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
> ```
>
> 或者在离线环境中使用本地 wheel 文件安装。 

## 使用

```bash
python vibe_coding.py --edge input.jpg
python vibe_coding.py --features input.jpg
python vibe_coding.py --match image1.jpg image2.jpg
python vibe_coding.py --stitch left.jpg center.jpg right.jpg --output output_folder
```

## Streamlit Web 应用

```bash
streamlit run app.py
```

Streamlit 应用现在包含内置示例图像：
- 边缘检测和特征点检测可直接使用示例图像
- 图像匹配和全景拼接也支持内置演示图像对和图像组

如果部署到 Streamlit Cloud，请确保 `app.py` 在项目根目录。

## 输出说明

- `--edge`：展示梯度幅值、非最大值抑制后结果、最终 Canny 边缘。
- `--features`：在图像上绘制 Harris（红色）和 SIFT（绿色）关键点。
- `--match`：展示 SIFT 初始匹配、RANSAC 内点匹配、以及图像对齐结果。
- `--stitch`：生成全景图，并比较不同 blending 方法。
