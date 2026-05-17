import streamlit as st
import numpy as np
import cv2
from io import BytesIO

from vibe_coding import (
    canny_manual,
    detect_harris,
    detect_sift,
    draw_keypoints,
    match_features,
    compute_ransac,
    warp_match_visualization,
    stitch_images,
)


def cv2_to_bytes(image):
    _, buffer = cv2.imencode('.png', image)
    return buffer.tobytes()


def read_uploaded_image(uploaded_file):
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('无法读取上传的图像，请确认文件格式正确。')
    return image


def to_rgb(image):
    if image is None:
        return image
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


st.set_page_config(page_title='Vibe Coding 图像特征检测与匹配', layout='wide')
st.title('Vibe Coding 图像特征检测与匹配')

mode = st.sidebar.selectbox(
    '选择演示模式',
    ['边缘检测', '特征点检测', '图像匹配', '全景拼接']
)

if mode == '边缘检测':
    uploaded = st.file_uploader('上传一张图像', type=['png', 'jpg', 'jpeg'])
    if uploaded is not None:
        try:
            image = read_uploaded_image(uploaded)
            magnitude, nms, edges = canny_manual(image)
            col1, col2, col3 = st.columns(3)
            col1.image(to_rgb(cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR)), caption='梯度幅值', use_column_width=True)
            col2.image(to_rgb(cv2.cvtColor(nms, cv2.COLOR_GRAY2BGR)), caption='非最大值抑制', use_column_width=True)
            col3.image(to_rgb(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)), caption='最终 Canny 边缘', use_column_width=True)
        except Exception as exc:
            st.error(f'处理失败：{exc}')

elif mode == '特征点检测':
    uploaded = st.file_uploader('上传一张图像', type=['png', 'jpg', 'jpeg'])
    if uploaded is not None:
        try:
            image = read_uploaded_image(uploaded)
            harris_kp, _ = detect_harris(image)
            sift_kp, _ = detect_sift(image)
            harris_vis = draw_keypoints(image, harris_kp, color=(255, 0, 0), radius_factor=4)
            sift_vis = draw_keypoints(image, sift_kp, color=(0, 255, 0), radius_factor=2)
            col1, col2 = st.columns(2)
            col1.image(to_rgb(harris_vis), caption='Harris 特征点', use_column_width=True)
            col2.image(to_rgb(sift_vis), caption='SIFT 特征点', use_column_width=True)
        except Exception as exc:
            st.error(f'处理失败：{exc}')

elif mode == '图像匹配':
    uploaded1 = st.file_uploader('上传第一张图像', type=['png', 'jpg', 'jpeg'], key='img1')
    uploaded2 = st.file_uploader('上传第二张图像', type=['png', 'jpg', 'jpeg'], key='img2')
    if uploaded1 is not None and uploaded2 is not None:
        try:
            img1 = read_uploaded_image(uploaded1)
            img2 = read_uploaded_image(uploaded2)
            kp1, kp2, matches = match_features(img1, img2)
            initial_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            H, mask = compute_ransac(kp1, kp2, matches)
            col1, col2 = st.columns(2)
            col1.image(to_rgb(initial_matches), caption='初始 SIFT 匹配', use_column_width=True)
            if H is not None:
                inliers = [m for m, msk in zip(matches, mask.ravel()) if msk]
                inlier_img = cv2.drawMatches(img1, kp1, img2, kp2, inliers, None, matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                aligned = warp_match_visualization(img1, img2, H)
                col2.image(to_rgb(inlier_img), caption='RANSAC 内点匹配', use_column_width=True)
                st.image(to_rgb(aligned), caption='变换对齐结果', use_column_width=True)
            else:
                col2.warning('RANSAC 未能找到可靠单应矩阵，请尝试更相似的图像组合。')
        except Exception as exc:
            st.error(f'处理失败：{exc}')

elif mode == '全景拼接':
    uploaded_files = st.file_uploader('上传多张重叠图像', type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
    if uploaded_files and len(uploaded_files) >= 2:
        try:
            images = [read_uploaded_image(f) for f in uploaded_files]
            panorama_linear = stitch_images(images, blend='linear')
            panorama_feather = stitch_images(images, blend='feather')
            col1, col2 = st.columns(2)
            col1.image(to_rgb(panorama_linear), caption='线性混合 Panorama', use_column_width=True)
            col2.image(to_rgb(panorama_feather), caption='羽化混合 Panorama', use_column_width=True)
        except Exception as exc:
            st.error(f'拼接失败：{exc}')
    else:
        st.info('请至少上传两张重叠场景图像进行拼接。')
