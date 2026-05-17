import argparse
import os
import cv2
import numpy as np
from matplotlib import pyplot as plt


def normalize(image):
    image = image.astype(np.float32)
    cv2.normalize(image, image, 0, 255, cv2.NORM_MINMAX)
    return image.astype(np.uint8)


def gaussian_blur(image, ksize=5, sigma=1.4):
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)


def compute_gradients(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)
    angle[angle >= 180] -= 180
    return magnitude, angle


def non_maximum_suppression(mag, angle):
    h, w = mag.shape
    result = np.zeros_like(mag, dtype=np.float32)
    angle_quant = ((angle + 22.5) // 45).astype(np.int32) % 4

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            direction = angle_quant[y, x]
            current = mag[y, x]
            if direction == 0:
                neighbors = (mag[y, x - 1], mag[y, x + 1])
            elif direction == 1:
                neighbors = (mag[y - 1, x + 1], mag[y + 1, x - 1])
            elif direction == 2:
                neighbors = (mag[y - 1, x], mag[y + 1, x])
            else:
                neighbors = (mag[y - 1, x - 1], mag[y + 1, x + 1])
            if current >= neighbors[0] and current >= neighbors[1]:
                result[y, x] = current
    return result


def hysteresis_threshold(nms, low_ratio=0.05, high_ratio=0.15):
    high = nms.max() * high_ratio
    low = high * low_ratio
    strong = 255
    weak = 75
    result = np.zeros_like(nms, dtype=np.uint8)
    strong_i, strong_j = np.where(nms >= high)
    weak_i, weak_j = np.where((nms <= high) & (nms >= low))
    result[strong_i, strong_j] = strong
    result[weak_i, weak_j] = weak

    h, w = nms.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if result[y, x] == weak:
                if 255 in result[y - 1:y + 2, x - 1:x + 2]:
                    result[y, x] = strong
                else:
                    result[y, x] = 0
    return result


def canny_manual(image, low_ratio=0.05, high_ratio=0.15):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = gaussian_blur(gray)
    magnitude, angle = compute_gradients(blurred)
    nms = non_maximum_suppression(magnitude, angle)
    edges = hysteresis_threshold(nms, low_ratio, high_ratio)
    return normalize(magnitude), normalize(nms), edges


def draw_keypoints(image, keypoints, color=(0, 255, 0), radius_factor=3, thickness=1):
    out = image.copy()
    for kp in keypoints:
        center = (int(kp.pt[0]), int(kp.pt[1]))
        radius = max(2, int(radius_factor * kp.size))
        cv2.circle(out, center, radius, color, thickness)
    return out


def detect_harris(image, block_size=2, ksize=3, k=0.04, threshold=0.01):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dst = cv2.cornerHarris(np.float32(gray), block_size, ksize, k)
    dst = cv2.dilate(dst, None)
    keypoints = []
    threshold_val = threshold * dst.max()
    ys, xs = np.where(dst > threshold_val)
    for x, y in zip(xs, ys):
        kp = cv2.KeyPoint(float(x), float(y), size=5)
        keypoints.append(kp)
    return keypoints, dst


def detect_sift(image, max_features=500):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features(img1, img2, ratio=0.75):
    kp1, des1 = detect_sift(img1)
    kp2, des2 = detect_sift(img2)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in raw_matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
    return kp1, kp2, good_matches


def compute_ransac(kp1, kp2, matches):
    if len(matches) < 4:
        return None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if H is not None:
        H = H.astype(np.float64)
    return H, mask


def warp_match_visualization(img1, img2, H):
    h2, w2 = img2.shape[:2]
    warped = cv2.warpPerspective(img1, H, (w2 + img1.shape[1], max(img1.shape[0], h2)))
    warped[0:h2, 0:w2] = img2
    return warped


def stitch_images(images, blend='linear'):
    base = images[0].copy()
    panorama = base.astype(np.float32)
    for i in range(1, len(images)):
        src = images[i]
        kp1, kp2, matches = match_features(base, src)
        H, mask = compute_ransac(kp1, kp2, matches)
        if H is None:
            raise ValueError(f"Not enough matches to align image {i}")

        corners = np.float32([[0, 0], [0, src.shape[0]], [src.shape[1], src.shape[0]], [src.shape[1], 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, H)
        all_corners = np.concatenate((warped_corners, np.float32([[0, 0], [0, base.shape[0]], [base.shape[1], base.shape[0]], [base.shape[1], 0]]).reshape(-1, 1, 2)), axis=0)
        [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
        translation = [-xmin, -ymin]
        transform = np.array([[1, 0, translation[0]], [0, 1, translation[1]], [0, 0, 1]], dtype=np.float64)

        output_size = (xmax - xmin, ymax - ymin)
        warped_base = cv2.warpPerspective(base, transform, output_size)
        warped_src = cv2.warpPerspective(src, transform.dot(H), output_size)

        if blend == 'linear':
            mask_base = (warped_base > 0).astype(np.float32)
            mask_src = (warped_src > 0).astype(np.float32)
            alpha = mask_base / (mask_base + mask_src + 1e-8)
            alpha = np.clip(alpha, 0, 1)
            panorama = (warped_base.astype(np.float32) * alpha + warped_src.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        else:
            overlap = (warped_base > 0).all(axis=2) & (warped_src > 0).all(axis=2)
            merged = warped_base.copy()
            merged[warped_src > 0] = warped_src[warped_src > 0]
            if blend == 'feather' and overlap.any():
                mask = np.zeros(output_size[::-1], dtype=np.float32)
                mask[overlap] = 1
                kernel = cv2.getGaussianKernel(101, 30)
                window = kernel * kernel.T
                feather = cv2.filter2D(mask, -1, window)
                feather = cv2.normalize(feather, None, 0, 1, cv2.NORM_MINMAX)
                for c in range(3):
                    merged[..., c] = warped_base[..., c] * (1 - feather) + warped_src[..., c] * feather
                panorama = merged.astype(np.uint8)
            else:
                panorama = merged

        base = panorama
    return base


def show_image(title, image, cmap=None):
    plt.figure(figsize=(10, 6))
    if cmap is None and len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image, cmap=cmap)
    plt.axis('off')
    plt.title(title)
    plt.tight_layout()


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图像：{image_path}。请检查文件路径是否正确。")
    return image


def compare_edge_detection(image_path, out_path=None):
    image = load_image(image_path)
    magnitude, nms, edges = canny_manual(image)
    show_image('Gradient Magnitude', magnitude, cmap='gray')
    show_image('After Non-Maximum Suppression', nms, cmap='gray')
    show_image('Final Canny Edges', edges, cmap='gray')
    if out_path:
        plt.savefig(out_path)
    plt.show()


def compare_feature_detection(image_path, out_path=None):
    image = load_image(image_path)
    harris_kp, _ = detect_harris(image)
    sift_kp, _ = detect_sift(image)
    harris_vis = draw_keypoints(image, harris_kp, color=(255, 0, 0), radius_factor=4)
    sift_vis = draw_keypoints(image, sift_kp, color=(0, 255, 0), radius_factor=2)
    show_image('Harris Keypoints', harris_vis)
    show_image('SIFT Keypoints', sift_vis)
    if out_path:
        plt.savefig(out_path)
    plt.show()


def visualize_matching(image1_path, image2_path, out_path=None):
    img1 = load_image(image1_path)
    img2 = load_image(image2_path)
    kp1, kp2, matches = match_features(img1, img2)
    initial_match_img = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    show_image('Initial SIFT Matches', initial_match_img)
    H, mask = compute_ransac(kp1, kp2, matches)
    if H is not None:
        inlier_matches = [m for m, msk in zip(matches, mask.ravel()) if msk]
        inlier_img = cv2.drawMatches(img1, kp1, img2, kp2, inlier_matches, None, matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        aligned = warp_match_visualization(img1, img2, H)
        show_image('RANSAC Inlier Matches', inlier_img)
        show_image('Warped Alignment', aligned)
    else:
        show_image('RANSAC Failed', np.zeros((100, 400, 3), dtype=np.uint8))
    if out_path:
        plt.savefig(out_path)
    plt.show()


def compare_blending(image_paths, out_dir=None):
    images = [cv2.imread(p) for p in image_paths]
    panorama_linear = stitch_images(images, blend='linear')
    try:
        panorama_feather = stitch_images(images, blend='feather')
    except Exception:
        panorama_feather = None
    show_image('Panorama with Linear Blending', panorama_linear)
    if panorama_feather is not None:
        show_image('Panorama with Feather Blending', panorama_feather)
    if out_dir:
        cv2.imwrite(os.path.join(out_dir, 'panorama_linear.png'), panorama_linear)
        if panorama_feather is not None:
            cv2.imwrite(os.path.join(out_dir, 'panorama_feather.png'), panorama_feather)
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description='Vibe Coding: 图像特征检测与匹配演示')
    parser.add_argument('--edge', help='输入图像路径，比较 Canny 边缘检测前后结果')
    parser.add_argument('--features', help='输入图像路径，比较 Harris 与 SIFT 特征点检测')
    parser.add_argument('--match', nargs=2, metavar=('IMG1', 'IMG2'), help='输入两幅图像，演示特征匹配与 RANSAC 对齐')
    parser.add_argument('--stitch', nargs='+', help='输入多幅图像，进行全景拼接并比较 blending')
    parser.add_argument('--output', help='保存输出图像或 panorama 结果目录')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.edge:
        compare_edge_detection(args.edge, args.output)
    elif args.features:
        compare_feature_detection(args.features, args.output)
    elif args.match:
        visualize_matching(args.match[0], args.match[1], args.output)
    elif args.stitch:
        out_dir = args.output or '.'
        os.makedirs(out_dir, exist_ok=True)
        compare_blending(args.stitch, out_dir)
    else:
        print('请使用 --edge、--features、--match 或 --stitch 选项。')


if __name__ == '__main__':
    main()
