import streamlit as st
import cv2
import numpy as np
from PIL import Image
import google.generativeai as genai
import io

# ==========================================
# 页面配置
# ==========================================
st.set_page_config(
    page_title="Manga-AA Studio (Web)",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 核心逻辑类 (保留原版算法)
# ==========================================
class ArtEngine:
    """高保真字符渲染引擎"""
    def __init__(self):
        self.SHADING_CHARS = " ░▒▓█"
        self.MANGA_CHARS = " .':,;!~+*eE#W@ノシレメー"
        
    def get_braille_char(self, block, threshold=128):
        mask = [1, 2, 4, 64, 8, 16, 32, 128]
        code = 0
        pixels = block.flatten()
        for i in range(min(len(pixels), 8)):
            if pixels[i] > threshold: 
                code += mask[i]
        return chr(0x2800 + code)

    def process(self, img, width=120, mode="Braille", contrast=1.5, brightness=0, edge_strength=100):
        h, w = img.shape[:2]
        aspect = h / w
        
        if mode.startswith("Braille"):
            tw, th = width * 2, int(width * 2 * aspect)
        else:
            tw, th = width, int(width * aspect * 0.5)
            
        # 避免尺寸过小
        if tw < 1 or th < 1: return "Image too small"

        resized = cv2.resize(img, (tw, th))
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized

        enhanced = cv2.convertScaleAbs(gray, alpha=contrast, beta=brightness)
        
        if mode.startswith("Braille"):
            return self._render_braille(enhanced)
        elif mode.startswith("Manga"):
            return self._render_manga_style(enhanced, edge_strength)
        else:
            return self._render_density(enhanced)

    def _render_braille(self, gray):
        output = ""
        h, w = gray.shape
        # 确保尺寸对齐
        for y in range(0, h - 3, 4):
            for x in range(0, w - 1, 2):
                block = gray[y:y+4, x:x+2]
                output += self.get_braille_char(block)
            output += "\n"
        return output

    def _render_manga_style(self, gray, edge_strength):
        edges = cv2.Canny(gray, edge_strength, edge_strength * 2)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        _, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        
        output = ""
        h, w = gray.shape
        for y in range(h):
            for x in range(w):
                if edges[y, x] > 0:
                    a = ang[y, x] % 180
                    if a < 22.5 or a > 157.5: output += "｜"
                    elif 22.5 <= a < 67.5: output += "／"
                    elif 67.5 <= a < 112.5: output += "ー"
                    else: output += "＼"
                else:
                    v = gray[y, x]
                    output += "  " if v > 180 else " ."
            output += "\n"
        return output

    def _render_density(self, gray):
        output = ""
        chars = self.MANGA_CHARS
        for row in gray:
            for p in row:
                output += chars[int(p/256 * len(chars))]
            output += "\n"
        return output

# ==========================================
# UI 界面逻辑
# ==========================================
def main():
    st.title("🎨 Manga-AA Studio Pro (Web Edition)")
    st.markdown("将图片转换为 **盲文 (Braille)** 或 **日漫风格** 的 ASCII 字符画。")

    # --- 侧边栏设置 ---
    with st.sidebar:
        st.header("⚙️ 参数设置")
        
        api_key = st.text_input("Gemini API Key (可选)", type="password", help="填入Key可以让AI评价你的字符画")
        if api_key:
            genai.configure(api_key=api_key)

        uploaded_file = st.file_uploader("上传图片", type=['png', 'jpg', 'jpeg', 'webp'])
        
        mode = st.selectbox("渲染模式", 
            ["Braille (极致精细)", "Manga Line (漫画勾勒)", "Density (怀旧阴影)"]
        )
        
        width = st.slider("分辨率 (字符宽度)", 50, 400, 120)
        contrast = st.slider("对比度", 0.5, 3.0, 1.5, 0.1)
        brightness = st.slider("亮度", -100, 100, 0)
        
        edge_strength = 100
        if "Manga" in mode:
            edge_strength = st.slider("线条阈值 (仅漫画模式)", 10, 200, 100)

    # --- 主区域 ---
    col1, col2 = st.columns([1, 1.5])

    if uploaded_file is not None:
        # 读取图片
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        # 转换 RGB 到 BGR (OpenCV格式)
        if len(img_array.shape) == 3:
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

        with col1:
            st.subheader("原始图片")
            st.image(image, use_container_width=True)

        # 处理图片
        engine = ArtEngine()
        result_art = engine.process(
            img_cv, 
            width=width, 
            mode=mode, 
            contrast=contrast, 
            brightness=brightness,
            edge_strength=edge_strength
        )

        with col2:
            st.subheader("字符画预览")
            # 使用代码块显示以保持等宽字体，并缩小字体以显示更多细节
            st.code(result_art, language=None)
            
            st.download_button(
                label="📥 下载字符画 (.txt)",
                data=result_art,
                file_name="ascii_art.txt",
                mime="text/plain"
            )

        # --- Gemini AI 互动 ---
        if api_key:
            st.divider()
            st.subheader("🤖 Gemini 艺术鉴赏")
            if st.button("让 Gemini 评价这幅字符画"):
                try:
                    model = genai.GenerativeModel('gemini-1.5-flash')
                    prompt = f"这是一幅用字符生成的画（ASCII Art），模式是{mode}。请简短评价这种视觉效果，并给出一个有趣的标题。"
                    # 这里我们将原图传给Gemini，因为Gemini看原图更准，配合Context理解这是字符画
                    response = model.generate_content([prompt, image])
                    st.write(response.text)
                except Exception as e:
                    st.error(f"API 调用失败: {e}")
    else:
        st.info("👈 请在左侧上传一张图片开始创作。")

if __name__ == "__main__":
    main()
