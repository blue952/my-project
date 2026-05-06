#!/usr/bin/env python3
"""
Gradio Web界面（集成摄像头舌象识别 + 阿里云 qwen3-omni-flash 增强描述）
默认使用阿里云，密钥硬编码在脚本中
"""
import gradio as gr
import requests
import numpy as np
from PIL import Image
import json
import io
import base64
from pathlib import Path
import sys
import tempfile
import os
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.inference.diagnosis_engine import TCMDiagnosisEngine

# ---------- 阿里云API配置（硬编码） ----------
ALIYUN_API_KEY = "sk-58fa3e5bb7954fbe8e08f6c84c7db464"  # 请替换为您的真实密钥
try:
    import dashscope
    from dashscope import MultiModalConversation
    dashscope.api_key = ALIYUN_API_KEY
    DASHSCOPE_AVAILABLE = True
except ImportError:
    DASHSCOPE_AVAILABLE = False
    print("警告: dashscope 未安装，阿里云增强功能将不可用。如需使用，请执行 pip install dashscope")

# ---------- 全局诊断引擎 ----------
engine = TCMDiagnosisEngine()
engine.initialize()

# 描述保存路径
DESC_SAVE_PATH = Path("data/processed/tongue_descriptions.json")
DESC_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

def load_existing_descriptions():
    """加载已有的描述记录"""
    if DESC_SAVE_PATH.exists():
        with open(DESC_SAVE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_description(image_path, tongue_result, ali_description):
    """保存描述到JSON文件"""
    records = load_existing_descriptions()
    records.append({
        "timestamp": datetime.now().isoformat(),
        "image_path": str(image_path),
        "tongue_class": tongue_result.get('primary', {}).get('class_name', 'unknown'),
        "confidence": tongue_result.get('confidence', 0),
        "ali_description": ali_description
    })
    with open(DESC_SAVE_PATH, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

def call_aliyun_multimodal(image):
    if not DASHSCOPE_AVAILABLE:
        return None, "dashscope未安装"
    try:
        # 将PIL图像转为base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": f"data:image/jpeg;base64,{img_base64}"},
                    {"text": "请用中医术语详细描述这张舌象的特征，包括舌色、舌苔、形态等。"}
                ]
            }
        ]
        response = MultiModalConversation.call(
            model="qwen3-omni-flash",
            messages=messages
        )
        if response.status_code == 200:
            description = response.output.choices[0].message.content[0]['text']
            return description, None
        else:
            return None, f"API错误: {response.message}"
    except Exception as e:
        return None, str(e)

def diagnose_tongue(image):
    """
    本地舌象分析 + 阿里云描述，返回两个结果
    """
    if image is None:
        return "未拍摄舌象", "未拍摄舌象，无法生成阿里云描述"

    # 保存临时文件供本地分析
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        temp_path = Path(f.name)
        image.save(temp_path)
        # 本地分析
        local_result = engine.analyze_tongue(temp_path)
        if 'primary' in local_result:
            local_str = f"{local_result['primary']['class_name']} (置信度: {local_result['confidence']:.2f})"
        else:
            local_str = f"分析失败: {local_result.get('error', '未知错误')}"

        # 阿里云描述
        ali_desc, error = call_aliyun_multimodal(image)
        if ali_desc:
            ali_str = ali_desc
            # 保存到文件
            save_description(temp_path, local_result, ali_desc)
        else:
            ali_str = f"阿里云增强失败: {error}"

    return local_str, ali_str

def chat_with_ai(message, history, tongue_image):
    """聊天函数，整合舌象信息和阿里云描述（默认使用阿里云）"""
    tongue_info = None

    if tongue_image is not None:
        # 先本地分析舌象（用于获取类别）
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            temp_path = Path(f.name)
            tongue_image.save(temp_path)
            tongue_result = engine.analyze_tongue(temp_path)
        if 'primary' in tongue_result:
            tongue_info = tongue_result
            local_desc = f"舌象类别: {tongue_result['primary']['class_name']} (置信度{tongue_result['confidence']:.2f})"
        else:
            local_desc = "舌象分析失败"

        # 调用阿里云API生成详细描述（默认使用）
        ali_desc, error = call_aliyun_multimodal(tongue_image)
        if ali_desc:
            enhanced_context = f"{local_desc}\n详细描述: {ali_desc}"
            # 保存到文件
            save_description(temp_path, tongue_result, ali_desc)
        else:
            enhanced_context = local_desc + f"\n(阿里云增强失败: {error})"
    else:
        enhanced_context = "未提供舌象"

    # 构造发送给RAG的增强问题
    enhanced_message = f"{enhanced_context}\n用户问题: {message}"
    result = engine.consult(enhanced_message, tongue_info=tongue_info)
    answer = result.get('answer', '未获取到回答')
    # 添加参考来源
    docs = result.get('relevant_docs', [])
    if docs:
        answer += "\n\n📚 参考来源:\n" + "\n".join([f"- {doc['source']}" for doc in docs[:3]])
    return answer

API_BASE = "http://localhost:8000/api"

def login_api(username, password):
    try:
        resp = requests.post(f"{API_BASE}/token", data={"username": username, "password": password})
        if resp.status_code == 200:
            return resp.json()["access_token"], None
        else:
            return None, resp.json().get("detail", "登录失败")
    except Exception as e:
        return None, str(e)

def register_api(username, password):
    try:
        resp = requests.post(f"{API_BASE}/register", json={"username": username, "password": password})
        if resp.status_code == 200:
            return True, None
        else:
            return False, resp.json().get("detail", "注册失败")
    except Exception as e:
        return False, str(e)

def get_me(token):
    try:
        resp = requests.get(f"{API_BASE}/me", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code == 200:
            return resp.json(), None
        else:
            return None, resp.json().get("detail", "获取用户信息失败")
    except Exception as e:
        return None, str(e)

def list_users(token):
    try:
        resp = requests.get(f"{API_BASE}/users", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code == 200:
            return resp.json(), None
        else:
            return None, resp.json().get("detail", "获取用户列表失败")
    except Exception as e:
        return None, str(e)

def delete_user_api(token, user_id):
    try:
        resp = requests.delete(f"{API_BASE}/users/{user_id}", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code == 200:
            return True, None
        else:
            return False, resp.json().get("detail", "删除失败")
    except Exception as e:
        return False, str(e)

def save_ali_description_api(token, record_id, ali_description):
    try:
        resp = requests.post(f"{API_BASE}/save_ali_description", 
                           headers={"Authorization": f"Bearer {token}"}, 
                           json={"record_id": record_id, "ali_description": ali_description})
        return resp.status_code == 200
    except Exception as e:
        return False

def save_chat_message_api(token, message, response, session_id="default"):
    try:
        resp = requests.post(f"{API_BASE}/save_chat_message", 
                           headers={"Authorization": f"Bearer {token}"}, 
                           json={"message": message, "response": response, "session_id": session_id})
        return resp.status_code == 200
    except Exception as e:
        return False

def get_chat_history_api(token, session_id="default", limit=50):
    try:
        resp = requests.get(f"{API_BASE}/chat_history", 
                          headers={"Authorization": f"Bearer {token}"}, 
                          params={"session_id": session_id, "limit": limit})
        if resp.status_code == 200:
            return resp.json(), None
        else:
            return None, resp.json().get("detail", "获取失败")
    except Exception as e:
        return None, str(e)

def create_interface():

    with gr.Blocks(title="智能中医诊断辅助系统") as app:
        gr.Markdown("""# 🏥 智能中医诊断辅助系统\n""")
        state = gr.State({"token": None, "user": None})

        with gr.Tab("登录/注册") as login_tab:
            login_username = gr.Textbox(label="用户名")
            login_password = gr.Textbox(label="密码", type="password")
            login_btn = gr.Button("登录")
            login_msg = gr.Markdown()
            reg_username = gr.Textbox(label="新用户名")
            reg_password = gr.Textbox(label="新密码", type="password")
            reg_btn = gr.Button("注册")
            reg_msg = gr.Markdown()

        # 主功能区
        with gr.Column(visible=False, elem_id="main_area") as main_area:
            # 显示当前用户和退出按钮
            user_info_md = gr.Markdown("", elem_id="user_info_md")
            logout_btn = gr.Button("退出登录", elem_id="logout_btn")


            with gr.Row():
                with gr.Column(scale=1):
                    tongue_input = gr.Image(
                        label="📷 拍摄舌象",
                        type="pil",
                        sources=["webcam"],
                        interactive=True
                    )
                    tongue_result = gr.Textbox(label="舌象识别结果（本地模型）", interactive=False, lines=2)
                    aliyun_result = gr.Textbox(label="阿里云增强描述", interactive=False, lines=6)
                    analyze_btn = gr.Button("本地模型识别")
                    aliyun_btn = gr.Button("阿里云增强描述")

                    def local_tongue_only(image):
                        if image is None:
                            return "未拍摄舌象"
                        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                            temp_path = Path(f.name)
                            image.save(temp_path)
                            local_result = engine.analyze_tongue(temp_path)
                        if 'primary' in local_result:
                            return f"{local_result['primary']['class_name']} (置信度: {local_result['confidence']:.2f})"
                        else:
                            return f"分析失败: {local_result.get('error', '未知错误')}"

                    def aliyun_desc_only(image):
                        if image is None:
                            return "未拍摄舌象，无法生成阿里云描述"
                        ali_desc, error = call_aliyun_multimodal(image)
                        if ali_desc:
                            return ali_desc
                        else:
                            return f"阿里云增强失败: {error}"

                    analyze_btn.click(local_tongue_only, tongue_input, tongue_result)
                    aliyun_btn.click(aliyun_desc_only, tongue_input, aliyun_result)

                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="对话历史", height=500)
                    msg = gr.Textbox(label="请输入您的问题", placeholder="例如：我最近总是乏力，应该怎么调理？")
                    clear = gr.Button("清空对话")

                    def respond(message, chat_history, tongue_image, s):
                        answer = chat_with_ai(message, chat_history, tongue_image)
                        chat_history.append({"role": "user", "content": message})
                        chat_history.append({"role": "assistant", "content": answer})
                        # 保存到数据库
                        if s["token"]:
                            save_chat_message_api(s["token"], message, answer)
                        return "", chat_history

                    msg.submit(respond, [msg, chatbot, tongue_input, state], [msg, chatbot])
                    clear.click(lambda: [], None, chatbot, queue=False)

            gr.Markdown("""
            ### 📌 使用说明
            1. 登录后可体验全部功能。
            2. 点击摄像头图标拍摄您的舌象。
            3. 点击“分析舌象”查看本地模型识别结果和阿里云生成的详细描述。
            4. 在下方输入框描述您的症状或问题，系统将结合舌象信息给出回答。
            5. 生成的阿里云描述会自动保存到 `data/processed/tongue_descriptions.json`。
            """)

            # 管理员用户管理区
            admin_panel = gr.Column(visible=False)
            user_list = gr.Dataframe(headers=["user_id", "username", "role", "create_time", "update_time"], interactive=False)
            refresh_btn = gr.Button("刷新用户列表")
            del_user_id = gr.Number(label="要删除的用户ID")
            del_btn = gr.Button("删除用户")
            admin_msg = gr.Markdown()

            def show_admin_panel(s):
                if s["user"] and s["user"]["role"] == "admin":
                    return gr.update(visible=True)
                else:
                    return gr.update(visible=False)


            def refresh_users(s):
                users, err = list_users(s["token"])
                print(f"[DEBUG] 前端收到用户列表: {users}, err: {err}")
                if users:
                    table = [[u.get("user_id"), u.get("username"), u.get("role"), u.get("create_time"), u.get("update_time")] for u in users]
                    return table, ""
                else:
                    return [], f"获取失败: {err}"

            def do_delete_user(s, uid):
                ok, err = delete_user_api(s["token"], int(uid))
                if ok:
                    return f"删除成功"
                else:
                    return f"删除失败: {err}"

            refresh_btn.click(refresh_users, state, [user_list, admin_msg])
            del_btn.click(do_delete_user, [state, del_user_id], admin_msg)

        # 登录逻辑
        def do_login(u, p, s):
            token, err = login_api(u, p)
            if token:
                user, err2 = get_me(token)
                if user:
                    s["token"] = token
                    s["user"] = user
                    # 加载对话历史
                    chat_history, err3 = get_chat_history_api(token)
                    if chat_history:
                        loaded_history = chat_history
                    else:
                        loaded_history = []
                        print(f"加载对话历史失败: {err3}")
                    # 显示主界面，隐藏登录tab，显示用户信息
                    user_md = f"**当前用户：{user['username']}**（角色：{user['role']}）"
                    return "登录成功！", s, gr.update(visible=False), gr.update(visible=True), user_md, gr.update(visible=True), loaded_history
                else:
                    return f"登录失败: {err2}", s, gr.update(), gr.update(), "", gr.update(visible=False), []
            else:
                return f"登录失败: {err}", s, gr.update(), gr.update(), "", gr.update(visible=False), []

        # 注册逻辑
        def do_register(u, p):
            ok, err = register_api(u, p)
            if ok:
                return "注册成功，请登录！"
            else:
                return f"注册失败: {err}"

        # 登出逻辑
        def do_logout(s):
            s["token"] = None
            s["user"] = None
            return s, gr.update(visible=True), gr.update(visible=False), "", gr.update(visible=False)

        # 事件绑定
        login_btn.click(do_login, [login_username, login_password, state], [login_msg, state, login_tab, main_area, user_info_md, logout_btn])
        reg_btn.click(do_register, [reg_username, reg_password], reg_msg)
        logout_btn.click(do_logout, state, [state, login_tab, main_area, user_info_md, logout_btn])

        with gr.Column(visible=False, elem_id="main_area") as main_area:

            with gr.Row():
                with gr.Column(scale=1):
                    tongue_input = gr.Image(
                        label="📷 拍摄舌象",
                        type="pil",
                        sources=["webcam"],
                        interactive=True
                    )
                    tongue_result = gr.Textbox(label="舌象识别结果（本地模型）", interactive=False, lines=2)
                    aliyun_result = gr.Textbox(label="阿里云增强描述", interactive=False, lines=6)
                    analyze_btn = gr.Button("分析舌象")
                    analyze_btn.click(
                        fn=diagnose_tongue,
                        inputs=tongue_input,
                        outputs=[tongue_result, aliyun_result]
                    )

                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="对话历史", height=500)
                    msg = gr.Textbox(label="请输入您的问题", placeholder="例如：我最近总是乏力，应该怎么调理？")
                    clear = gr.Button("清空对话")

                    def respond(message, chat_history, tongue_image, s):
                        answer = chat_with_ai(message, chat_history, tongue_image)
                        chat_history.append({"role": "user", "content": message})
                        chat_history.append({"role": "assistant", "content": answer})
                        # 保存到数据库
                        if s["token"]:
                            save_chat_message_api(s["token"], message, answer)
                        return "", chat_history

                    msg.submit(respond, [msg, chatbot, tongue_input, state], [msg, chatbot])
                    clear.click(lambda: [], None, chatbot, queue=False)

            gr.Markdown("""
            ### 📌 使用说明
            1. 登录后可体验全部功能。
            2. 点击摄像头图标拍摄您的舌象。
            3. 点击“分析舌象”查看本地模型识别结果和阿里云生成的详细描述。
            4. 在下方输入框描述您的症状或问题，系统将结合舌象信息给出回答。
            5. 生成的阿里云描述会自动保存到 `data/processed/tongue_descriptions.json`。
            """)

            # 管理员用户管理区
            admin_panel = gr.Column(visible=False)
            user_list = gr.Dataframe(headers=["user_id", "username", "role", "create_time", "update_time"], interactive=False)
            refresh_btn = gr.Button("刷新用户列表")
            del_user_id = gr.Number(label="要删除的用户ID")
            del_btn = gr.Button("删除用户")
            admin_msg = gr.Markdown()

            def show_admin_panel(s):
                if s["user"] and s["user"]["role"] == "admin":
                    return gr.update(visible=True)
                else:
                    return gr.update(visible=False)

            def refresh_users(s):
                users, err = list_users(s["token"])
                if users:
                    return users, ""
                else:
                    return [], f"获取失败: {err}"

            def do_delete_user(s, uid):
                ok, err = delete_user_api(s["token"], int(uid))
                if ok:
                    return f"删除成功"
                else:
                    return f"删除失败: {err}"

            refresh_btn.click(refresh_users, state, [user_list, admin_msg])
            del_btn.click(do_delete_user, [state, del_user_id], admin_msg)

        logout_btn = gr.Button("退出登录", visible=False, elem_id="logout_btn")
        def do_logout(s):
            s["token"] = None
            s["user"] = None
            return s, gr.update(visible=True), gr.update(visible=False)
        logout_btn.click(do_logout, state, [state, main_area, logout_btn])

    return app

def main():
    print("启动中医诊断系统Web界面...")
    print("请在浏览器中访问: http://localhost:7860")
    app = create_interface()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)

if __name__ == "__main__":
    main()