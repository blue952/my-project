#!/usr/bin/env python3
"""
一键启动脚本
"""
import subprocess
import time
import sys
from pathlib import Path
import webbrowser

def start_database():
    """启动数据库"""
    print("启动SQL Server数据库...")
    import platform
    import time
    if platform.system() == "Windows":
        # 检查服务状态
        service_name = "MSSQLSERVER"  # 如有自定义实例名请修改
        check_cmd = f'sc query {service_name}'
        result = subprocess.run(check_cmd, shell=True, capture_output=True, text=True)
        if "RUNNING" in result.stdout:
            print("SQL Server 已经在运行")
        else:
            print("SQL Server 未运行，尝试启动...")
            start_cmd = f'net start {service_name}'
            start_result = subprocess.run(start_cmd, shell=True, capture_output=True, text=True)
            if start_result.returncode == 0:
                print("SQL Server 启动成功")
                time.sleep(3)
            else:
                print("SQL Server 启动失败，请检查服务名和权限！")
                print(start_result.stdout)
                print(start_result.stderr)
    else:
        print("请手动确保数据库服务已启动，或补充适配你的系统的启动命令。")
    print("数据库已启动")

def start_api_server():
    """启动API服务器"""
    print("启动FastAPI服务器...")
    api_process = subprocess.Popen(
        [sys.executable, "src/inference/api_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # 等待服务器启动
    time.sleep(5)
    return api_process

def start_web_ui():
    """启动Web界面"""
    print("启动Gradio Web界面...")
    web_process = subprocess.Popen(
        [sys.executable, "web_ui/app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # 打开浏览器
    time.sleep(3)
    webbrowser.open("http://localhost:7860")
    
    return web_process

# def start_web_ui():
#     print("启动Gradio Web界面...")
#     web_process = subprocess.Popen(
#         [sys.executable, "web_ui/app.py"]
#     )
#     time.sleep(3)
#     webbrowser.open("http://localhost:7860")
#     return web_process

def check_dependencies():
    """检查依赖"""
    print("检查系统依赖...")
    
    required_packages = [
        "torch", "fastapi", "gradio", "sqlalchemy",
        "pymssql", "sentence-transformers", "faiss"
    ]
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} 未安装")
            return False
    
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("智能中医诊断辅助系统")
    print("=" * 60)
    
    # 检查依赖
    if not check_dependencies():
        print("\n请先安装缺失的依赖包")
        print("运行: pip install -r requirements.txt")
        return
    
    print("\n选择启动模式:")
    print("1. 完整模式（数据库 + API + Web界面）")
    print("2. 仅API服务器")
    print("3. 仅Web界面")
    print("4. 测试模式")
    
    choice = input("\n请输入选择 (1-4): ").strip()
    
    processes = []
    
    try:
        if choice == "1":
            # 完整模式
            start_database()
            api_process = start_api_server()
            web_process = start_web_ui()
            processes.extend([api_process, web_process])
            
            print("\n" + "=" * 60)
            print("系统已启动！")
            print("API服务器: http://localhost:8000")
            print("Web界面: http://localhost:7860")
            print("按Ctrl+C停止系统")
            
        elif choice == "2":
            # 仅API
            start_database()
            api_process = start_api_server()
            processes.append(api_process)
            
            print("\nAPI服务器已启动: http://localhost:8000")
            print("按Ctrl+C停止")
            
        elif choice == "3":
            # 仅Web界面
            print("注意: 需要先启动API服务器")
            web_process = start_web_ui()
            processes.append(web_process)
            
        elif choice == "4":
            # 测试模式
            print("运行系统测试...")
            subprocess.run([sys.executable, "tests/test_system.py"])
            return
        
        else:
            print("无效选择")
            return
        
        # 等待用户中断
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n正在停止系统...")
    
    finally:
        # 清理进程
        for process in processes:
            if process and process.poll() is None:
                process.terminate()
                process.wait()
        
        print("系统已停止")

if __name__ == "__main__":
    main()