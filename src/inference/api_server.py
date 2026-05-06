#!/usr/bin/env python3
"""
FastAPI后端服务
"""
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from passlib.context import CryptContext
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
import secrets
import uvicorn
import json
import base64
from io import BytesIO
from pathlib import Path
import sys
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.inference.diagnosis_engine import TCMDiagnosisEngine
from src.utils.database import TCMDatabase
# 密码哈希上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# OAuth2 token（简化实现，生产环境建议JWT）
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/token")

# 简单内存token存储（可换为redis等）
fake_tokens = {}

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def authenticate_user(db: TCMDatabase, username: str, password: str):
    user = db.get_user_by_username(username)
    if not user:
        return None
    if not verify_password(password, user['password_hash']):
        return None
    return user

def get_current_user(token: str = Depends(oauth2_scheme)):
    user = fake_tokens.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="无效token，请重新登录")
    return user

def get_current_admin(token: str = Depends(oauth2_scheme)):
    user = fake_tokens.get(token)
    if not user or user['role'] != 'admin':
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user
from config.paths import *

# 数据模型
class PatientInfo(BaseModel):
    patient_code: str
    name: Optional[str] = None
    gender: Optional[str] = None
    age: Optional[int] = None
    phone: Optional[str] = None

class SymptomsInput(BaseModel):
    symptoms: List[str]
    chief_complaint: str
    medical_history: Optional[str] = None

class DiagnosisRequest(BaseModel):
    patient_info: PatientInfo
    symptoms: SymptomsInput
    tongue_image_base64: Optional[str] = None
    face_image_base64: Optional[str] = None

class DiagnosisResponse(BaseModel):
    success: bool
    record_id: Optional[int] = None
    diagnosis_result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    timestamp: str

class UserRegisterRequest(BaseModel):
    username: str
    password: str

class UserInfo(BaseModel):
    user_id: int
    username: str
    role: str
    create_time: str
    update_time: str

# 创建FastAPI应用
app = FastAPI()

@app.post("/api/register")
async def register_user(user: UserRegisterRequest):
    print(f"[DEBUG] register_user: username={user.username}, password={user.password!r}, len={len(user.password)}")
    db = TCMDatabase()
    db.connect()
    # 检查用户名是否已存在
    if db.get_user_by_username(user.username):
        print("[DEBUG] 用户名已存在")
        db.close()
        return {"success": False, "message": "用户名已存在"}
    # 检查密码长度
    if len(user.password) < 6:
        print("[DEBUG] 密码太短")
        db.close()
        return {"success": False, "message": "密码长度不能小于6位"}
    if len(user.password) > 20:
        print("[DEBUG] 密码太长")
        db.close()
        return {"success": False, "message": "密码长度不能超过20位"}
    if user.password != user.password.strip():
        print("[DEBUG] 密码首尾有空格")
        db.close()
        return {"success": False, "message": "密码不能包含首尾空格"}
    pw_bytes = user.password.encode('utf-8')
    print(f"[DEBUG] password bytes len={len(pw_bytes)}")
    if len(pw_bytes) > 72:
        print("[DEBUG] 密码编码后超72字节")
        db.close()
        return {"success": False, "message": "密码过长，编码后不能超过72字节"}
    # 注册用户
    success, msg = register_new_user(db, user.username, user.password)
    print(f"[DEBUG] register_new_user result: success={success}, msg={msg}")
    db.close()
    return {"success": success, "message": msg}

# 注册新用户的实现
def register_new_user(db: TCMDatabase, username: str, password: str):
    try:
        password_hash = get_password_hash(password)
        user_id = db.create_user(username, password_hash, role='user')
        return True, f"注册成功，用户ID: {user_id}"
    except Exception as e:
        print(f"[DEBUG] register_new_user error: {e}")
        return False, f"注册失败: {e}"  
# 登录接口，返回token
@app.post("/api/token")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    db = TCMDatabase()
    db.connect()
    user = authenticate_user(db, form_data.username, form_data.password)
    db.close()
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = secrets.token_hex(16)
    fake_tokens[token] = user
    return {"access_token": token, "token_type": "bearer"}

# 获取当前用户信息
@app.get("/api/me", response_model=UserInfo)
def get_me(current_user: dict = Depends(get_current_user)):
    return UserInfo(
        user_id=current_user['user_id'],
        username=current_user['username'],
        role=current_user['role'],
        create_time=str(current_user['create_time']),
        update_time=str(current_user['update_time'])
    )

# 管理员获取所有用户
@app.get("/api/users", response_model=List[UserInfo])
def list_users(current_user: dict = Depends(get_current_admin)):
    db = TCMDatabase()
    db.connect()
    users = db.list_users()
    print(f"[DEBUG] /api/users 查询到用户: {users}")
    db.close()
    # 转换时间字段为字符串
    user_objs = []
    for u in users:
        u = dict(u)
        if isinstance(u.get("create_time"), (str, type(None))):
            pass
        else:
            u["create_time"] = str(u["create_time"])
        if isinstance(u.get("update_time"), (str, type(None))):
            pass
        else:
            u["update_time"] = str(u["update_time"])
        user_objs.append(UserInfo(**u))
    return user_objs

# 管理员删除用户
@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, current_user: dict = Depends(get_current_admin)):
    db = TCMDatabase()
    db.connect()
    if not db.delete_user(user_id):
        db.close()
        raise HTTPException(status_code=404, detail="用户不存在")
    db.close()
    return {"success": True}

# CORS设置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应指定具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- lifespan事件处理器替代on_event ----
from contextlib import asynccontextmanager

diagnosis_engine = None
database = None

@asynccontextmanager
async def lifespan(app):
    global diagnosis_engine, database
    print("启动智能中医诊断系统...")
    try:
        diagnosis_engine = TCMDiagnosisEngine()
        diagnosis_engine.initialize()
        database = TCMDatabase()
        database.connect()
        print("系统初始化完成")
        yield
    finally:
        if database:
            database.close()
        print("系统已关闭")

app.router.lifespan_context = lifespan

@app.get("/")
async def root():
    """根端点"""
    return {
        "message": "欢迎使用智能中医诊断辅助系统API",
        "version": "1.0.0",
        "status": "运行中"
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "engine_ready": diagnosis_engine is not None and diagnosis_engine.is_ready(),
        "database_connected": database is not None and database.is_connected()
    }

@app.post("/api/diagnose", response_model=DiagnosisResponse)
async def diagnose(request: DiagnosisRequest):
    """
    执行中医诊断
    
    Args:
        request: 诊断请求，包含患者信息、症状和多模态数据
    
    Returns:
        诊断结果
    """
    try:
        # 验证输入
        if not request.symptoms.symptoms and not request.tongue_image_base64:
            raise HTTPException(
                status_code=400,
                detail="至少需要提供症状描述或舌象图像"
            )
        
        print(f"接收诊断请求，患者: {request.patient_info.patient_code}")
        
        # 保存图像文件（如果有）
        tongue_image_path = None
        face_image_path = None
        
        if request.tongue_image_base64:
            tongue_image_path = save_base64_image(
                request.tongue_image_base64,
                "tongue",
                request.patient_info.patient_code
            )
        
        if request.face_image_base64:
            face_image_path = save_base64_image(
                request.face_image_base64,
                "face",
                request.patient_info.patient_code
            )
        
        # 执行诊断
        diagnosis_result = diagnosis_engine.diagnose(
            tongue_image_path=tongue_image_path,
            face_image_path=face_image_path,
            symptoms=request.symptoms.symptoms,
            chief_complaint=request.symptoms.chief_complaint
        )
        
        # 保存到数据库
        record_id = database.save_diagnosis_record(
            patient_code=request.patient_info.patient_code,
            patient_name=request.patient_info.name,
            patient_gender=request.patient_info.gender,
            patient_age=request.patient_info.age,
            tongue_image_path=tongue_image_path,
            face_image_path=face_image_path,
            symptoms=request.symptoms.symptoms,
            chief_complaint=request.symptoms.chief_complaint,
            diagnosis_result=diagnosis_result
        )
        
        # 构建响应
        response = DiagnosisResponse(
            success=True,
            record_id=record_id,
            diagnosis_result=diagnosis_result,
            timestamp=datetime.now().isoformat()
        )
        
        return response
    
    except Exception as e:
        print(f"诊断过程出错: {e}")
        return DiagnosisResponse(
            success=False,
            error_message=str(e),
            timestamp=datetime.now().isoformat()
        )

@app.get("/api/records/{record_id}")
async def get_record(record_id: int):
    """获取诊断记录"""
    try:
        record = database.get_diagnosis_record(record_id)
        if not record:
            raise HTTPException(status_code=404, detail="记录不存在")
        
        return JSONResponse(content=record)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/patients/{patient_code}/records")
async def get_patient_records(patient_code: str, limit: int = 10, offset: int = 0):
    """获取患者的历史记录"""
    try:
        records = database.get_patient_records(patient_code, limit, offset)
        return JSONResponse(content=records)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/consult")
async def consult_with_rag(question: str = Form(...)):
    """与RAG系统对话"""
    try:
        if not question:
            raise HTTPException(status_code=400, detail="问题不能为空")
        
        result = diagnosis_engine.consult(question)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/syndromes")
async def get_syndromes(category: Optional[str] = None):
    """获取中医证型列表"""
    try:
        syndromes = database.get_syndromes(category)
        return JSONResponse(content=syndromes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def save_base64_image(base64_str: str, image_type: str, patient_code: str) -> Path:
    """保存Base64编码的图像"""
    try:
        # 解码Base64
        image_data = base64.b64decode(base64_str.split(',')[-1])

        # 创建保存目录
        save_dir = PROCESSED_DATA_DIR / "uploads" / patient_code
        save_dir.mkdir(parents=True, exist_ok=True)

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{image_type}_{timestamp}.jpg"
        filepath = save_dir / filename

        # 保存文件
        with open(filepath, 'wb') as f:
            f.write(image_data)

        print(f"图像已保存: {filepath}")
        return filepath
    except Exception as e:
        print(f"保存图像失败: {e}")
        raise HTTPException(status_code=500, detail=f"图像保存失败: {e}")


# 保存阿里云描述到诊断记录
@app.post("/api/save_ali_description")
async def save_ali_description(record_id: int, ali_description: str, current_user: dict = Depends(get_current_user)):
    db = TCMDatabase()
    try:
        db.connect()
        success = db.update_diagnosis_with_ali_desc(record_id, ali_description)
        if success:
            return {"success": True}
        else:
            raise HTTPException(status_code=404, detail="诊断记录不存在")
    finally:
        db.close()


# 保存对话消息
@app.post("/api/save_chat_message")
async def save_chat_message(message: str, response: str, session_id: str = "default", current_user: dict = Depends(get_current_user)):
    db = TCMDatabase()
    try:
        db.connect()
        chat_id = db.save_chat_message(current_user['user_id'], message, response, session_id)
        return {"chat_id": chat_id}
    finally:
        db.close()


# 获取用户对话历史
@app.get("/api/chat_history")
async def get_chat_history(session_id: str = "default", limit: int = 50, current_user: dict = Depends(get_current_user)):
    db = TCMDatabase()
    try:
        db.connect()
        history = db.get_user_chat_history(current_user['user_id'], session_id, limit)
        # 转换为前端格式
        chat_history = []
        for item in history:
            chat_history.append({"role": "user", "content": item['message']})
            chat_history.append({"role": "assistant", "content": item['response']})
        return chat_history
    finally:
        db.close()


# 文件上传端点（备选方案）
@app.post("/api/upload/tongue")
async def upload_tongue_image(
    file: UploadFile = File(...),
    patient_code: str = Form(...)
):
    """上传舌象图像"""
    try:
        # 读取文件
        contents = await file.read()

        # 保存文件
        save_dir = PROCESSED_DATA_DIR / "uploads" / patient_code
        save_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tongue_{timestamp}_{file.filename}"
        filepath = save_dir / filename
        
        with open(filepath, 'wb') as f:
            f.write(contents)
        
        return {
            "success": True,
            "filepath": str(filepath),
            "filename": filename
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )