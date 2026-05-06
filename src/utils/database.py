# src/utils/database.py

import pymssql
from typing import Dict, List, Any, Optional
import json
from datetime import datetime
import sys
from pathlib import Path
# 动态添加config目录到sys.path，确保DB_CONFIG可导入
config_path = Path(__file__).resolve().parent.parent / "config"
if str(config_path) not in sys.path:
    sys.path.insert(0, str(config_path))
from config.db_config import DB_CONFIG  # 确保config/DB_CONFIG.py存在

class TCMDatabase:
    # 用户相关操作
    def create_user(self, username: str, password_hash: str, role: str = 'user') -> int:
        """注册新用户，返回user_id"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("INSERT INTO Users (username, password_hash, role) VALUES (%s, %s, %s)", (username, password_hash, role))
            self.conn.commit()
            cursor.execute("SELECT @@IDENTITY")
            user_id = cursor.fetchone()[0]
            return user_id
        except Exception as e:
            self.conn.rollback()
            raise e
        finally:
            cursor.close()

    def get_user_by_username(self, username: str) -> Optional[Dict]:
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("SELECT * FROM Users WHERE username = %s", (username,))
        row = cursor.fetchone()
        cursor.close()
        return row

    def get_user_by_id(self, user_id: int) -> Optional[Dict]:
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("SELECT * FROM Users WHERE user_id = %s", (user_id,))
        row = cursor.fetchone()
        cursor.close()
        return row

    def list_users(self) -> list:
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("SELECT user_id, username, role, create_time, update_time FROM Users")
        rows = cursor.fetchall()
        cursor.close()
        return rows

    def delete_user(self, user_id: int) -> bool:
        cursor = self.conn.cursor()
        try:
            cursor.execute("DELETE FROM Users WHERE user_id = %s", (user_id,))
            self.conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            self.conn.rollback()
            raise e
        finally:
            cursor.close()
    def __init__(self, config: dict = None):
        self.config = config or {
            'host': 'localhost',
            'port': 1433,
            'user': 'sa',
            'password': '123456',
            'database': 'TCMDiagnosisDB'
        }
        self.conn = None

    def connect(self):
        """连接数据库"""
        self.conn = pymssql.connect(
            server=self.config['host'],
            port=self.config['port'],
            user=self.config['user'],
            password=self.config['password'],
            database=self.config['database'],
            charset='utf8'
        )
        return self.conn

    def close(self):
        if self.conn:
            self.conn.close()

    def is_connected(self):
        return self.conn is not None and self.conn.open

    def save_diagnosis_record(self, patient_code: str, patient_name: str = None,
                                patient_gender: str = None, patient_age: int = None,
                                tongue_image_path: str = None, face_image_path: str = None,
                                symptoms: List[str] = None, chief_complaint: str = None,
                                diagnosis_result: Dict = None) -> int:
        """保存诊断记录，返回 record_id"""
        cursor = self.conn.cursor()
        try:
            # 先检查或插入患者
            cursor.execute("SELECT patient_id FROM Patients WHERE patient_code = %s", (patient_code,))
            row = cursor.fetchone()
            if row:
                patient_id = row[0]
            else:
                cursor.execute(
                    "INSERT INTO Patients (patient_code, name, gender, age) VALUES (%s, %s, %s, %s)",
                    (patient_code, patient_name, patient_gender, patient_age)
                )
                self.conn.commit()
                cursor.execute("SELECT @@IDENTITY")
                patient_id = cursor.fetchone()[0]

            # 插入诊断记录
            symptoms_json = json.dumps(symptoms, ensure_ascii=False) if symptoms else None
            diagnosis_json = json.dumps(diagnosis_result, ensure_ascii=False) if diagnosis_result else None

            cursor.execute("""
                INSERT INTO DiagnosisRecords (
                    patient_id, visit_date, chief_complaint,
                    tongue_image_path, face_image_path,
                    symptoms_json, integrated_diagnosis,
                    create_time, update_time
                ) VALUES (%s, GETDATE(), %s, %s, %s, %s, %s, GETDATE(), GETDATE())
            """, (
                patient_id, chief_complaint,
                tongue_image_path, face_image_path,
                symptoms_json, diagnosis_json
            ))
            self.conn.commit()
            cursor.execute("SELECT @@IDENTITY")
            record_id = cursor.fetchone()[0]
            return record_id
        except Exception as e:
            self.conn.rollback()
            raise e
        finally:
            cursor.close()

    def get_diagnosis_record(self, record_id: int) -> Optional[Dict]:
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("SELECT * FROM DiagnosisRecords WHERE record_id = %s", (record_id,))
        row = cursor.fetchone()
        cursor.close()
        return row

    def get_patient_records(self, patient_code: str, limit: int = 10, offset: int = 0) -> List[Dict]:
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("""
            SELECT r.* FROM DiagnosisRecords r
            JOIN Patients p ON r.patient_id = p.patient_id
            WHERE p.patient_code = %s
            ORDER BY r.visit_date DESC
            OFFSET %s ROWS FETCH NEXT %s ROWS ONLY
        """, (patient_code, offset, limit))
        rows = cursor.fetchall()
        cursor.close()
        return rows

    def get_syndromes(self, category: str = None) -> List[Dict]:
        cursor = self.conn.cursor(as_dict=True)
        if category:
            cursor.execute("SELECT * FROM TCM_Syndromes WHERE syndrome_category = %s", (category,))
        else:
            cursor.execute("SELECT * FROM TCM_Syndromes")
        rows = cursor.fetchall()
        cursor.close()
        return rows

    def update_diagnosis_with_ali_desc(self, record_id: int, ali_description: str):
        """更新诊断记录的阿里云描述"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("UPDATE DiagnosisRecords SET ali_description = %s WHERE record_id = %s", (ali_description, record_id))
            self.conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            self.conn.rollback()
            raise e
        finally:
            cursor.close()

    def save_chat_message(self, user_id: int, message: str, response: str, session_id: str = 'default'):
        """保存用户对话消息"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("INSERT INTO ChatHistory (user_id, session_id, message, response) VALUES (%s, %s, %s, %s)",
                          (user_id, session_id, message, response))
            self.conn.commit()
            return cursor.lastrowid
        except Exception as e:
            self.conn.rollback()
            raise e
        finally:
            cursor.close()

    def get_user_chat_history(self, user_id: int, session_id: str = 'default', limit: int = 50):
        """获取用户对话历史"""
        cursor = self.conn.cursor(as_dict=True)
        cursor.execute("""
            SELECT message, response, timestamp FROM ChatHistory
            WHERE user_id = %s AND session_id = %s
            ORDER BY timestamp ASC
            OFFSET 0 ROWS FETCH NEXT %s ROWS ONLY
        """, (user_id, session_id, limit))
        rows = cursor.fetchall()
        cursor.close()
        return rows