-- -- 创建中医诊断数据库
-- CREATE DATABASE TCMDiagnosisDB;
-- GO

-- USE TCMDiagnosisDB;
-- GO

-- -- 患者信息表
-- CREATE TABLE Patients (
--     patient_id INT PRIMARY KEY IDENTITY(1,1),
--     patient_code NVARCHAR(50) UNIQUE NOT NULL,
--     name NVARCHAR(100),
--     gender NVARCHAR(10) CHECK (gender IN ('男', '女', '其他')),
--     age INT,
--     phone NVARCHAR(20),
--     create_time DATETIME DEFAULT GETDATE(),
--     update_time DATETIME DEFAULT GETDATE()
--     );
--     GO

--     CREATE INDEX idx_patient_id ON DiagnosisRecords(patient_id);
--     CREATE INDEX idx_visit_date ON DiagnosisRecords(visit_date);
--     GO
-- CREATE TABLE DiagnosisRecords (
--     record_id INT PRIMARY KEY IDENTITY(1,1),
--     patient_id INT FOREIGN KEY REFERENCES Patients(patient_id),
--     visit_date DATETIME DEFAULT GETDATE(),

--     -- 切换到目标数据库

--     IF DB_ID(N'TCMDiagnosisDB') IS NULL
--         CREATE DATABASE TCMDiagnosisDB;
--     GO
--     USE TCMDiagnosisDB;
--     GO

--     -- 先删外键依赖表
--     IF OBJECT_ID(N'dbo.ChatHistory', N'U') IS NOT NULL DROP TABLE dbo.ChatHistory;
--     IF OBJECT_ID(N'dbo.DiagnosisRecords', N'U') IS NOT NULL DROP TABLE dbo.DiagnosisRecords;
--     IF OBJECT_ID(N'dbo.TCM_Syndromes', N'U') IS NOT NULL DROP TABLE dbo.TCM_Syndromes;
--     -- 先删主表
--     IF OBJECT_ID(N'dbo.Patients', N'U') IS NOT NULL DROP TABLE dbo.Patients;
--     IF OBJECT_ID(N'dbo.Users', N'U') IS NOT NULL DROP TABLE dbo.Users;
--     GO
-- -- 用户表
-- CREATE TABLE Users (
--     user_id INT PRIMARY KEY IDENTITY(1,1),
--     username NVARCHAR(50) UNIQUE NOT NULL,
--     password_hash NVARCHAR(255) NOT NULL,
--     role NVARCHAR(20) DEFAULT 'user',
--     create_time DATETIME DEFAULT GETDATE(),
--     update_time DATETIME DEFAULT GETDATE()
-- );
-- GO

-- -- 患者信息表
-- CREATE TABLE Patients (
--     patient_id INT PRIMARY KEY IDENTITY(1,1),
--     patient_code NVARCHAR(50) UNIQUE NOT NULL,
--     name NVARCHAR(100),
--     gender NVARCHAR(10) CHECK (gender IN ('男', '女', '其他')),
--     age INT,
--     phone NVARCHAR(20),
--     create_time DATETIME DEFAULT GETDATE(),
--     update_time DATETIME DEFAULT GETDATE()
-- );
-- GO

--     -- 患者信息表
--     CREATE TABLE Patients (
--         patient_id INT PRIMARY KEY IDENTITY(1,1),
--         patient_code NVARCHAR(50) UNIQUE NOT NULL,
--         name NVARCHAR(100),
--         gender NVARCHAR(10) CHECK (gender IN ('男', '女', '其他')),
--         phone NVARCHAR(20),
--         create_time DATETIME DEFAULT GETDATE(),
--         update_time DATETIME DEFAULT GETDATE()
--     );
--     GO

--     -- 诊断记录表
--     CREATE TABLE DiagnosisRecords (
--         record_id INT PRIMARY KEY IDENTITY(1,1),
--         patient_id INT FOREIGN KEY REFERENCES Patients(patient_id),
--         visit_date DATETIME DEFAULT GETDATE(),
--         chief_complaint NVARCHAR(500),
--         tongue_image_path NVARCHAR(500),
--         tongue_features_json NVARCHAR(MAX),
--         tongue_diagnosis NVARCHAR(200),
--         tongue_confidence FLOAT,
--         face_image_path NVARCHAR(500),
--         face_features_json NVARCHAR(MAX),
--         face_diagnosis NVARCHAR(200),
--         face_confidence FLOAT,
--         symptoms_json NVARCHAR(MAX),
--         question_answers_json NVARCHAR(MAX),
--         integrated_diagnosis NVARCHAR(200),
--         diagnosis_confidence FLOAT,
--         syndrome_type NVARCHAR(100),
--         ali_description NVARCHAR(MAX),
--         chat_history_json NVARCHAR(MAX),
--         model_version NVARCHAR(50),
--         create_time DATETIME DEFAULT GETDATE(),
--         update_time DATETIME DEFAULT GETDATE()
--     );
--     GO

--     CREATE TABLE ChatHistory (
--         chat_id INT PRIMARY KEY IDENTITY(1,1),
--         user_id INT NOT NULL,
--         session_id NVARCHAR(100) DEFAULT 'default',
--         message NVARCHAR(MAX),
--         response NVARCHAR(MAX),
--         timestamp DATETIME DEFAULT GETDATE()
--     );
--     GO

--     -- 添加外键（分开写，避免表顺序依赖问题）
--     ALTER TABLE ChatHistory ADD CONSTRAINT FK_ChatHistory_User FOREIGN KEY (user_id) REFERENCES Users(user_id);
--     GO

--     CREATE TABLE TCM_Syndromes (
--         syndrome_id INT PRIMARY KEY IDENTITY(1,1),
--         syndrome_code NVARCHAR(50) UNIQUE,
--         syndrome_name NVARCHAR(100) NOT NULL,
--         syndrome_category NVARCHAR(50),
--         symptoms_description NVARCHAR(1000),
--         tongue_manifestation NVARCHAR(500),
--         pulse_manifestation NVARCHAR(500),
--         facial_manifestation NVARCHAR(500),
--         treatment_principle NVARCHAR(500),
--         acupuncture_points NVARCHAR(500),
--         source_references NVARCHAR(500),
--         create_time DATETIME DEFAULT GETDATE()
--     );
--     GO

--     -- 用户表
--     CREATE TABLE Users (
--         user_id INT PRIMARY KEY IDENTITY(1,1),
--         username NVARCHAR(50) UNIQUE NOT NULL,
--         password_hash NVARCHAR(255) NOT NULL,
--         role NVARCHAR(20) DEFAULT 'user',
--         create_time DATETIME DEFAULT GETDATE(),
--         update_time DATETIME DEFAULT GETDATE()
--     );
--     GO

--     CREATE INDEX idx_diagnosis_syndrome ON DiagnosisRecords(syndrome_type);
--     CREATE INDEX idx_patients_code ON Patients(patient_code);
--     CREATE INDEX idx_chat_user ON ChatHistory(user_id);
--     GO

--     IF OBJECT_ID(N'vw_Diagnosis_Stats', N'V') IS NOT NULL DROP VIEW vw_Diagnosis_Stats;
--     GO
--     CREATE VIEW vw_Diagnosis_Stats AS
--     SELECT 
--         syndrome_type,
--         COUNT(*) as diagnosis_count,
--         AVG(diagnosis_confidence) as avg_confidence,
--         MIN(visit_date) as first_diagnosis,
--         MAX(visit_date) as last_diagnosis
--     FROM DiagnosisRecords
--     GROUP BY syndrome_type;
--     GO
-- IF OBJECT_ID(N'sp_AddDiagnosisRecord', N'P') IS NOT NULL DROP PROCEDURE sp_AddDiagnosisRecord;
-- GO
-- CREATE PROCEDURE sp_AddDiagnosisRecord
--     @patient_code NVARCHAR(50),
--     @chief_complaint NVARCHAR(500),
--     @tongue_image_path NVARCHAR(500),
--     @face_image_path NVARCHAR(500),
--     @symptoms_json NVARCHAR(MAX),
--     @integrated_diagnosis NVARCHAR(200),
--     @model_version NVARCHAR(50)
-- AS
-- BEGIN
--     SET NOCOUNT ON;
--     DECLARE @patient_id INT;
--     SELECT @patient_id = patient_id FROM Patients WHERE patient_code = @patient_code;
--     IF @patient_id IS NULL
--     BEGIN
--         INSERT INTO Patients (patient_code, create_time)
--         VALUES (@patient_code, GETDATE());
--         SET @patient_id = SCOPE_IDENTITY();
--     END
--     INSERT INTO DiagnosisRecords (
--         patient_id, chief_complaint,
--         tongue_image_path, face_image_path,
--         symptoms_json, integrated_diagnosis,
--         model_version
--     )
--     VALUES (
--         @patient_id, @chief_complaint,
--         @tongue_image_path, @face_image_path,
--         @symptoms_json, @integrated_diagnosis,
--         @model_version
--     );
--     SELECT SCOPE_IDENTITY() as record_id;
-- END
-- GO
--     GO

IF DB_ID(N'TCMDiagnosisDB') IS NULL
    CREATE DATABASE TCMDiagnosisDB;
GO
USE TCMDiagnosisDB;
GO

-- 先删表（如已存在，建议手动执行）
DROP TABLE IF EXISTS ChatHistory;
DROP TABLE IF EXISTS DiagnosisRecords;
DROP TABLE IF EXISTS TCM_Syndromes;
DROP TABLE IF EXISTS Patients;
DROP TABLE IF EXISTS Users;
GO

-- 依次建表
CREATE TABLE Users (
    user_id INT PRIMARY KEY IDENTITY(1,1),
    username NVARCHAR(50) UNIQUE NOT NULL,
    password_hash NVARCHAR(255) NOT NULL,
    role NVARCHAR(20) DEFAULT 'user',
    create_time DATETIME DEFAULT GETDATE(),
    update_time DATETIME DEFAULT GETDATE()
);
GO

CREATE TABLE Patients (
    patient_id INT PRIMARY KEY IDENTITY(1,1),
    patient_code NVARCHAR(50) UNIQUE NOT NULL,
    name NVARCHAR(100),
    gender NVARCHAR(10) CHECK (gender IN ('男', '女', '其他')),
    age INT,
    phone NVARCHAR(20),
    create_time DATETIME DEFAULT GETDATE(),
    update_time DATETIME DEFAULT GETDATE()
);
GO

CREATE TABLE DiagnosisRecords (
    record_id INT PRIMARY KEY IDENTITY(1,1),
    patient_id INT FOREIGN KEY REFERENCES Patients(patient_id),
    visit_date DATETIME DEFAULT GETDATE(),
    chief_complaint NVARCHAR(500),
    tongue_image_path NVARCHAR(500),
    tongue_features_json NVARCHAR(MAX),
    tongue_diagnosis NVARCHAR(200),
    tongue_confidence FLOAT,
    face_image_path NVARCHAR(500),
    face_features_json NVARCHAR(MAX),
    face_diagnosis NVARCHAR(200),
    face_confidence FLOAT,
    symptoms_json NVARCHAR(MAX),
    question_answers_json NVARCHAR(MAX),
    integrated_diagnosis NVARCHAR(200),
    diagnosis_confidence FLOAT,
    syndrome_type NVARCHAR(100),
    ali_description NVARCHAR(MAX),
    chat_history_json NVARCHAR(MAX),
    model_version NVARCHAR(50),
    create_time DATETIME DEFAULT GETDATE(),
    update_time DATETIME DEFAULT GETDATE()
);
GO

CREATE TABLE ChatHistory (
    chat_id INT PRIMARY KEY IDENTITY(1,1),
    user_id INT NOT NULL,
    session_id NVARCHAR(100) DEFAULT 'default',
    message NVARCHAR(MAX),
    response NVARCHAR(MAX),
    timestamp DATETIME DEFAULT GETDATE()
);
GO
ALTER TABLE ChatHistory ADD CONSTRAINT FK_ChatHistory_User FOREIGN KEY (user_id) REFERENCES Users(user_id);
GO

CREATE TABLE TCM_Syndromes (
    syndrome_id INT PRIMARY KEY IDENTITY(1,1),
    syndrome_code NVARCHAR(50) UNIQUE,
    syndrome_name NVARCHAR(100) NOT NULL,
    syndrome_category NVARCHAR(50),
    symptoms_description NVARCHAR(1000),
    tongue_manifestation NVARCHAR(500),
    pulse_manifestation NVARCHAR(500),
    facial_manifestation NVARCHAR(500),
    treatment_principle NVARCHAR(500),
    acupuncture_points NVARCHAR(500),
    source_references NVARCHAR(500),
    create_time DATETIME DEFAULT GETDATE()
);
GO

-- 索引
CREATE INDEX idx_diagnosis_syndrome ON DiagnosisRecords(syndrome_type);
CREATE INDEX idx_patients_code ON Patients(patient_code);
CREATE INDEX idx_chat_user ON ChatHistory(user_id);
GO